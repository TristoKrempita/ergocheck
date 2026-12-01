"""Lifter v2 (TRAINING ONLY: needs torch; inference is numpy, see infer.py).

Same dilated temporal convolutions as v1 (model.py), but the head is structured:
  * per frame, a unit direction for each of the NB bones of the kinematic tree (skeleton.py),
  * per bone ONE length for the whole window (mean over time of a per-frame log-length output),
  * per frame, per bone an angular uncertainty sigma (radians).
Joints are rebuilt by walking the tree, so bone lengths are constant over time (the per-frame v1 output was not).
Loss: MPJPE (torso units) + cosine direction loss on all bones + log-length loss + Gaussian NLL of the bone
direction error angle (detached from the direction so the uncertainty head cannot degrade the mean).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ergocheck.lift.features import N_FEAT
from ergocheck.lift.mocap import J, NJ
from ergocheck.lift.model import DILATIONS, PAD, RECEPTIVE, Block, _fold  # noqa: F401
from ergocheck.lift.skeleton import BI, NB, JOINT_BONE  # noqa: F401

SIGMA_MIN, SIGMA_MAX = 0.01, 1.5  # rad


def _bv(p: torch.Tensor) -> torch.Tensor:
    """Joints (...,NJ,3) -> bone vectors (...,NB,3); torch twin of skeleton.bone_vectors."""
    mid_hip = 0.5 * (p[..., J["l_hip"], :] + p[..., J["r_hip"], :])
    mid_sh = 0.5 * (p[..., J["l_shoulder"], :] + p[..., J["r_shoulder"], :])

    def d(a, b):
        return p[..., J[b], :] - p[..., J[a], :]

    return torch.stack([
        p[..., J["l_hip"], :] - mid_hip, mid_sh - mid_hip, p[..., J["l_shoulder"], :] - mid_sh,
        p[..., J["nose"], :] - mid_sh, p[..., J["l_ear"], :] - mid_sh, p[..., J["r_ear"], :] - mid_sh,
        d("l_shoulder", "l_elbow"), d("l_elbow", "l_wrist"), d("r_shoulder", "r_elbow"), d("r_elbow", "r_wrist"),
        d("l_hip", "l_knee"), d("l_knee", "l_ankle"), d("r_hip", "r_knee"), d("r_knee", "r_ankle"),
    ], dim=-2)


def _joints(vec: torch.Tensor) -> torch.Tensor:
    """Bone vectors (...,NB,3) -> joints (...,NJ,3) (torch twin of skeleton.joints_from_bones)."""
    def b(n):
        return vec[..., BI[n], :]

    parts = [None] * NJ
    parts[J["l_hip"]], parts[J["r_hip"]] = b("pelvis"), -b("pelvis")
    mid_sh = b("trunk")
    parts[J["l_shoulder"]], parts[J["r_shoulder"]] = mid_sh + b("shoulders"), mid_sh - b("shoulders")
    parts[J["nose"]], parts[J["l_ear"]], parts[J["r_ear"]] = mid_sh + b("nose"), mid_sh + b("l_ear"), mid_sh + b("r_ear")
    for s in "lr":
        parts[J[f"{s}_elbow"]] = parts[J[f"{s}_shoulder"]] + b(f"{s}_upper_arm")
        parts[J[f"{s}_wrist"]] = parts[J[f"{s}_elbow"]] + b(f"{s}_forearm")
        parts[J[f"{s}_knee"]] = parts[J[f"{s}_hip"]] + b(f"{s}_thigh")
        parts[J[f"{s}_ankle"]] = parts[J[f"{s}_knee"]] + b(f"{s}_shank")
    return torch.stack(parts, dim=-2)


class Lifter2(nn.Module):
    def __init__(self, channels: int = 512, dropout: float = 0.15):
        super().__init__()
        self.expand = nn.Conv1d(N_FEAT, channels, 3, bias=False)
        self.bn = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(channels, d, dropout) for d in DILATIONS)
        self.head = nn.Conv1d(channels, NB * 3 + NB, 1)  # directions, log lengths
        self.sig = nn.Conv1d(channels, NB, 1)            # log sigma, fed with detached features (no gradient into the trunk)
        with torch.no_grad():
            self.head.bias[NB * 3:].zero_()
            self.sig.bias.fill_(float(np.log(0.3)))

    def forward(self, x):
        """x (B,T,F) -> dict: dirs (B,T',NB,3) unit, loglen (B,NB) window mean, sigma (B,T',NB) rad, joints (B,T',NJ,3)."""
        x = self.drop(torch.relu(self.bn(self.expand(x.transpose(1, 2)))))
        for blk in self.blocks:
            x = blk(x)
        h = torch.cat([self.head(x), self.sig(x.detach())], dim=1).transpose(1, 2)  # (B,T',NB*5)
        B, T = h.shape[:2]
        dirs = torch.nn.functional.normalize(h[..., :NB * 3].reshape(B, T, NB, 3), dim=-1, eps=1e-6)
        loglen = h[..., NB * 3:NB * 4].mean(dim=1).clamp(-4.0, 2.0)
        # clamp in log space: clamping after exp() gives 0 * inf = NaN gradients once exp overflows
        sigma = torch.exp(h[..., NB * 4:].clamp(float(np.log(SIGMA_MIN)), float(np.log(SIGMA_MAX))))
        joints = _joints(dirs * torch.exp(loglen)[:, None, :, None])
        return {"dirs": dirs, "loglen": loglen, "sigma": sigma, "joints": joints}


# loss-only directions that are not tree bones but matter for the angles (as in v1): head pitch (ear -> nose) and the
# trunk's left / right edges (hip -> shoulder, which carry the trunk's twist and side bend)
EXTRA = [("l_ear", "nose"), ("r_ear", "nose"), ("l_hip", "l_shoulder"), ("r_hip", "r_shoulder")]
EXTRA_IDX = torch.tensor([[J[a], J[b]] for a, b in EXTRA])


def lifter2_loss(out: dict, target: torch.Tensor, w_dir: float = 1.0, w_len: float = 0.5, w_nll: float = 0.1,
                 w_extra: float = 1.0):
    """target (B,T',NJ,3) root-relative torso units. Returns (loss, parts)."""
    mpjpe = torch.linalg.norm(out["joints"] - target, dim=-1).mean()
    tv = _bv(target)
    tl = torch.linalg.norm(tv, dim=-1)                       # (B,T',NB)
    tdir = tv / tl.clamp_min(1e-6)[..., None]
    cos = (out["dirs"] * tdir).sum(-1).clamp(-1, 1)           # (B,T',NB)
    dirloss = (1 - cos).mean()
    if w_extra:
        ei = EXTRA_IDX.to(target.device)
        pe = out["joints"][:, :, ei[:, 1]] - out["joints"][:, :, ei[:, 0]]
        te = target[:, :, ei[:, 1]] - target[:, :, ei[:, 0]]
        dirloss = dirloss + w_extra * (1 - torch.nn.functional.cosine_similarity(pe, te, dim=-1, eps=1e-6)).mean()
    len_loss = (out["loglen"] - torch.log(tl.mean(dim=1).clamp_min(1e-3))).abs().mean()
    ang = torch.acos((out["dirs"].detach() * tdir).sum(-1).clamp(-1 + 1e-6, 1 - 1e-6))
    sig = out["sigma"]
    nll = (ang ** 2 / (2 * sig ** 2) + 2 * torch.log(sig)).mean()  # 2-D isotropic Gaussian on the tangent plane
    loss = mpjpe + w_dir * dirloss + w_len * len_loss + w_nll * nll
    return loss, {"mpjpe": mpjpe.item(), "dir": dirloss.item(), "len": len_loss.item(), "nll": nll.item(),
                  "sig_med": sig.median().item()}


def export_npz2(model: Lifter2, path: str, meta: dict | None = None) -> None:
    """Fold BatchNorm and save plain arrays for the numpy runtime (infer.py). Format version 2."""
    model.eval()
    out = {}
    out["expand_w"], out["expand_b"] = _fold(model.expand, model.bn)
    for i, b in enumerate(model.blocks):
        out[f"b{i}_w1"], out[f"b{i}_b1"] = _fold(b.c1, b.b1)
        out[f"b{i}_w2"], out[f"b{i}_b2"] = _fold(b.c2, b.b2)
    hw, hb = _fold(model.head, None)
    sw, sb = _fold(model.sig, None)
    out["head_w"], out["head_b"] = np.concatenate([hw, sw]), np.concatenate([hb, sb])
    out["dilations"] = np.array(DILATIONS)
    out["meta_version"] = np.array(2)
    for k, v in (meta or {}).items():
        out[f"meta_{k}"] = np.array(v)
    np.savez_compressed(path, **out)
