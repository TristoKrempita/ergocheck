"""Torch model + export for the lifter (TRAINING ONLY: needs torch; inference is numpy, see infer.py).

Architecture (VideoPose3D-style temporal convolutions, non-causal, valid padding):
  expand conv (k=3) -> N residual blocks [conv k=3 dilation d, conv k=1] -> 1x1 head -> NJ*3
Receptive field = 1 + 2 * (1 + sum(dilations)) frames (dilations 3, 9, 27 -> 81 frames = 3.2 s at 25 fps).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from ergocheck.lift.features import N_FEAT
from ergocheck.lift.mocap import J, NJ

DILATIONS = (3, 9, 27)
RECEPTIVE = 1 + 2 * (1 + sum(DILATIONS))  # 81
PAD = (RECEPTIVE - 1) // 2                # 40 frames of context each side

# bones whose direction the loss supervises (parent joint, child joint)
BONES = [("l_shoulder", "l_elbow"), ("r_shoulder", "r_elbow"), ("l_elbow", "l_wrist"), ("r_elbow", "r_wrist"),
         ("l_hip", "l_knee"), ("r_hip", "r_knee"), ("l_knee", "l_ankle"), ("r_knee", "r_ankle"),
         ("l_ear", "nose"), ("r_ear", "nose"), ("l_hip", "l_shoulder"), ("r_hip", "r_shoulder")]
BONE_IDX = torch.tensor([[J[a], J[b]] for a, b in BONES])


class Block(nn.Module):
    def __init__(self, c: int, d: int, p: float):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 3, dilation=d, bias=False)
        self.b1 = nn.BatchNorm1d(c)
        self.c2 = nn.Conv1d(c, c, 1, bias=False)
        self.b2 = nn.BatchNorm1d(c)
        self.drop = nn.Dropout(p)
        self.d = d

    def forward(self, x):
        y = self.drop(torch.relu(self.b1(self.c1(x))))
        y = self.drop(torch.relu(self.b2(self.c2(y))))
        return x[:, :, self.d:-self.d] + y


class Lifter(nn.Module):
    def __init__(self, channels: int = 512, dropout: float = 0.15):
        super().__init__()
        self.expand = nn.Conv1d(N_FEAT, channels, 3, bias=False)
        self.bn = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(channels, d, dropout) for d in DILATIONS)
        self.head = nn.Conv1d(channels, NJ * 3, 1)

    def forward(self, x):  # x (B, T, F) -> (B, T - 2*PAD, NJ, 3)
        x = self.drop(torch.relu(self.bn(self.expand(x.transpose(1, 2)))))
        for b in self.blocks:
            x = b(x)
        y = self.head(x).transpose(1, 2)
        return y.reshape(y.shape[0], y.shape[1], NJ, 3)


def lifter_loss(pred: torch.Tensor, target: torch.Tensor, w_dir: float = 0.5) -> tuple[torch.Tensor, dict]:
    """MPJPE (torso units) + cosine loss on bone directions. Both (B,T,NJ,3)."""
    mpjpe = torch.linalg.norm(pred - target, dim=-1).mean()
    bi = BONE_IDX.to(pred.device)
    dp = pred[:, :, bi[:, 1]] - pred[:, :, bi[:, 0]]
    dt = target[:, :, bi[:, 1]] - target[:, :, bi[:, 0]]
    cos = torch.nn.functional.cosine_similarity(dp, dt, dim=-1, eps=1e-6)
    def trunk(p):
        return (0.5 * (p[:, :, J["l_shoulder"]] + p[:, :, J["r_shoulder"]])
                - 0.5 * (p[:, :, J["l_hip"]] + p[:, :, J["r_hip"]]))

    cos_t = torch.nn.functional.cosine_similarity(trunk(pred), trunk(target), dim=-1, eps=1e-6)
    ang = (1 - torch.cat([cos, cos_t[..., None]], -1)).mean()
    return mpjpe + w_dir * ang, {"mpjpe": float(mpjpe), "dir": float(ang)}


def _fold(conv: nn.Conv1d, bn: nn.BatchNorm1d | None):
    w = conv.weight.detach().cpu().numpy().astype(np.float32)
    b = conv.bias.detach().cpu().numpy() if conv.bias is not None else np.zeros(w.shape[0], np.float32)
    if bn is not None:
        g = bn.weight.detach().cpu().numpy() / np.sqrt(bn.running_var.detach().cpu().numpy() + bn.eps)
        w = w * g[:, None, None]
        b = (b - bn.running_mean.detach().cpu().numpy()) * g + bn.bias.detach().cpu().numpy()
    return w.astype(np.float32), b.astype(np.float32)


def export_npz(model: Lifter, path: str, meta: dict | None = None) -> None:
    """Fold BatchNorm and save plain arrays for the numpy runtime (infer.py)."""
    model.eval()
    out = {}
    out["expand_w"], out["expand_b"] = _fold(model.expand, model.bn)
    for i, b in enumerate(model.blocks):
        out[f"b{i}_w1"], out[f"b{i}_b1"] = _fold(b.c1, b.b1)
        out[f"b{i}_w2"], out[f"b{i}_b2"] = _fold(b.c2, b.b2)
    out["head_w"], out["head_b"] = _fold(model.head, None)
    out["dilations"] = np.array(DILATIONS)
    for k, v in (meta or {}).items():
        out[f"meta_{k}"] = np.array(v)
    np.savez_compressed(path, **out)
