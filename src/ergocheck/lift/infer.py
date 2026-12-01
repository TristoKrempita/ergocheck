"""Numpy runtime of the trained lifter: no torch needed. Weights come from `model.export_npz`.

    lifter = Lifter.load(path)                       # path defaults to $ERGOCHECK_LIFTER or the packaged file
    pts = lifter.predict(uv, vis)                    # (T,NJ,2),(T,NJ) -> (T,NJ,3) torso units, gravity-aligned camera axes
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ergocheck.lift.features import build_features
from ergocheck.lift.mocap import NJ
from ergocheck.lift.skeleton import NB, structured

# v2 = lifter_v2.npz (copy of the seed-1 weights of research_notes/lifter-v2.md); v1 = lifter_v1b.npz (24 000 + 8 000 steps, lifter-prototype.md);
# lifter_v1.npz is a different, later 40 000-step v1 run that was never benchmarked
DEFAULT_WEIGHTS = Path(os.environ.get("ERGOCHECK_LIFTER", "C:/Users/Tristan/projects/datasets/lifter/lifter_v2.npz"))
_CACHE: dict[str, Lifter] = {}


def _conv(x: np.ndarray, w: np.ndarray, b: np.ndarray, d: int = 1) -> np.ndarray:
    """x (T,Cin), w (Cout,Cin,k) -> valid conv (T - d*(k-1), Cout)."""
    k = w.shape[2]
    T = x.shape[0] - d * (k - 1)
    acc = np.zeros((T, w.shape[0]), np.float32) + b
    for i in range(k):
        acc += x[i * d:i * d + T] @ w[:, :, i].T
    return acc


class Lifter:
    def __init__(self, weights: dict[str, np.ndarray]):
        self.w = weights
        self.dil = [int(d) for d in weights["dilations"]]
        self.pad = 1 + sum(self.dil)
        self.version = int(weights["meta_version"]) if "meta_version" in weights else 1

    @classmethod
    def load(cls, path: str | Path | None = None) -> Lifter:
        p = str(path or DEFAULT_WEIGHTS)
        if p not in _CACHE:
            if not Path(p).exists():
                raise FileNotFoundError(f"lifter weights not found: {p} (set ERGOCHECK_LIFTER; see research_notes/lifter-prototype.md)")
            with np.load(p) as z:
                _CACHE[p] = cls({k: z[k] for k in z.files})
        return _CACHE[p]

    def _forward(self, f: np.ndarray) -> np.ndarray:
        w = self.w
        x = np.maximum(_conv(f, w["expand_w"], w["expand_b"]), 0)
        for i, d in enumerate(self.dil):
            y = np.maximum(_conv(x, w[f"b{i}_w1"], w[f"b{i}_b1"], d), 0)
            y = np.maximum(_conv(y, w[f"b{i}_w2"], w[f"b{i}_b2"]), 0)
            x = x[d:-d] + y
        return _conv(x, w["head_w"], w["head_b"])

    def _raw(self, uv: np.ndarray, vis: np.ndarray, chunk: int = 4000) -> np.ndarray:
        T = len(uv)
        feats, _ = build_features(uv[None], vis[None])
        fp = np.pad(feats[0], ((self.pad, self.pad), (0, 0)), mode="edge")
        n_out = self.w["head_w"].shape[0]
        out = np.empty((T, n_out), np.float32)
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            out[s:e] = self._forward(fp[s:e + 2 * self.pad])
        return out

    def predict_full(self, uv: np.ndarray, vis: np.ndarray) -> dict:
        """uv (T,NJ,2) image-height units (NaN = missing), vis (T,NJ) ->
        joints (T,NJ,3) root-relative torso units, sigma (T,NB) bone-direction uncertainty in radians (v2 only, else
        NaN), lengths (NB,) the clip's constant bone lengths in torso units (v2 only)."""
        raw = self._raw(uv, vis)
        T = len(raw)
        if self.version < 2:
            return {"joints": raw.reshape(T, NJ, 3), "sigma": np.full((T, NB), np.nan, np.float32), "lengths": None}
        dirs = raw[:, :NB * 3].reshape(T, NB, 3)
        lengths = np.exp(raw[:, NB * 3:NB * 4].mean(axis=0))
        sigma = np.clip(np.exp(raw[:, NB * 4:NB * 5]), 0.01, 1.5)
        return {"joints": structured(dirs, lengths).astype(np.float32), "sigma": sigma.astype(np.float32),
                "lengths": lengths}

    def predict(self, uv: np.ndarray, vis: np.ndarray, chunk: int = 4000) -> np.ndarray:
        """uv (T,NJ,2) image-height units (NaN = missing), vis (T,NJ) -> (T,NJ,3) root-relative, torso units."""
        return self.predict_full(uv, vis)["joints"]
