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

DEFAULT_WEIGHTS = Path(os.environ.get("ERGOCHECK_LIFTER", "C:/Users/Tristan/projects/datasets/lifter/lifter_v1.npz"))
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

    def predict(self, uv: np.ndarray, vis: np.ndarray, chunk: int = 4000) -> np.ndarray:
        """uv (T,NJ,2) image-height units (NaN = missing), vis (T,NJ) -> (T,NJ,3) root-relative, torso units."""
        T = len(uv)
        feats, _ = build_features(uv[None], vis[None])
        f = feats[0]
        fp = np.pad(f, ((self.pad, self.pad), (0, 0)), mode="edge")
        out = np.empty((T, NJ * 3), np.float32)
        for s in range(0, T, chunk):
            e = min(T, s + chunk)
            out[s:e] = self._forward(fp[s:e + 2 * self.pad])
        return out.reshape(T, NJ, 3)
