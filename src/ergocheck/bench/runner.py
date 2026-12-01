"""Run the ergocheck analysis on benchmark clips (with a deterministic pose cache).

The expensive step is the MediaPipe pass; its raw landmarks are cached on disk keyed by the
video content and the pose settings, so re-scoring experiments (smoothers, angle maths,
plausibility changes) run in seconds. Everything after the pose pass is pure pandas/numpy.
"""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ergocheck.bench.clip import Clip, file_key

logger = logging.getLogger(__name__)

POSE_SETTINGS = {
    # what `ergocheck ergo` does by default
    "default": {"num_poses": 4, "detector": "topdown"},
    # one person assumed: classic single-pose pass, no tracking / subject selection
    "single": {"num_poses": 1, "detector": "topdown"},
    # GPU YOLOX + RTMPose (halpe26) 2D keypoints; world landmarks from MediaPipe on the same box (J3)
    "rtm": {"num_poses": 4, "detector": "rtmpose"},
    # same, 2D only (no world landmarks: only meaningful with --angles 2d)
    "rtm2d": {"num_poses": 4, "detector": "rtmpose-2d"},
    # J9: the default pass + a rotation-augmented retry of the missing / inverted frames (retry.py)
    "retry": {"num_poses": 4, "detector": "topdown", "retry": True},
    # J12: the same candidates, accepted only when consistent with the prediction from the surrounding good frames
    "seeded": {"num_poses": 4, "detector": "topdown", "retry": "seeded"},
    # J12: + gaps nothing verifies are filled from the prediction (flagged `predicted`, reported separately)
    "seeded_fill": {"num_poses": 4, "detector": "topdown", "retry": "predict"},
}


def cache_dir() -> Path:
    d = Path(os.environ.get("ERGOCHECK_BENCH_CACHE", "C:/Users/Tristan/projects/datasets/_bench_cache"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def pose_model_key() -> str:
    from ergocheck.pose import _default_model_path

    p = _default_model_path()
    return f"{p.stat().st_size}" if p.exists() else "nomodel"


def landmarks_for(clip: Clip, pose: str = "default", refresh: bool = False) -> tuple[pd.DataFrame, dict]:
    """Raw per-frame landmarks (landmarks.parquet schema) for a clip, cached."""
    if clip.landmarks is not None:
        return clip.landmarks, {"pose_s": 0.0, "cached": True, "aspect": clip.width / clip.height, "fps": clip.fps}
    cfg = POSE_SETTINGS[pose]
    if cfg.get("retry"):
        return _landmarks_retry(clip, pose, refresh)
    key = f"{Path(clip.video).stem}.{file_key(clip.video)}.{pose}.m{pose_model_key()}"
    pq = cache_dir() / f"{key}.landmarks.parquet"
    mj = cache_dir() / f"{key}.json"
    if pq.exists() and mj.exists() and not refresh:
        meta = json.loads(mj.read_text())
        meta["cached"] = True
        return pd.read_parquet(pq), meta
    from ergocheck.ingest import prepare_video
    from ergocheck.pose import estimate_subject_poses

    work = cache_dir() / "_work"
    work.mkdir(exist_ok=True)
    usable, vmeta = prepare_video(clip.video, work)
    t0 = time.time()
    stage: dict = {}
    df, sel, ts = estimate_subject_poses(usable, vmeta, timings=stage, **cfg)
    dt = time.time() - t0
    meta = {"stages": stage, "pose_s": dt, "aspect": vmeta.aspect, "fps": vmeta.fps, "frames": len(ts),
            "subject": sel.note(), "width": vmeta.width, "height": vmeta.height}
    df.to_parquet(pq, index=False)
    mj.write_text(json.dumps(meta))
    meta["cached"] = False
    return df, meta


def _landmarks_retry(clip: Clip, pose: str, refresh: bool) -> tuple[pd.DataFrame, dict]:
    """Cached landmarks of the plain pass with the missing / inverted frames re-detected (retry.augment_landmarks)."""
    base_cfg = {k: v for k, v in POSE_SETTINGS[pose].items() if k != "retry"}
    base = next(n for n, c in POSE_SETTINGS.items() if c == base_cfg and not c.get("retry"))
    df0, meta0 = landmarks_for(clip, base, refresh)
    if POSE_SETTINGS[pose]["retry"] in ("seeded", "predict"):
        return _landmarks_seeded(clip, pose, df0, meta0, refresh)
    key = f"{Path(clip.video).stem}.{file_key(clip.video)}.{pose}.m{pose_model_key()}"
    pq, mj = cache_dir() / f"{key}.landmarks.parquet", cache_dir() / f"{key}.json"
    if pq.exists() and mj.exists() and not refresh:
        meta = json.loads(mj.read_text())
        meta["cached"] = True
        return pd.read_parquet(pq), meta
    from ergocheck.ingest import prepare_video
    from ergocheck.retry import augment_landmarks

    usable, vmeta = prepare_video(clip.video, cache_dir() / "_work")
    df, st = augment_landmarks(df0, usable, vmeta)
    meta = {**meta0, "retry": {"bad": st.bad, "missing": st.missing, "inverted": st.inverted, "recovered": st.recovered,
                               "by_rotation": {str(k): v for k, v in st.by_rotation.items()}, "calls": st.calls,
                               "retry_s": st.seconds}}
    df.to_parquet(pq, index=False)
    mj.write_text(json.dumps(meta))
    meta["cached"] = False
    return df, meta


def _landmarks_seeded(clip: Clip, pose: str, df0: pd.DataFrame, meta0: dict, refresh: bool):
    """J12: detector candidates of every rotation are cached once (`.cands.pkl`); the verification / fill is redone on
    every call (seconds), so its thresholds can change without new detector calls."""
    import pickle
    from types import SimpleNamespace

    from ergocheck import seeded_retry as SR

    key = f"{Path(clip.video).stem}.{file_key(clip.video)}.seeded.m{pose_model_key()}"
    pk = cache_dir() / f"{key}.cands.pkl"
    if pk.exists() and not refresh:
        cands, cst = pickle.load(open(pk, "rb"))
    else:
        from ergocheck.ingest import prepare_video

        usable, vmeta = prepare_video(clip.video, cache_dir() / "_work")
        cands, cst = SR.collect_candidates(df0, usable, vmeta)
        pickle.dump((cands, cst), open(pk, "wb"))
    meta = SimpleNamespace(aspect=meta0.get("aspect") or clip.width / clip.height)
    df, st = SR.apply_selection(df0, cands, meta, predict=POSE_SETTINGS[pose]["retry"] == "predict")
    meta_out = {**meta0, "cached": True, "retry": {"bad": st.bad, "candidates": st.candidates, "verified": st.verified,
                                                    "rejected": st.rejected, "predicted": st.predicted,
                                                    "by_rotation": {str(k): v for k, v in st.by_rotation.items()},
                                                    "calls": cst.calls, "retry_s": cst.collect_s + st.select_s}}
    return df, meta_out


# ---------------------------------------------------------------------------
# Pipelines: raw landmarks -> per-frame score table (what reba_scores.csv holds)
# ---------------------------------------------------------------------------
def _score(cleaned: pd.DataFrame, aspect: float, angles: str | None = "2d") -> tuple[pd.DataFrame, pd.DataFrame]:
    """The named pipelines pin their angle path ("2d" = the image-plane angles, so old and new commits stay
    comparable); angles=None uses whatever the engine defaults to."""
    from ergocheck.ergo import score_all_frames

    try:
        if angles is None or angles == "2d" and "angles" not in score_all_frames.__code__.co_varnames:
            return cleaned, score_all_frames(cleaned, aspect=aspect)  # older commits: no `angles` argument
        return cleaned, score_all_frames(cleaned, aspect=aspect, angles=angles)
    except TypeError:  # commits before the aspect fix: no aspect argument
        return cleaned, score_all_frames(cleaned)


def pipeline_savgol(lm: pd.DataFrame, aspect: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Visibility filter + gap fill + Savitzky-Golay (the pre-plausibility cleaner)."""
    from ergocheck.clean import clean_landmarks

    return _score(clean_landmarks(lm, smoother="savgol"), aspect)


def pipeline_one_euro(lm: pd.DataFrame, aspect: float):
    from ergocheck.clean import clean_landmarks

    return _score(clean_landmarks(lm, smoother="one_euro"), aspect)


def pipeline_raw(lm: pd.DataFrame, aspect: float):
    """No cleaning at all (visibility < 0.5 is NOT masked): upper bound of detector noise."""
    return _score(lm, aspect)


def pipeline_plausibility(lm: pd.DataFrame, aspect: float):
    """Current default of `ergocheck ergo`: plausibility layer (outliers + RTS smoother)."""
    from ergocheck.plausibility import apply_plausibility

    return _score(apply_plausibility(lm, aspect).df, aspect)


def pipeline_plaus_3d(lm: pd.DataFrame, aspect: float):
    """Plausibility layer + anatomical 3D angles, both sides (stage 2a)."""
    from ergocheck.plausibility import apply_plausibility

    return _score(apply_plausibility(lm, aspect).df, aspect, "3d")


def pipeline_plaus_default(lm: pd.DataFrame, aspect: float):
    """Plausibility layer + the engine's default angle path (what `ergocheck ergo` does)."""
    from ergocheck.plausibility import apply_plausibility

    return _score(apply_plausibility(lm, aspect).df, aspect, None)


def pipeline_plaus_hybrid(lm: pd.DataFrame, aspect: float):
    """Plausibility layer + 3D angles with the 2D sagittal angles in side views."""
    from ergocheck.plausibility import apply_plausibility

    return _score(apply_plausibility(lm, aspect).df, aspect, "hybrid")


def pipeline_plaus_fit3d(lm: pd.DataFrame, aspect: float):
    """Plausibility layer + anatomical angles on the kinematic body fit (stage 2b)."""
    from ergocheck.plausibility import apply_plausibility

    return _score(apply_plausibility(lm, aspect).df, aspect, "fit3d")


def pipeline_plaus_hybrid_fit(lm: pd.DataFrame, aspect: float):
    """Plausibility layer + hybrid angles with the fitted 3D points."""
    from ergocheck.plausibility import apply_plausibility
    from ergocheck.seeded_retry import mark_predicted

    cleaned, scores = _score(apply_plausibility(lm, aspect).df, aspect, "hybrid_fit")
    return cleaned, mark_predicted(scores, lm)  # J12: no-op unless the pose pass filled predicted frames


def pipeline_plaus_hybrid_fit_worse(lm: pd.DataFrame, aspect: float):
    """plaus_hybrid_fit with the unscored frames filled from the higher-scored bracketing frame (J10)."""
    from ergocheck.ergo import score_all_frames
    from ergocheck.plausibility import apply_plausibility

    cleaned = apply_plausibility(lm, aspect).df
    return cleaned, score_all_frames(cleaned, aspect=aspect, angles="hybrid_fit", gap_fill="worse")


def pipeline_plaus_hybrid_fit_deep(lm: pd.DataFrame, aspect: float):
    """plaus_hybrid_fit with deep bends scored (J10)."""
    from ergocheck.ergo import score_all_frames
    from ergocheck.plausibility import apply_plausibility

    cleaned = apply_plausibility(lm, aspect).df
    return cleaned, score_all_frames(cleaned, aspect=aspect, angles="hybrid_fit", deep_bends=True)


def pipeline_plaus_lifter(lm: pd.DataFrame, aspect: float):
    """Plausibility layer + hybrid angles on the learned 3D lifter (J6)."""
    from ergocheck.plausibility import apply_plausibility

    return _score(apply_plausibility(lm, aspect).df, aspect, "lifter")


def pipeline_plaus_lifter_fit(lm: pd.DataFrame, aspect: float):
    """Plausibility layer + kinematic fit with the lifter's 3D as its world-landmark prior (J6)."""
    from ergocheck.plausibility import apply_plausibility

    return _score(apply_plausibility(lm, aspect).df, aspect, "lifter_fit")


PIPELINES = {
    "plaus_lifter": pipeline_plaus_lifter,
    "plaus_lifter_fit": pipeline_plaus_lifter_fit,
    "plaus_fit3d": pipeline_plaus_fit3d,
    "plaus_hybrid_fit": pipeline_plaus_hybrid_fit,
    "plaus_hybrid_fit_worse": pipeline_plaus_hybrid_fit_worse,
    "plaus_hybrid_fit_deep": pipeline_plaus_hybrid_fit_deep,
    "plaus_default": pipeline_plaus_default,
    "plaus_3d": pipeline_plaus_3d,
    "plaus_hybrid": pipeline_plaus_hybrid,
    "savgol": pipeline_savgol,
    "plausibility": pipeline_plausibility,
    "one_euro": pipeline_one_euro,
    "raw": pipeline_raw,
}
DEFAULT_PIPELINES = ["savgol", "plausibility"]


@dataclass
class ClipRun:
    clip: Clip
    pipeline: str
    scores: pd.DataFrame
    landmarks: pd.DataFrame  # raw detector output
    cleaned: pd.DataFrame  # what the pipeline scored
    meta: dict


def run_clip(clip: Clip, pipeline: str, pose: str = "default", refresh: bool = False) -> ClipRun:
    lm, meta = landmarks_for(clip, pose, refresh)
    aspect = meta.get("aspect") or clip.width / clip.height
    cleaned, scores = PIPELINES[pipeline](lm.copy(), aspect)  # pipelines must never mutate the raw landmarks
    return ClipRun(clip, pipeline, scores, lm, cleaned, meta)
