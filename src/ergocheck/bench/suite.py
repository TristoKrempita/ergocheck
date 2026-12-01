"""Orchestration: load datasets, run pipelines, score, write JSON + markdown."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ergocheck.bench import evaluate as E
from ergocheck.bench import metrics as M
from ergocheck.bench import report, runner
from ergocheck.bench.clip import Clip

DATASETS = ("synthetic", "andy", "hand")
EXTERNAL_DATASETS = ("comfi",)  # second, independent lab (J0c); only run with --suite ext2
DATA_DIR = Path(__file__).parent / "data"


def git_rev() -> str:
    try:
        root = Path(__file__).resolve().parents[3]
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "-uno", "src"],
                               capture_output=True, text=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def _andy_sync_known() -> dict:
    p = DATA_DIR / "andy_sync.json"
    return json.loads(p.read_text()) if p.exists() else {}


# A trial window: (trial, start_s, dur_s). Windows are chosen where the worker is active.
def andy_trials(subset: str) -> list[str]:
    from ergocheck.bench import andy
    return list(andy.SUBSETS[subset])


ANDY_WINDOWS = {
    "quick": [
        ("Participant_5124_Setup_B_Seq_1_Trial_1", 20, 30),
        ("Participant_5124_Setup_B_Seq_4_Trial_2", 30, 30),
        ("Participant_909_Setup_A_Seq_1_Trial_1", 20, 30),
        ("Participant_909_Setup_A_Seq_3_Trial_1", 30, 30),
    ],
}
ANDY_WINDOWS["full"] = [(t, s, 45) for t, s, _ in ANDY_WINDOWS["quick"]] + [
    ("Participant_5124_Setup_B_Seq_1_Trial_1", 80, 45), ("Participant_5124_Setup_B_Seq_4_Trial_2", 90, 45),
    ("Participant_909_Setup_A_Seq_1_Trial_1", 80, 45), ("Participant_909_Setup_A_Seq_3_Trial_1", 90, 45),
]


# Held-out suite: participants the engine was never tuned on (see research_notes/heldout-validation.md).
# One 45 s window per trial, same trials fetched for both cameras. Windows are fixed here, before any
# engine result was looked at; they are not tuned.
ANDY_WINDOWS["heldout"] = [(t, 30, 45) for t in andy_trials("heldout")]
ANDY_WINDOWS["val"] = [(t, 30, 45) for t in andy_trials("val")]  # participant 8524 (lifter-v3 recipe selection)
SUITES = {"tuning": None, "heldout": "heldout", "ext2": "ext2", "val": "val"}


def resolve_subset(suite: str, subset: str) -> str:
    """`--suite heldout` selects the held-out trials; `--suite tuning` keeps the --subset choice."""
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r} (tuning | heldout | ext2 | val)")
    return SUITES[suite] or subset


def clip_suite(subset: str) -> str:
    return subset if subset in ("heldout", "ext2", "val") else "tuning"


def _sync_key(trial: str, camera: str) -> str:
    from ergocheck.bench import andy
    return andy.clip_id(trial, camera)


def _andy_cameras(subset: str, camera: str = "all") -> tuple[str, ...]:
    from ergocheck.bench import andy
    cams = andy.SUBSET_CAMERAS.get(subset, ("camera1",))
    return cams if camera == "all" else tuple(c for c in cams if c == camera)


def load_clips(dataset: str, subset: str, pose: str, log=print, camera: str = "all") -> list[Clip]:
    if dataset == "synthetic":
        from ergocheck.bench import synthetic
        return synthetic.list_clips(subset)
    if dataset == "hand":
        from ergocheck.bench import handlabel
        return handlabel.load_clips()
    if dataset == "andy":
        from ergocheck.bench import andy, view
        root = andy.dataset_root()
        known = _andy_sync_known()
        clips = []
        for trial, start, dur in ANDY_WINDOWS[subset]:
          for cam in _andy_cameras(subset, camera):
            if not (root / "processed" / f"{trial}.xsens.parquet").exists() or not andy.video_path(root, trial, cam).exists():
                log(f"andy: {trial} {cam} not downloaded, run `bench fetch --subset {subset}`")
                continue
            key = _sync_key(trial, cam)
            if _andy_quality_known().get(key, {}).get("ok") is False:  # a stored sync verdict (val suite) fails: not scored
                log(f"andy: {key} skipped, its video/Xsens sync failed the quality rule")
                continue
            off = known.get(key)
            clip = andy.load_clip(trial, root, start_s=start, dur_s=dur, offset_s=off if off is not None else 0.0, camera=cam)
            lm, meta = runner.landmarks_for(clip, pose)
            xs = pd.read_parquet(root / "processed" / f"{trial}.xsens.parquet", columns=["t"] + [
                f"pos_{s}_{a}" for s in ("RightUpperArm", "LeftUpperArm") for a in "z"])
            z = 0.5 * (xs["pos_RightUpperArm_z"].to_numpy() + xs["pos_LeftUpperArm_z"].to_numpy())
            if off is None:
                est = view.estimate_offset(lm, clip.fps, xs["t"].to_numpy(), z, start_s=start)
                log(f"andy: sync estimate {key}@{start}: {est}")
                off = est["offset"]
                if not np.isfinite(off):
                    log("  no sync possible, skipping clip")
                    continue
                clip = andy.load_clip(trial, root, start_s=start, dur_s=dur, offset_s=off, camera=cam)
            clip.tags["offset_s"] = off
            full = andy.load_clip(trial, root, start_s=start, dur_s=dur, offset_s=off, camera=cam)
            hv = view.estimate_view(lm, full.gt["heading_deg"].to_numpy(), meta.get("aspect") or clip.width / clip.height)
            clip.view_deg = hv
            clips.append(clip)
        return clips
    if dataset == "comfi":
        return _comfi_clips(subset, pose, log, camera)
    raise ValueError(dataset)


def _comfi_cameras(subset: str, camera: str = "all") -> tuple[str, ...]:
    from ergocheck.bench import comfi
    cams = comfi.SUBSET_CAMERAS[subset]
    return cams if camera == "all" else tuple(c for c in cams if c == camera)


def _comfi_clips(subset: str, pose: str, log=print, camera: str = "all") -> list[Clip]:
    """COMFI clips: the first 30 s of each trial; mocap is hardware-aligned to the video, so offset 0."""
    from ergocheck.bench import comfi, view
    root = comfi.dataset_root()
    start, dur = comfi.SUBSET_WINDOWS[subset]
    clips = []
    for pid, task in comfi.SUBSETS[subset]:
        for cam in _comfi_cameras(subset, camera):
            if not comfi.gt_path(root, pid, task).exists() or not comfi.video_path(root, pid, task, cam).exists():
                log(f"comfi: {pid} {task} {cam} not downloaded, run `bench fetch --subset {subset}`")
                continue
            clip = comfi.load_clip(pid, task, cam, root, start_s=start, dur_s=dur)
            lm, meta = runner.landmarks_for(clip, pose)
            clip.view_deg = view.estimate_view(lm, clip.gt["heading_deg"].to_numpy(),
                                               meta.get("aspect") or clip.width / clip.height)
            clips.append(clip)
    return clips


def run_suite(datasets: list[str], subset: str = "quick", pipelines: list[str] | None = None,
              poses: list[str] | None = None, name: str = "run", log=print, camera: str = "all") -> dict:
    pipelines = pipelines or runner.DEFAULT_PIPELINES
    poses = poses or ["default"]
    pose = ",".join(poses)
    t_wall = time.time()
    res: dict = {"meta": {"name": name, "git": git_rev(), "subset": subset, "suite": clip_suite(subset), "camera": camera, "pose": pose,
                          "pipelines": pipelines, "datasets": datasets}, "runs": {}}
    pose_s = 0.0
    jobs = []
    for ds in datasets:
        for ps in (["-"] if ds == "synthetic" else poses):
            jobs.append((ds, ps))
    for ds, ps in jobs:
        clips = load_clips(ds, subset, ps, log, camera)
        if not clips:
            log(f"{ds}: no clips")
            continue
        label = ds if ps == "-" else f"{ds}:{ps}"
        for pl in pipelines:
            all_pairs, all_reba, gl, covs, per_clip = [], [], [], [], {}
            for c in clips:
                run = runner.run_clip(c, pl, "default" if ps == "-" else ps)
                if not run.meta.get("cached"):
                    pose_s += run.meta.get("pose_s", 0.0)
                pairs = E.build_pairs(run)
                all_pairs.append(pairs)
                rp = E.reba_pairs(run)
                if len(rp):
                    all_reba.append(rp)
                gl.append(E.glitch_table(run))
                cv = E.coverage(run)
                covs.append(cv)
                jt = {j: M.angle_stats(g["pred"], g["gt"])["mae"] for j, g in pairs.groupby("joint")}
                per_clip[c.id] = {**cv, "mae": jt}
            pairs = pd.concat(all_pairs, ignore_index=True)
            entry = {
                "gt_type": sorted({c.gt_dims for c in clips})[0],
                "coverage": {"clips": len(clips), "frames": sum(c["frames"] for c in covs),
                             "scored": sum(c["scored"] for c in covs),
                             "scored_frac": sum(c["scored"] for c in covs) / max(sum(c["frames"] for c in covs), 1)},
                "joints": E.joint_table(pairs),
                "peaks": E.clip_peak_table(pairs),
                "strata": E.strata_table(pairs),
                "per_clip": per_clip,
            }
            if all_reba:
                rb = pd.concat(all_reba, ignore_index=True)
                entry["reba"] = M.reba_agreement(rb["pred"], rb["gt"], rb["pred_level"], rb["gt_level"])
                if "gt_full" in rb and rb["gt_full"].notna().any():
                    entry["reba_full"] = M.reba_agreement(rb["pred"], rb["gt_full"], rb["pred_level"], rb["gt_full_level"])
            if gl:
                keys = [k for k in gl[0] if isinstance(gl[0][k], (int, float))]
                tot = {k: float(np.nansum([g.get(k, 0) for g in gl])) for k in keys}
                nfr = max(tot.get("n_frames", 1), 1)
                tot["glitch_rate"] = tot["glitch_frames"] / nfr
                for k in keys:
                    if k.endswith(("_jerk", "_jump_rate")):
                        tot[k] = float(np.nanmean([g.get(k, np.nan) for g in gl]))
                for k in ("kin_frames", "bone_frames", "glitch_frames", "events", "n_frames", "raw_glitch_frames"):
                    if k in tot:
                        tot[k] = int(tot[k])
                entry["glitch"] = tot
            res["runs"][f"{label}/{pl}"] = entry
            log(f"done {label}/{pl}")
    res["meta"]["pose_s"] = pose_s
    res["meta"]["wall_s"] = time.time() - t_wall
    return res


def clean_nan(o):
    if isinstance(o, dict):
        return {k: clean_nan(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean_nan(v) for v in o]
    if isinstance(o, float) and (o != o):
        return None
    return o


def write_results(res: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(clean_nan(res), indent=1, sort_keys=True, default=float))
    (out_dir / "report.md").write_text(report.render_report(_nan_restore(res)))


def _nan_restore(o):
    if isinstance(o, dict):
        return {k: _nan_restore(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_nan_restore(v) for v in o]
    return float("nan") if o is None else o


def load_results(path: Path) -> dict:
    p = Path(path)
    if p.is_dir():
        p = p / "results.json"
    return _nan_restore(json.loads(p.read_text()))


def sync_subset(subset: str = "heldout", search=(-30.0, 40.0), log=print, full_trial: bool = True) -> dict:
    """Estimate the video/Xsens offset of every clip in `subset` with view.estimate_offset (the same
    shoulder-height cross-correlation the tuning clips use), store the offsets in andy_sync.json and the
    peak quality (r, runner-up r2 more than 1 s away, valid frames) in andy_sync_quality.json.
    With `full_trial` the whole video is correlated (not just the scoring window): a 45 s window of repetitive
    work gives ambiguous peaks (r2 ~ r), a whole trial does not."""
    from ergocheck.bench import andy, view
    root = andy.dataset_root()
    known, quality = _andy_sync_known(), _andy_quality_known()
    for trial, start, dur in ANDY_WINDOWS[subset]:
        for cam in _andy_cameras(subset):
            key = _sync_key(trial, cam)
            w0, wd = (0.0, None) if full_trial else (start, dur)
            clip = andy.load_clip(trial, root, start_s=w0, dur_s=wd, offset_s=0.0, camera=cam)
            lm, _ = runner.landmarks_for(clip, "default")
            xs = pd.read_parquet(root / "processed" / f"{trial}.xsens.parquet", columns=["t"] + [
                f"pos_{s}_z" for s in ("RightUpperArm", "LeftUpperArm")])
            z = 0.5 * (xs["pos_RightUpperArm_z"].to_numpy() + xs["pos_LeftUpperArm_z"].to_numpy())
            est = view.estimate_offset(lm, clip.fps, xs["t"].to_numpy(), z, start_s=w0, search=search)
            log(f"sync {key}@{start}: {est}")
            if np.isfinite(est["offset"]):
                known[key] = round(est["offset"], 2)
                quality[key] = {**{k: (round(v, 3) if isinstance(v, float) else v) for k, v in est.items()}, "start_s": w0, "full_trial": full_trial}
    (DATA_DIR / "andy_sync.json").write_text(json.dumps(known, indent=1, sort_keys=True) + "\n")
    (DATA_DIR / "andy_sync_quality.json").write_text(json.dumps(quality, indent=1, sort_keys=True) + "\n")
    return known


def _andy_quality_known() -> dict:
    p = DATA_DIR / "andy_sync_quality.json"
    return json.loads(p.read_text()) if p.exists() else {}


def sync_check_comfi(subset: str = "ext2", search=(-3.0, 3.0), log=print) -> dict:
    """Independent check of the dataset's own video/mocap alignment: cross-correlate the detected shoulder-centre
    height with the mocap shoulder-centre height over the scored window (same estimator as `sync`). The aligned
    mocap should give offset ~0; the result is stored in comfi_sync_check.json and is NOT used to shift the GT."""
    from ergocheck.bench import comfi, view
    root = comfi.dataset_root()
    start, dur = comfi.SUBSET_WINDOWS[subset]
    out = {}
    for pid, task in comfi.SUBSETS[subset]:
        for cam in _comfi_cameras(subset):
            if not comfi.video_path(root, pid, task, cam).exists():
                continue
            clip = comfi.load_clip(pid, task, cam, root, start_s=start, dur_s=dur)
            lm, _ = runner.landmarks_for(clip, "default")
            tbl = comfi.gt_frame_table(pd.read_parquet(comfi.gt_path(root, pid, task)))
            est = view.estimate_offset(lm, clip.fps, tbl["t"].to_numpy(), tbl["sh_c_z"].to_numpy(),
                                       start_s=start, search=search)
            key = comfi.clip_id(pid, task, cam)
            log(f"sync-check {key}: {est}")
            out[key] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in est.items()}
    (DATA_DIR / "comfi_sync_check.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return out
