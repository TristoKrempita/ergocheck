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


def load_clips(dataset: str, subset: str, pose: str, log=print) -> list[Clip]:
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
            if not (root / "processed" / f"{trial}.xsens.parquet").exists():
                log(f"andy: {trial} not downloaded, run `bench fetch --subset {subset}`")
                continue
            off = known.get(trial)
            clip = andy.load_clip(trial, root, start_s=start, dur_s=dur, offset_s=off if off is not None else 0.0)
            lm, meta = runner.landmarks_for(clip, pose)
            xs = pd.read_parquet(root / "processed" / f"{trial}.xsens.parquet", columns=["t"] + [
                f"pos_{s}_{a}" for s in ("RightUpperArm", "LeftUpperArm") for a in "z"])
            z = 0.5 * (xs["pos_RightUpperArm_z"].to_numpy() + xs["pos_LeftUpperArm_z"].to_numpy())
            if off is None:
                est = view.estimate_offset(lm, clip.fps, xs["t"].to_numpy(), z, start_s=start)
                log(f"andy: sync estimate {trial}@{start}: {est}")
                off = est["offset"]
                if not np.isfinite(off):
                    log("  no sync possible, skipping clip")
                    continue
                clip = andy.load_clip(trial, root, start_s=start, dur_s=dur, offset_s=off)
            clip.tags["offset_s"] = off
            full = andy.load_clip(trial, root, start_s=start, dur_s=dur, offset_s=off)
            hv = view.estimate_view(lm, full.gt["heading_deg"].to_numpy(), meta.get("aspect") or clip.width / clip.height)
            clip.view_deg = hv
            clips.append(clip)
        return clips
    raise ValueError(dataset)


def run_suite(datasets: list[str], subset: str = "quick", pipelines: list[str] | None = None,
              poses: list[str] | None = None, name: str = "run", log=print) -> dict:
    pipelines = pipelines or runner.DEFAULT_PIPELINES
    poses = poses or ["default"]
    pose = ",".join(poses)
    t_wall = time.time()
    res: dict = {"meta": {"name": name, "git": git_rev(), "subset": subset, "pose": pose,
                          "pipelines": pipelines, "datasets": datasets}, "runs": {}}
    pose_s = 0.0
    jobs = []
    for ds in datasets:
        for ps in (["-"] if ds == "synthetic" else poses):
            jobs.append((ds, ps))
    for ds, ps in jobs:
        clips = load_clips(ds, subset, ps, log)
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
