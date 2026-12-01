"""Real (MediaPipe 2D -> Xsens 3D) pairs for lifter v3 from the AndyData TRAINING participants only.

Per (trial, camera): the engine's pose pass + plausibility layer (the 2D input the lifter sees in production), the
bench's time sync (`view.estimate_offset`, whole trial) refined by the reprojection error, a robust static-camera fit
of the Xsens joints to the detections, and the hip-centred gravity-aligned target. One npz per pair + a json summary.

    python scripts/build_lifter_real.py <video_dir> <xsens_dir> <out_dir> [--workers N] [--limit K] [participant ...]

Participants 909, 5124, 2193, 541, 8410, 3327 (the benchmark suites) are refused.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

BENCH = {"909", "5124", "2193", "541", "8410", "3327"}
TRAIN = ["2274", "5319", "5521", "5535", "8524"]


def process(job):
    video, xs_file, out = map(Path, job)
    dst = out / (video.stem + ".npz")
    if dst.exists():
        return video.stem, json.loads(dst.with_suffix(".json").read_text())
    import pandas as pd

    from ergocheck.bench import runner, view
    from ergocheck.bench.clip import Clip
    from ergocheck.lift import realpairs as RP
    from ergocheck.lift.mocap import J
    from ergocheck.plausibility import apply_plausibility

    t0 = time.time()
    import cv2
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    clip = Clip(id=video.stem, dataset="andy", video=video, gt=pd.DataFrame(), fps=fps, width=w, height=h)
    lm, meta = runner.landmarks_for(clip, "default")
    aspect = meta.get("aspect") or w / h
    xs = np.load(xs_file)
    joints, t = xs["joints"].astype(np.float64), xs["t"]
    shz = 0.5 * (joints[:, J["l_shoulder"], 1] + joints[:, J["r_shoulder"], 1])
    est = view.estimate_offset(lm, fps, t, shz, start_s=0.0, search=(-30.0, 40.0))
    info = {"video": video.name, "fps": fps, "frames": n, "sync": est, "sync_ok": RP.sync_ok(est), "pose_s": meta.get("pose_s"),
            "subject": meta.get("subject")}
    if not np.isfinite(est["offset"]):
        info["status"] = "no_sync"
        dst.with_suffix(".json").write_text(json.dumps(info))
        return video.stem, info
    cleaned = apply_plausibility(lm.copy(), aspect).df
    frames, uv, vis = RP.landmarks_to_lifter_inputs(cleaned, aspect)
    vid_t = np.arange(n) / fps
    uv_d = np.full((n,) + uv.shape[1:], np.nan)
    vis_d = np.zeros((n,) + vis.shape[1:])
    keep = frames < n
    uv_d[frames[keep]], vis_d[frames[keep]] = uv[keep], vis[keep]
    off = est["offset"]
    cam = None
    for it in range(3):  # camera fit <-> offset search (wide scan first, so a wrong cross-correlation peak is corrected)
        wv, inside = RP.interp_world(joints, t, vid_t + off)
        cam = RP.fit_camera(wv[inside], uv_d[inside], vis_d[inside])
        if cam is None:
            break
        cands, errs = RP.offset_scan(cam, joints, t, vid_t, uv_d, vis_d, off, 8.0 if it == 0 else 3.0)
        q = RP.scan_quality(cands, errs)
        info.setdefault("refine", []).append([round(off, 3), round(q["offset"], 3), q["err"]])
        done = abs(q["offset"] - off) < 0.02
        off = q["offset"] if np.isfinite(q["offset"]) else off
        if done:
            break
    if cam is None:
        info["status"] = "no_camera"
        dst.with_suffix(".json").write_text(json.dumps(info))
        return video.stem, info
    wv, inside = RP.interp_world(joints, t, vid_t + off)
    cam = RP.fit_camera(wv[inside], uv_d[inside], vis_d[inside]) or cam
    cands, errs = RP.offset_scan(cam, joints, t, vid_t, uv_d, vis_d, off, 8.0)
    q = RP.scan_quality(cands, errs)
    off = q["offset"] if np.isfinite(q["offset"]) else off
    info["scan"] = q
    info["sync_ok_reproj"] = q["ok"]
    pair = RP.build_pair(frames, uv, vis, fps, n, joints, t, off, cam)
    info.update({"status": "ok", "offset": off, "offset_xcorr": est["offset"], "median_err": cam.median_err,
                 "cam": {"yaw_deg": float(np.degrees(cam.yaw)), "pitch_deg": float(np.degrees(cam.pitch)),
                         "roll_deg": float(np.degrees(cam.roll)), "pos": cam.pos.tolist(), "f": cam.f},
                 "coverage": float((pair["vis"][:, [J["l_shoulder"], J["r_shoulder"], J["l_hip"], J["r_hip"]]] >= 0.5).all(-1).mean()),
                 "valid_frac": float(pair["valid"].mean()), "wall_s": time.time() - t0})
    np.savez_compressed(dst, **pair)
    dst.with_suffix(".json").write_text(json.dumps(info))
    return video.stem, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video_dir")
    ap.add_argument("xsens_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("parts", nargs="*")
    a = ap.parse_args()
    parts = a.parts or TRAIN
    for p in parts:
        assert p in TRAIN and p not in BENCH, f"{p} is not a training participant"
    assert a.workers <= max(1, (os.cpu_count() or 4) - 2), "leave cores for the production worker"
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for v in sorted(Path(a.video_dir).glob("Participant_*.mp4")):
        if v.name.split("_")[1] not in parts:
            continue
        trial = v.name.split(".camera")[0]
        x = Path(a.xsens_dir) / f"{trial}.npz"
        if x.exists():
            jobs.append((str(v), str(x), str(out)))
    # interleave participants / setups: trial 1 of every sequence first, then trial 2, ... (a partial run stays balanced)
    jobs.sort(key=lambda j: (int(Path(j[0]).name.split("_Trial_")[1][0]), Path(j[0]).name.split("_Seq_")[1][0],
                             Path(j[0]).name.split("_")[1], Path(j[0]).name))
    if a.limit:
        jobs = jobs[: a.limit]
    print("jobs", len(jobs), flush=True)
    with Pool(a.workers) as pool:
        for name, info in pool.imap_unordered(process, jobs):
            s = info.get("sync", {})
            print(name, info.get("status"), "ok" if info.get("sync_ok_reproj") else "SYNC-WEAK", "r=%.2f r2=%.2f" % (s.get("r", np.nan), s.get("r2", np.nan)),
                  "err=%s" % info.get("median_err"), flush=True)


if __name__ == "__main__":
    sys.exit(main())
