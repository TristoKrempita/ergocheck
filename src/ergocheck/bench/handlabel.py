"""Hand-annotated 2D ground truth on our own test videos (IMAGE-PLANE angles only).

A human (later: an ergonomist) clicks/reads pixel coordinates of the body points on a frame;
the angles are then computed with exactly the formulas `ergo.extract_angles_for_frame` uses,
in pixel-proportional space. This GT therefore measures *landmark localisation + 2D geometry*;
it says nothing about the true 3D joint angle (a 2D view cannot). Always labelled "2d".

Label file: data/handlabels.json
    {"version": 1, "annotator": "...", "clips": {
       "<clip id>": {"video": "<path relative to the test-videos root>", "side": "left|right",
                     "frames": {"<frame_idx>": {"shoulder": [x, y], "hip": [x, y], "knee": [x, y],
                                                "ankle": [x, y], "elbow": [x, y], "wrist": [x, y],
                                                "ear": [x, y], "index": [x, y]}}}}}
Pixel coordinates refer to the upright decoded frame. Any point may be omitted; angles that need
it are then not labelled for that frame.

Tool: `python -m ergocheck.bench annotate export --video V --n 30 --out DIR` writes sample frames
with a labelled pixel grid and a `template.json` to fill in.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ergocheck.bench.clip import SIDED, Clip
from ergocheck.ergo import facing_sign, flexion_vs_trunk
from ergocheck.geometry import joint_angle, segment_angle_vs_vertical

LABELS = Path(__file__).parent / "data" / "handlabels.json"
POINTS = ("shoulder", "hip", "knee", "ankle", "elbow", "wrist", "ear", "index")


def video_root() -> Path:
    return Path(os.environ.get("ERGOCHECK_TEST_VIDEOS", "C:/Users/Tristan/projects/formcheck/test_videos"))


def angles_from_points(pts: dict, aspect: float) -> dict[str, float]:
    """2D angles from labelled points, identical to ergo.extract_angles_for_frame."""
    P = {k: np.array([v[0] * aspect, v[1]], float) for k, v in pts.items()}  # pixel-proportional
    out: dict[str, float] = {}
    if "shoulder" not in P or "hip" not in P:
        return out
    trunk = float(segment_angle_vs_vertical(P["shoulder"], P["hip"]))
    out["trunk"] = trunk
    facing = facing_sign(P.get("nose"), [P["ear"]] if "ear" in P else [], [], P["shoulder"], P["hip"])
    if "ear" in P:
        out["neck"] = float(segment_angle_vs_vertical(P["ear"], P["shoulder"])) - trunk
    if "elbow" in P:
        out["upper_arm"] = flexion_vs_trunk(P["hip"] - P["shoulder"], P["elbow"] - P["shoulder"], facing, trunk_down=True)
        if "wrist" in P:
            out["lower_arm"] = 180.0 - float(joint_angle(P["shoulder"], P["elbow"], P["wrist"]))
            if "index" in P:
                out["wrist"] = 180.0 - float(joint_angle(P["elbow"], P["wrist"], P["index"]))
    if "knee" in P and "ankle" in P:
        out["knee"] = max(0.0, 180.0 - float(joint_angle(P["hip"], P["knee"], P["ankle"])))
    return out


def load_clips(path: Path | None = None) -> list[Clip]:
    path = path or LABELS
    if not path.exists():
        return []
    data = json.loads(path.read_text())
    clips = []
    for cid, c in data["clips"].items():
        video = video_root() / c["video"]
        if not video.exists():
            continue
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        rot = 0
        try:
            from ergocheck.ingest import probe_video

            rot = probe_video(video).rotation
        except Exception:
            pass
        if rot in (90, 270):
            w, h = h, w
        cols: dict[str, np.ndarray] = {}
        joints = set()
        for fi, pts in c["frames"].items():
            side = pts.get("side", c["side"])  # a frame may override the clip's labelled side
            pts = {k: v for k, v in pts.items() if k != "side"}
            ang = angles_from_points(pts, w / h)
            for j, v in ang.items():
                name = f"{side}_{j}" if j in SIDED else j
                cols.setdefault(name, np.full(n, np.nan))[int(fi)] = v
                joints.add(j)
        gt = pd.DataFrame({"frame_idx": np.arange(n), "t": np.arange(n) / fps})
        for k, v in cols.items():
            gt[k] = v
        for j in SIDED:  # absent side stays NaN
            for s in ("left", "right"):
                if f"{s}_{j}" not in gt:
                    gt[f"{s}_{j}"] = np.nan
        for j in ("trunk", "neck"):
            if j not in gt:
                gt[j] = np.nan
        clips.append(Clip(id=f"hand_{cid}", dataset="hand", video=video, gt=gt, fps=float(fps),
                          width=w, height=h, tags={"labelled_frames": len(c["frames"])},
                          gt_dims="2d", joints=[j for j in ("trunk", "neck", "upper_arm", "lower_arm", "wrist", "knee")
                                                if j in joints]))
    return clips


def export_frames(video: Path, out: Path, n: int = 30) -> None:
    """Write n evenly spaced frames with a pixel grid and a template.json to fill in."""
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(total * 0.03, total * 0.97, n).astype(int)
    tpl = {"video": video.name, "side": "right", "frames": {}}
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if not ok:
            continue
        h, w = fr.shape[:2]
        for x in range(0, w, 50):
            cv2.line(fr, (x, 0), (x, h), (255, 255, 0), 1)
            cv2.putText(fr, str(x), (x + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        for y in range(0, h, 50):
            cv2.line(fr, (0, y), (w, y), (255, 255, 0), 1)
            cv2.putText(fr, str(y), (2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        cv2.imwrite(str(out / f"{video.stem}_f{int(i):05d}.jpg"), fr)
        tpl["frames"][str(int(i))] = {k: None for k in POINTS}
    cap.release()
    (out / "template.json").write_text(json.dumps(tpl, indent=1))
    print(f"wrote {len(tpl['frames'])} frames + template.json to {out}")


def summary() -> None:
    if not LABELS.exists():
        print("no hand labels yet")
        return
    d = json.loads(LABELS.read_text())
    for cid, c in d["clips"].items():
        print(f"{cid}: {len(c['frames'])} frames, side {c['side']}")
