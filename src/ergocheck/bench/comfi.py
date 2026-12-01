"""COMFI loader: multi-view RGB video + Qualisys optical mocap ground truth (second, independent bench dataset).

Dataset: Chalabi et al., "COMFI: A Multimodal Industrial Human Motion Dataset for Markerless Motion Capture and
Collaborative Robotics" (LAAS-CNRS), https://zenodo.org/records/17206264 (CC BY 4.0, commercial use incl.
evaluation allowed with attribution). 18 participants, 24 tasks, 4 webcams (1280x720, 40 Hz), Qualisys marker
data time-aligned to the video frames ("aligned" mocap: one row per video frame).

The archives are 6-11 GB each, so `fetch` reads single members out of the remote zips with HTTP range requests
(stdlib only, reusing the AndyData helpers) and keeps per trial: the videos of the chosen cameras (~35 MB each)
and a trimmed GT parquet (joint-centre + marker positions of the used points, metres, z up).

Layout under the dataset root (default C:/Users/Tristan/projects/datasets/comfi, override with the
ERGOCHECK_DATASETS env var = parent folder):
    raw/<pid>_<Task>.cam<N>.mp4
    processed/<pid>_<Task>.gt.parquet   (one row per video frame, 40 Hz)

Ground-truth definitions (all 3D, from the aligned joint-centre positions, `bench/xsens_gt.py` unchanged):
  trunk, upper arm, elbow, knee   identical to the AndyData definitions (COMFI "Shoulder" = glenohumeral joint
                                  centre = Xsens UpperArm origin; Elbow/Wrist/Hip/Knee/Ankle likewise).
  neck                            Xsens-style C7 -> head axis relative to the trunk axis, with the head point =
                                  mean of the four head-band markers (FHD, BHD, LHD, RHD) and the C7 marker.
                                  NOT N-pose calibrated like the AndyData neck (that one is an Xsens joint angle);
                                  at quiet standing this geometric neck reads about -1 deg, so no offset removal.
  wrist                           180 - interior angle elbow-wrist-hand, hand = mid-point of the 2nd and 5th
                                  metacarpal-head markers (HM2, HM5): total forearm/hand bend, like the magnitude of
                                  Xsens deviation + flexion. Marker-based, so it carries the wrist-marker placement.
"""

from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ergocheck.bench import andy, xsens_gt
from ergocheck.bench.clip import Clip, trim_video

RECORD = "18163808"  # version v5 (2025-12-01) of concept record 17206264
BASE = f"https://zenodo.org/api/records/{RECORD}/files/"
FPS = 40.0

# participant -> video archive
VIDEO_ZIP = {
    "1012": 1, "1118": 1, "1508": 2, "1602": 2, "1847": 2, "2112": 3, "2198": 3, "2307": 3, "3361": 3,
    "4162": 4, "4216": 4, "4279": 4, "4509": 5, "4612": 5, "4665": 5, "4687": 6, "4801": 6, "4827": 6,
}
# Chosen once, before any engine result was looked at: one participant pair per video archive (6 people, never
# tuned on), five ergonomic task types. No participant/task was swapped afterwards.
EXT2_PARTICIPANTS = ["1118", "1602", "2198", "4279", "4612", "4801"]
EXT2_TASKS = ["Lifting", "QuickLifting", "Picking", "Crouching", "Squatting", "SideOverhead"]
EXT2_CAMERAS = ("cam0", "cam4")  # cam0 faces the subject's start pose, cam4 is the opposite side (see the note)
WINDOW = (0.0, 30.0)  # (start_s, dur_s): the first 30 s of each trial, fixed

SUBSETS = {"ext2": [(p, t) for p in EXT2_PARTICIPANTS for t in EXT2_TASKS]}
SUBSET_CAMERAS = {"ext2": EXT2_CAMERAS}
SUBSET_WINDOWS = {"ext2": WINDOW}

# GT points kept per trial: output segment name -> joint-centre column prefix
JC_POINTS = {
    "RightUpperArm": "Right_Shoulder", "LeftUpperArm": "Left_Shoulder",
    "RightForearm": "Right_Elbow", "LeftForearm": "Left_Elbow",
    "RightHand": "Right_Wrist", "LeftHand": "Left_Wrist",
    "RightUpperLeg": "Right_Hip", "LeftUpperLeg": "Left_Hip",
    "RightLowerLeg": "Right_Knee", "LeftLowerLeg": "Left_Knee",
    "RightFoot": "Right_Ankle", "LeftFoot": "Left_Ankle",
    "Neck": "Neck",
}
HEAD_MARKERS = ("FHD", "BHD", "LHD", "RHD")
HAND_MARKERS = {"left": ("LHM2", "LHM5"), "right": ("RHM2", "RHM5")}


def dataset_root() -> Path:
    base = Path(os.environ.get("ERGOCHECK_DATASETS", "C:/Users/Tristan/projects/datasets"))
    return base / "comfi"


def trial_id(pid: str, task: str) -> str:
    return f"{pid}_{task}"


def video_path(root: Path, pid: str, task: str, cam: str) -> Path:
    return root / "raw" / f"{trial_id(pid, task)}.{cam}.mp4"


def gt_path(root: Path, pid: str, task: str) -> Path:
    return root / "processed" / f"{trial_id(pid, task)}.gt.parquet"


def clip_id(pid: str, task: str, cam: str) -> str:
    return f"{trial_id(pid, task)}.{cam}"


def cam_index(cam: str) -> int:
    return int(cam.removeprefix("cam"))


# ---------------------------------------------------------------------------
# GT adapter (pure functions, unit-tested)
# ---------------------------------------------------------------------------
def _cols(df: pd.DataFrame, name: str, unit: str = "[mm]") -> np.ndarray:
    return df[[f"{name}_{a}{unit}" for a in "XYZ"]].to_numpy(dtype=float) / 1000.0


def trim_gt(jc: pd.DataFrame, mk: pd.DataFrame) -> pd.DataFrame:
    """Joint-centre CSV + marker CSV (mm, z up) -> trimmed per-frame table in metres, one column per axis."""
    if len(jc) != len(mk):
        raise ValueError(f"joint-centre rows {len(jc)} != marker rows {len(mk)}")
    out: dict[str, np.ndarray] = {"t": np.arange(len(jc)) / FPS}

    def put(name: str, arr: np.ndarray) -> None:
        for i, a in enumerate("xyz"):
            out[f"pos_{name}_{a}"] = arr[:, i].astype("float32")

    for seg, col in JC_POINTS.items():
        put(seg, _cols(jc, col))
    head = np.stack([_cols(mk, m, "[mm]") for m in HEAD_MARKERS])
    put("Head", np.nanmean(head, axis=0))
    put("C7", _cols(mk, "C7"))
    for side, (a, b) in HAND_MARKERS.items():
        put(f"{side.capitalize()}HandMC", 0.5 * (_cols(mk, a) + _cols(mk, b)))
    return pd.DataFrame(out)


def gt_frame_table(gt: pd.DataFrame) -> pd.DataFrame:
    """Per-frame GT table in the benchmark's canonical columns (degrees), same schema as andy.gt_frame_table."""
    def P(name: str) -> np.ndarray:
        return gt[[f"pos_{name}_{a}" for a in "xyz"]].to_numpy(dtype=float)

    pos = {seg: P(seg) for seg in list(JC_POINTS) + ["Head"]}
    # the Xsens neck definition measures from the neck/C7 point; COMFI's "Neck" joint centre is a regression
    # point, the C7 marker is the anatomical landmark -> use the marker
    pos["Neck"] = P("C7")
    wr = {s: 180.0 - xsens_gt.interior_angle(pos[f"{S}Forearm"], pos[f"{S}Hand"], P(f"{S}HandMC"))
          for s, S in (("left", "Left"), ("right", "Right"))}
    ang = xsens_gt.ergonomic_angles(pos, wr)
    t = pd.DataFrame({"t": gt["t"].to_numpy()})
    t["trunk"] = np.abs(ang["trunk_flexion"])
    t["trunk_flexion"] = ang["trunk_flexion"]
    t["trunk_side_bend"] = ang["trunk_side_bend"]
    t["trunk_twist"] = ang["trunk_twist"]
    t["trunk_side_bend_isb"] = ang["trunk_side_bend_isb"]
    t["neck"] = ang["neck_flexion"]
    t["neck_flexion"] = t["neck"]
    for side in ("left", "right"):
        t[f"{side}_upper_arm"] = ang[f"{side}_upper_arm_elev"]
        t[f"{side}_upper_arm_flexion"] = ang[f"{side}_upper_arm_flexion"]
        t[f"{side}_upper_arm_abduction"] = ang[f"{side}_upper_arm_abduction"]
        t[f"{side}_upper_arm_abduction_isb"] = ang[f"{side}_upper_arm_abduction_isb"]
        t[f"{side}_lower_arm"] = ang[f"{side}_elbow"]
        t[f"{side}_wrist"] = ang[f"{side}_wrist"]
        t[f"{side}_knee"] = ang[f"{side}_knee"]
    f = xsens_gt.body_frame(pos)
    t["heading_deg"] = np.degrees(np.arctan2(f["fwd"][:, 1], f["fwd"][:, 0]))
    t["sh_c_z"] = f["sh_c"][:, 2]
    return t


# ---------------------------------------------------------------------------
# Fetch (HTTP range reads out of the remote zips)
# ---------------------------------------------------------------------------
def _open_remote_zip(name: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(andy._HttpFile(BASE + name + "/content"), buffer_size=8 << 20))


def _read_member(z: zipfile.ZipFile, member: str) -> bytes:
    return z.read(member)


def fetch(subset: str = "ext2", log=print) -> list[tuple[str, str]]:
    root = dataset_root()
    (root / "raw").mkdir(parents=True, exist_ok=True)
    (root / "processed").mkdir(parents=True, exist_ok=True)
    trials = SUBSETS[subset]
    cams = SUBSET_CAMERAS[subset]
    # GT: one pass over mocap.zip
    todo = [(p, t) for p, t in trials if not gt_path(root, p, t).exists()]
    if todo:
        z = _open_remote_zip("mocap.zip")
        for p, t in todo:
            log(f"gt {p} {t}")
            d = f"mocap/aligned/{p}/{t}/"
            jc = pd.read_csv(io.BytesIO(_read_member(z, d + "joint_center_positions.csv")))
            mk = pd.read_csv(io.BytesIO(_read_member(z, d + "markers_trajectories.csv")))
            trim_gt(jc, mk).to_parquet(gt_path(root, p, t), index=False)
    # video: one pass per video archive
    for k in sorted(set(VIDEO_ZIP[p] for p, _ in trials)):
        need = [(p, t, c) for p, t in trials if VIDEO_ZIP[p] == k for c in cams
                if not video_path(root, p, t, c).exists()]
        if not need:
            continue
        z = _open_remote_zip(f"videos{k}.zip")
        for p, t, c in need:
            log(f"video {p} {t} {c}")
            data = _read_member(z, f"videos{k}/{p}/{t}/camera_{cam_index(c)}.mp4")
            video_path(root, p, t, c).write_bytes(data)
    return list(trials)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_clip(pid: str, task: str, cam: str, root: Path | None = None, start_s: float = 0.0,
              dur_s: float | None = None, offset_s: float = 0.0) -> Clip:
    """Build a Clip: (optionally trimmed) video + per-frame GT.

    The aligned mocap has one row per video frame (40 Hz, hardware-triggered), so video frame i of the full
    video is mocap row i; `offset_s` (default 0) shifts that by whole frames and exists only for sync checks.
    """
    import cv2

    root = root or dataset_root()
    src = video_path(root, pid, task, cam)
    vid = src
    if dur_s is not None or start_s:
        dur = dur_s if dur_s is not None else 1e5
        vid = root / "raw" / "windows" / f"{trial_id(pid, task)}.{cam}.s{start_s:g}_d{dur:g}.mp4"
        trim_video(src, vid, start_s, dur)
    cap = cv2.VideoCapture(str(vid))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    table = gt_frame_table(pd.read_parquet(gt_path(root, pid, task)))
    shift = int(round(offset_s * FPS))
    rows = np.arange(n) + int(round(start_s * FPS)) + shift
    inside = (rows >= 0) & (rows < len(table))
    rows = np.clip(rows, 0, len(table) - 1)
    gt = pd.DataFrame({"frame_idx": np.arange(n), "t": np.arange(n) / fps})
    for col in table.columns:
        if col != "t":
            gt[col] = np.where(inside, table[col].to_numpy()[rows], np.nan)
    cid = clip_id(pid, task, cam)
    return Clip(
        id=cid if vid == src else f"{cid}@{start_s:g}+{dur_s:g}", dataset="comfi", video=vid, gt=gt,
        fps=float(fps), width=w, height=h,
        tags={"participant": pid, "task": task, "camera": cam, "start_s": start_s},
        gt_dims="3d",
    )


def list_clips(subset: str = "ext2") -> list[str]:
    return [trial_id(p, t) for p, t in SUBSETS[subset]]
