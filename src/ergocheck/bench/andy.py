"""AndyData-lab-onePerson loader: phone-like video + Xsens MVN ground truth.

Dataset: https://zenodo.org/records/3254403 (CC BY 4.0, commercial use incl. evaluation
allowed with attribution). Maurice et al., "Human Movement and Ergonomics: an Industry-Oriented
Dataset for Collaborative Robotics", IJRR 2019.

The full archive is ~120 GB, so `fetch` reads single files out of the remote zips with HTTP
range requests (stdlib only) and keeps per trial: the camera1 mp4 (~20 MB), the label csv
and a trimmed Xsens parquet (positions + wrist joint angles, ~10 MB).

Layout under the dataset root (default C:/Users/Tristan/projects/datasets/andydata-onePerson,
override with the ERGOCHECK_DATASETS env var = parent folder):
    raw/<trial>.camera1.mp4
    raw/<trial>.labels.csv
    processed/<trial>.xsens.parquet      (240 Hz, cols: t, pos_<Seg>_{x,y,z}, wrist_{L,R}_{x,z})
    processed/sync.json                  {trial: offset_s} video time = xsens time - offset
"""

from __future__ import annotations

import io
import json
import os
import struct
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ergocheck.bench import xsens_gt
from ergocheck.bench.clip import Clip, trim_video

RECORD = "3254403"
BASE = f"https://zenodo.org/records/{RECORD}/files/"
PARTICIPANTS = [
    "5124", "909", "2193", "2274", "3327", "5319", "541", "5521", "5535", "8410", "8524",
]

# Trial subsets. Names are Participant_<id>_Setup_<A|B>_Seq_<n>_Trial_<m>.
SUBSETS = {
    # ~4 clips, 2 participants, different task sequences: aim < 10 min incl. cold pose pass
    "quick": [
        "Participant_5124_Setup_B_Seq_1_Trial_1",
        "Participant_5124_Setup_B_Seq_4_Trial_2",
        "Participant_909_Setup_A_Seq_1_Trial_1",
        "Participant_909_Setup_A_Seq_3_Trial_1",
    ],
    "full": [
        f"Participant_{p}_Setup_{s}_Seq_{q}_Trial_1"
        for p, s in (("5124", "B"), ("909", "A"))
        for q in (1, 2, 3, 4, 5)
    ],
    # held-out: participants the engine was never tuned on (tuning used only 5124 and 909)
    "heldout": [
        "Participant_2193_Setup_B_Seq_3_Trial_1",
        "Participant_2193_Setup_B_Seq_5_Trial_1",
        "Participant_541_Setup_A_Seq_3_Trial_1",
        "Participant_541_Setup_A_Seq_5_Trial_1",
        "Participant_8410_Setup_A_Seq_1_Trial_1",
        "Participant_8410_Setup_A_Seq_2_Trial_1",
        "Participant_3327_Setup_A_Seq_3_Trial_1",
        "Participant_3327_Setup_A_Seq_4_Trial_1",
    ],
    # validation: participant 8524 only (a lifter-v3 TRAINING-side participant held back for recipe selection;
    # in neither the tuning nor the held-out suite). First trial of each of its three sequences.
    "val": [
        "Participant_8524_Setup_B_Seq_2_Trial_1",
        "Participant_8524_Setup_B_Seq_4_Trial_1",
        "Participant_8524_Setup_B_Seq_6_Trial_1",
    ],
}
# Cameras fetched per subset. camera1 is the original benchmark view; camera2 is a second, fixed viewpoint.
SUBSET_CAMERAS = {"quick": ("camera1",), "full": ("camera1",), "heldout": ("camera1", "camera2"),
                 "val": ("camera1", "camera2")}
CAMERAS = ("camera1", "camera2")


def dataset_root() -> Path:
    base = Path(os.environ.get("ERGOCHECK_DATASETS", "C:/Users/Tristan/projects/datasets"))
    return base / "andydata-onePerson"


# ---------------------------------------------------------------------------
# Remote zip access by HTTP range (no third-party deps)
# ---------------------------------------------------------------------------
RETRY_CODES = (429, 500, 502, 503, 504)


class FetchError(RuntimeError):
    """Download failed after retries; the message names the URL."""


def _urlopen_retry(req, tries: int = 8, sleep=None):
    """urlopen with exponential backoff.

    Zenodo answers 429 under bursts of range requests and intermittently 500/502/503/504; network
    errors and timeouts are retried too. Raises FetchError naming the URL when retries run out.
    """
    import time
    import urllib.error

    sleep = sleep or time.sleep
    url = req.full_url if hasattr(req, "full_url") else str(req)
    last = None
    for i in range(tries):
        try:
            return urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_CODES:
                raise FetchError(f"HTTP {e.code} for {url}") from e
            last = f"HTTP {e.code}"
            ra = e.headers.get("Retry-After") if e.headers else None
            try:
                wait = float(ra) if ra else 2.0 ** (i + 1)
            except ValueError:
                wait = 2.0 ** (i + 1)
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = f"{type(e).__name__}: {e}"
            wait = 2.0 ** (i + 1)
        if i < tries - 1:
            sleep(min(60.0, wait))
    raise FetchError(f"giving up after {tries} tries ({last}) for {url}")


def _atomic_write(path: Path, data: bytes) -> None:
    """Write via a temp file + rename so an interrupted fetch never leaves a truncated file."""
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)


def _read_member(z: zipfile.ZipFile, name: str) -> bytes:
    """Read a zip member; zipfile verifies the CRC32, and the size is checked as well."""
    info = z.getinfo(name)
    data = z.read(name)
    if len(data) != info.file_size:
        raise FetchError(f"{name}: got {len(data)} bytes, expected {info.file_size}")
    return data


class _HttpFile(io.RawIOBase):
    def __init__(self, url: str):
        self.url = url
        r = _urlopen_retry(urllib.request.Request(url, method="HEAD"))
        self.size = int(r.headers["Content-Length"])
        self.pos = 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        data = _urlopen_retry(req).read()
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


class _Slice(io.RawIOBase):
    """Read-only view of [off, off+size) of another seekable file (for a stored zip member)."""

    def __init__(self, base, off, size):
        self.b, self.off, self.size, self.pos = base, off, size, 0

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, o, w=0):
        self.pos = o if w == 0 else self.pos + o if w == 1 else self.size + o
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        self.b.seek(self.off + self.pos)
        d = self.b.read(n)
        self.pos += len(d)
        return d

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


def _open_zip(name: str) -> tuple[zipfile.ZipFile, _HttpFile]:
    h = _HttpFile(BASE + name)
    return zipfile.ZipFile(io.BufferedReader(h, buffer_size=4 << 20)), h


def _open_inner_zip(outer: str, inner: str) -> zipfile.ZipFile:
    z, h = _open_zip(outer)
    zi = z.getinfo(inner)
    if zi.compress_type != 0:
        raise RuntimeError("expected a stored (uncompressed) inner zip")
    h.seek(zi.header_offset)
    nl, el = struct.unpack("<HH", h.read(30)[26:30])
    return zipfile.ZipFile(io.BufferedReader(_Slice(h, zi.header_offset + 30 + nl + el, zi.file_size), buffer_size=4 << 20))


def trial_participant(trial: str) -> str:
    return trial.split("_")[1]


def video_path(root: Path, trial: str, camera: str = "camera1") -> Path:
    return root / "raw" / f"{trial}.{camera}.mp4"


def clip_id(trial: str, camera: str = "camera1") -> str:
    """Clip / sync key: the bare trial name for camera1 (keeps old keys valid), `<trial>.camera2` otherwise."""
    return trial if camera == "camera1" else f"{trial}.{camera}"


def fetch_trial(trial: str, root: Path | None = None, log=print, cameras: tuple[str, ...] = ("camera1",)) -> None:
    """Download one trial's video(s) + labels and write the trimmed Xsens parquet."""
    root = root or dataset_root()
    (root / "raw").mkdir(parents=True, exist_ok=True)
    (root / "processed").mkdir(parents=True, exist_ok=True)
    pid = trial_participant(trial)
    for cam in cameras:
        vid = video_path(root, trial, cam)
        if not vid.exists():
            z, _ = _open_zip(f"videos_{cam}_mp4.zip")
            log(f"  video {trial} {cam}")
            _atomic_write(vid, _read_member(z, f"videos_{cam}_mp4/Participant_{pid}/{trial}.{cam}.mp4"))
    lab = root / "raw" / f"{trial}.labels.csv"
    if not lab.exists():
        z, _ = _open_zip("labels_csv.zip")
        _atomic_write(lab, _read_member(z, f"labels_csv/Participant_{pid}/{trial}.labels.csv"))
    out = root / "processed" / f"{trial}.xsens.parquet"
    if not out.exists():
        log(f"  xsens {trial} (~100 MB compressed, streamed)")
        z = _open_inner_zip("xsens_csv.zip", f"xsens_csv/Participant_{pid}.zip")
        with z.open(f"Participant_{pid}/{trial}.xsens.csv") as f:
            df = pd.read_csv(f, skiprows=[1], low_memory=False)
        trim = pd.DataFrame({"t": df["timestamp"].to_numpy(dtype=np.float64) - float(df["timestamp"].iloc[0])})
        for seg in xsens_gt.SEGMENTS:
            for ax in "xyz":
                trim[f"pos_{seg}_{ax}"] = df[f"position_{seg}_{ax}"].astype("float32")
        for side, S in (("L", "Left"), ("R", "Right")):
            trim[f"wrist_{side}_x"] = df[f"jointAngle_j{S}Wrist_x"].astype("float32")
            trim[f"wrist_{side}_z"] = df[f"jointAngle_j{S}Wrist_z"].astype("float32")
        # Xsens joint angles (ZXY, z = flexion, calibrated to the N-pose): neck = T1C7 + C1Head,
        # spine = sum of the four lumbar/thoracic joints (kept for reference, not used as GT)
        trim["ja_neck_z"] = (df["jointAngle_jT1C7_z"] + df["jointAngle_jC1Head_z"]).astype("float32")
        trim["ja_spine_z"] = sum(df[f"jointAngle_j{j}_z"] for j in ("L5S1", "L4L3", "L1T12", "T9T8")).astype("float32")
        trim["t0_epoch"] = float(df["timestamp"].iloc[0])
        tmp = out.with_name(out.name + ".part")
        trim.to_parquet(tmp, index=False)
        tmp.replace(out)


def fetch(subset: str = "quick", log=print) -> list[str]:
    trials = SUBSETS[subset]
    for t in trials:
        log(f"fetch {t}")
        fetch_trial(t, log=log, cameras=SUBSET_CAMERAS.get(subset, ("camera1",)))
    return trials


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_sync(root: Path) -> dict:
    p = root / "processed" / "sync.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_sync(root: Path, sync: dict) -> None:
    (root / "processed" / "sync.json").write_text(json.dumps(sync, indent=1, sort_keys=True))


def gt_frame_table(xs: pd.DataFrame) -> pd.DataFrame:
    """Per-Xsens-sample GT table in the benchmark's canonical columns (degrees)."""
    pos = {seg: xs[[f"pos_{seg}_x", f"pos_{seg}_y", f"pos_{seg}_z"]].to_numpy(dtype=float)
           for seg in xsens_gt.SEGMENTS}
    wr = {"left": xsens_gt.wrist_magnitude(xs["wrist_L_x"], xs["wrist_L_z"]),
          "right": xsens_gt.wrist_magnitude(xs["wrist_R_x"], xs["wrist_R_z"])}
    ang = xsens_gt.ergonomic_angles(pos, wr)
    t = pd.DataFrame({"t": xs["t"].to_numpy()})
    t["trunk"] = np.abs(ang["trunk_flexion"])  # the pipeline's trunk angle is unsigned
    t["trunk_flexion"] = ang["trunk_flexion"]
    t["trunk_side_bend"] = ang["trunk_side_bend"]
    t["trunk_twist"] = ang["trunk_twist"]
    t["trunk_side_bend_isb"] = ang["trunk_side_bend_isb"]
    # neck: Xsens N-pose-calibrated joint angles (T1C7 + C1Head); the position-based neck axis
    # carries a ~10-25 deg natural forward-head offset that no 2D method sees as flexion
    t["neck"] = xs["ja_neck_z"].to_numpy(dtype=float)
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


def load_clip(trial: str, root: Path | None = None, start_s: float | None = None,
              dur_s: float | None = None, offset_s: float | None = None, camera: str = "camera1") -> Clip:
    """Build a Clip: video path + per-video-frame GT (nearest 240 Hz sample).

    Video time t_v maps to Xsens time start_s + t_v + offset_s (offset from sync.json, default
    0). With start_s/dur_s the video is cut to that window (cached next to the raw video).
    """
    import cv2

    root = root or dataset_root()
    src = video_path(root, trial, camera)
    start_s = 0.0 if start_s is None else float(start_s)
    vid = src
    if dur_s is not None or start_s:
        dur = dur_s if dur_s is not None else 1e5
        cam_tag = "" if camera == "camera1" else f".{camera}"
        vid = root / "raw" / "windows" / f"{trial}{cam_tag}.s{start_s:g}_d{dur:g}.mp4"
        trim_video(src, vid, start_s, dur)
    xs = pd.read_parquet(root / "processed" / f"{trial}.xsens.parquet")
    if offset_s is None:
        offset_s = float(load_sync(root).get(clip_id(trial, camera), 0.0))
    cap = cv2.VideoCapture(str(vid))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    table = gt_frame_table(xs)
    tv = np.arange(n) / fps
    tx = table["t"].to_numpy()
    q = start_s + tv + offset_s
    inside = (q >= tx[0]) & (q <= tx[-1])
    idx = np.clip(np.searchsorted(tx, q), 1, len(tx) - 1)
    idx = np.where(np.abs(tx[idx - 1] - q) <= np.abs(tx[idx] - q), idx - 1, idx)
    gt = pd.DataFrame({"frame_idx": np.arange(n), "t": tv})
    for col in table.columns:
        if col != "t":
            gt[col] = np.where(inside, table[col].to_numpy()[idx], np.nan)
    gt.attrs["offset_s"] = offset_s
    return Clip(
        id=clip_id(trial, camera) if vid == src else f"{clip_id(trial, camera)}@{start_s:g}+{dur:g}",
        dataset="andy", video=vid, gt=gt, fps=float(fps), width=w, height=h,
        tags={"participant": trial_participant(trial), "setup": trial.split("_")[3],
              "start_s": start_s, "camera": camera},
        gt_dims="3d",
    )


def list_clips(subset: str = "quick") -> list[str]:
    return list(SUBSETS[subset])
