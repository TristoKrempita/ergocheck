"""Pose estimation via MediaPipe Pose Landmarker (Tasks API, VIDEO mode)."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import mediapipe as mp
import numpy as np
import pandas as pd

from ergocheck.faces import FaceDetector, combine_faces, head_box, track_head_boxes, write_faces
from ergocheck.ingest import VideoMeta, iter_frames
from ergocheck.persons import TopDownPoser, default_person_model_path
from ergocheck.tracking import (
    Detection,
    SubjectSelection,
    Track,
    CutDetector,
    build_tracks,
    distinct_people,
    select_subject,
)

logger = logging.getLogger(__name__)

DEFAULT_NUM_POSES = 4
DETECTORS = ("topdown", "multipose", "rtmpose", "rtmpose-2d")
RTM_DETECTORS = ("rtmpose", "rtmpose-2d")  # GPU YOLOX + RTMPose backend (rtm.py)
DEFAULT_DETECTOR = "topdown"
SCAN_INTERVAL_S = 0.5  # pre-scan sampling interval
SCAN_MIN_SAMPLES = 2  # samples with 2+ distinct people needed to switch to the multi-pose pass
FALLBACK_MAX_MULTI = 0.05  # share of frames with 2+ distinct people below which a clip is single-person
FALLBACK_MAX_COVERAGE = 0.6  # ... and the chosen track covers less than this of the frames
FALLBACK_MIN_GAIN = 0.15  # single-pose pass must cover this much more to replace the tracked subject

# MediaPipe landmark names for the 33-point BlazePose model
LANDMARK_NAMES: list[str] = [
    "nose",
    "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear",
    "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_pinky", "right_pinky",
    "left_index", "right_index",
    "left_thumb", "right_thumb",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]


def _default_model_path() -> Path:
    """Return the default model path (models/ dir in repo root)."""
    return Path(__file__).resolve().parents[2] / "models" / "pose_landmarker_heavy.task"


def _nan_rows(frame_idx: int, ts: float) -> list[dict]:
    return [{
        "frame_idx": frame_idx, "timestamp_s": ts,
        "landmark_id": lm_id, "landmark_name": lm_name,
        "img_x": np.nan, "img_y": np.nan, "img_z": np.nan, "img_visibility": 0.0,
        "world_x": np.nan, "world_y": np.nan, "world_z": np.nan, "world_visibility": 0.0,
    } for lm_id, lm_name in enumerate(LANDMARK_NAMES)]


def _detect_all(
    path: Path,
    meta: VideoMeta,
    model_path: Path | None,
    num_poses: int,
    cut_detector: CutDetector | None = None,
    face_detector: FaceDetector | None = None,
    face_out: list | None = None,
    topdown: bool = False,
    rtm: str | None = None,
    timings: dict | None = None,
) -> tuple[list[list[Detection]], list[float], float]:
    """Stream the video through the landmarker (VIDEO mode), one frame at a time.

    Returns (per-frame detections with payload (img, world), timestamps_s, aspect).
    Only landmarks are kept in memory, never frames. If cut_detector is given it is
    fed every frame in the same pass.
    """
    options = _make_options(model_path, num_poses, mp.tasks.vision.RunningMode.VIDEO)
    poser = TopDownPoser(model_path or _default_model_path()) if topdown else None
    if rtm is not None:
        from ergocheck.rtm import RTMTopDownPoser

        poser = RTMTopDownPoser(world="none" if rtm == "rtmpose-2d" else "mediapipe",
                                mp_model_path=model_path)

    out: list[list[Detection]] = []
    timestamps: list[float] = []
    aspect = 1.0
    last_ms = -1
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        for frame_idx, (frame, ts) in enumerate(iter_frames(path, meta)):
            if frame_idx == 0:
                aspect = frame.shape[1] / frame.shape[0]
            timestamps.append(ts)
            if face_detector is not None and face_out is not None:
                face_out.append(face_detector.detect(frame))
            if cut_detector is not None:
                cut_detector.update(frame)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            # MediaPipe expects timestamps in milliseconds, strictly increasing
            # (phone VFR can produce duplicates)
            ts_ms = int(ts * 1000)
            if frame_idx > 0 and ts_ms <= last_ms:
                ts_ms = last_ms + 1
            last_ms = ts_ms

            if poser is not None:
                people = poser.detect(frame)
            else:
                result = landmarker.detect_for_video(mp_image, ts_ms)
                people = [
                    (np.array([[p.x, p.y, p.z, p.visibility] for p in img_lms]),
                     np.array([[p.x, p.y, p.z, p.visibility] for p in world_lms]))
                    for img_lms, world_lms in zip(result.pose_landmarks, result.pose_world_landmarks)
                ]
            out.append([
                Detection(kp=np.nan_to_num(img[:, [0, 1, 3]]), payload=(img, world), aspect=aspect)
                for img, world in people
            ])

            if (frame_idx + 1) % 100 == 0:
                logger.info("Processed %d frames", frame_idx + 1)
    if poser is not None:
        if rtm is not None and timings is not None:
            timings.update(poser.timings)
        poser.close()
    return out, timestamps, aspect


def _make_options(model_path: Path | None, num_poses: int, mode):
    if model_path is None:
        model_path = _default_model_path()
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            "Run: uv run python scripts/download_model.py"
        )
    return mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mode,
        num_poses=num_poses,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )


def _scan_multi_person(
    path: Path,
    meta: VideoMeta,
    model_path: Path | None,
    num_poses: int,
    interval_s: float = SCAN_INTERVAL_S,
) -> int:
    """Cheap pre-scan: detect on ~1 frame per interval_s; count samples with 2+ distinct people.

    MediaPipe multi-pose often adds a ghost skeleton on top of the real person, so the raw
    count is not enough: duplicates, low-visibility and tiny fragments are dropped first.
    """
    options = _make_options(model_path, num_poses, mp.tasks.vision.RunningMode.IMAGE)
    multi = 0
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
        for frame, _ts in iter_frames(path, meta, min_interval_s=interval_s):
            result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame))
            if len(result.pose_landmarks) < 2:
                continue
            aspect = frame.shape[1] / frame.shape[0]
            dets = [
                Detection(kp=np.array([[p.x, p.y, p.visibility] for p in lms]), aspect=aspect)
                for lms in result.pose_landmarks
            ]
            if len(distinct_people(dets)) >= 2:
                multi += 1
    return multi


def _single_track(detections: list[list[Detection]]) -> list[Track]:
    """One person by construction: a single track over every detected frame."""
    t = Track(id=0)
    for f, dets in enumerate(detections):
        if dets:
            t.frames.append(f)
            t.dets.append(dets[0])
    return [t] if t.frames else []


def _multi_fraction(detections: list[list[Detection]]) -> float:
    """Share of frames showing 2+ distinct, reasonably visible people."""
    if not detections:
        return 0.0
    return sum(1 for dets in detections if len(dets) >= 2 and len(distinct_people(dets)) >= 2) / len(detections)


def estimate_subject_poses(
    path: Path,
    meta: VideoMeta,
    model_path: Path | None = None,
    num_poses: int = DEFAULT_NUM_POSES,
    subject: str | int = "auto",
    subject_point: tuple[float, float] | None = None,
    subject_time: float | None = None,
    faces_path: Path | None = None,
    face_model_path: Path | None = None,
    detector: str = DEFAULT_DETECTOR,
    timings: dict | None = None,
    retry: bool = False,
    fallback_detector: str | None = None,
) -> tuple[pd.DataFrame, SubjectSelection, list[float]]:
    """Detect up to num_poses people, track them and return the chosen subject's landmarks.

    The DataFrame has one row per (frame, landmark) containing:
        frame_idx, timestamp_s, landmark_id, landmark_name,
        img_x, img_y, img_z, img_visibility,
        world_x, world_y, world_z, world_visibility
    Frames where the subject is not detected have NaN landmarks.

    detector: "topdown" (person detector + pose per crop, avoids merged skeletons) or
    "multipose" (MediaPipe multi-pose on the full frame). Only used when the pre-scan finds
    several people; single-person clips always use the classic single-pose pass.

    retry: re-detect the subject's missing and upside-down frames on rotated square crops (retry.py, J9); a
    second pass over the video that touches only those frames.

    fallback_detector: "rtmpose" fills those frames with a second, occlusion-robust detector on a crop around the
    subject's interpolated track box (fallback.py, J11); frames the first detector scored are never replaced and
    fallback frames are marked in a `provenance` column (1).

    If faces_path is given, a head box for EVERY detected person (not only the chosen
    subject) is written there for every frame (see faces.write_faces).

    The video is streamed from `path` (never held in memory). Returns
    (landmarks_df, selection, timestamps_s).
    """
    num_poses = max(1, int(num_poses))
    if detector not in DETECTORS:
        raise ValueError(f"unknown detector '{detector}' ({', '.join(DETECTORS)})")

    # Multi-pose mode runs MediaPipe differently from single-pose mode (slower, and landmarks
    # differ slightly). Pre-scan sparsely; if nobody else shows up, use the classic single-pose
    # pass so single-person clips give exactly the same landmarks as before.
    rtm = detector if detector in RTM_DETECTORS else None
    single = num_poses == 1 and rtm is None
    if rtm is not None:
        single = False  # the RTM backend is always top-down (YOLOX boxes feed the tracker)
    elif not single:
        multi_samples = _scan_multi_person(path, meta, model_path, num_poses)
        single = multi_samples < SCAN_MIN_SAMPLES
        logger.info(
            "Person scan: %d sample(s) with 2+ people -> %s pass",
            multi_samples, "single-pose" if single else f"multi-pose ({num_poses})",
        )
    face_detector = FaceDetector(face_model_path) if faces_path is not None else None

    def run_pass(single_pass: bool):
        topdown = not single_pass and detector == "topdown"
        use_rtm = rtm if not single_pass else None
        if topdown and not default_person_model_path().exists():
            logger.warning(
                "Person detector model missing (%s); falling back to multipose. "
                "Run: uv run python scripts/download_model.py", default_person_model_path(),
            )
            topdown = False
        cut_detector = None if single_pass else CutDetector()
        face_dets: list[list[list[float]]] = []
        detections, timestamps_s, aspect = _detect_all(
            path, meta, model_path, 1 if single_pass else num_poses, cut_detector,
            face_detector=face_detector, face_out=face_dets, topdown=topdown,
            rtm=use_rtm, timings=timings,
        )
        if not detections:
            raise RuntimeError("no frames read from video")
        if single_pass:
            tracks = _single_track(detections)
        else:
            tracks = build_tracks(
                detections, timestamps_s, aspect=aspect,
                cuts=cut_detector.cuts, hard_cuts=cut_detector.hard,
            )
        return detections, timestamps_s, aspect, face_dets, tracks

    detections, timestamps_s, aspect, face_dets, tracks = run_pass(single)
    fallback = ""
    if not single and rtm is None and subject == "auto" and subject_point is None:
        # Safety net: the tracked pass can lose a lone worker (small or occluded person the
        # detector misses, fragmented tracks). When nobody else is ever really there and the
        # subject covers little of the clip, the classic single-pose pass is the better bet.
        multi_frac = _multi_fraction(detections)
        sel0 = select_subject(tracks, len(timestamps_s), timestamps_s, subject=subject, aspect=aspect)
        cov0 = sel0.chosen.coverage if sel0.chosen else 0.0
        if multi_frac < FALLBACK_MAX_MULTI and cov0 < FALLBACK_MAX_COVERAGE:
            alt = run_pass(True)
            cov1 = sum(1 for dets in alt[0] if dets) / len(alt[0])
            logger.info(
                "Single-person check: 2+ people in %.1f%% of frames, tracked subject %.0f%%, "
                "single-pose pass %.0f%%", 100 * multi_frac, 100 * cov0, 100 * cov1,
            )
            if cov1 >= cov0 + FALLBACK_MIN_GAIN:
                detections, timestamps_s, aspect, face_dets, tracks = alt
                fallback = (f"single-pose pass: only one person in view, {100 * cov1:.0f}% of frames "
                            f"(tracking found {100 * cov0:.0f}%)")
    if faces_path is not None:
        pose_heads = [[b for b in (head_box(d.payload[0], aspect) for d in dets) if b is not None]
                      for dets in detections]
        pred: dict[int, list[list[float]]] = {}
        for t in tracks:
            samples = {f: (head_box(d.payload[0], aspect), [float(v) for v in d.box])
                       for f, d in zip(t.frames, t.dets)}
            for f, boxes in track_head_boxes(samples, len(detections), aspect).items():
                pred.setdefault(f, []).extend(boxes)
        faces, sources = combine_faces(pose_heads, face_dets, pred)
        fps = (len(timestamps_s) - 1) / (timestamps_s[-1] - timestamps_s[0]) if len(timestamps_s) > 1 and timestamps_s[-1] > timestamps_s[0] else meta.fps
        write_faces(faces, fps, faces_path, sources)

    selection = select_subject(
        tracks, len(timestamps_s), timestamps_s,
        subject=subject, point=subject_point, point_time=subject_time, aspect=aspect,
    )
    if fallback and selection.chosen is not None:
        selection.reason = fallback
    chosen = selection.chosen
    by_frame = dict(zip(chosen.frames, chosen.dets)) if chosen else {}
    logger.info("%s (%d track(s))", selection.note(), len(tracks))

    rows: list[dict] = []
    for frame_idx, ts in enumerate(timestamps_s):
        det = by_frame.get(frame_idx)
        if det is None:
            rows.extend(_nan_rows(frame_idx, ts))
            continue
        img, world = det.payload
        for lm_id, lm_name in enumerate(LANDMARK_NAMES):
            rows.append({
                "frame_idx": frame_idx,
                "timestamp_s": ts,
                "landmark_id": lm_id,
                "landmark_name": lm_name,
                "img_x": img[lm_id, 0],
                "img_y": img[lm_id, 1],
                "img_z": img[lm_id, 2],
                "img_visibility": img[lm_id, 3],
                "world_x": world[lm_id, 0],
                "world_y": world[lm_id, 1],
                "world_z": world[lm_id, 2],
                "world_visibility": world[lm_id, 3],
            })

    logger.info("Pose estimation complete: %d frames, %d landmark rows", len(timestamps_s), len(rows))

    df = pd.DataFrame(rows)
    # Use efficient dtypes
    df["frame_idx"] = df["frame_idx"].astype("int32")
    df["landmark_id"] = df["landmark_id"].astype("int8")
    df["landmark_name"] = df["landmark_name"].astype("category")
    for col in ["img_x", "img_y", "img_z", "img_visibility",
                "world_x", "world_y", "world_z", "world_visibility"]:
        df[col] = df[col].astype("float32")
    if retry:
        from ergocheck.retry import augment_landmarks

        t0 = time.time()
        df, st = augment_landmarks(df, path, meta, model_path)
        if timings is not None:
            timings["retry_s"] = time.time() - t0
            timings["retry_recovered"] = st.recovered
        df = _restore_dtypes(df)
    if fallback_detector:
        from ergocheck.fallback import augment_landmarks as fallback_landmarks

        t0 = time.time()
        df, fst = fallback_landmarks(df, path, meta, fallback_detector)
        if timings is not None:
            timings["fallback_s"] = time.time() - t0
            timings["fallback_recovered"] = fst.recovered
            timings["fallback_bad"] = fst.bad
        df = _restore_dtypes(df)
    return df, selection, timestamps_s


def _restore_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    df["frame_idx"] = df["frame_idx"].astype("int32")
    df["landmark_id"] = df["landmark_id"].astype("int8")
    df["landmark_name"] = df["landmark_name"].astype("category")
    return df


def estimate_poses(
    path: Path,
    meta: VideoMeta,
    model_path: Path | None = None,
    **subject_kwargs,
) -> pd.DataFrame:
    """Landmarks DataFrame for the chosen subject (see estimate_subject_poses)."""
    return estimate_subject_poses(path, meta, model_path, **subject_kwargs)[0]


def write_subjects(selection: SubjectSelection, timestamps_s: list[float], path: Path) -> None:
    """Write subjects.json."""
    path.write_text(json.dumps(selection.to_dict(timestamps_s), indent=2))


def save_landmarks(df: pd.DataFrame, path: Path) -> None:
    """Save landmarks DataFrame to Parquet."""
    df.to_parquet(path, index=False, engine="pyarrow")
    logger.info("Saved landmarks -> %s (%.1f MB)", path, path.stat().st_size / 1e6)
