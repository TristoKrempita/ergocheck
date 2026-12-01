# ErgoCheck

AI-powered workplace ergonomic assessment from phone video. Scores postures using REBA (Rapid Entire Body Assessment) via MediaPipe pose estimation.

## What it does

Point your phone at a worker, record a task, get a REBA risk score with a detailed report.

```
ergocheck ergo video.mp4 --load 10 --grip fair
```

Output:
- `report.html` -- REBA score timeline, risk distribution, segment breakdown
- `reba_scores.csv` -- per-frame scores for further analysis. One NaN-free row per frame; frames where the subject was not detected are filled from the nearest scored frame and flagged `interpolated=True` (the `interpolated` column is present only when there are such frames)
- `summary.json` -- `frames_total` is every frame; `frames_scored` counts only frames with a real score (not interpolated)
- `landmarks.parquet` -- raw pose landmarks (face blur always reads this file)
- `landmarks_corrected.parquet` -- landmarks after the plausibility layer (same columns plus `conf`, `corrected`); scoring and the annotated video use it
- `suspicious.json` -- frames where the tracker glitched (see below)

## Setup (Windows)

### Prerequisites

```powershell
winget install Git.Git
winget install Gyan.FFmpeg
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Install

```powershell
git clone https://github.com/TristoKrempita/ergocheck.git
cd ergocheck
uv sync
```

### Download the models (pose ~31 MB, face detector ~0.2 MB)

```powershell
uv run python scripts/download_model.py
```

The YuNet face detector runs on every frame so faces are blurred even when the pose model misses a person (faces.json = union of face boxes, pose head boxes and predicted heads).

## Usage

### Ergonomic assessment (REBA)

```powershell
uv run ergocheck ergo path\to\task_video.mp4
```

### Options

```
--assessment TEXT  Assessment type (default: reba)
--load FLOAT      Load held by worker in kg (default: 0)
--grip TEXT        Grip quality: good, fair, poor, unacceptable (default: good)
--out PATH        Output directory (default: out/)
--smoother TEXT    Landmark smoother: savgol or one_euro (default: savgol; only used with --no-plausibility)
--plausibility/--no-plausibility  Temporal plausibility layer (default: on)
--angles TEXT     Angle path: hybrid_fit (default), fit3d, hybrid, 3d or 2d; see "3D anatomical angles" below
--subject TEXT    Person to analyse: auto, largest, or a track id (default: auto)
--subject-point X,Y  Pick the person at normalised image coords (0-1), e.g. 0.4,0.6
--subject-time SEC   Time for --subject-point (default: each person's first visible frame)
--max-duration SEC   Reject videos longer than this (default: 600; 0 disables)
--num-poses INT   Max people detected per frame, 1-4 (default: 4)
-v/--verbose      Debug logging
```

### 3D anatomical angles (`--angles`, angle methods 4 and 5)

`--angles 3d` measures the ergonomic angles on the 3D body geometry (MediaPipe world landmarks, converted to a body frame x = left, y = up, z = forward) instead of in the image plane, scores **both sides** on every frame and reports the one with the higher REBA score (`side_used`). `--angles 2d` is the old image-plane path (one side). `--angles hybrid` is 3D with the 2D knee and wrist angles, and the 2D neck angle in side views, where those beat the raw-landmark 3D ones on the benchmark. `fit3d` and `hybrid_fit` (default) take the 3D points from the kinematic body fit (`fit3d.py`) instead of the raw MediaPipe world landmarks. `src/ergocheck/angles3d.py` documents every angle definition (ISB-style trunk and neck flexion / lateral bend / twist against the pelvis and thorax frames, upper arm elevation / flexion / abduction against the thorax, shoulder raise, elbow, knee). `angles3d.anatomical_angles(points3d, conf, view_deg)` takes any (33, 3) body-frame joint array, so a fitted skeleton can replace the raw landmarks.

Each angle gets a confidence (0..1): the lowest joint visibility it uses times a camera-view factor (sagittal flexion needs a side-ish view, trunk twist needs the shoulder and hip lines along the camera axis, lateral bend and shoulder raise a frontal-ish view). The REBA adjustments (trunk / neck twist and side-bend, shoulder raised, arm abducted, +1 each) only apply when their own confidence is at least 0.5. A trunk reading beyond 110 degrees (an upside-down detection) is not scored.

`reba_scores.csv` new columns (all append-only): `view_deg` (camera view, 0 frontal to 90 side), `angle_source`, `angle_trunk_flexion_deg` (signed), `angle_trunk_side_bend_deg`, `angle_trunk_twist_deg`, `angle_neck_side_bend_deg`, `angle_neck_twist_deg`, `angle_shoulder_raise_deg`, `angle_upper_arm_abduction_deg`, per side `angle_{left,right}_{upper_arm,lower_arm,wrist,knee,shoulder_raise,upper_arm_abduction}_deg` and `{left,right}_reba_final`, adjustments `adj_{trunk_twisted,trunk_side_bent,neck_twisted,neck_side_bent,shoulder_raised,upper_arm_abducted}` (0/1, selected side), confidences `conf_{trunk,neck,upper_arm,lower_arm,wrist,knee,trunk_side_bend,trunk_twist,neck_side_bend,neck_twist}` and `angles_low_conf` (angles under 0.5). The existing `angle_*_deg` columns hold the scored side's values; `angle_upper_arm_deg` is the elevation against the trunk (negative behind it). `summary.json` has `angle_method` 6 and `angles`.

**Elbow convention (angle method 5).** REBA scores the lower arm 1 for 60-100 deg of elbow FLEXION (0 = straight arm), else 2. Methods 1-4 measured the interior angle shoulder-elbow-wrist (180 = straight) and scored that against the same band, so a 60 deg flexion (interior 120) scored 2 and a 120 deg flexion (interior 60) scored 1. Since method 5 `angle_lower_arm_deg` (and the per-side `angle_{left,right}_lower_arm_deg`, in both the 2D and 3D paths) is flexion = 180 - interior, and that is what is scored; the not-measured default is 80 (inside the band). The knee was already flexion (180 - interior: REBA +1 for 30-60, +2 above 60). A consumer reading older runs converts the lower arm with `180 - angle` when `angle_method` is below 5.

### Depth ambiguity and the neck (angle method 6)

One camera cannot see an arm's depth head on: mirroring it about the image plane gives a second arm with the same pixels. On the default fit path (`--angles hybrid_fit`, angle method 6) the engine therefore says where a number is not really measured instead of presenting it as measured (details, thresholds and validation: `research_notes/j7-ambiguity.md`):

- **Neck: not measured.** The fitted neck did not beat a constant against Xsens in any camera view and does not follow the true neck motion within a clip, so it is no longer scored from the fit. It is scored at an assumed 21 deg (a typical working forward head, REBA neck score 2), listed in `angles_not_measured`, and the neck twist / side-bend adjustments are off. Treat the neck contribution as an assumption.
- **Upper arm, frontal views** (view under 50 deg): an upper arm fitted "behind the trunk" by more than 15 deg is read as "in front" (the depth sign is not observable), and frames where the depth-mirrored arm would differ by more than 60 deg are flagged. Flagged angles get their confidence capped at 0.3 (`angles_low_conf`).
- **Trunk, frontal views** (view under 45 deg): frames where the lean implied by the torso's image foreshortening differs from the fitted lean by more than 20 deg are flagged.

`reba_scores.csv` column `ambiguity_flags` (int bitmask, 0 on the other angle paths): **32** upper arm depth-ambiguous, **64** neck not measured, **128** trunk depth-ambiguous. These bits are OR-ed into the `suspicious.json` frame flags (bits 1/2/4/8/16 are the plausibility ones, see below), runs of 32 / 128 become `info` events (`kind` `depth_ambiguous_arm` / `depth_ambiguous_trunk`, `corrected: false`), and since the neck applies to the whole clip it is written once as `measurement.neck = "not_measured"` and `summary.neck_measured = false` instead of bit 64 on every frame. Old readers ignore all of this: the existing bits and fields are unchanged.

### Temporal plausibility layer and `suspicious.json`

Pose models sometimes attach a limb to a background object for a few frames (high visibility, so a visibility filter cannot see it). The plausibility layer (`src/ergocheck/plausibility.py`) rejects such samples (Hampel median filter, 3D bone-length rule that fires only when the violation starts or ends with a jump, wrist without elbow, short isolated islands), then smooths with a constant-velocity Kalman + RTS smoother whose noise depends on visibility and bridges gaps up to 8 frames. Left/right swaps are detected and flagged but not corrected. `--no-plausibility` restores the old Savitzky-Golay path.

`reba_scores.csv` new columns (existing ones unchanged): `angles_not_measured` and `angles_held` are comma-separated lists of angles (`neck`, `knee`, `upper_arm`, `lower_arm`, `wrist`). A held angle was interpolated or held from measured neighbouring frames (gaps up to 10 frames). A not-measured angle had no landmarks for longer and was scored with its neutral default (upper arm 0, lower arm 80, others 0) -- treat the REBA contribution of that segment as unknown. `side_used` is the body side scored on that frame. `summary.json` gains `side_scored`, `angles_not_measured_frames` and `plausibility` (event counts).

`suspicious.json` (version 1):

```json
{
  "version": 1, "fps": 30.0, "frames_total": 703,
  "method": {"name": "plausibility-v1", "bone_tol": 0.3, "hampel_half": 5, "hampel_sigma": 3.0,
             "smoother": "rts-cv", "swap_correction": false},
  "frame_cols": ["frame_idx", "confidence", "flags"],
  "frames": [[125, 61, 1], [126, 63, 1]],
  "events": [
    {"start_frame": 125, "end_frame": 126, "t_start": 4.167, "t_end": 4.2,
     "part": "left_arm", "kind": "outlier", "severity": "warn", "corrected": true,
     "landmarks": ["left_elbow", "left_wrist"],
     "reason": "left arm jumped to an implausible position for 2 frame(s), corrected"}
  ],
  "summary": {"warn_events": 25, "info_events": 42, "warn_frames": 34}
}
```

- `frames`: sparse, only flagged frames. `confidence` 0-100 is the mean landmark confidence over shoulders, elbows, wrists, hips, knees, ankles. `flags` is a bitmask: 1 landmark corrected, 2 possible L/R swap, 4 weak tracking, 8 uncorrected impossible speed, 16 upside-down skeleton dropped, 32 upper arm depth-ambiguous, 128 trunk depth-ambiguous (64, neck not measured, is clip-wide and lives in `measurement` / `summary.neck_measured`).
- `events`: consecutive flagged frames merged per body part and kind. `part` is e.g. `left_arm`, `right_leg`, `head`, `torso`. `kind`: `outlier`, `bone_length`, `lr_swap`, `impossible_speed` (all `severity: "warn"`; `corrected` is false for the last two) and `unsupported`, `isolated` (`severity: "info"`, samples dropped because tracking was weak or lost; show as a dim band, not a list). `reason` is human readable.

### Multi-person clips

Up to 4 people are detected per frame and tracked across frames (torso-box IoU plus centroid
distance, gaps up to 0.5 s tolerated, tracks under 0.5 s dropped). Duplicate detections are
merged, skeletons stitched from two people are split or rejected, tracks do not continue
across shot cuts, and fragments of one person are stitched back together (gaps up to 2 s,
including zoom changes within one scene). One person is analysed:

- `--subject auto` (default): the person with the most movement (trunk/leg displacement over
  0.5 s windows normalised by torso length, sway ignored; weighted by coverage, visibility and
  whether the legs are visible; tiny background people are ignored)
- `--subject largest`: biggest person in frame
- `--subject 2`: a track id from `subjects.json` of a previous run
- `--subject-point 0.4,0.6 [--subject-time 3.5]`: the person at that point (tap the worker)

Each run writes `subjects.json` (tracks, frame spans, sampled boxes, motion scores, chosen id
and reason); the chosen subject is also noted in the log, `summary.json` and the report.
Single-person clips behave as before.

### Gym lift analysis (legacy)

```powershell
uv run ergocheck analyze path\to\squat_video.mp4 --lift squat
```

## Camera protocol

For best results:
- Phone on a tripod, **landscape** orientation
- **Side view**, perpendicular to the movement plane
- Roughly hip height, 3-5 m away
- Whole body in frame for the entire task
- 30-60 fps, good lighting, fitted clothing

## REBA risk levels

| Score | Risk | Action |
|-------|------|--------|
| 1 | Negligible | None necessary |
| 2-3 | Low | Change may be needed |
| 4-7 | Medium | Further investigate, change soon |
| 8-10 | High | Investigate and implement change |
| 11+ | Very High | Implement change immediately |

## Development

```powershell
uv run pytest          # run tests 
uv run ruff check .    # lint
uv run ruff format .   # format
```

## License

MIT
