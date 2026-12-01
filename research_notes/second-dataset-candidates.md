# Second validation dataset: candidates (J0c)

Need: a lab/environment other than AndyData-lab-onePerson, ergonomic tasks, synchronised RGB video, 3D ground truth
(optical mocap or IMU), licence that allows commercial use (at minimum for evaluation), free, subset < ~3 GB.
Checked 2026-12-01. "Verified" = I read the licence on the dataset's own page or API in this session. Anything I
could not read is "unclear" and is rejected for shipping. Evaluation-only use of a non-commercial dataset is the
owner's call and is flagged separately; it is not recommended (a "does the engine work" check is fine, but numbers
from it could not go in marketing or a customer report without a licence).

## Verdict

**COMFI (LAAS-CNRS, Zenodo 17206264) is the pick**: CC BY 4.0 (verified via the Zenodo API,
`"license": {"id": "cc-by-4.0"}`), 18 participants, 24 tasks incl. lifting / picking / crouching / squatting /
overhead work, 4 calibrated 1280x720 40 Hz webcams, Qualisys optical mocap with joint centres + markers hardware
-aligned to the video, single files extractable by HTTP range out of the zips (no login).

## Table

| Name | Content | Licence, source, quote | Commercial OK | Integrate |
|---|---|---|---|---|
| **COMFI** | 18 people, 24 tasks (lifting, picking, crouching, squatting, overhead, screwing, welding, HRC), 4 RGB cams 40 Hz, Qualisys markers + joint centres + IK angles, force plates. 86.5 GB total, per-file extractable | CC BY 4.0. https://zenodo.org/records/17206264 (API: https://zenodo.org/api/records/18163808, `license.id = cc-by-4.0`). Page: "Creative Commons Attribution 4.0 International". The project site itself is CC BY-SA 4.0 (https://comfi-gepetto.github.io/), that is the website, the data record is CC BY | **Yes** (attribution) | Done in this PR: `bench/comfi.py`. Medium effort |
| OpenCap lab validation (Stanford) | 10 people, squats, sit-to-stand, drop jump, walking; 5 RGB cams, Vicon markers, force plates, IK. FieldStudy: 100 people squats, no video | Apache 2.0, "Apache 2.0 Use Agreement" popover on https://simtk.org/projects/opencap ("Licensed under the Apache License, Version 2.0 ... distributed on an AS IS BASIS"). Downloads need a free SimTK login (download_confirm redirects to /account/login.php) | Yes by licence text, but I did not create an account on your behalf. Package with video is **19 GB** (`LabValidation_withVideos.zip`), the 2.9 GB one has no video | Blocked by login + 19 GB; lower-body tasks only (no lifting, no arm work). Second choice if COMFI had failed |
| Kuopio Full-Body Dataset (UEF, Zenodo 17826878) | 13 people, Vicon + Xsens + EMG; crouch-and-lift, deep squats, kettlebell, 12 kg tote ergonomics tasks | CC BY 4.0, https://zenodo.org/records/17826878 | Yes | **No video**: the record page lists none and the sensor modalities are Vicon, Xsens, Delsys EMG only. Nothing to run the engine on. Rejected for this purpose (useful only as lifter training data) |
| MMH kinematic + EMG dataset (Zenodo 23669308) | 40 people, lifting/lowering, push/pull; IMU + Kinect + EMG armband | CC BY 4.0, https://zenodo.org/records/23669308 | Yes | No RGB video listed (Kinect skeleton files only); 8.8 GB. Rejected |
| MMH Vicon dataset (bioRxiv 2026.04.22.718747) | 10 men, lifting 3 techniques, Vicon + force plates + EMG | licence not stated in the article; Google Drive link | Unclear | No RGB video. Rejected |
| SyncMMH (GitHub s2h22) | manual material handling, GoPro video + mocap 60 Hz | 3D mocap "available upon request from the first author" | Unclear | Not openly downloadable. Rejected |
| BioCV (Bath, researchdata.bath.ac.uk/1258) | 15 people, 9 cams 200 fps, Qualisys markers; jumps, walking, running, squat-type | Page: "All Rights Reserved", access on request, agree to terms (the Scientific Data paper is CC BY, the data is not) | No | 15 GB per participant. Rejected |
| Benchmarking markerless (Lyon, Data in Brief 2025; Zenodo 15730244) | 2 people, walking, sit-to-stand, box handling | raw video: restricted, data-use charter; processed data has no video | No / unclear | Rejected |
| Gait + fitness dual-system (Zenodo 19720803) | 21 men, OptiTrack + 2 phones, squats, lunges, walking | CC BY 4.0 | Yes | Gait/fitness, no lifting or arm work; markers only; 1.1 GB. Fallback if COMFI had failed, weaker for ergonomics |
| MoVi / BMLmovi (York) | 90 people, 9 h mocap, 4 cams | York biomotion lab data licence: limited to non-commercial research; commercial use, incl. training methods for commercial use, excluded (as shown by the search result of https://www.yorku.ca/research/biomotionlab/?p=531; I did not open the page itself) | **No** | Rejected |
| 3DPW (MPI) | in-the-wild video + IMU-fitted SMPL | https://virtualhumans.mpi-inf.mpg.de/3DPW/license.html: "Any other use, in particular any use for commercial purposes, is prohibited." | **No** | Rejected. Evaluation-only is conceivable (owner's call) |
| TotalCapture (Surrey) | 5 people, 8 cams, Vicon + IMU | https://cvssp.org/data/totalcapture/: "The datasets should not be used for commercial purposes", "free for research use only", registration | **No** | Rejected |
| AIST++ | dance, multi-view video, 3D from fitting (not mocap) | annotations CC BY 4.0 per Google; videos under AIST Dance Video DB terms (not read, the page says "make sure you have read and agree") | Unclear (videos) | Dance, and the 3D is a multi-view fit not ground truth. Rejected |
| Fit3D | 611 sequences, 37 exercises, 3M images, 3D skeletons (mocap) | https://fit3d.imar.ro/ : licence is on a separate /legal page I could not read | Unclear | Rejected for shipping (unread); fitness, not workplace tasks. Evaluation-only after reading /legal is possible |
| PSU-TMM100, EgoBody, HumanEva, Human3.6M | - | not re-read; from memory academic / non-commercial licences | Treat as No | Rejected |
| AndyData-lab-onePerson | the existing bench dataset | CC BY 4.0 | yes | already used (this is the single-lab problem) |

## Why COMFI is acceptable as "independent"

- Different lab (LAAS-CNRS Toulouse vs the AndyData Xsens lab), different people, different cameras (webcams, 40 Hz,
  face-blurred), different GT system (Qualisys optical markers, not an Xsens suit), different tasks.
- Weaknesses, stated up front: participants are shirtless / in shorts with reflective markers (not workwear, and
  markers are a visible cue for the detector); one box and a stool, i.e. clean lab with mild clutter; faces are
  blurred, which hurts head / ear landmarks and therefore the neck; the lifter v2 was trained on AndyData, never
  on COMFI. Participants are young volunteers (ages not in the record).

## Sources

- https://zenodo.org/records/17206264 and https://zenodo.org/api/records/18163808 (COMFI, CC BY 4.0)
- https://comfi-gepetto.github.io/ (dataset site)
- https://simtk.org/projects/opencap (OpenCap, Apache 2.0)
- https://zenodo.org/records/17826878 (Kuopio, CC BY 4.0, no video)
- https://zenodo.org/records/23669308, https://zenodo.org/records/19720803 (CC BY 4.0, no lifting video)
- https://researchdata.bath.ac.uk/1258/ (BioCV, all rights reserved)
- https://virtualhumans.mpi-inf.mpg.de/3DPW/license.html, https://cvssp.org/data/totalcapture/ (non-commercial)
