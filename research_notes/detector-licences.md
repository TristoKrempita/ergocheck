# Licences of the GPU 2D detector candidates (J3)

Question: can a commercial product ship RTMPose / RTMW / RTMDet / YOLOX weights? Code and weights are
separate questions. Checked 2026-11-30 from the pages below (fetched and summarised, not legal advice).
Where I could not verify a dataset term from a primary page it is marked "from memory, unverified".

## Summary

| Component | Code | Weights | Verdict for shipping |
|---|---|---|---|
| MMPose / RTMPose / RTMW code (and rtmlib) | Apache-2.0 | n/a | OK |
| RTMPose body7 and halpe26 weights (used here) | Apache-2.0 | no weight licence stated; trained on 7 datasets incl. non-commercial ones | **Unclear, reject for shipping** |
| RTMW (cocktail14, COCO-WholeBody) | Apache-2.0 | COCO-WholeBody annotations are CC BY-NC 4.0, "ONLY for research and non-commercial use" | **Reject** |
| DWPose / rtmpose ucoco_dw (COCO-WholeBody) | Apache-2.0 | same dataset | **Reject** |
| YOLOX-m "humanart" (mmpose detector) | Apache-2.0 | trained on Human-Art, released for non-commercial use on request | **Reject** |
| RTMDet-nano/m person ("coco-obj365-person") | Apache-2.0 | COCO + Objects365 (Objects365 terms: from memory, non-commercial research; unverified) | **Unclear, reject** |
| YOLOX (Megvii) COCO weights, onnx releases | Apache-2.0 | trained on COCO only (annotations CC BY 4.0) | OK as far as COCO is OK |
| RTMPose trained on COCO only (`rtmpose-*_coco-*.pth`) | Apache-2.0 | COCO only | Probably OK, but no ONNX is published (see below) |

Bottom line: the code is clean, the published high-accuracy weights are not. The only plausibly clean
combination is COCO-only RTMPose (17 keypoints, no feet) plus Megvii COCO YOLOX. For the J3 accuracy
experiment I used the body7/halpe26 RTMPose and the HumanArt YOLOX purely as an EVALUATION upper bound; nothing
trained on them may be shipped, and the downloaded files are not committed to the repository.

## Evidence

- Code licence. MMPose repository: Apache-2.0 (`https://github.com/open-mmlab/mmpose/blob/main/LICENSE`,
  "Copyright 2018-2020 Open-MMLab"). rtmlib README: "The rtmlib repository and the RTMPose series code are
  under the Apache-2.0 license" (`https://github.com/Tau-J/rtmlib`). Hugging Face mirror
  `https://huggingface.co/Tau-J/RTMPose` tags the files `license: apache-2.0` with an empty README.
- How OpenMMLab states weight licensing. The RTMPose project README
  (`https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose`) has no licence statement for the
  checkpoints; the only licence-like text is the citation block (`copyright = {Creative Commons Attribution 4.0
  International}` on the paper entry). The mmpose dataset-zoo page
  (`docs/en/dataset_zoo/2d_body_keypoint.md`) lists download sources but no terms. So the weights are
  published under the repo's Apache-2.0 by default and say nothing about their training data.
- The maintainer's own answer. rtmlib issue #65 (`https://github.com/Tau-J/rtmlib/issues/65`): code is
  Apache-2.0 and usable commercially, but weights trained on non-commercial datasets are a separate matter.
  COCO-WholeBody's README says "ONLY for research and non-commercial use" (annotations CC BY-NC 4.0, images
  under Flickr terms); a user who asked the dataset authors was told MMPose models trained on it cannot be
  used commercially without a licence. Asked about the Body7/Halpe-26 checkpoint, the maintainer listed the
  seven source datasets (including MS COCO and Halpe) but said the licences were not checked and told the
  asker to review them. No definitive answer is given there.
- Body7 training sets: AI Challenger, COCO, CrowdPose, Halpe, MPII, sub-JHMDB, PoseTrack18 (named in the
  RTMPose README and the issue above). Halpe-FullBody
  (`https://github.com/Fang-Haoshu/Halpe-FullBody`) states no licence at all (its train images come from
  HICO-DET and COCO). AI Challenger and PoseTrack are research-only datasets (from memory, unverified); MPII is
  BSD-style (from memory). Because at least some components are not cleared and none is documented, the whole
  weight set counts as unclear.
- Human-Art (`https://github.com/IDEA-Research/HumanArt`): "Fill out this form to request authorization to use
  Human-Art for non-commercial purposes"; the Apache-2.0 on that page covers the code, not the data. The
  mmpose YOLOX-m/l/s humanart detectors (`yolox_*_8xb8-300e_humanart-*.zip`) are trained on it.
- YOLOX (`https://github.com/Megvii-BaseDetection/YOLOX`): Apache-2.0 code; the 0.1.1rc0 release onnx files
  (`yolox_s/m/l/x.onnx`) are COCO-trained.
- Download sources used (official only): `download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/`
  (rtmpose-m / rtmpose-x halpe26, yolox_m humanart) and the Megvii GitHub release (yolox_s/m/l/x). PyPI for
  onnxruntime-gpu and the NVIDIA runtime wheels.

## Not tested because it is licence-blocked or unavailable

- RTMW / RTMW3D / DWPose (COCO-WholeBody): rejected above.
- A COCO-only RTMPose ONNX: the OpenMMLab model zoo publishes COCO-only checkpoints as `.pth` only (ONNX SDK
  zips exist for body7/halpe26/ucoco/cocktail sets). Exporting would need torch + mmpose + mmdeploy; not done.
- RTMO (one-stage, body7): same Body7 weights, same unclear status.

## What would make this shippable

1. Train or fine-tune RTMPose (Apache-2.0 code) ourselves on a clean set (COCO with the CC BY 4.0
   annotations; plus our own labelled data), or get written confirmation of the Body7 sub-dataset terms.
2. Use the Megvii COCO YOLOX (or a detector we train) for boxes.
3. Keep attribution for Apache-2.0 / CC BY artefacts.
