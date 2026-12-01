# Lifter training data: licence check (J6)

Rule: every dataset and weight used for the learned lifter must allow commercial use. Checked 2026-11-30. Only
sources I could read the terms of in this session are marked "verified"; anything else is excluded, not assumed.

## Used

### CMU Graphics Lab Motion Capture Database (ASF/AMC) - used for training
- Source: http://mocap.cs.cmu.edu (official site; `allasfamc.zip`, 1.08 GB, fetched over plain HTTP because the
  site's TLS certificate chain does not verify from this machine).
- Terms, verified on the official home page (`http://mocap.cs.cmu.edu/`, fetched 2026-11-30), two passages:
  - welcome text: "This dataset of motions is free for all uses."
  - news/terms text: "This data is free for use in research projects. You may include this data in commercially-sold
    products, but you may not resell this data directly, even in converted form."
  - a third-party BVH conversion (github.com/meshula/cmu-mocap, `READMEFIRST.txt`) quotes the CMU site as "This data
    is free for use in research and commercial projects worldwide."; I did not find that wording on the live
    home page, so I rely on the two quotes above.
- Conditions: attribution is requested ("The data used in this project was obtained from mocap.cs.cmu.edu. The
  database was created with funding from NSF EIA-0196217."). No direct resale of the data, also not converted.
- How this prototype complies: the raw data and the converted 25 fps joint arrays stay on disk under
  `C:/Users/Tristan/projects/datasets/cmu-mocap/` and are never committed or redistributed; only the trained
  weights (a model, not the data) would ship. Reading "free for research projects ... may include in
  commercially-sold products" as covering a model trained on the data is an interpretation, not a legal opinion.
  Before shipping, get a written confirmation from CMU (the contact on the site is jkh+mocap@cs.cmu.edu) or counsel.
- Acknowledgement to add to the product/report: the sentence above.

## Checked, not used (time, not licence)

| Source | Licence (source) | Why not used |
|---|---|---|
| AndyData-lab-onePerson (Zenodo 3254403), Xsens + Qualisys, industrial tasks | CC BY 4.0 ("Creative Commons Attribution 4.0 International", zenodo.org/records/3254403) | The bench's ground truth. The 2 tuning participants (909, 5124) are the benchmark's TUNING suite, so training on them would contaminate the tuning numbers; the held-out participants (2193, 541, 8410, 3327) are never used. Full archive is 92.5 GB (Xsens CSV 15.6 GB). Not needed for a first prototype. |
| 100STYLE (Zenodo 8127870), Xsens locomotion, 100 styles | CC BY 4.0 (zenodo.org/records/8127870, ianxmason.com/100style) | Locomotion only (little arm/trunk work), 1.5 GB; candidate for a later iteration. |
| Kuopio Full-Body Dataset (Zenodo 17826878), Vicon + Xsens, 13 participants, lifting, squats, carrying | CC BY 4.0 (zenodo.org/records/17826878) | Most relevant to ergonomics (crouch-lift, heavy object lift) but 36.7 GB and the file format is not documented on the record page; candidate for a later iteration. |

## Rejected (non-commercial or unclear)

From memory, not re-verified this session; all excluded regardless:
- AMASS (research/non-commercial licence), Human3.6M, HumanEva, TotalCapture, 3DPW, MPI-INF-3DHP (academic or
  non-commercial), and everything SMPL/SMPL-X based (the body models are non-commercial without a paid licence).
- HDM05 (CC BY-NC-SA), LaFAN1 (CC BY-NC-ND), GENEA 2022 BVH (partly CC BY-NC) - non-commercial clauses.
- Mixamo animations (Adobe terms, not a redistributable dataset).

Result: one commercially usable source of reasonable size exists and is used (CMU, about 9 h of mocap, 140+
subjects); the CC BY Zenodo sets are available to widen it (ergonomic lifting from Kuopio, industrial postures from
AndyData's non-benchmark participants) if the prototype shows promise.
