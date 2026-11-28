# Ergonomic Scoring Methods: REBA, RULA, and Beyond

Research compiled for FormCheck project -- mapping standardized ergonomic
assessment methods to MediaPipe Pose Landmarker for automated scoring.

---

## 1. REBA (Rapid Entire Body Assessment)

**Reference:** Hignett & McAtamney, Applied Ergonomics 31 (2000) 201-205

REBA assesses the **whole body** including load handling, grip coupling, and
dynamic postures. It produces a final score from **1 to 15**.

### 1.1 Body Segments and Angle Thresholds

REBA divides the body into two groups:

- **Group A** (trunk/core): Neck, Trunk, Legs
- **Group B** (upper limbs): Upper Arm, Lower Arm, Wrist

#### GROUP A -- Neck, Trunk, Legs

**Neck Score (range 1-3 after adjustments):**

| Posture                       | Score |
|-------------------------------|-------|
| 0-20 deg flexion              | 1     |
| >20 deg flexion OR extension  | 2     |

Adjustments: +1 if neck is twisted, +1 if neck is side bending.

**Trunk Score (range 1-5 after adjustments):**

| Posture                                       | Score |
|-----------------------------------------------|-------|
| Upright (0 deg)                               | 1     |
| 0-20 deg flexion OR 0-20 deg extension        | 2     |
| 20-60 deg flexion OR >20 deg extension        | 3     |
| >60 deg flexion                               | 4     |

Adjustments: +1 if trunk is twisted, +1 if trunk is side bending.

**Leg Score (range 1-4 after adjustments):**

| Posture                                           | Score |
|---------------------------------------------------|-------|
| Bilateral weight bearing, walking, sitting         | 1     |
| Unilateral weight bearing, unstable, feathered     | 2     |

Adjustments based on knee flexion:
- 30-60 deg knee flexion: +1
- >60 deg knee flexion: +2

#### GROUP B -- Upper Arm, Lower Arm, Wrist

**Upper Arm Score (range 1-6 after adjustments):**

| Posture                                      | Score |
|----------------------------------------------|-------|
| 20 deg extension to 20 deg flexion           | 1     |
| >20 deg extension OR 20-45 deg flexion       | 2     |
| 45-90 deg flexion                            | 3     |
| >90 deg flexion                              | 4     |

Adjustments: +1 if shoulder is raised, +1 if upper arm is abducted,
-1 if arm is supported or person is leaning.

**Lower Arm Score (range 1-2):**

| Posture                            | Score |
|------------------------------------|-------|
| 60-100 deg flexion                 | 1     |
| <60 deg OR >100 deg flexion       | 2     |

No adjustments.

**Wrist Score (range 1-3 after adjustments):**

| Posture                            | Score |
|------------------------------------|-------|
| 0-15 deg flexion/extension         | 1     |
| >15 deg flexion/extension          | 2     |

Adjustments: +1 if wrist is bent from midline (deviation) or twisted.


### 1.2 Load/Force Score (added to Table A score)

| Condition                                    | Score |
|----------------------------------------------|-------|
| Load < 11 lbs (5 kg)                         | +0    |
| Load 11-22 lbs (5-10 kg)                     | +1    |
| Load > 22 lbs (10 kg)                        | +2    |
| Shock or rapid buildup of force              | +1 additional |


### 1.3 Coupling Score (added to Table B score)

| Grip Quality                                              | Score |
|-----------------------------------------------------------|-------|
| Good -- well-fitting handle, mid-range power grip         | +0    |
| Fair -- acceptable but not ideal hand hold                | +1    |
| Poor -- hand hold not acceptable but possible             | +2    |
| Unacceptable -- no handles, awkward, unsafe               | +3    |


### 1.4 Activity Score (added to Table C score)

Each condition that applies adds +1 (max +3):

- 1 or more body parts held for longer than 1 minute (static)
- Repeated small range actions (more than 4x per minute)
- Action causes rapid large range changes in postures or unstable base


### 1.5 REBA Lookup Tables

**Table A** -- indexed by [Neck (1-3)][Trunk (1-5)][Legs (1-4)]:

```
Neck=1:
  Trunk  Legs=1  Legs=2  Legs=3  Legs=4
  1      1       2       3       4
  2      2       3       4       5
  3      2       4       5       6
  4      3       5       6       7
  5      4       6       7       8

Neck=2:
  Trunk  Legs=1  Legs=2  Legs=3  Legs=4
  1      1       2       3       4
  2      3       4       5       6
  3      4       5       6       7
  4      5       6       7       8
  5      6       7       8       9

Neck=3:
  Trunk  Legs=1  Legs=2  Legs=3  Legs=4
  1      3       3       5       6
  2      4       5       6       7
  3      5       6       7       8
  4      6       7       8       9
  5      7       8       9       9
```

**Table B** -- indexed by [Upper Arm (1-6)][Lower Arm (1-2)][Wrist (1-3)]:

```
              Lower Arm=1          Lower Arm=2
Upper Arm  Wrist=1  2    3     Wrist=1  2    3
1          1        2    2     1        2    3
2          1        2    3     2        3    4
3          3        4    5     4        5    5
4          4        5    5     5        6    7
5          6        7    8     7        8    8
6          7        8    8     8        9    9
```

**Table C** -- indexed by [Score A (1-12)][Score B (1-12)]:

```
ScoreA  B=1  B=2  B=3  B=4  B=5  B=6  B=7  B=8  B=9  B=10 B=11 B=12
  1      1    1    1    2    3    3    4    5    6    7    7    7
  2      1    2    2    3    4    4    5    6    6    7    7    8
  3      2    3    3    3    4    5    6    7    7    8    8    8
  4      3    4    4    4    5    6    7    8    8    9    9    9
  5      4    4    4    5    6    7    8    8    9    9    9    9
  6      6    6    6    7    8    8    9    9   10   10   10   10
  7      7    7    7    8    9    9    9   10   10   11   11   11
  8      8    8    8    9   10   10   10   10   10   11   11   11
  9      9    9    9   10   10   10   11   11   11   12   12   12
 10     10   10   10   11   11   11   11   12   12   12   12   12
 11     11   11   11   11   12   12   12   12   12   12   12   12
 12     12   12   12   12   12   12   12   12   12   12   12   12
```


### 1.6 Final REBA Score Interpretation

| Final Score | Risk Level      | Action                                |
|-------------|-----------------|---------------------------------------|
| 1           | Negligible      | None necessary                        |
| 2-3         | Low             | Change may be needed                  |
| 4-7         | Medium          | Further investigate, change soon      |
| 8-10        | High            | Investigate and implement change      |
| 11-15       | Very High       | Implement change immediately          |


### 1.7 REBA Computation Flow

```
Group A:                              Group B:
  Neck score (1-3)                      Upper arm score (1-6)
  Trunk score (1-5)                     Lower arm score (1-2)
  Leg score (1-4)                       Wrist score (1-3)
       |                                     |
       v                                     v
   Table A --> Posture Score A          Table B --> Posture Score B
       |                                     |
   + Load/Force Score (0-3)             + Coupling Score (0-3)
       |                                     |
       v                                     v
     Score A                              Score B
       |                                     |
       +-----------> Table C <---------------+
                       |
                 + Activity Score (0-3)
                       |
                       v
                   REBA Score (1-15)
```

---

## 2. RULA (Rapid Upper Limb Assessment)

**Reference:** McAtamney & Corlett, Applied Ergonomics 1993, 24(2), 91-99

RULA focuses on **upper limb** musculoskeletal risk. Best for seated or
workstation-anchored repetitive tasks. Final score from **1 to 7**.

### 2.1 Body Segments and Angle Thresholds

RULA also uses two groups but organized differently:

- **Group A** (arm & wrist): Upper Arm, Lower Arm, Wrist, Wrist Twist
- **Group B** (neck/trunk/legs): Neck, Trunk, Legs

#### GROUP A -- Upper Arm, Lower Arm, Wrist, Wrist Twist

**Upper Arm Score (range 1-6 after adjustments):**

| Posture                                      | Score |
|----------------------------------------------|-------|
| 20 deg extension to 20 deg flexion           | 1     |
| >20 deg extension OR 20-45 deg flexion       | 2     |
| 45-90 deg flexion                            | 3     |
| >90 deg flexion                              | 4     |

Adjustments: +1 if shoulder is raised, +1 if upper arm is abducted,
-1 if arm is supported or person is leaning.

**Lower Arm Score (range 1-3 after adjustments):**

| Posture                            | Score |
|------------------------------------|-------|
| 60-100 deg flexion                 | 1     |
| <60 deg OR >100 deg flexion       | 2     |

Adjustments: +1 if arm is working across midline or out to side of body.

**Wrist Score (range 1-4 after adjustments):**

| Posture                            | Score |
|------------------------------------|-------|
| Neutral (0 deg)                    | 1     |
| 0-15 deg flexion or extension      | 2     |
| >15 deg flexion or extension       | 3     |

Adjustments: +1 if wrist is bent from midline (ulnar/radial deviation).

**Wrist Twist Score (range 1-2):**

| Posture                            | Score |
|------------------------------------|-------|
| Mainly mid-range twist             | 1     |
| At or near end of twisting range   | 2     |


#### GROUP B -- Neck, Trunk, Legs

**Neck Score (range 1-6 after adjustments):**

| Posture                            | Score |
|------------------------------------|-------|
| 0-10 deg flexion                   | 1     |
| 10-20 deg flexion                  | 2     |
| >20 deg flexion                    | 3     |
| In extension                       | 4     |

Adjustments: +1 if neck is twisted, +1 if neck is side bending.

**Trunk Score (range 1-6 after adjustments):**

| Posture                            | Score |
|------------------------------------|-------|
| Sitting, well-supported, upright   | 1     |
| 0-20 deg flexion                   | 2     |
| 20-60 deg flexion                  | 3     |
| >60 deg flexion                    | 4     |

Adjustments: +1 if trunk is twisted, +1 if trunk is side bending.

**Leg Score (range 1-2):**

| Posture                                       | Score |
|-----------------------------------------------|-------|
| Legs and feet well supported, balanced         | 1     |
| Legs and feet NOT properly supported           | 2     |


### 2.2 Muscle Use Score (applied to BOTH groups)

+1 if posture is mainly static (held >10 minutes) OR action repeated
4x per minute or more.


### 2.3 Force/Load Score (applied to BOTH groups)

| Condition                                        | Score |
|--------------------------------------------------|-------|
| Load < 4.4 lbs (2 kg), intermittent              | +0    |
| Load 4.4-22 lbs (2-10 kg), intermittent          | +1    |
| Load 4.4-22 lbs (2-10 kg), static or repeated    | +2    |
| Load > 22 lbs (10 kg), or repeated shocks        | +3    |


### 2.4 RULA Lookup Tables

**Table A** -- indexed by [Upper Arm (1-6)][Lower Arm (1-3)][Wrist (1-4)][Wrist Twist (1-2)]:

```
Upper  Lower  Wrist Score:   1        2        3        4
Arm    Arm    Wrist Twist: 1   2    1   2    1   2    1   2
------------------------------------------------------------
  1      1                 1   2    2   2    2   3    3   3
  1      2                 2   2    2   2    3   3    3   3
  1      3                 2   3    3   3    3   3    4   4

  2      1                 2   3    3   3    3   4    4   4
  2      2                 3   3    3   3    3   4    4   4
  2      3                 3   4    4   4    4   4    5   5

  3      1                 3   3    4   4    4   4    5   5
  3      2                 3   4    4   4    4   4    5   5
  3      3                 4   4    4   4    4   5    5   5

  4      1                 4   4    4   4    4   5    5   5
  4      2                 4   4    4   4    4   5    5   5
  4      3                 4   4    4   5    5   5    6   6

  5      1                 5   5    5   5    5   6    6   7
  5      2                 5   6    6   6    6   7    7   7
  5      3                 6   6    6   7    7   7    7   8

  6      1                 7   7    7   7    7   8    8   9
  6      2                 8   8    8   8    8   9    9   9
  6      3                 9   9    9   9    9   9    9   9
```

**Table B** -- indexed by [Neck (1-6)][Trunk (1-6)][Legs (1-2)]:

```
Neck  Trunk:  1       2       3       4       5       6
      Legs: 1   2   1   2   1   2   1   2   1   2   1   2
--------------------------------------------------------------
  1         1   3   2   3   3   4   5   5   6   6   7   7
  2         2   3   2   3   4   5   5   5   6   7   7   7
  3         3   3   3   4   4   5   5   6   6   7   7   7
  4         5   5   5   6   6   7   7   7   7   7   8   8
  5         7   7   7   7   7   8   8   8   8   8   8   8
  6         8   8   8   8   8   8   8   9   9   9   9   9
```

**Table C** -- indexed by [Wrist & Arm Score (1-8+)][Neck/Trunk/Leg Score (1-7+)]:

```
Wrist &     Neck, Trunk, Leg Score
Arm Score   1    2    3    4    5    6    7+
  1         1    2    3    3    4    5    5
  2         2    2    3    4    4    5    5
  3         3    3    3    4    4    5    6
  4         3    3    3    4    5    6    6
  5         4    4    4    5    6    7    7
  6         4    4    5    6    6    7    7
  7         5    5    6    6    7    7    7
  8+        5    5    6    7    7    7    7
```


### 2.5 Final RULA Score Interpretation

| Final Score | Action Level | Action Required                           |
|-------------|-------------|-------------------------------------------|
| 1-2         | Level 1     | Acceptable posture                        |
| 3-4         | Level 2     | Further investigation, change may be needed |
| 5-6         | Level 3     | Further investigation, change soon        |
| 7           | Level 4     | Investigate and implement change immediately |


### 2.6 RULA Computation Flow

```
Group A (Arm & Wrist):                Group B (Neck/Trunk/Legs):
  Upper arm score (1-6)                 Neck score (1-6)
  Lower arm score (1-3)                 Trunk score (1-6)
  Wrist score (1-4)                     Leg score (1-2)
  Wrist twist score (1-2)                   |
       |                                    v
       v                               Table B --> Posture Score B
  Table A --> Posture Score A                |
       |                                + Muscle Use Score (0-1)
  + Muscle Use Score (0-1)              + Force/Load Score (0-3)
  + Force/Load Score (0-3)                   |
       |                                    v
       v                               Neck/Trunk/Leg Score
  Wrist & Arm Score                          |
       |                                    |
       +---------> Table C <----------------+
                      |
                      v
                  RULA Score (1-7)
```

---

## 3. REBA vs. RULA -- Key Differences

| Aspect               | REBA                              | RULA                              |
|----------------------|-----------------------------------|-----------------------------------|
| Scope                | Whole body                        | Upper limbs primarily             |
| Score range          | 1-15                              | 1-7                               |
| Risk levels          | 5 (negligible to very high)       | 4 (action levels 1-4)             |
| Leg assessment       | Detailed (knee angle, support)    | Simple (supported vs not)         |
| Load handling        | Yes (load/force score)            | Yes (force/load score)            |
| Grip/coupling        | Yes (coupling score 0-3)          | No                                |
| Activity/dynamics    | Yes (activity score 0-3)          | No (only muscle use 0-1)          |
| Wrist twist          | Simplified (twist = +1 adjust)    | Explicit score (1-2)              |
| Static posture       | Covered via activity score        | Covered via muscle use score      |
| Best for             | Dynamic full-body tasks, manual   | Seated/workstation repetitive     |
|                      | handling, variable postures       | tasks, keyboard/assembly work     |
| Neck angle bins      | 2 bins (0-20, >20)                | 4 bins (0-10, 10-20, >20, ext)   |
| Original publication | 2000                              | 1993                              |

**Practical note:** Studies show RULA tends to rate the same posture as
higher-risk than REBA (30 of 36 comparative studies found this). REBA is
considered more comprehensive for tasks involving the whole body.

---

## 4. Mapping to MediaPipe Pose Landmarks

### 4.1 MediaPipe Pose Landmarker -- 33 Landmarks

```
INDEX  NAME                     INDEX  NAME
  0    Nose                      17    Left pinky
  1    Left eye (inner)          18    Right pinky
  2    Left eye                  19    Left index finger
  3    Left eye (outer)          20    Right index finger
  4    Right eye (inner)         21    Left thumb
  5    Right eye                 22    Right thumb
  6    Right eye (outer)         23    Left hip
  7    Left ear                  24    Right hip
  8    Right ear                 25    Left knee
  9    Mouth (left)              26    Right knee
 10    Mouth (right)             27    Left ankle
 11    Left shoulder             28    Right ankle
 12    Right shoulder            29    Left heel
 13    Left elbow                30    Right heel
 14    Right elbow               31    Left foot index
 15    Left wrist                32    Right foot index
 16    Right wrist
```

### 4.2 Landmark Mapping for REBA/RULA Angles

Each ergonomic angle can be computed from specific landmark triplets (the
angle is measured at the middle landmark):

```
BODY SEGMENT          ANGLE COMPUTED                    LANDMARKS (triplet)
---------------------------------------------------------------------------
TRUNK FLEXION         Hip-to-shoulder vs vertical       Shoulder(11/12), Hip(23/24), Knee(25/26)
                      Or: mid-hip to mid-shoulder
                      vs vertical reference

TRUNK SIDE BEND       Lateral tilt of shoulder          L.Shoulder(11), R.Shoulder(12),
                      line vs horizontal                L.Hip(23), R.Hip(24)

TRUNK TWIST           Shoulder rotation vs hip          Requires 3D: compare shoulder
                      rotation in transverse plane      plane to hip plane (z-coords)

NECK FLEXION          Ear/nose to shoulder vs           Ear(7/8) or Nose(0),
                      shoulder-to-hip line              Shoulder(11/12), Hip(23/24)

NECK SIDE BEND        Head tilt lateral                 L.Ear(7), R.Ear(8) vs
                                                        L.Shoulder(11), R.Shoulder(12)

NECK TWIST            Head rotation                     Nose(0) relative to shoulder
                                                        midpoint -- needs 3D z-depth

UPPER ARM FLEXION     Shoulder-elbow angle vs trunk     Elbow(13/14), Shoulder(11/12),
                                                        Hip(23/24)

UPPER ARM ABDUCTION   Elbow displacement lateral        Requires 3D or frontal view:
                      from body                         Elbow(13/14) z vs Shoulder(11/12) z

SHOULDER RAISED       Shoulder height relative to       L.Shoulder(11) y vs R.Shoulder(12) y
                      neutral                           compared to ear/neck baseline

LOWER ARM (ELBOW)     Elbow flexion angle               Shoulder(11/12), Elbow(13/14),
                                                        Wrist(15/16)

WRIST FLEXION/EXT     Wrist angle vs forearm            Elbow(13/14), Wrist(15/16),
                                                        Index(19/20) or Pinky(17/18)

WRIST DEVIATION       Ulnar/radial deviation            Requires frontal/top view:
                                                        Wrist(15/16), Index(19/20),
                                                        Pinky(17/18) relative to forearm

WRIST TWIST           Pronation/supination              Thumb(21/22), Wrist(15/16),
(pronation/supination)                                  Pinky(17/18) -- needs 3D

KNEE FLEXION          Leg bend angle                    Hip(23/24), Knee(25/26),
                                                        Ankle(27/28)

LEG SUPPORT           Bilateral vs unilateral           Compare L vs R hip/ankle
                      weight bearing                    vertical alignment -- heuristic
```

### 4.3 What We CAN Compute from 2D Pose (Sagittal/Side View)

These are reliably computable from a single side-view camera:

| Criterion              | Method                                   | Reliability |
|------------------------|------------------------------------------|-------------|
| Trunk flexion/ext      | Shoulder-hip vs vertical                 | HIGH        |
| Neck flexion/ext       | Ear-shoulder vs shoulder-hip             | HIGH        |
| Upper arm flexion/ext  | Elbow-shoulder vs vertical trunk line    | HIGH        |
| Lower arm (elbow)      | Shoulder-elbow-wrist angle               | HIGH        |
| Knee flexion           | Hip-knee-ankle angle                     | HIGH        |
| Wrist flexion/ext      | Elbow-wrist-finger angle                 | MODERATE    |
| Leg support (walking)  | Step size between ankles                 | MODERATE    |

### 4.4 What We CANNOT Reliably Compute from 2D Pose

These require 3D depth, additional sensors, or manual input:

| Criterion              | Why It Fails in 2D                       | Workaround          |
|------------------------|------------------------------------------|---------------------|
| Trunk twist            | Rotation in transverse plane invisible   | Use MediaPipe 3D z  |
| Trunk side bend        | Only visible from front view             | Use MediaPipe 3D z  |
| Neck twist             | Head rotation invisible in profile       | Use MediaPipe 3D z  |
| Neck side bend         | Only visible from front view             | Use MediaPipe 3D z  |
| Upper arm abduction    | Invisible in pure side view              | Use MediaPipe 3D z  |
| Shoulder raised        | Subtle vertical shift, noisy             | Heuristic threshold |
| Wrist deviation        | Ulnar/radial invisible in side view      | Cannot compute      |
| Wrist twist (pro/sup)  | Rotation along forearm axis              | Cannot compute      |
| Load/force             | Cannot detect from video                 | Manual input        |
| Coupling/grip quality  | Cannot detect from video                 | Manual input        |
| Weight distribution    | Cannot detect from single view           | Heuristic guess     |

**Key insight:** MediaPipe provides pseudo-3D coordinates (x, y, z) where z
represents depth relative to the hip midpoint. The z values are less accurate
than x/y but can help estimate twist and side-bend if the subject is facing
roughly toward/away from the camera. For our gym use case (side-view phone
video of lifts), trunk twist/side-bend and neck twist are the main gaps.

### 4.5 Practical Scoring Strategy for FormCheck

For the FormCheck pipeline, we can compute a **partial REBA/RULA score** with
the following approach:

**Directly computable (from side-view video):**
- Trunk flexion -> trunk score (minus twist/side-bend adjustments)
- Neck flexion -> neck score (minus twist/side-bend adjustments)
- Upper arm flexion -> upper arm score (minus abduction adjustment)
- Lower arm flexion -> lower arm score (fully computable)
- Knee flexion -> leg score adjustment (fully computable)
- Wrist flexion -> wrist score (minus deviation adjustment)

**Require user input (config/metadata):**
- Load weight (barbell/dumbbell weight) -> load/force score
- Grip type -> coupling score
- Rep cadence -> static/repetition modifiers

**Defaults/assumptions for gym context:**
- Bilateral weight bearing during most lifts (leg score base = 1)
- Coupling = "Good" for barbell (+0), "Fair" for dumbbell (+1)
- Activity score: repetitive small-range if accessory work (+1)
- Twist/side-bend adjustments default to 0 unless 3D data says otherwise

---

## 5. Other Ergonomic Assessment Methods

### 5.1 OWAS (Ovako Working posture Analysis System)

**Origin:** Developed 1974-1978 by Ovako Oy (Finland) with the Finnish
Institute of Occupational Health, originally for the steel industry.

**What it measures:** Classifies postures of back, arms, and legs plus load
handled. Unlike REBA/RULA which score individual postures, OWAS evaluates
all postures adopted during a task collectively through time-sampling.

**Scoring:** Each observation is coded as a 4-digit number:
- Digit 1: Back position (1-4: straight, bent, twisted, bent+twisted)
- Digit 2: Arms position (1-3: both below shoulder, one above, both above)
- Digit 3: Legs position (1-7: sitting, standing on two legs, one leg, etc.)
- Digit 4: Load (1-3: <10 kg, 10-20 kg, >20 kg)

Each combination maps to one of 4 action categories:
1. Normal, no corrective action needed
2. Corrective action in near future
3. Corrective action as soon as possible
4. Corrective action immediately

**Relevance to FormCheck:** Less granular than REBA/RULA. The time-sampling
approach is interesting -- could sample every N frames rather than every
frame. But the coarse 4-category output provides less useful feedback.


### 5.2 NIOSH Lifting Equation (Revised, 1991)

**What it measures:** Calculates a Recommended Weight Limit (RWL) for
two-handed lifting/lowering tasks.

**Formula:**
```
RWL = LC x HM x VM x DM x AM x FM x CM

LC = Load Constant = 51 lbs (23 kg)
HM = Horizontal Multiplier = 10/H (H = horizontal distance in inches)
VM = Vertical Multiplier = 1 - 0.0075 |V - 30| (V = vertical height)
DM = Distance Multiplier = 0.82 + 1.8/D (D = vertical travel distance)
AM = Asymmetric Multiplier = 1 - 0.0032A (A = angle of asymmetry, degrees)
FM = Frequency Multiplier (lookup table based on lifts/min, duration, V)
CM = Coupling Multiplier (lookup table based on grip quality and V)
```

**Lifting Index:** LI = Actual Load Weight / RWL
- LI <= 1.0: Nominal risk for healthy workers
- LI > 1.0: Increased risk; fraction of population at risk grows with LI
- LI > 3.0: Substantially increased risk

**Relevance to FormCheck:** Directly applicable to deadlifts, barbell rows,
and any lift involving picking weight up from the floor. We could compute
H, V, D, and A from pose data, with the user providing the actual load
weight. The asymmetry angle A is particularly interesting -- it maps to
trunk twist which we can estimate from MediaPipe 3D coordinates.


### 5.3 Strain Index (Job Strain Index / JSI)

**What it measures:** Risk of developing distal upper extremity (hand/wrist)
disorders from repetitive tasks.

**6 risk factors scored:**
1. Intensity of exertion (1-5 scale, mapped to multiplier 1.0-13.0)
2. Duration of exertion per cycle (% of cycle: <10% to >80%)
3. Efforts per minute (frequency: <4 to >20)
4. Hand/wrist posture (neutral to near-extreme, multiplier 1.0-3.0)
5. Speed of work (very slow to very fast, multiplier 1.0-2.0)
6. Duration per day (hours: <1 to >8)

**Calculation:** SI = product of all 6 multiplied factors

**Interpretation:** SI < 3: safe; SI 3-7: borderline; SI > 7: hazardous

**Relevance to FormCheck:** Less directly applicable since it focuses on
hand/wrist repetitive tasks (typing, assembly). Could theoretically apply
to high-rep accessory movements (bicep curls, etc.) but the factors
(intensity of exertion, speed of work) are hard to derive from video.


### 5.4 OCRA (Occupational Repetitive Actions)

**What it measures:** Risk of upper limb musculoskeletal disorders from
repetitive work, with emphasis on temporal factors.

**Components scored:**
- Recovery time factor
- Frequency factor (actions/minute)
- Force factor
- Posture factor (shoulder, elbow, wrist, hand/finger positions)
- Additional factors (vibration, compression, temperature, etc.)

**Risk levels:** Green (<7.5 acceptable), Yellow (7.6-11 borderline),
Light Red (11.1-14 slight risk), Medium Red (14.1-22.5 present risk),
Purple (>22.5 high risk)

**Relevance to FormCheck:** The temporal/recovery concepts are interesting
for workout programming (rest between sets), but the method is designed for
occupational task analysis, not exercise.


### 5.5 HAL/TLV (Hand Activity Level / Threshold Limit Value)

**What it measures:** Hand activity risk based on frequency and force.

**Two inputs:**
- HAL (0-10): Based on exertion frequency and duty cycle
- Peak force (0-10): Normalized peak hand force

**Assessment:** Plot HAL vs force on a graph. Below the TLV line = acceptable;
above the Action Limit = hazardous.

**Relevance to FormCheck:** Very specialized for hand-intensive repetitive
work. Not directly applicable to weight training.


### 5.6 QEC (Quick Exposure Check)

**What it measures:** Combined practitioner + worker assessment of
exposure to MSD risk factors for back, shoulder/arm, wrist/hand, and neck.

**Relevance to FormCheck:** Requires subjective worker input, so not
automatable from video alone.


### 5.7 Summary Table

| Method    | Body Region       | Output Type       | Automatable from Video? |
|-----------|-------------------|-------------------|-------------------------|
| REBA      | Whole body        | Score 1-15        | Mostly (minus load/grip)|
| RULA      | Upper limb focus  | Score 1-7         | Mostly (minus load)     |
| OWAS      | Back, arms, legs  | Action cat 1-4    | Mostly                  |
| NIOSH LE  | Lifting task      | Lifting Index     | Partially (need weight) |
| Strain Idx| Hand/wrist        | SI value          | Poorly                  |
| OCRA      | Upper limb        | OCRA index        | Partially               |
| HAL/TLV   | Hand              | HAL vs force      | Poorly                  |
| QEC       | Whole body        | Exposure scores   | No (needs worker input) |

---

## 6. Task Cycles and Rep Detection

### 6.1 Ergonomic Definition of a Task Cycle

In ergonomic assessment, a **task cycle** (or **work cycle**) is defined as:

> The time interval from the moment the operator starts a work cycle until
> the same work cycle begins again.

Key characteristics:
- A task is considered **repetitive** when cycle time is **2 minutes or less**
  and is repeated throughout a shift
- **Highly repetitive** work has cycles of **30 seconds or less**
- For assessment, practitioners typically observe **10-20 complete cycles**
  or **30 minutes** of continuous operation (whichever gives enough data)
- The "worst posture" within each cycle is typically the one scored

### 6.2 How This Maps to Rep Detection

Our FormCheck rep detection concept maps directly to the ergonomic task
cycle concept:

| Ergonomic Concept        | FormCheck Equivalent                        |
|--------------------------|---------------------------------------------|
| Task cycle               | One rep (e.g., one squat descent + ascent)  |
| Cycle time               | Rep duration (typically 2-6 seconds)        |
| Repetitive task          | A set of reps (always repetitive by defn)   |
| Observation period       | One set or one full video                   |
| Worst posture in cycle   | "Bottom" of rep (max trunk flexion, etc.)   |
| Recovery period          | Rest between sets                           |
| Shift duration           | Total workout session                       |

### 6.3 Scoring Strategy Per Rep

For each detected rep, we can compute REBA/RULA scores at key moments:

1. **Peak flexion point** (e.g., bottom of squat) -- typically highest risk
2. **Start/end position** (standing) -- should be low risk
3. **Transition points** (e.g., lockout in OHP) -- may catch arm angle issues
4. **Continuous scoring** -- compute REBA at every frame, report max and
   time-weighted average per rep

### 6.4 Recommended Approach

For FormCheck, the most useful approach is:

1. **Per-frame REBA scoring** using the computable subset of body segments
2. **Per-rep aggregation**: report max REBA score, mean REBA score, and the
   frame/timestamp where max occurred
3. **Cross-rep comparison**: flag if REBA score increases across reps (fatigue
   indicator -- form degradation under fatigue)
4. **Partial scores**: report individual body segment scores separately so the
   user knows which body part has the worst posture (e.g., "trunk flexion
   score peaked at 4 on rep 8" is more useful than "REBA score was 9")

This aligns with how ergonomists use the tool -- they observe the worst
posture in a cycle and score that, rather than averaging. For exercise,
the worst posture typically corresponds to the most mechanically
challenging point in the rep (bottom of squat, bottom of bench press,
start of deadlift, overhead lockout in OHP).

---

## Sources

- Hignett & McAtamney, "Rapid Entire Body Assessment (REBA)", Applied Ergonomics 31 (2000) 201-205
- McAtamney & Corlett, "RULA: a survey method for the investigation of work-related upper limb disorders", Applied Ergonomics 1993, 24(2), 91-99
- Waters et al., "Revised NIOSH equation for the design and evaluation of manual lifting tasks", Ergonomics 1993
- Karhu et al., "Correcting working postures in industry: A practical method for analysis", Applied Ergonomics 1977
- Moore & Garg, "The Strain Index: a proposed method to analyze jobs for risk of distal upper extremity disorders", AIHAJ 1995
- Occhipinti, "OCRA: a concise index for the assessment of exposure to repetitive movements of the upper limbs", Ergonomics 1998
- MediaPipe Pose Landmarker documentation: https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker
