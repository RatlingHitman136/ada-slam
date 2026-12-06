# "Ours": three-phase online adaptation of the VGGT depth prior

## Where it sits in the SLAM loop

- **Tracker.** HI-SLAM2 (DROID-style frontend and backend plus 3DGS mapping).
- **How the prior is used.** VGGT predicts **single-frame depth** (monocular, no context frames) for each new keyframe. The tracker uses it in JDSA (joint depth and scale alignment):
  - The prior is aligned to the map by a per-frame 2×2 scale grid, so only its *shape* is used, not its absolute scale.
  - Its weight is `mono_depth_alpha` 0.01. KITTI uses 0.05 with far-field gain 2.
- **Adaptation runs inline in the prior call.** When the tracker asks for a new frame's depth and a unit is due, the unit trains first (the tracker waits), then VGGT predicts with the updated weights. All later frames are served by the updated adapter.
- **Start state.** LoRA B is zero-initialised, so the run starts as stock VGGT-1B. Learning is allowed from keyframe 13 (`warmup_kf = handover_kf = 12`, `warmup_prior: self`). But the first unit can only train once its keyframes are 45 keyframes old, so the first optimiser step lands at keyframe 55. Until then, stock VGGT serves every frame.

## What is trained

| Item | Setting |
|---|---|
| Adapter | LoRA rank 8, alpha 16, on `attn.qkv`, `attn.proj`, `mlp.fc1`, `mlp.fc2` of VGGT's alternating-attention stack |
| Frozen | Patch embedding and heads |
| Optimiser | One AdamW for the whole run (continual, not reset per unit), lr 1e-4, no weight decay, gradient clip 1.0 |
| Loss | Depth only, no pose loss |

## Pseudo ground truth and loss

- **Target keyframe.** Taken `lag = 45` keyframes behind the newest one, so bundle adjustment has already settled its pose and depth. Its target is the tracker's dense depth (inverse of its upsampled disparity).
- **Supervision mask.** A pixel is kept if both hold:
  - its projected depth agrees to within 0.005 map units with at least 2 of its 6 neighbouring keyframes (the 3 before and the 3 after), checked at 1/8 resolution (DROID's `depth_filter`);
  - its disparity is at least 0.5× the frame's mean disparity (very far pixels are dropped).
- **Gauge normalisation** (`normalize_target`):
  - The target is divided by its own gauge: the mean distance of the keyframe's back-projected points over every valid-depth pixel (not only the mask), with distances clamped at 2× their median.
  - The SLAM map's arbitrary, drifting global scale therefore cancels out of the target exactly.
- **Loss.** Masked L1 in depth space against the normalised target, with the scale fixed to 1, not re-fitted per sample. The loss therefore carries gradient about scale relative to the gauge, unlike a scale-invariant loss.

## The three phases

A **unit** is one short training session. It makes 5 shuffled passes over its window in batches of 2.

**1. Domain unit (once).**
- Trains on the first 10 keyframes (`domain_kf: 10`) as soon as they are settled, at keyframe 55. Five passes at window 10 give 25 optimiser steps.
- These frames are never replayed later.
- No gates apply.

**2. Anchor units (7 of them).**
- After the domain unit, one unit every `select_k` keyframes, seven in total (`select_n: 7`). Their targets are keyframes 10, 10 + k, …, 10 + 6k.
- Together they cover the first stretch of the route.
- `select_k` per sequence:

| Sequences | `select_k` |
|---|---|
| RELLIS-3D 00000/00001/00004 | 4 |
| KITTI 00, M2DGR street_01 | 5 |
| M2DGR street_02, BotanicGarden 1005-01 | 10 |

**3. Turn-onset units (one per detected turn).**
- **The signal** is the camera yaw from the tracker's own estimated poses: the optical axis projected onto the plane normal to the mean camera "up", smoothed over 5 keyframes.
- **When a turn counts:**
  - A coarse score, yaw(t+12) − yaw(t−12), opens a turn above 25°.
  - It is accepted if the heading after the turn differs from the heading before it by at least 45°.
  - A fine score, yaw(t+5) − yaw(t−5), splits a turn into sub-turns of at least 30°.
- **Which keyframe trains.** The target trains when the slot 5 keyframes after it is an accepted turn onset. So the unit lands just before the turn, using 40 keyframes of look-ahead (lag 45 minus shift 5).

**Window of anchor and turn units** (`window_source: all_units`).
- The window is every keyframe that any earlier anchor or turn unit trained on, plus the new target.
- It grows by one keyframe per unit.
- The early anchors therefore stay in every later update.

## Gates

| Gate | Rule |
|---|---|
| Loss gate | Skip a target whose current loss exceeds 0.1 (raw); treated as a broken target |
| Reprojection gate | Reproject the target depth into the 2 previous keyframes. Skip only if both have enough overlap and both disagree, meaning more than 10% of mask pixels are off by more than 20% relative disparity |
| Retry | A refused anchor or turn selection moves to the next arrival, so the unit lands on the first clean keyframe |
| Rotation gate | Observe only: logged, never blocks |

## What stays fixed

- **The recipe is shared within a dataset.**
  - RELLIS 00001/00004 reuse the 00000 recipe, and KITTI 03/04 reuse the KITTI 00 recipe. Only the data paths and the keyframe buffer size differ.
  - The exception is M2DGR: street_01 and street_02 each use their own validated anchor spacing (5 and 10). Everything else in their recipe is identical.
- **Tracking configuration per dataset:**

| Dataset | Tracking config | Loop closure |
|---|---|---|
| RELLIS-3D | `config/rellis_config.yaml` | off |
| BotanicGarden | `config/rellis_config.yaml` | off |
| M2DGR | `config/m2dgr_config.yaml` | off |
| KITTI | `config/kitti_fg2_a05_config.yaml` | on |

- **No ground truth is used for adaptation.** Ground truth is only read by `evo_ape` for scoring (Sim(3)-aligned ATE).
- **One deviation from the dataset recipe.** BotanicGarden's "Ours" in the final table uses anchor spacing 10 (`select_k: 10`), chosen in the BotanicGarden sweep (`run_configs/botanic_sweep/anchors10`). The RELLIS recipe's spacing of 4 gives 16.23 m instead of 15.25 m there.
