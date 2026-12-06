# Test ada-slam against AdaVGGT and metric priors

ada-slam needs three kinds of comparison, and only one existing method is a true head-to-head rival. **AdaVGGT** (arXiv, 2 Dec 2026) adapts the same VGGT-1B with the same rank-8 LoRA, online and without ground truth. It reports a KITTI mean ATE drop from **18.09 m to 6.15 m** ([AdaVGGT](https://arxiv.org/html/2612.03732v1)). It differs from ada-slam in exactly the two choices ada-slam claims as its own: it is supervised photometrically rather than by SLAM depth, and its LoRA sits in the heads rather than the aggregator. So it must be both run, on a 48 GB node, and re-implemented inside HI-SLAM2 as a loss-and-placement ablation. The strongest non-adaptive alternative is a **frozen metric depth prior inside the DROID-style bundle adjustment**. DROID-SLAM + Metric3D cuts KITTI ATE from **100.28 m to 21.26 m** ([Scalix](https://arxiv.org/html/2608.17553)). ada-slam has to build that arm in its own tracker and show that adaptation beats it off-domain, where published evidence already shows frozen metric priors failing. The third class is schedule controls. CL-SLAM, CoVIO, CoMoDA, Loo et al., GeoRefine and SOL-SLAM are the canonical online-adaptation papers. But they run on weak Monodepth2-class trackers, need speed sensors, or have no code, so their *strategies* belong as in-pipeline arms at matched gradient budget, next to controls from the TTA literature (random-rate updates, EMA-teacher serving, resets). VGGT-Long and VGGT-Long++ are worth running as system-level rows. Online3R, LoRA3D, Scalix and most of the rest are cite-only. **No published method reports ATE on RELLIS-3D, M2DGR or BotanicGarden**, so every off-road number must come from your own runs, and KITTI is the only place where published numbers can be quoted.

## Each baseline must answer one of four reviewer questions

ada-slam combines four design choices:
1. It regresses on HI-SLAM2's *dense, BA-refined* depth.
2. It normalises that target to the map's drifting gauge.
3. The adapted prior feeds the tracker's scale alignment (JDSA), not the poses directly.
4. It trains *sparsely*, in event-triggered units (domain, anchors, turn onsets), with replay and quality gates.

The adapter is a rank-8, alpha-16 LoRA on the `qkv`, `proj`, `fc1` and `fc2` layers of the aggregator's frame and global attention blocks. The DPT and camera heads stay frozen (`adaslam/adapt/lora.py`, `run_configs/live_default.yaml`).

Across all four research notes, no published method shares more than two of these choices:
- **AdaVGGT** shares the model, rank and online setting ([AdaVGGT](https://arxiv.org/html/2612.03732v1)).
- **Online3R** shares the idea of using the SLAM system's own fused geometry as pseudo-ground truth, with one update per keyframe inside a running SLAM ([Online3R](https://arxiv.org/html/2604.09480)).
- **SOL-SLAM** shares the SLAM-derived depth target, rank-8 low-rank refiners on a frozen network, and adapt-early-then-stop ([SOL-SLAM](https://arxiv.org/pdf/2504.11698)).

Every prior VO/SLAM adaptation method trains on every frame (CL-SLAM, CoVIO, CoMoDA), every keyframe (Loo et al., GeoRefine) or every chunk (AdaVGGT). None uses geometric event triggers or target-quality gates ([CL-SLAM](https://arxiv.org/pdf/2203.01578), [CoVIO](https://arxiv.org/pdf/2303.10149), [Loo et al.](https://ar5iv.labs.arxiv.org/html/2111.04096), [GeoRefine](https://ar5iv.labs.arxiv.org/html/2205.01656)).

That shapes the baseline set. Each arm should answer one question a reviewer will ask:
1. **"Why supervise with SLAM depth rather than photometric self-supervision?"** AdaVGGT answers this, as a run and as an in-pipeline loss swap.
2. **"Why adapt at all, rather than use a better frozen prior?"** A frozen metric prior in BA answers this.
3. **"Why sparse units rather than updating continually?"** Schedule controls drawn from CL-SLAM/CoVIO and TTA answer this.
4. **"Where does the whole system stand?"** External system rows answer this: VGGT-Long, VGGT-Long++ and ViPE.

A baseline that answers none of these, such as a classic Monodepth2 continual-SLAM system, only measures the tracker gap.

The dataset situation sets a hard constraint. None of the systems surveyed reports trajectories on RELLIS-3D, M2DGR or BotanicGarden. VSLAM-LAB, the broadest recent benchmark of DROID-SLAM, DPVO and MASt3R-SLAM, includes only one outdoor sequence, KITTI 04 ([VSLAM-LAB](https://arxiv.org/html/2504.04457v1)). Every off-road baseline number must therefore be produced in-house, with stride, intrinsics and prior model reported. Even on KITTI, published numbers are fragile. VGGT-Long's KITTI mean is 22.72-26.36 m in its own paper and 25.94-29.41 m when re-run by others ([VGGT-Long](https://arxiv.org/html/2507.16443v2), [AMB3R-SLAM](https://arxiv.org/html/2609.19518), [VGGT-Align](https://arxiv.org/html/2608.15260)). Quote external KITTI numbers with their protocol, and treat them as context, not as a head-to-head.

## AdaVGGT is the must-run rival, and it differs on both claimed choices

**AdaVGGT** freezes the VGGT backbone and caches its features. It trains rank-8 LoRA in every Linear/Conv layer of the **depth and camera heads**, with B zero-initialised. The losses are:
- photometric reprojection (SSIM + L1, α = 0.85) at frame offsets {1, 3, 5};
- cross-frame depth consistency (λ = 0.5);
- sky (SAM3), auto- and scale-consistency masks.

It streams over overlapping chunks (KITTI: window 60, overlap 30) with **70 Adam updates per chunk** at LR 3e-4. LoRA weights and Adam state carry over from chunk to chunk, and there is no replay ([AdaVGGT](https://arxiv.org/html/2612.03732v1)). On KITTI 00-10 it improves every sequence. The mean goes from 18.09 m to 6.15 m after loop closure and from **31.78 m to 8.87 m before it**, so the gain is not a loop-closure artefact. It also lowers depth AbsRel (KITTI 0.064 → 0.060, VKITTI2 0.065 → 0.055) ([AdaVGGT](https://arxiv.org/html/2612.03732v1)). The authors list three limitations. Gains largely disappear when VGGT predicts the intrinsics instead of being given them. Outdoor sky masking depends on SAM3. Sliding-window processing is expensive ([AdaVGGT](https://arxiv.org/html/2612.03732v1)).

AdaVGGT differs from ada-slam on both central claims.
- **Supervision.** It is photometric plus consistency, not L1 to gauge-normalised SLAM depth.
- **Placement.** It is the mirror image of ada-slam's. AdaVGGT adapts the heads and freezes the aggregator; ada-slam adapts the aggregator and freezes the heads.
- **Pose source.** AdaVGGT also adapts the camera head, and VGGT's own chunk poses form the trajectory. In ada-slam, poses come from the DROID tracker, and the prior only affects scale alignment.

The pose-source difference is the likeliest explanation for the discrepancy reviewers will raise: AdaVGGT gains on all 11 KITTI sequences, while ada-slam gains little on KITTI. Two facts support this. AdaVGGT's own table puts DROID-SLAM at 100.28 m against raw chunked VGGT at 18.09 m, so the host system dominates on KITTI. And AdaVGGT's largest gains are on 02, 08 and 09, where chunk stitching drifts (41.72 → 6.32, 32.86 → 6.09, 17.92 → 6.50 m) ([AdaVGGT](https://arxiv.org/html/2612.03732v1)). This explanation is an inference, not a tested fact. The in-pipeline arm below is what tests it.

**Feasibility is medium.** The code is public. It is seven days old, with 7 stars and **no licence file**. It ships a *modified* VGGT camera head that must not be swapped for stock VGGT, and its KITTI launcher is written for 8 GPUs ([AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT), [GitHub API](https://api.github.com/repos/shaoyaoqw/AdaVGGT)). It pins PyTorch 2.8 / CUDA 12.8, so it needs its own venv. It peaks at **26.42 GiB allocated and about 40 GiB reserved** ([AdaVGGT](https://arxiv.org/html/2612.03732v1)). That rules out the shared 24 GB RTX 4090 unless the window is shrunk, and shrinking it changes the method. On a 48 GB SLURM node it should fit as published. KITTI took 22,206 s for 769 chunks, about 29 s per chunk. By extrapolation, an 18k-frame route at stride 30 is about 600 chunks, or **roughly 5 GPU-hours per run**. Input is an ordered frame list plus intrinsics K, and sky masks are optional for custom data ([AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT)). ada-slam's sequences already come with released calibration, which avoids AdaVGGT's predicted-intrinsics failure mode.

**Role: both run baseline and in-pipeline ablation.** Run it externally on two or three KITTI sequences first, to check that the install reproduces the published per-sequence numbers. Then run it on the off-road routes. That gives the system-level row reviewers will ask for by name. The more informative experiment is a 2x2 inside ada-slam's own loop:

| | SLAM-depth L1 (ours) | Photometric + consistency (AdaVGGT) |
|---|---|---|
| **Aggregator LoRA (ours)** | ada-slam | supervision swap |
| **Head LoRA (AdaVGGT)** | placement swap | AdaVGGT recipe, ada-slam schedule and tracker |

Keep the schedule, gates, routes and step budget fixed. Two implementation points matter:
- With HI-SLAM2 poses supplying the warp, the photometric loss needs the predicted depth expressed in the SLAM gauge. The per-sample gauge scale ada-slam already computes can supply this. That makes the loss arm a GeoRefine-style "photometric with SLAM poses" loss.
- Head-only LoRA lets the frozen aggregator features be cached, as AdaVGGT does, so that cell is cheaper per step. If it matches ada-slam's accuracy, that is a finding in its own right.

The survey behind this report found no published work that compares SLAM pseudo-depth and photometric supervision for the *same* foundation model, so the 2x2's outcome is unpredicted either way.

### One more system row, one rule to borrow, the rest cited

**VGGT-Long++** (arXiv 2611.41137, 30 Nov 2026) is real, despite one survey note failing to find it. The arXiv page and a public repository confirm it ([arXiv](https://arxiv.org/abs/2611.41137), [GitHub](https://github.com/ruixu15/vggt-long-plus-plus)). Its experiments adapt **π³, not VGGT**. The README has users download π³ weights, and the paper sets the foundation model to pretrained π³. It trains a **rank-64 LoRA** in the QKV projections of global-attention blocks 10-15, with a cross-chunk consistency loss (rotation, translation direction, intrinsics) plus a Sampson epipolar loss on SIFT matches, using AdamW at 5e-4. Online adaptation is the largest single gain in its KITTI ablation: mean ATE goes from 15.40 m without the adaptation losses to 10.55 m with both. It also reports 1.41 m on Oxford Spires and 3.59 m on VBR. It runs at **28.86 FPS with a 13.85 GiB peak on one RTX 4090** ([VGGT-Long++ HTML](https://arxiv.org/html/2611.41137v1)).

The environment is torch 2.5.1 / cu118, so it needs a separate venv. The README's "RTX 4090 (48 GB VRAM)" is almost certainly a typo, given the paper's 14 GiB peak. The README documents **no flag to switch adaptation off**, so the on/off ablation needs its `base.yaml` config to be inspected ([GitHub README](https://github.com/ruixu15/vggt-long-plus-plus)). **Role: run baseline (system-level)**, on all routes, with adaptation on, and off if the config allows. It answers whether a feed-forward pipeline with its own online adaptation beats a DROID tracker with an adapted prior off-road. It is not a same-prior comparison.

**VGGT-Align** (ACM MM 2026) adapts only LayerNorm parameters, with 3 Adam steps per chunk on photometric, geometric and temporal losses. It sets chunk scale from camera height above a fitted ground plane and from road width. It improves KITTI from 29.41 m (its own VGGT-Long re-run) to 19.99 m, but gets worse on KITTI 02 (47.04 vs 37.56 m, from a search snippet) ([VGGT-Align](https://arxiv.org/html/2608.15260)). The code is public under the VGGT licence and peaks around 12.36 GiB ([AdaVGGT's measurement](https://arxiv.org/html/2612.03732v1), [repo](https://github.com/WZ-CS/VGGT-Align)). Its road-geometry scale cue assumes a flat ground plane and lane-width regularity. RELLIS trails and BotanicGarden paths break both assumptions, so as an inference it is a **KITTI-only optional run**. Its LayerNorm-only update is worth borrowing as a cheap in-pipeline *capacity* ablation (LayerNorm vs LoRA).

**Online3R** (CVPR 2026) is the closest mechanism in the literature. It inserts learnable prompts into MASt3R inside MASt3R-SLAM. One loss is L1 to a keyframe's confidence-fused pointmap, used as pseudo-ground truth. A second, global loss compares two predictions of the current keyframe, each paired with a random historical keyframe. It takes one AdamW step per keyframe. It is indoor-only, with TUM ATE 0.030 → 0.027 m, and its code is still "Coming Soon" ([Online3R](https://arxiv.org/html/2604.09480), [project page](https://shunkaizhou.github.io/online3r-1.0/)). **Role: cite**, and optionally borrow its global cross-keyframe consistency term as a regulariser on ada-slam's depth-only L1.

The per-scene and streaming-state methods are **cite-only**:
- **Free Geometry** updates normalisation layers by self-distillation from a full-scene consensus, in about 2 minutes per scene, with CC BY 4.0 code. Its README targets benchmark datasets rather than arbitrary image folders ([arXiv](https://arxiv.org/abs/2604.14048), [repo](https://github.com/yuhangdai427/Free-Geometry)). It could serve as an optional external "adapt on a prefix, then freeze" competitor.
- **LoRA3D** trains a rank-16 LoRA on robust-alignment pseudo-labels, with Geman-McClure confidence re-weighting. It cuts Waymo ATE by up to 88 %, but no code was found ([LoRA3D](https://arxiv.org/html/2412.07746v1)).
- **Self-Geometry** has no trajectory metrics, and its repo is a project page ([arXiv](https://arxiv.org/html/2608.10708v1)).
- **IntriAdapt** adapts on a short sequence and reuses the adapter, which is structurally ada-slam's prefix design. It has no code ([arXiv](https://arxiv.org/abs/2610.24607)).
- **Test3R** works on DUSt3R pairs and reports no pose metric ([arXiv](https://arxiv.org/html/2506.13750v1)).
- **TTT3R, Info3R and Scal3R** update recurrent state or fast-weight memory, not a depth prior. Scal3R also needs 32×A800 end-to-end pretraining ([TTT3R](https://arxiv.org/html/2509.26645v2), [Scal3R](https://arxiv.org/html/2604.08542)).

One cautionary result belongs in the related-work discussion. Dark3R adapters inside MASt3R-SLAM made usable trajectories more common in the dark (1/6 → 5/6). But on a bright scene, ATE got worse (0.178 → 0.421 m) ([Dark3R study](https://arxiv.org/html/2611.30173)). Adapting to a hard domain can cost accuracy on easy ones, which mirrors ada-slam's KITTI result.

| Candidate | Mechanism | Key difference from ada-slam | Code | Feasibility here | Role |
|---|---|---|---|---|---|
| AdaVGGT | VGGT head LoRA r8, photometric + consistency, every chunk | Supervision, placement, pose source, dense schedule | Yes, no licence, PT 2.8 | 48 GB node, ~5 h per 18k frames | **Run + in-pipeline 2x2** |
| VGGT-Long++ | π³ QKV LoRA r64, consistency + epipolar | Different model and pipeline | Yes, cu118 | 4090 fits (14 GiB) | **Run (system row)** |
| VGGT-Align | LayerNorm TTA per chunk, road-geometry scale | Road priors, LN only | Yes, VGGT licence | 4090 fits (12 GiB) | Optional KITTI run; LN ablation |
| Online3R | MASt3R prompts, SLAM-fused pseudo-GT per keyframe | MASt3R, indoor | No | n/a | Cite; borrow global loss |
| Free Geometry | Per-scene norm-layer self-distillation | Offline per scene | Yes, CC BY 4.0 | Needs loader | Optional prefix competitor |
| LoRA3D, Self-Geometry, IntriAdapt, Test3R | Per-scene LoRA/prompts | Offline per scene | Mostly no | n/a | Cite |
| TTT3R, Scal3R, Info3R | State or fast-weight updates | Not prior adaptation | Partly | n/a | Cite |

## Classic continual-SLAM methods contribute strategies, not runnable rivals

**CL-SLAM** (ISRR 2022) and **CoVIO** (CVPRW 2023) are the methods reviewers in this line expect to see. Both adapt Monodepth2-style DepthNet and PoseNet decoders with frozen encoders. The loss is photometric plus **velocity supervision from a speed sensor**, with 5 update cycles per frame, and frames with less than 0.2 m of travel are skipped.
- **CL-SLAM** keeps an "expert" and a "generalizer" copy. The generalizer replays one random triplet per previously seen environment.
- **CoVIO** keeps a fixed 100-sample diversity buffer, admitting a frame if its maximum cosine similarity to the buffer is below 0.95 ([CL-SLAM](https://arxiv.org/pdf/2203.01578), [CoVIO](https://arxiv.org/pdf/2303.10149)).

Their results are in KITTI t_err, not ATE. CoVIO reaches **2.11-3.71 %** on KITTI 04/05/06/07/10, against **28.9-49.6 %** for the Cityscapes-only source model ([CoVIO](https://arxiv.org/pdf/2303.10149)). The two papers disagree on CL-SLAM's KITTI 10: CL-SLAM reports 2.22 %, while CoVIO re-reports it as 11.18 % ([CL-SLAM](https://arxiv.org/pdf/2203.01578), [CoVIO](https://arxiv.org/pdf/2303.10149)).

Three facts rule out running them:
- The shared repo pins torch 1.10 / Python 3.8 and needs g2opy built from source. Torch 1.10 wheels predate sm_89 support, so running on the 4090 is doubtful ([CL-SLAM repo](https://github.com/robot-learning-freiburg/CL-SLAM), [requirements](https://raw.githubusercontent.com/robot-learning-freiburg/CL-SLAM/main/requirements.txt)).
- The velocity loss needs per-frame speed. CL-SLAM drops KITTI 03 because its IMU data were never released ([CL-SLAM](https://arxiv.org/pdf/2203.01578)). On RELLIS, M2DGR or BotanicGarden, the speed would have to come from GNSS, IMU or wheel odometry, so the comparison would no longer be monocular.
- Their starting point is a 30-50 % t_err tracker, so a run would measure HI-SLAM2's superiority, not the adaptation strategy.

**Role: cite, and re-implement the strategy** (dense per-keyframe updates with a CoVIO diversity buffer) inside ada-slam.

**SOL-SLAM** (Ji et al., IEEE TIM 2025) is the closest classic design. It freezes a pretrained DepthNet and trains only LoRA-style refiners, with rank 8 best. The target is pseudo-depth from ORB-SLAM3, run as a "pseudo RGB-D" SLAM: sparse map points are densified with semantic segmentation, and the loss is ‖1/D − 1/D_d‖₁. A stop-learning rule ends adaptation once the variance of the EMA-smoothed loss over 50 steps falls below 0.1, after at least 300 steps ([SOL-SLAM](https://arxiv.org/pdf/2504.11698)). Online learning lowers its KITTI 00-10 mean t_err from **3.75 % to 2.64 %** ([SOL-SLAM](https://arxiv.org/pdf/2504.11698)).

It differs from ada-slam in four ways: a small CNN instead of VGGT, sparse densified ORB-SLAM3 depth instead of dense BA depth, no gauge handling, and a convergence-based stop instead of event units. The code exists but has no licence and builds on ORB-SLAM3, a DDAD-pretrained checkpoint and a segmentation network ([repo](https://github.com/jixingwu/SOL-SLAM)). **Role: cite**, and re-implement its stop rule as a principled "adapt-then-stop" alternative to ada-slam's fixed domain-plus-anchor prefix.

**Loo et al.** (2021) and **GeoRefine** (ECCV 2022) are the original "SLAM as teacher" papers, and neither released code.
- **Loo et al.** fine-tune Monodepth2 on SVO keyframes with photometric plus sparse map-point losses. Each step uses the latest keyframe plus one random old one, with online EWC, and fine-tuning stops on held-out keyframes. Their ablation finds recent-keyframes-only training worst ([Loo et al.](https://ar5iv.labs.arxiv.org/html/2111.04096)).
- **GeoRefine** refines DPT using RAFT-SLAM poses and map points. It keeps an 11-keyframe queue, clears it on SLAM failure, and skips pure rotation and low translation ([GeoRefine](https://ar5iv.labs.arxiv.org/html/2205.01656)).

**CoMoDA** provides the cleanest evidence that stream-only adaptation hurts depth. Naive per-frame adaptation doubles KITTI AbsRel (0.129 → 0.266), while adding three replayed samples per step gives 0.117 ([CoMoDA](https://openaccess.thecvf.com/content/WACV2021/papers/Kuznietsov_CoMoDA_Continuous_Monocular_Depth_Adaptation_Using_Past_Experiences_WACV_2021_paper.pdf)). Li et al. 2021 ([CVPR](https://openaccess.thecvf.com/content/CVPR2021/papers/Li_Generalizing_to_the_Open_World_Deep_Visual_Odometry_With_Online_CVPR_2021_paper.pdf)), LPF and Li et al. 2020 have no released code. CoDEPS adds panoptic segmentation ([arXiv](https://arxiv.org/abs/2303.10147)). MADNet is TensorFlow-1 stereo. All are **cite-only**.

| Candidate | What adapts / supervision | Schedule and forgetting | Code | Role |
|---|---|---|---|---|
| CL-SLAM / CoVIO | Monodepth2 decoders; photometric + speed | Every frame; per-environment or diversity replay | GPL-3.0, torch 1.10, needs speed | Cite; re-implement dense + diversity buffer |
| SOL-SLAM | Low-rank refiners; L1 inverse depth to densified ORB-SLAM3 depth | Stop on loss-variance plateau | Yes, no licence | Cite; re-implement stop rule |
| Loo et al. | Monodepth2; photometric + SVO points | Latest + 1 random keyframe, EWC, validation stop | No | Cite; re-implement replay + EWC |
| GeoRefine | DPT encoder; photometric + map points | Keyframe queue, failure flush | No | Cite |
| CoMoDA, Li 2020/2021, LPF, CoDEPS, MADNet | Small CNNs, photometric | Per frame, replay or meta-learning | Mixed | Cite |

## A frozen metric prior in BA is the non-adaptive arm reviewers will demand

The literature's dominant non-adaptive fix for monocular scale drift is to put a frozen metric depth model into a DROID-style bundle adjustment, and on KITTI it is very strong. Feeding Metric3Dv2 depth into DROID-SLAM "without any tuning" cuts KITTI 00 t_rel from **33.9 % to 1.44 %** ([Metric3D v2](https://arxiv.org/html/2404.15506v2)). Re-run by the Scalix authors, it lowers mean ATE from **100.28 m to 21.26 m** under Sim(3), and to 51.06 m under SE(3) ([Scalix](https://arxiv.org/html/2608.17553)). Scalix adds trained per-frame and per-pixel uncertainty heads to a frozen Metric3Dv2 and treats scale as a filter state. It reaches **4.60 m** mean KITTI ATE (3.87 m with full BA). Without its scale optimisation the error rises to 12.78 m. It has no code ([Scalix](https://arxiv.org/html/2608.17553)).

The same literature also supplies the case for adaptation, because frozen metric priors break off-domain:
- **RoMeO** gates a metric depth term in a DPVO-style BA. It reports 3.81 m KITTI ATE without scale alignment, but its **4Seasons RTE is worse than plain DPVO (19.59 vs 9.95)** ([RoMeO](https://arxiv.org/html/2412.11530)).
- DROID+Metric3D still fails on KITTI 01 (150 m) ([Scalix](https://arxiv.org/html/2608.17553)).
- DROID-Splat finds that a prior's temporal scale consistency matters more than its single-image accuracy ([DROID-Splat](https://arxiv.org/html/2411.17660)).

ada-slam's out-of-domain claim is that adaptation helps exactly where a frozen prior is miscalibrated.

**Role: in-pipeline baseline, must-have.** Build HI-SLAM2 with a frozen metric prior in BA, through the existing BA-depth-prior path, and a second arm that swaps the prior in JDSA. These are the fairest possible comparisons: same tracker, same map, same routes. Together with what ada-slam already has, they fill a 2x2 of {relative prior in JDSA, metric prior in BA} × {frozen, adapted}. The survey found no published ablation that crosses a metric BA prior with online adaptation in the same tracker, so the adapted × metric-in-BA cell would be new.

The repository currently exposes only `omnidata`, `vggt_base` and adapter directories as prior generators (`adaslam/end2end/config.py`), so the metric arm needs a new generator. Candidate models:
- **Metric3Dv2** (BSD-2) has the only published DROID-on-KITTI table ([repo](https://github.com/YvanYin/Metric3D)).
- **Depth Anything 3** is Apache-2.0 ([repo](https://github.com/ByteDance-Seed/Depth-Anything-3)).
- **UniDepth** weights are CC BY-NC ([repo](https://github.com/lpiccinelli-eth/UniDepth)).

Report both Sim(3) and SE(3) ATE, as Scalix does, since metric scale is the selling point of these priors. One unknown matters for interpretation: the research did not verify whether KITTI or similar driving data is in these models' training sets.

**ViPE** is the best *external*, published DROID-plus-metric-prior system to run. It adds an uncertainty-masked metric depth term to DROID-style keyframe BA, with Metric3Dv2, UniDepthV2, MoGe-2 or DA3 as the prior, and reports 9.2 m on KITTI ([ViPE](https://arxiv.org/html/2508.10934)). It is Apache-2.0 and installs with `uv`. Its `pose_only_long` mode keeps memory bounded by a sliding keyframe window for arbitrarily long videos ([README](https://raw.githubusercontent.com/nv-tlabs/vipe/HEAD/README.md)). At the reported 3-5 FPS on an RTX 5090, an 18k-frame route is one to two hours (extrapolated). Its CUDA kernels must compile under CUDA 13, which is untested. **Role: run baseline.** MetricTrail, the DPVO-based long-sequence system bundled with ViPE, has its weights only as a planned non-commercial release, so skip it for now ([README](https://raw.githubusercontent.com/nv-tlabs/vipe/HEAD/README.md)).

The other non-adaptive families are context rows at most:
- **VGGT-Long** runs chunked VGGT-1B with Sim(3) stitching and loop closure ([README](https://raw.githubusercontent.com/DengKaiCQ/VGGT-Long/HEAD/README.md)). It uses **the same VGGT-1B weights as ada-slam's frozen arm**, which makes it the natural "same prior, different usage" row. It fits a 24 GB 4090. It writes about 50 GiB of intermediates per 4,500 KITTI frames, roughly 200 GiB at 18k frames (extrapolated), so run it from `/storage/user`. The authors recommend subsampling to about 1 fps, and the stride must be reported. **Role: run.**
- **DA3-Long (16.83 m) and π³-Long (21.17 m)** come from the same repository family and are cheap extra rows ([AMB3R-SLAM table](https://arxiv.org/html/2609.19518)).
- **AMB3R-SLAM (13.11 m), VGGT-Motion (4Seasons 12.22 m), SCE-SLAM and SG-Init** have no code: cite only ([AMB3R-SLAM](https://arxiv.org/html/2609.19518), [VGGT-Motion](https://arxiv.org/html/2602.05508v1), [SCE-SLAM](https://arxiv.org/html/2601.09665)).
- **Feed-forward SLAM** fails outdoors. MASt3R-SLAM loses tracking on every KITTI sequence in VGGT-Long's runs. VGGT-SLAM 2.0 loses tracking on KITTI 00/02/08 ([VGGT-Motion](https://arxiv.org/html/2602.05508v1), [AMB3R-SLAM](https://arxiv.org/html/2609.19518)). Worth one row at most.
- **GLORIE-SLAM and Splat-SLAM** are the same relative scale-and-shift alignment family as HI-SLAM2. They are evaluated only indoors, and Splat-SLAM crashes or drifts 30-130 m on KITTI ([GigaSLAM](https://arxiv.org/html/2503.08071)). Cite only.
- **GigaSLAM** (UniDepth + DF-VO tracker + Gaussian voxels; 15.58 m KITTI, 4Seasons 92.95 m) needs a 48 GB GPU and 128 GB RAM above 4,000 frames, and pins torch 2.2 / cu118 ([GigaSLAM](https://arxiv.org/html/2503.08071)). Optional.
- **DPV-SLAM++** (25.75 m) is an MIT-licensed no-prior reference ([SCE-SLAM table](https://arxiv.org/html/2601.09665)). Optional.

| KITTI 00-10 mean ATE (m) | Value | Family | Code | Source |
|---|---|---|---|---|
| DROID-SLAM (no prior) | 100.28 | DROID | Yes | [Scalix](https://arxiv.org/html/2608.17553) |
| DROID + Metric3D | 21.26 (SE(3) 51.06) | Frozen metric in BA | Build in-house | [Scalix](https://arxiv.org/html/2608.17553) |
| Scalix (w/o / with BA) | 4.60 / 3.87 | Metric + learned uncertainty | No | [Scalix](https://arxiv.org/html/2608.17553) |
| ViPE | 9.2 (subset unstated) | DROID + metric | Yes | [ViPE](https://arxiv.org/html/2508.10934) |
| GigaSLAM | 15.58 | UniDepth + classical VO | Yes | [GigaSLAM](https://arxiv.org/html/2503.08071) |
| VGGT-Long | 22.72-29.41 (by runner) | Chunked VGGT | Yes | [VGGT-Long](https://arxiv.org/html/2507.16443v2) |
| DA3-Long | 16.83 | Chunked DA3 | Yes | [AMB3R-SLAM](https://arxiv.org/html/2609.19518) |
| AMB3R-SLAM | 13.11 | Chunked DA3 + pose graph | No | [AMB3R-SLAM](https://arxiv.org/html/2609.19518) |
| VGGT-Align (adaptive) | 19.99 | Chunked VGGT + LN TTA | Yes | [VGGT-Align](https://arxiv.org/html/2608.15260) |
| VGGT-Long++ (adaptive) | 15.40 → 10.55 | Chunked π³ + LoRA | Yes | [VGGT-Long++](https://arxiv.org/html/2611.41137v1) |
| AdaVGGT (adaptive) | 18.09 → 6.15 | Chunked VGGT + head LoRA | Yes | [AdaVGGT](https://arxiv.org/html/2612.03732v1) |

## Schedule controls must match ada-slam's gradient budget

ada-slam's schedule claim is unusual: training on every 20th-30th keyframe beats training on every keyframe. Its own dose-curve experiments show this on all four routes. The published evidence on sparse updating is mostly about *parity*, not gains:
- **SNAP** loses less than 3.3 % accuracy while adapting on only 1-50 % of batches ([SNAP](https://arxiv.org/abs/2511.15276)).
- **HAMLET's** shift-triggered training is 5x faster for under 2.6 mIoU ([HAMLET](https://arxiv.org/abs/2307.15063)).
- **DUA** needs under 1 % of target data ([DUA](https://arxiv.org/abs/2112.00463)).
- **Alfarra et al.** find the opposite once a method is forced to skip stream samples: for a given method, fewer adapted samples hurt ([Alfarra et al.](https://arxiv.org/abs/2304.04795)).

The closest support for "less accumulated adaptation is better" comes from four results. RDumb's hard reset every 1,000 steps matches or beats continual TTA methods, most of which collapse below a frozen model on long streams ([RDumb](https://arxiv.org/abs/2306.05401)). CoMoDA's stream-only collapse is the second. SOL-SLAM's and Loo et al.'s adapt-then-stop rules are the third and fourth. A reviewer will suspect the sparse-schedule result is confounded by compute or by placement luck. The controls must therefore **match the total number of gradient steps (or keyframe visits)** of the ada-slam schedule.

Eight controls follow from the literature, each changing one element of the schedule.

1. **Random-rate arm** (SNAP/Alfarra). Train on a seeded Bernoulli draw of keyframes at the same unit count. This separates *how many* units from *which* ones. Project records show that `every_k` is deterministic, so seeds train the same keyframes; a random-phase draw is the only way to estimate placement variance.
2. **Uniform-random replay** (CoMoDA, Loo, CL-SLAM). Replay K random earlier keyframes instead of the anchor+turn set. This tests whether *specific* anchors matter or any replay will do ([CoMoDA](https://openaccess.thecvf.com/content/WACV2021/papers/Kuznietsov_CoMoDA_Continuous_Monocular_Depth_Adaptation_Using_Past_Experiences_WACV_2021_paper.pdf)).
3. **CoVIO diversity buffer**. Admit a keyframe when its maximum cosine similarity of frozen-VGGT pooled tokens to the buffer is below 0.95, and evict the most redundant entry. This sets content diversity against geometric events as the selection signal. CoVIO's own ablation found the diversity buffer helped on KITTI 04 (2.62 → 2.11) but hurt on 06 (1.75 → 2.13) ([CoVIO](https://arxiv.org/pdf/2303.10149)).
4. **EMA-teacher serving with stochastic restore** (CoTTA: EMA 0.999, per-element restore probability 0.01). SLAM is served by a slow copy while the student trains, which breaks ada-slam's unusually tight model → SLAM → target → model loop ([CoTTA](https://arxiv.org/abs/2203.13591)). Restoring a LoRA B entry to zero restores the source model for that rank component.
5. **Periodic or triggered resets** (RDumb; SAR). One caveat: SAR resets when the loss becomes suspiciously low. In ada-slam's closed loop, the prior-vs-SLAM L1 can fall precisely because SLAM is following a drifting prior, so a low-loss trigger, or PeTTA-style divergence from the frozen prediction, is a plausible collapse detector for the M2DGR street_02 failure mode ([SAR](https://arxiv.org/abs/2302.12400), [PeTTA](https://arxiv.org/abs/2311.18193)).
6. **Adapt-then-stop** with SOL-SLAM's loss-variance rule (N = 300, L = 50, τ = 0.1), against ada-slam's fixed prefix ([SOL-SLAM](https://arxiv.org/pdf/2504.11698)).
7. **Per-pixel target mask against the frozen source** (Li et al., ICRA 2023: relative squared difference < 0.4), against the keyframe-level reprojection gate ([Li ICRA'23](https://malefikus.github.io/data/ICRA2023.pdf)).
8. **Appearance- or loss-triggered units** (HAMLET; Khan et al.), against the geometric turn trigger ([HAMLET](https://arxiv.org/abs/2307.15063)).

Several of these are already configuration (`adaslam/online/config.py`):
- `select_policy` has `all` (dense), `every_k`, `first_n` (fixed prefix, then freeze), `turn_onsets` and `fixed`.
- `anchor_random` draws anchor offsets from a seeded generator.
- `window_source` already offers `all_units` and a random `straights` sampler.
- `breaker_serve: base` serves stock VGGT while the unit breaker is tripped. It is a reset-like fallback that does not reset the adapter.

The new code is small. The EMA teacher with restore, periodic resets and the pixel mask are tens of lines each. The diversity buffer and the stop rule are under about 100 lines each. These are engineering estimates, not measurements.

Two conditions apply to every arm. First, project records show adapting runs are **not repeatable** even at a fixed seed, so each arm needs at least 2-3 runs per route. Second, all replay arms must use the same target policy as ada-slam: either the depth stored when the keyframe was inserted, or the current, re-optimised SLAM depth. Later BA changes old targets, so mixing policies would confound the comparison. Architecture-changing methods (ViDA dual adapters, SVDP prompts, DPCore/ProtoDepth coresets, MAD module sampling) are not schedule baselines and should be cited only ([ViDA](https://arxiv.org/abs/2306.04344), [SVDP](https://arxiv.org/abs/2303.09792)).

| Control | Source | Tests | Repo status | Effort |
|---|---|---|---|---|
| Dense every-keyframe | CL-SLAM, CoVIO, GeoRefine | Sparse vs dense | `select_policy: all` exists | Config |
| Random-rate, matched count | SNAP, Alfarra | Placement vs rate | Partly (`anchor_random`) | ~10 lines |
| Uniform-random replay | CoMoDA, Loo | Anchors vs any replay | Partly (`straights`) | Small |
| Diversity buffer | CoVIO, CoDEPS | Content vs event selection | New | ~100 lines |
| EMA teacher + restore | CoTTA, Li ICRA'23 | Weight-space anchor; loop decoupling | New | ~40 lines |
| Periodic / triggered reset | RDumb, SAR, PeTTA | Value of accumulation; collapse | Partial (`breaker_serve`) | 10-40 lines |
| Adapt-then-stop | SOL-SLAM, Loo | Principled prefix | Fixed variant (`first_n`) | ~50 lines |
| Pixel mask vs frozen | Li ICRA'23 | Pixel vs keyframe gating | New | ~30 lines |

## Prioritised plan: four decisive arms first, system rows second

The order follows information per GPU-hour. Each first-tier arm tests a central claim, inside the same tracker, so a positive or negative result changes the paper. The second tier places ada-slam among published systems. The third tier is defence in depth.

| Priority | Arm | Kind | Routes | Runs per route | Question answered | Cost |
|---|---|---|---|---|---|---|
| **1** | HI-SLAM2 + frozen metric prior in BA (Metric3Dv2 first, then DA3 or MoGe-2), plus prior swap in JDSA; report Sim(3) and SE(3) | In-pipeline, non-adaptive | All, incl. KITTI | 1-2 | Why adapt instead of using a metric prior? | New prior generator; frozen runs only |
| **2** | AdaVGGT 2x2: photometric + consistency loss × head vs aggregator LoRA, ada-slam schedule | In-pipeline ablation | All, incl. KITTI | 2-3 | Why SLAM-depth supervision? Why aggregator LoRA? Is the KITTI null about the host? | Loss + LoRA placement code; 3 new arms |
| **3** | Dense every-keyframe and matched-count random-rate arms | In-pipeline control | All | 2-3 (random: 3+ seeds) | Do event units beat rate-matched random placement? | Mostly config |
| **4** | AdaVGGT external run (2-3 KITTI sequences to validate, then off-road routes) | Run baseline | KITTI subset + all | 1 | Head-to-head with the named rival | Separate PT 2.8 venv, 48 GB SLURM node, ~5 h per 18k frames |
| **5** | EMA-teacher serving + stochastic restore; periodic and low-loss-triggered resets | In-pipeline control | M2DGR street_02 first, then all | 2-3 | Can weight-space anchors or resets replace anchor replay and stop collapse? | ~40-80 lines |
| **6** | VGGT-Long (same VGGT-1B) and VGGT-Long++ (π³ + online LoRA, on/off if configurable) | Run baselines (system rows) | All | 1 | Where do feed-forward pipelines, with and without adaptation, stand off-road? | cu118 venvs; ~200 GiB disk per 18k frames for VGGT-Long |
| **7** | ViPE `pose_only_long` with a metric prior | Run baseline | All | 1 | Published DROID + metric prior | Kernel build under CUDA 13 untested |
| **8** | Diversity buffer; uniform-random replay; SOL-SLAM stop rule; pixel mask vs frozen | In-pipeline controls | 2 routes (street_02 + one RELLIS) | 2 | Which samples, when to stop, which pixels | ~100 lines each or less |
| 9 | VGGT-Align (KITTI), Free Geometry prefix, DPV-SLAM++, one MASt3R-SLAM row, GigaSLAM if a 48 GB node is free | Optional runs | KITTI / subset | 1 | Completeness | Varies |
| — | CL-SLAM, CoVIO, CoMoDA, SOL-SLAM, Loo et al., GeoRefine, Li 2020/2021, LPF, Online3R, LoRA3D, Self-Geometry, IntriAdapt, Test3R, TTT3R, Scal3R, Scalix, RoMeO, AMB3R-SLAM, VGGT-Motion, GLORIE/Splat-SLAM | Cite only | — | — | Related work; KITTI numbers with protocol notes | None |

**Why this order.**
- **Arm 1 goes first** because it is a frozen-model run, which is cheaper and less noisy than any adapting arm. It also answers the most likely reviewer objection. If a frozen metric prior wins on KITTI and loses off-road, that *explains* ada-slam's KITTI null instead of leaving it as a weakness.
- **Arm 2 ranks above the external AdaVGGT run** because it isolates the claim under identical tracker, routes and budget. The external run can then be read as "a different system", not as the test of the idea.
- **Arm 3 is nearly free.** The dose curve that motivates it already exists, and the missing piece is a placement-randomised control at matched unit count.
- **Arm 5 targets the documented street_02 collapse**, where the literature's best tools (EMA teachers, resets) have never been tried on a closed SLAM loop.
- **Arms 6-7 are system-level context.** They cost new environments and storage rather than research effort: place AdaVGGT and GigaSLAM on 48 GB SLURM nodes, and write VGGT-Long intermediates to `/storage/user/treh`.

Two time-sensitive cautions apply. AdaVGGT and VGGT-Long++ are unreviewed preprints posted 2 and 4 days before this report. Re-check their numbers, licences and code state before submission, and check Online3R's code release at the same time ([AdaVGGT](https://arxiv.org/abs/2612.03732), [VGGT-Long++](https://arxiv.org/abs/2611.41137), [Online3R](https://shunkaizhou.github.io/online3r-1.0/)).

## Conclusion

The comparisons that decide ada-slam's story are two swaps inside HI-SLAM2, not races against other systems. One is the supervision swap (SLAM depth vs AdaVGGT's photometric loss). The other is the prior swap (adapted relative prior vs a frozen metric one). Both are cheap because the tracker, routes and evaluation already exist. Both are new evidence: no published work crosses supervision type on the same foundation model, and none crosses a metric BA prior with online adaptation. They also turn the KITTI null result from a liability into a prediction. If a frozen metric prior already saturates KITTI, while adaptation wins where frozen priors are known to misbehave (4Seasons for RoMeO, KITTI 01 for DROID+Metric3D, and ada-slam's own off-road routes), then adaptation is a domain-shift tool, not a general accuracy boost. That is a more defensible claim than "adaptation helps".

The literature also shows where ada-slam's contribution is unusually strong. Published sparse-update results show parity at best, and published collapse defences were developed on classification streams, not on a loop where the model's output shapes its own targets. A matched-budget random-placement control and an EMA-teacher/reset arm would either confirm that event-triggered units and anchor replay are genuinely better, or show that the gain comes from accumulating less. Either result is publishable. Because nobody has reported foundation-prior SLAM on RELLIS-3D, M2DGR or BotanicGarden, the baseline runs themselves, released with their configs, would be the first public reference numbers for off-road monocular SLAM with foundation priors.
