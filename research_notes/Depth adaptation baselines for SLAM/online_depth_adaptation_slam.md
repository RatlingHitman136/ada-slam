# Online / continual adaptation of monocular depth (and pose) networks inside VO/SLAM, 2018-2026: candidate baselines for ada-slam

Scope note: research done 2026-12-04. Sources were arXiv abstracts and the arXiv API, paper PDFs read as text (arXiv and CVF open access), arXiv HTML, ar5iv, and GitHub (API metadata and READMEs). GitHub numbers (stars, last push, licence) are as of 2026-12-04 from the GitHub REST API. "t_err" is KITTI translational drift in %, and "r_err" is rotational drift in °/100 m unless stated otherwise. "ATE" is RMSE in metres after Sim(3) alignment unless stated otherwise. Nothing large was downloaded; PDFs were read as text only. An earlier note, `research_notes/Candidate datasets for depth adaptation/prior_work_benchmarks.md`, was used as a starting point. Its CL-SLAM/CoVIO numbers were re-checked here against the PDFs.

## Q1. Which methods do online/continual self-supervised depth (and pose) adaptation for VO/SLAM, and how do they do it (what adapts, supervision, frame selection, forgetting, online vs offline)?

### Takeaway
There are three generations.
1. **2019-2023 "classic" online adaptation.** These adapt a Monodepth2/SfMLearner-sized CNN, usually pretrained on Cityscapes or vKITTI and adapted to KITTI. Examples are Li et al. 2020/2021, Zhang et al. 2020, CoMoDA, CL-SLAM, CoVIO and MADNet (stereo). They are supervised mainly by photometric reprojection, plus velocity for scale.
2. **"SLAM-as-teacher" methods.** These use SLAM poses and sparse map points as pseudo-labels for a depth CNN: Loo et al. 2021, GeoRefine (ECCV 2022) and SOL-SLAM (Ji et al., IEEE TIM 2025). SOL-SLAM also uses **LoRA-style low-rank refiners** and SLAM-densified depth as an L1 target. That makes it the closest classic analogue to ada-slam's supervision.
3. **2024-2026 foundation-model test-time adaptation.** These include LoRA3D, Test3R, TTT3R, Self-Geometry, **AdaVGGT (arXiv 2 Dec 2026: VGGT + rank-8 LoRA, online, self-supervised, KITTI ATE 18.09 → 6.15 m)** and **VGGT-Long++ (arXiv 30 Nov 2026: online LoRA on VGGT inside a long-sequence pipeline)**.

I found no published method that adapts a depth foundation model online using a DROID/HI-SLAM-style tracker's own *refined dense depth* as the target. I also found none that does it inside a 3DGS/NeRF SLAM system: those use frozen priors with scale alignment.

### Cited Findings

**A. Classic online/continual adaptation of self-supervised depth+pose CNNs (VO/SLAM)**

| Method (year, venue) | What adapts | Supervision | Frame selection / forgetting | Online? | Source |
|---|---|---|---|---|---|
| **CL-SLAM**, Vödisch, Cattaneo, Burgard, Valada (ISRR 2022; Springer SPAR vol 27) | Monodepth2-style DepthNet + PoseNet (separate ResNet-18 encoders), in an "expert" and a "generalizer" copy. **Encoders are frozen during adaptation; only decoders update.** | Self-supervised photometric + smoothness + **velocity supervision** (scalar speed from vehicle/IMU/GNSS, weight λ=0.05) to get metric scale | Per frame: triplet (I_t, I_t-1, I_t-2), **c = 5 update cycles**. Frames are skipped if driven distance < 0.2 m. The expert sees only online data. The generalizer batch is online data plus one random triplet per previously seen environment from a **replay buffer** (every frame is added). The expert is discarded after deployment and the generalizer is kept. Loop closures come from a frozen place-recognition CNN plus pose-graph optimisation. | Yes, per frame | [CL-SLAM PDF](https://arxiv.org/pdf/2203.01578), [arXiv abs](https://arxiv.org/abs/2203.01578) |
| **CoVIO**, Vödisch et al. (CVPRW 2023) | Same Monodepth2-style DepthNet + PoseNet. **Only decoders updated** (following McCraith et al.) | Photometric + velocity from IMU | Fixed-size **diversity replay buffer (|B| = 100)**. An image is added if its max cosine similarity (on DepthNet-encoder features) to the buffer is below θ = 0.95. If the buffer is full, the most redundant sample is removed. Batch = current triplet + N buffer samples (batch 3), c = 5 steps, colour augmentation on replay. An **asynchronous** variant decouples VO inference from learner updates (ROS/ROS2). No loop closure. | Yes | [CoVIO PDF](https://arxiv.org/pdf/2303.10149), [arXiv abs (CVPRW journal-ref)](https://arxiv.org/abs/2303.10149) |
| **CoDEPS**, Vödisch et al. (RSS 2023) | Depth + panoptic segmentation networks | Self-supervised depth; pseudo-labels from domain mixing for segmentation | Fixed-size replay buffer built from rare-semantic-class sampling and image diversity | Yes | [arXiv 2303.10147](https://arxiv.org/abs/2303.10147) |
| **Li et al., "Self-Supervised Deep VO with Online Adaptation"** (CVPR 2020 oral) | Whole VO network. Online meta-learning with convLSTM, plus online feature-distribution alignment | Self-supervised photometric | Meta-learning objective: minimise error on the next iteration. Feature-statistic alignment acts as regularisation | Yes; 32 FPS on GTX 1080Ti | [arXiv PDF 2005.06136](https://arxiv.org/pdf/2005.06136) |
| **Li et al., "Generalizing to the Open World"** (CVPR 2021) | DepthNet (Monodepth2 architecture + 5x5 uncertainty head) and FlowNet, **retrained 2 iterations every time step** (Adam, lr 1e-4) | Photometric loss weighted by an online-learned photometric uncertainty. Depth NLL against a Bayesian-refined depth that fuses triangulated patches from flow + pose. Pose is solved geometrically from flow+depth with a differentiable Gauss-Newton layer (3 iterations) | No explicit replay or regularisation found in the text | Yes (per frame; GTX 2080Ti) | [CVF PDF](https://openaccess.thecvf.com/content/CVPR2021/papers/Li_Generalizing_to_the_Open_World_Deep_Visual_Odometry_With_Online_CVPR_2021_paper.pdf), [arXiv 2103.15279](https://arxiv.org/abs/2103.15279) |
| **Zhang et al., "Online Depth Learning against Forgetting in Monocular Videos" (LPF)** (CVPR 2020) | SfMLearner / SC-SfMLearner DispNet + PoseNet. **Only meta-learned adapters + regressors (decoder) are updated online.** The adapters are an "online statistics adapter" (Kalman-like BN statistics update) and weight adapters (series/attention) | Unsupervised photometric (L_target) | Meta-learned adapter initialisation (learn-to-adapt on source videos) plus a temporal-consistent regulariser against overfitting the current frame | Yes (per frame) | [CVF PDF](https://openaccess.thecvf.com/content_CVPR_2020/papers/Zhang_Online_Depth_Learning_Against_Forgetting_in_Monocular_Videos_CVPR_2020_paper.pdf) |
| **CoMoDA**, Kuznietsov et al. (WACV 2021) | Depth + pose nets (Monodepth2-based) | Photometric + velocity supervision. Moving objects masked with YOLOv5/Mask-RCNN boxes | Continuous adaptation over the whole video instead of isolated triplets. Each batch = 1 test triplet + samples drawn from a **replay buffer of previously seen data (e.g. pretraining data)**. **1 backprop per frame** | Yes; 107 ms/frame on GTX 1080Ti | [CVF PDF](https://openaccess.thecvf.com/content/WACV2021/papers/Kuznietsov_CoMoDA_Continuous_Monocular_Depth_Adaptation_Using_Past_Experiences_WACV_2021_paper.pdf), [GitHub](https://github.com/Yevkuzn/CoMoDA) |
| **MADNet / MAD**, Tonioni et al. (CVPR 2019 oral), **stereo** | Lightweight stereo network. MAD trains independent sub-blocks of the network instead of full backprop. Continual follow-up in TPAMI ("Continual Adaptation for Deep Stereo") | Unsupervised (stereo photometric). The TPAMI version uses proxy disparities | Modular partial updates for real-time speed | Yes, real time | [arXiv 1810.05424](https://arxiv.org/abs/1810.05424), [GitHub README](https://github.com/CVLAB-Unibo/Real-time-self-adaptive-deep-stereo) |
| MonoDepthCL (WACV 2024) | Unsupervised monocular depth, continual (across domains, not within one run) | Spatio-temporal consistency | Rehearsal-based dual memory | Continual (domain-sequential) | [arXiv 2311.02393](https://arxiv.org/abs/2311.02393) |
| ORB-SfMLearner (ICRA 2025) | Self-supervised VO with ORB-guided PoseNet | Self-supervised | "Selective online adaptation" of parameters across domains (KITTI, vKITTI) | Yes | [arXiv 2409.11692](https://arxiv.org/abs/2409.11692) |
| Adaptive VIO (CVPR 2024) | Correspondence net + IMU-bias net | **VI bundle-adjustment outputs fed back as self-supervision** | Online continual learning (EuRoC, TUM-VI) | Yes | [arXiv 2405.16754](https://arxiv.org/abs/2405.16754) |
| UL-VIO (ECCV 2024) | **BatchNorm parameters only** of a <1M-parameter VIO net | Inertia-referred network outputs as pseudo-labels | Test-time adaptation (KITTI, EuRoC, Marulan) | Yes | [arXiv 2409.13106](https://arxiv.org/abs/2409.13106) |

**B. "SLAM as teacher": SLAM output used to fine-tune a depth network online**

| Method (year, venue) | What adapts | Supervision | Frame selection / forgetting | Online? | Source |
|---|---|---|---|---|---|
| **Loo, Shakeri, Tang, Mashohor, Zhang, "Online Mutual Adaptation of Deep Depth Prediction and Visual SLAM"** (arXiv Nov 2021, v3 Feb 2022) | Monodepth2 (mono+stereo 640x192). EWC penalties are applied to all parameters, so the whole net appears to be updated | L = L_photo (min-reprojection using **SVO 2.0 keyframe poses**) + 0.1·L_sparse_depth (inverse depth vs **SVO sparse map points**) + 0.1·smoothness. The adapted depth is then used to cull noisy map points before a global photometric BA | Every SVO keyframe is used. Each step uses **latest keyframe + 1 random old keyframe (experience replay)**, plus **modified EWC** (β = 5e7; SI and MAS "perform similarly"). Validation every 5 keyframes with patience 3 triggers global BA | Online, across two machines: SLAM on Jetson AGX Xavier, fine-tuning on a laptop GTX 1070 (about 250 ms/iteration; Adam lr 1e-3) | [ar5iv 2111.04096](https://ar5iv.labs.arxiv.org/html/2111.04096), [arXiv abs](https://arxiv.org/abs/2111.04096) |
| **GeoRefine**, Ji, Yan, Ma, Xu (OPPO; ECCV 2022) | DPT (NYUv2-finetuned) with **decoder frozen** (encoder updated). Monodepth2 also tested | Photometric over a 5-frame snippet using **RAFT-SLAM poses** (ORB-SLAM3 back-end + RAFT flow front-end) + edge-aware smoothness + **sparse SLAM map-point depth** (points seen in ≥ 5 keyframes, reprojection ≤ 1 px) + occlusion-aware depth consistency | Keyframe queue of 11 (3 steps per keyframe) and per-frame queue of 2 (1 step). Queues are cleared on SLAM failure. No explicit forgetting mechanism | Online, about 11 fps overall; keyframe refinement about 300 ms (the main text also says about 1 s per keyframe) | [ar5iv 2205.01656](https://ar5iv.labs.arxiv.org/html/2205.01656); ECCV venue per [Semantic Scholar citation record](https://api.semanticscholar.org/graph/v1/paper/arXiv:2103.15279/citations?fields=title,year,venue&limit=500) |
| **SOL-SLAM**, Ji (Jixing Wu) et al., "An Online Adaptation Method for Robust Depth Estimation and VO in the Open World" (IEEE TIM 2025) | **R-DepthNet: pretrained DepthNet frozen, only low-rank adapter "refiners" (LoRA-style, W0 + BA, r ≪ d) trained.** Monodepth2 / SC-DepthV3 backbones are in the repo | **Pseudo-depth from the SLAM**: ORB-SLAM3 run as "pseudo RGB-D SLAM" (predicted depth as virtual depth, **no loop closure**). Its sparse map points are densified with semantic segmentation (Sparse Depth Densification). Loss L_d = ‖1/D − 1/D_d‖₁ plus semantic/geometric consistency masks for dynamic objects | "Stop-learning" rule: after N = 300 steps, adaptation stops once the EMA loss variance over 50 steps falls below 0.1. Batch 4, Adam lr 1e-4 decayed 0.1× per 100 iterations. Pretrained on DDAD | Online (RTX 2080) | [arXiv PDF 2504.11698](https://arxiv.org/pdf/2504.11698); venue per [Semantic Scholar citation record](https://api.semanticscholar.org/graph/v1/paper/arXiv:2203.01578/citations?fields=title,year,venue&limit=500) and [repo README](https://github.com/jixingwu/SOL-SLAM) ("Submission for TIM") |
| SelfTune, Choi et al. (arXiv Mar 2022) | Pre-trained *supervised* depth nets (MiDaS/DPT family), teacher-student | Metric poses from monocular SLAM + proprioceptive sensors (VIO), photometric (L1 + SSIM), teacher fixed | Teacher-student distillation | Fine-tuning on the target sequences. The paper says it "can work in parallel with the SLAM" (EuRoC, OpenLORIS, ScanNet) | [arXiv 2203.05332](https://arxiv.org/abs/2203.05332), [PDF](https://arxiv.org/pdf/2203.05332) |
| Consistent Video Depth (CVD), Luo et al. (SIGGRAPH 2020) | Single-image depth CNN, fine-tuned **per video at test time** | Geometric constraints from a conventional **SfM (COLMAP)** reconstruction | n/a (per video) | **Offline** | [arXiv 2004.15021](https://arxiv.org/abs/2004.15021) |
| Robust CVD, Kopf et al. (CVPR 2021) | Learning-based depth prior combined with geometric optimisation: flexible deformation splines + geometry-aware depth filtering; no input poses needed | Geometric optimisation | n/a | Offline | [arXiv 2012.05901](https://arxiv.org/abs/2012.05901) |

**C. 2024-2026 test-time / online adaptation of 3D or depth foundation models**

| Method (date) | What adapts | Supervision | Schedule / forgetting | Online? | Source |
|---|---|---|---|---|---|
| **AdaVGGT**, Shan, Chen, Xiu, Wang (Beihang / Westlake / Partica.ai; arXiv **2 Dec 2026**) | **VGGT backbone frozen. Rank-8 LoRA in all Linear/Conv2d/ConvTranspose2d layers of the depth and camera heads.** B is zero-initialised. Gradients flow through the camera head's 4 refinement steps | **Photometric reprojection (SSIM + L1, α = 0.85) + cross-frame depth consistency (λ = 0.5)**, frame offsets Δ = {1, 3, 5}. Sky (SAM3), auto-mask and scale-consistency masks. No pose loss; pose is learned through the warp. No external flow, no extra data | Overlapping chunks in chronological order: KITTI window 60 / overlap 30, **70 updates per chunk**, lr 3e-4. **Adapter weights and Adam state carried chunk to chunk.** No replay or forgetting mitigation described. Sim(3) RANSAC stitching + loop-closure pose graph on KITTI | **Online**, chunk-sequential | [arXiv abs](https://arxiv.org/abs/2612.03732), [arXiv HTML](https://arxiv.org/html/2612.03732v1), [GitHub README](https://github.com/shaoyaoqw/AdaVGGT) |
| **VGGT-Long++**, Xu et al. (arXiv **30 Nov 2026**) | **LoRA rank 64 in the QKV projections of VGGT global-attention blocks 10-15**, pretrained weights frozen, AdamW lr 5e-4 | "Camera-guided online adaptation": cross-chunk consistency of relative rotation, translation direction and intrinsics on overlapping frames, + epipolar (Sampson, SIFT + RANSAC) loss. No GT, no offline training | Progressive over the stream. Iteration counts and forgetting handling were not in the excerpt read (Appendix A.5) | **Online**, streaming at 28.86 FPS | [arXiv abs](https://arxiv.org/abs/2611.41137), [arXiv HTML](https://arxiv.org/html/2611.41137v1), [GitHub](https://github.com/ruixu15/vggt-long-plus-plus) |
| LoRA3D, Lu et al. (arXiv Dec 2024) | LoRA on DUSt3R-style 3D foundation models (18 MB per adapter) | The model's own multi-view predictions, globally aligned with confidence re-weighting, become **pseudo-labels** | Per-scene self-calibration, about 5 min on 1 GPU | Per scene, not streaming | [arXiv 2412.07746](https://arxiv.org/abs/2412.07746) |
| Test3R (arXiv Jun 2025) | DUSt3R, optimised at test time ("minimal ... parameter footprint") | Cross-pair consistency of triplets (I1,I2) vs (I1,I3) | Per input set | Test-time | [arXiv 2506.13750](https://arxiv.org/abs/2506.13750) |
| TTT3R (ICLR 2026) | CUT3R recurrent state treated as fast weights (training-free) | Online-learning view of the state update | Streaming | Online | [arXiv 2509.26645](https://arxiv.org/abs/2509.26645), [GitHub](https://github.com/Inception3D/TTT3R) |
| Self-Geometry (arXiv Aug 2026) | LoRA on VGGT, π3, DA3 (Giant/Large/Base/Small) | Multi-view consistency + epipolar consistency from 2D correspondences as pseudo-GT; SO(3)-geodesic view sampler | Per scene; 7Scenes, ETH3D, ScanNet++, HiRoom | Test-time | [arXiv 2608.10708](https://arxiv.org/abs/2608.10708) |
| RayTun3R (arXiv Jul 2026) | 10,752-parameter positional-encoding / camera adapter on DUSt3R/MASt3R/VGGT/π3/DA3 for fisheye. Beats LoRA with ~14× fewer parameters | Geometric losses on a short temporal segment, then transferred to the rest of the sequence | Adapt once, then frozen | Online (early segment) | [arXiv 2607.02711](https://arxiv.org/abs/2607.02711) |
| Re-Depth Anything (CVPR 2026 Findings) | DA-V2/DA3: intermediate embeddings + decoder only | Diffusion re-lighting / SDS (shape from shading) | Single image | Test-time | [arXiv 2512.17908](https://arxiv.org/abs/2512.17908) |
| SAGE (NeurIPS 2026) | MV-DUSt3R, VGGT | SfM sparse anchors + 3DGS rendering consistency from internet video; replays a small fraction of supervised data against forgetting | **Offline** | No | [arXiv 2602.07891](https://arxiv.org/abs/2602.07891) |
| Depth rescaling TTA (IROS 2025) | No fine-tuning: rescales Depth Anything with sparse 3D points (LiDAR or SfM with IMU poses) | Sparse metric points | n/a | Online-capable | [arXiv 2412.14103](https://arxiv.org/abs/2412.14103) |
| Spade-SLAM (arXiv Nov 2026) | Self-supervised dense visual SLAM network | Photometric warping + sparse feature-match correspondence loss | Search snippet: self-supervised adaptation on unlabeled target data, ScanNet mean ATE 0.309 → 0.166 m (not verified on the paper) | Unclear | [arXiv 2611.01937](https://arxiv.org/abs/2611.01937) |

**D. Non-adaptive context (learned depth inside VO/SLAM, no online weight updates)**
- CNN-SLAM (CVPR 2017) fuses CNN depth with direct monocular SLAM and uses it for absolute scale. No adaptation is described — [arXiv 1704.03489](https://arxiv.org/abs/1704.03489)
- CodeSLAM (CVPR 2018) and DeepFactors (RA-L 2020) optimise a **compact learned depth code** per keyframe jointly with poses (photometric/reprojection/geometric factors). This is test-time optimisation of latent codes, not of network weights — [CodeSLAM](https://arxiv.org/abs/1804.00874), [DeepFactors](https://arxiv.org/abs/2001.05049)
- DeepV2D (2018) is differentiable SfM that alternates motion and depth — [arXiv 1812.04605](https://arxiv.org/abs/1812.04605)
- D3VO (CVPR 2020) feeds deep depth, pose and photometric uncertainty (trained on stereo video) into direct VO — [arXiv 2003.01060](https://arxiv.org/abs/2003.01060)
- DF-VO (ICRA 2020 / extended 2021) combines flow+depth networks with multi-view geometry — [arXiv 2103.00933](https://arxiv.org/abs/2103.00933)
- TANDEM (CoRL 2021) uses a real-time MVS net (CVA-MVSNet) with photometric BA and TSDF fusion — [arXiv 2111.07418](https://arxiv.org/abs/2111.07418)
- **3DGS/NeRF monocular SLAM with depth priors.** A targeted search found frozen priors only. D4GS keeps the depth model fixed as a virtual RGB-D sensor and aligns its scale online, GeoGS-SLAM adds a loss keeping rendered depth consistent with the prior, and HI-SLAM2/Splat-SLAM align the prior rather than fine-tune it (search-result level) — [D4GS](https://arxiv.org/pdf/2610.36853), [GeoGS-SLAM](https://arxiv.org/pdf/2607.11184), [UniGS-SLAM related-work summary](https://arxiv.org/pdf/2611.02051)
- Other titles found citing CL-SLAM/CoVIO, with no details read: "Fast Online Adaptation of Visual SLAM via Variational Information Transfer and Preservation" (ACM MM Asia 2024), "A continual evolving Visual-Inertial Odometry for drones in flight" (ISPRS J. 2026), "FreSTVO: Online VO for Autonomous Vehicles" (T-ITS 2026), "Towards Domain-Invariant Localization and Mapping with Visual Foundation Model" (ICUS 2025) — [Semantic Scholar citations of CL-SLAM](https://api.semanticscholar.org/graph/v1/paper/arXiv:2203.01578/citations?fields=title,year,venue&limit=500), [of CoVIO](https://api.semanticscholar.org/graph/v1/paper/arXiv:2303.10149/citations?fields=title,year,venue&limit=500)

### Inferences
- **The three design axes map well onto ada-slam's choices:**
  - *What adapts.* Whole net (Loo, Li 2021), decoder only (CL-SLAM, CoVIO), encoder only with decoder frozen (GeoRefine), adapters/BN (LPF, UL-VIO), LoRA (SOL-SLAM, AdaVGGT r8 heads-only, VGGT-Long++ r64 global-attention). ada-slam's VGGT-1B rank-8 LoRA sits with AdaVGGT/VGGT-Long++ on this axis.
  - *Supervision.* Photometric (most classic methods, AdaVGGT), SLAM sparse points + poses (Loo, GeoRefine, SOL-SLAM), cross-chunk pose consistency + epipolar (VGGT-Long++). **Only SOL-SLAM uses the SLAM's (densified) depth as a direct L1 regression target**, which is the same supervision family as ada-slam's depth-only L1 on HI-SLAM2 refined depth. SOL-SLAM's target is sparse-and-densified, not dense-BA-refined, and it is not scale-gauge-normalised.
  - *Frame selection / forgetting.* All prior methods train on **every frame or every keyframe**: CL-SLAM, CoVIO and CoMoDA per frame; Loo every keyframe; GeoRefine every keyframe + every frame; AdaVGGT 70 steps per chunk. Forgetting is handled by replay (CL-SLAM, CoVIO, CoMoDA, Loo), EWC (Loo), frozen parts (most), or a stop rule (SOL-SLAM). **None uses sparse event-triggered units (start/anchor/turn), quality gates on the targets, or a lag behind the newest keyframe.** These are ada-slam's distinguishing scheduling elements. The closest are SOL-SLAM's stop-learning rule (adapt early, then freeze) and Loo's validation-gated BA.
- ada-slam's replay of all earlier anchor/turn keyframes is a CoVIO-like fixed replay. Its "domain unit on first 10 keyframes + 7 anchors early" is close to SOL-SLAM's "adapt early, then stop" and to RayTun3R's "adapt on a short segment, transfer".

### Gaps
- I could not open the full experiment section of Spade-SLAM, Self-Geometry, LoRA3D, Test3R, TTT3R, ORB-SfMLearner, Adaptive VIO or UL-VIO. Their entries rest on abstracts only.
- VGGT-Long++: update schedule, iteration counts and forgetting handling (Appendix A.5) were not in the excerpt read.
- I did not find whether Loo et al. was published at a venue (arXiv v3, Feb 2022; the Semantic Scholar request was rate-limited).
- CasualSAM ("Structure and Motion from Casual Videos", which reportedly fine-tunes a depth network per video) was not verified and is left out.
- No 2024-2026 paper was found that fine-tunes a depth network *inside* a 3DGS/NeRF SLAM loop. The searches surfaced only frozen-prior systems, but absence is not proven.

## Q2. What results do they report and on which datasets?

### Takeaway
- **Classic methods report KITTI odometry t_err/r_err** (Cityscapes → KITTI 04/05/06/07/10 or 09/10), Oxford RobotCar (CL-SLAM, CoVIO), KITTI → TUM RGB-D RPE (Li 2020/2021, SOL-SLAM), and depth on the KITTI Eigen split or nuScenes (CoMoDA, LPF, GeoRefine).
- **SLAM-as-teacher methods** report mostly indoor results: TUM, ICL-NUIM, EuRoC, ScanNet and own robots. SOL-SLAM adds KITTI 00-10.
- **Only the 2026 VGGT works report KITTI 00-10 ATE in metres**, which is the metric ada-slam uses. AdaVGGT: mean ATE 18.09 → 6.15 m. VGGT-Long++: 15.40 (no adaptation) → 10.55 m. VGGT-Long++ also reports Oxford Spires (1.41 m) and VBR (3.59 m).
- **No method reports RELLIS-3D, M2DGR or BotanicGarden.**

### Cited Findings

**KITTI odometry, t_err (%) / r_err (°/100 m)**

| Method (pretraining) | 04 | 05 | 06 | 07 | 09 | 10 | Source |
|---|---|---|---|---|---|---|---|
| CL-SLAM w/o loops (Cityscapes, online) | 4.37 / 0.51 | 4.41 / 1.33 | 3.07 / 0.73 | 3.74 / 1.91 | — | 2.22 / 0.34 | [CL-SLAM Tab. 1](https://arxiv.org/pdf/2203.01578) |
| CL-SLAM with loops | — | 4.30 / 1.01 | 2.53 / 0.63 | 2.10 / 0.83 | — | — | [CL-SLAM Tab. 1](https://arxiv.org/pdf/2203.01578) |
| CL-SLAM as re-reported by CoVIO | 4.37 / 0.51 | 4.30 / 1.01 | 2.53 / 0.63 | 2.10 / 0.83 | — | **11.18 / 1.74** | [CoVIO Tab. 1](https://arxiv.org/pdf/2303.10149) — **conflicts** with CL-SLAM's own 2.22 on seq 10 |
| CoVIO (Cityscapes, online, no LC) | 2.11 / 0.53 | 2.88 / 0.94 | 2.13 / 0.47 | 3.19 / 1.26 | — | 3.71 / 1.55 | [CoVIO Tab. 1](https://arxiv.org/pdf/2303.10149) |
| "Only source" (Cityscapes, no adaptation) | 28.94 | 46.13 | 49.57 | 37.75 | — | 30.91 | [CoVIO Tab. 1](https://arxiv.org/pdf/2303.10149) |
| Monodepth2+vel trained on KITTI {0,1,2,8,9} | 10.72 | 34.55 | 15.20 | 12.77 | — | 55.27 | [CL-SLAM Tab. 1](https://arxiv.org/pdf/2203.01578) |
| DeepSLAM (KITTI-trained) | 5.22 | 4.04 | 5.99 | 4.88 | — | 10.77 | [CL-SLAM Tab. 1](https://arxiv.org/pdf/2203.01578) |
| ORB-SLAM (GT median-scaled) | 0.62 | 2.51 | 7.80 | 1.53 | — | 2.96 | [CL-SLAM Tab. 1](https://arxiv.org/pdf/2203.01578) |
| Li et al. 2020 (KITTI 00-08 → 09/10 online) | — | — | — | — | 5.89 / 3.34 | 4.79 / 0.83 | [Li 2020 Tab. 1](https://arxiv.org/pdf/2005.06136) |
| Li et al. 2021 (Cityscapes → KITTI, online) | 1.22 / 0.27 | 1.07 / 0.44 | 1.02 / 0.41 | 2.06 / 1.18 | 1.87 / 0.46 | 1.93 / 0.30 | [Li 2021 Tab. 1](https://openaccess.thecvf.com/content/CVPR2021/papers/Li_Generalizing_to_the_Open_World_Deep_Visual_Odometry_With_Online_CVPR_2021_paper.pdf) |
| SOL-SLAM (DDAD → KITTI, online) | 1.42 / 0.11 | 2.29 / 0.14 | 4.66 / 0.11 | 3.22 / 0.11 | 1.98 / 0.12 | 1.07 / 0.13 | [SOL-SLAM Tab. I](https://arxiv.org/pdf/2504.11698) |
| SOL-SLAM w/o online learning | 2.43 / 0.16 | 3.22 / 0.17 | 6.71 / 0.32 | 4.14 / 0.14 | 1.99 / 0.45 | 2.81 / 0.18 | [SOL-SLAM Tab. I](https://arxiv.org/pdf/2504.11698) |

- Li 2021 on the remaining KITTI sequences (t_err): 00 1.32, 01 2.83, 02 1.42, 03 1.77, 08 1.50. DF-VO (KITTI-trained) gets 00 2.25, **01 66.98**, 02 3.60, 08 1.60. ORB-SLAM2 (LC) gets 00 2.35, 01 109.10, 08 9.41. Li 2021 aligns the full trajectory with a single scale factor rather than computing short-snippet ATE — [Li 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Li_Generalizing_to_the_Open_World_Deep_Visual_Odometry_With_Online_CVPR_2021_paper.pdf)
- SOL-SLAM 00-10 mean t_err/r_err: 2.64 / 0.20, against 3.75 / 0.29 without online learning, ORB-SLAM3 (mono) 11.2 / 0.21 and VINS (stereo) 8.67 / 0.22. Its "Adaptation" rows copy CL-SLAM (mean 4.90 incl. seq 10 = 11.2) and CoVIO (mean 2.80) from CoVIO's table — [SOL-SLAM Tab. I](https://arxiv.org/pdf/2504.11698)
- Units conflict: CoVIO's table header states r_err in °/m, while CL-SLAM states °/100 m for the same CL-SLAM numbers. CoVIO's label is probably a typo — [CoVIO](https://arxiv.org/pdf/2303.10149), [CL-SLAM](https://arxiv.org/pdf/2203.01578)
- Comparability caveat: CoVIO compares its no-loop-closure result to CL-SLAM's *with*-loop-closure numbers on 05-07 — [CoVIO Tab. 1 note](https://arxiv.org/pdf/2303.10149)

**Oxford RobotCar / multi-domain continual results**
- CL-SLAM, Cityscapes → KITTI 09 (k1) → RobotCar (r1) → KITTI 10 (k2) → RobotCar (r2), t_err %:
  - Cityscapes-only B_fixed: 130.74 (k1), 170.76 (r1), 164.77 (k2).
  - CL-SLAM: 2.50 (k1), 28.94 (r1), 4.85 (k2), 20.50 (r2).
  - Expert-only: 45.20 on k2. Generalizer-only: 8.48 on k2.
  - Adaptation quality AQ_trans: CL-SLAM 0.848, B_expert 0.831, B_general 0.787.
  
  Source: [CL-SLAM Tab. 2-3](https://arxiv.org/pdf/2203.01578)
- CoVIO on RobotCar r1 after Cityscapes: t_err 6.62 vs CL-SLAM 28.94. After ct→k9: 11.00 vs 30.13. On KITTI 09: CoVIO 3.89 vs CL-SLAM 2.50. AQ_trans 0.94 vs 0.85 — [CoVIO Tab. 3](https://arxiv.org/pdf/2303.10149)
- CoVIO sequential KITTI 04 → 05 → 06 → 07 → 10 (forward/backward transfer): after adapting to 10, t_err on 04/05/06/07/10 is 9.80 / 13.73 / 5.76 / 9.60 / 2.65, so forgetting of earlier sequences is visible — [CoVIO Tab. 2](https://arxiv.org/pdf/2303.10149)

**KITTI odometry, ATE (m), VGGT foundation-model online adaptation (2026)**

| Seq | VGGT raw (AdaVGGT protocol) | **AdaVGGT** | **VGGT-Long++** | VGGT-Long (DA3) | VGGT-Align | DPV-SLAM | Source |
|---|---|---|---|---|---|---|---|
| 00 | 7.55 | 2.71 | 4.50 | 5.13 | 7.74 | 113.19 | [AdaVGGT](https://arxiv.org/html/2612.03732v1), [VGGT-Long++](https://arxiv.org/html/2611.41137v1) |
| 01 | 69.09 | 35.49 | 34.14 | 78.76 | 65.11 | 16.76 | same |
| 02 | 41.72 | 6.32 | 20.04 | 35.64 | 47.04 | 113.06 | same |
| 03 | 5.83 | 1.80 | 1.49 | 5.38 | 5.12 | 2.44 | same |
| 04 | 1.08 | 0.92 | 0.50 | 3.18 | 2.55 | 0.99 | same |
| 05 | 4.68 | 1.89 | 3.09 | 3.04 | 4.97 | 59.42 | same |
| 06 | 5.49 | 1.57 | 3.91 | 2.83 | 4.21 | 53.32 | same |
| 07 | 2.22 | 1.35 | 3.32 | 2.32 | 4.48 | 18.90 | same |
| 08 | 32.86 | 6.09 | 22.39 | 26.55 | 43.98 | 110.36 | same |
| 09 | 17.92 | 6.50 | 12.09 | 8.86 | 23.11 | 74.60 | same |
| 10 | 10.61 | 3.04 | 10.53 | 13.42 | 11.66 | 13.74 | same |
| Mean | 18.09 | **6.15** | **10.55** | 16.83 | 19.99 | 52.43 | same |

- AdaVGGT's protocol: calibrated P2 intrinsics, and the raw and adapted runs share the same RANSAC/loop-closure stitcher. ATE is translation RMSE after full-sequence Sim(3) alignment — [AdaVGGT README](https://github.com/shaoyaoqw/AdaVGGT), [AdaVGGT HTML](https://arxiv.org/html/2612.03732v1)
- AdaVGGT's KITTI table also lists ORB-SLAM3 16.30, LDSO 22.43, DROID-SLAM 100.28, DPV-SLAM++ 25.75, VGGT-Long 26.36 / 22.72, TTT3R 184.18 and Scal3R 14.55. CUT3R and VGGT run OOM on most sequences — [AdaVGGT HTML](https://arxiv.org/html/2612.03732v1)
- AdaVGGT other datasets:
  - KITTI depth AbsRel 0.064 → 0.060.
  - VKITTI2 global ATE 1.19 → 1.11 and AbsRel 0.065 → 0.055.
  - ScanNet++ AbsRel 0.043 → 0.041.
  - 7Scenes AbsRel 0.073 → 0.067.
  
  Source: [AdaVGGT HTML](https://arxiv.org/html/2612.03732v1)
- VGGT-Long++ ablation (mean ATE, KITTI / Oxford Spires / VBR):
  - No adaptation losses: 15.40 / 2.05 / 3.81.
  - Consistency only: 10.71 / 1.37 / 4.01.
  - Full: 10.55 / 1.41 / 3.59.
  
  Online adaptation is the largest single KITTI gain in its ablation — [VGGT-Long++ Tab. 4](https://arxiv.org/html/2611.41137v1)
- VGGT-Long++ Oxford Spires / VBR means: 1.41 / 3.59, against AMB3R-SLAM 2.00 / 7.42, VGGT-Long (π³) 8.49 / 72.20 and DPVO 1.56 / 72.25 — [VGGT-Long++ Tab. 2](https://arxiv.org/html/2611.41137v1)

**Depth-only / indoor results of the SLAM-as-teacher methods**
- **Loo et al.** (TUM, ICL-NUIM, own TurtleBot Lab1/Lab2; no KITTI):
  - Depth accuracy (% pixels with relative error < 10%): pre-trained 19.795, CoMoDA 35.948, ours 41.293.
  - Against Luo et al. (CVD): 21.052 / 24.630 / 34.015.
  - Scale-invariant inverse-depth error (Lab1/Lab2): MiDaS v2.1 0.271/0.256, Monodepth2 pre-trained 0.401/0.399, adapted 0.235/0.219.
  - ATE average 0.141 → 0.134 with global BA; TUM seq2 0.029 → 0.011.
  
  Source: [ar5iv 2111.04096](https://ar5iv.labs.arxiv.org/html/2111.04096)
- **GeoRefine:**
  - EuRoC AbsRel, DPT → monocular refined: V1_01 0.140 → 0.050, V2_03 0.099 → 0.053.
  - EuRoC ATE: RAFT-SLAM mean 0.023, DROID-SLAM 0.022.
  - TUM RPE: mono 0.089 vs Li et al. 0.169.
  - ScanNet AbsRel: e.g. 0.080 → 0.050.
  - KITTI (appendix): Monodepth2 AbsRel 0.106 → 0.096. The authors say moving objects limit gains on KITTI.
  
  Source: [ar5iv 2205.01656](https://ar5iv.labs.arxiv.org/html/2205.01656)
- **SOL-SLAM depth AbsRel:**
  - KITTI, DDAD-pretrained: Bian et al. 0.223 → 0.168 and SC-DepthV3 0.254 → 0.196 with online learning.
  - TUM mean: SC-DepthV3 0.421 → 0.320.
  
  Source: [SOL-SLAM Tab. III-IV](https://arxiv.org/pdf/2504.11698)
- **SOL-SLAM TUM pose (Table II, RPE-style):** e.g. desk 0.096 vs Li et al. 0.158, and 0.119 without online learning. The Li et al. values match Li 2021's TUM RPE in m/s — [SOL-SLAM](https://arxiv.org/pdf/2504.11698), [Li 2021 Tab. 2](https://openaccess.thecvf.com/content/CVPR2021/papers/Li_Generalizing_to_the_Open_World_Deep_Visual_Odometry_With_Online_CVPR_2021_paper.pdf)
- **Li 2021, KITTI → TUM RPE (m/s):** e.g. fr2/desk 0.158 vs DF-VO 0.306. ORB-SLAM2 fails on 6 of 9 sequences — [Li 2021 Tab. 2](https://openaccess.thecvf.com/content/CVPR2021/papers/Li_Generalizing_to_the_Open_World_Deep_Visual_Odometry_With_Online_CVPR_2021_paper.pdf)
- **LPF (Zhang 2020), KITTI depth AbsRel, naive online vs LPF:**
  - vKITTI-pretrained: 0.2242 → 0.2033 and 0.1782 → 0.1528 (two base frameworks).
  - Cityscapes-pretrained: 0.2016 → 0.1751 and 0.1675 → 0.1383.
  
  Source: [Zhang 2020 Tab. 3](https://openaccess.thecvf.com/content_CVPR_2020/papers/Zhang_Online_Depth_Learning_Against_Forgetting_in_Monocular_Videos_CVPR_2020_paper.pdf)
- **CoMoDA:** KITTI Eigen train → test and KITTI → nuScenes (100+ videos of about 240 frames), depth only. 15× faster than test-time refinement (0.107 s vs about 1.6 s per frame) — [CoMoDA](https://openaccess.thecvf.com/content/WACV2021/papers/Kuznietsov_CoMoDA_Continuous_Monocular_Depth_Adaptation_Using_Past_Experiences_WACV_2021_paper.pdf)
- **LoRA3D:** Replica, TUM and Waymo Open (>160 scenes), "up to 88%" improvement in reconstruction, pose and NVS — [arXiv 2412.07746](https://arxiv.org/abs/2412.07746)

### Inferences
- **Metric mismatch.** Classic methods report t_err/r_err or RPE. Only AdaVGGT and VGGT-Long++ report Sim(3)-aligned ATE in metres on KITTI 00-10, the same protocol as ada-slam. Any comparison with CL-SLAM, CoVIO or SOL-SLAM needs t_err computed for ada-slam, or ATE re-computed for them by running their code.
- **Starting points differ by orders of magnitude.** CL-SLAM and CoVIO adapt from a Cityscapes-only Monodepth2 with 29-50% t_err. AdaVGGT starts from raw VGGT at 18.09 m mean ATE. ada-slam starts from a strong DROID-style tracker with a VGGT prior. Relative gains are therefore not comparable across these lines.
- **The AdaVGGT KITTI result contrasts with ada-slam's own KITTI null result** (VGGT prior inside HI-SLAM2: no gain on most KITTI sequences). One plausible reason is that AdaVGGT adapts the **camera-pose head** as well as depth, and VGGT itself is the tracker there. Its large gains are on 02/08/09, where chunk stitching drifts. In ada-slam, poses come from the DROID tracker, and the prior only affects JDSA scale. This is an inference, not tested.
- **None of the cited works uses RELLIS-3D, M2DGR or BotanicGarden.** Off-road, campus and garden results for any online depth adaptation method would be new.

### Gaps
- CoVIO/CL-SLAM ATE in metres (as opposed to t_err) is not reported in either paper.
- I did not read MADNet's numeric KITTI stereo tables (D1-all). Only the abstract/README claims (real-time, MAD partial updates) are recorded.
- AdaVGGT's appendix comparison to Test3R has no results (Test3R appears only in references/appendix text, per the fetch). Whether AdaVGGT compares against LoRA3D or MASt3R-SLAM was not found.
- VGGT-Long++ per-sequence Oxford Spires/VBR tables and its KITTI DROID-SLAM row were not extracted.
- Whether Li 2021, LPF, Loo or GeoRefine report anything beyond the numbers above (e.g. RobotCar) was not checked in their supplements.

## Q3. Which have public code that still runs, and could plausibly run on RELLIS-3D / M2DGR / BotanicGarden / KITTI with monocular RGB? What do they cost?

### Takeaway
Public code exists for:
- CL-SLAM + CoVIO (one repo, GPL-3.0, PyTorch 1.10 / Python 3.8, needs g2opy and a **speed signal**)
- CoDEPS, CoMoDA (PyTorch 1.3)
- MADNet (TensorFlow 1.10, stereo only)
- SOL-SLAM (no licence, conda env)
- **AdaVGGT** (PyTorch 2.8 / CUDA 12.8, no licence file, **peak about 26-40 GiB GPU memory**)
- **VGGT-Long++** (PyTorch 2.5.1 / cu118, 13.85 GiB peak on an RTX 4090, 28.86 FPS)
- Test3R and TTT3R

**No public code was found** for Li 2020, Li 2021, LPF (Zhang 2020), Loo et al., GeoRefine or LoRA3D.

The most practical to run *directly* on our monocular RGB sequences are **VGGT-Long++** (uncalibrated monocular RGB, fits a 24 GB 4090 by its own report) and **AdaVGGT** (memory must be cut to fit 24 GB). CL-SLAM/CoVIO can run on KITTI (they ship KITTI configs), but need per-frame vehicle speed for their velocity loss.

### Cited Findings

| Method | Repo | Licence | Framework / env | Last push; stars | Compute (paper) | Source |
|---|---|---|---|---|---|---|
| CL-SLAM + CoVIO | github.com/robot-learning-freiburg/CL-SLAM ("official implementation of ... Continual SLAM and CoVIO"; also in OpenDR) | GPL-3.0 | Python 3.8 conda; torch 1.10.0, torchvision 0.11.1, faiss-gpu; g2opy built from source; ROS/ROS2 for async CoVIO | 2025-03-06; 173 | CL-SLAM: TITAN X, c = 5 updates per frame, 192x640. CoVIO: buffer 100, batch 3, c = 5 | [GitHub API](https://api.github.com/repos/robot-learning-freiburg/CL-SLAM), [README](https://github.com/robot-learning-freiburg/CL-SLAM), [requirements.txt](https://raw.githubusercontent.com/robot-learning-freiburg/CL-SLAM/main/requirements.txt), [CL-SLAM PDF](https://arxiv.org/pdf/2203.01578), [CoVIO PDF](https://arxiv.org/pdf/2303.10149) |
| CoDEPS | github.com/robot-learning-freiburg/CoDEPS | GPL-3.0 | Python 3.8; Cityscapes-pretrained weights downloadable; configs for KITTI-360, SemKITTI-DVPS | 2025-03-06; 31 | — | [GitHub API](https://api.github.com/repos/robot-learning-freiburg/CoDEPS), [README](https://github.com/robot-learning-freiburg/CoDEPS) |
| CoMoDA | github.com/Yevkuzn/CoMoDA | NOASSERTION (custom) | "python 3 and pytorch 1.3 or compatible". Needs per-frame velocity files (`_kin.txt`), though it "is possible to run the adaptation without velocity supervision". Pre-generated replay list | 2021-02-12; 14 | 107 ms/frame on GTX 1080Ti | [GitHub API](https://api.github.com/repos/Yevkuzn/CoMoDA), [README](https://github.com/Yevkuzn/CoMoDA), [CoMoDA PDF](https://openaccess.thecvf.com/content/WACV2021/papers/Kuznietsov_CoMoDA_Continuous_Monocular_Depth_Adaptation_Using_Past_Experiences_WACV_2021_paper.pdf) |
| MADNet / MAD (+ TPAMI continual) | github.com/CVLAB-Unibo/Real-time-self-adaptive-deep-stereo | Apache-2.0 | python3 + **TensorFlow 1.10**; stereo input | 2023-03-24; 420 | Real time | [GitHub API](https://api.github.com/repos/CVLAB-Unibo/Real-time-self-adaptive-deep-stereo), [README](https://github.com/CVLAB-Unibo/Real-time-self-adaptive-deep-stereo) |
| SOL-SLAM | github.com/jixingwu/SOL-SLAM | none detected | conda `requirement.yml`. Online and offline learning modes; Monodepth2 / SC-DepthV3 in `libs/deep_models`. The paper uses ORB-SLAM3 | 2025-04-01; 7 | RTX 2080 + i7-9700 | [GitHub API](https://api.github.com/repos/jixingwu/SOL-SLAM), [README](https://github.com/jixingwu/SOL-SLAM), [paper](https://arxiv.org/pdf/2504.11698) |
| **AdaVGGT** | github.com/shaoyaoqw/AdaVGGT | none detected | Python 3.10+, **PyTorch 2.8 / CUDA 12.8**. Ships a **modified VGGT camera head** ("do not replace it with an unmodified public VGGT checkout"). Needs SAM3 sky masks + loop caches; KITTI launcher written for 8 GPUs | created 2026-10-04, pushed 2026-12-03; 7 | 0.41 s per update (amortised). **Peak allocated 26.42 GiB, reserved 39.64 GiB** (GPU model not stated). Total KITTI time 22,206 s | [GitHub API](https://api.github.com/repos/shaoyaoqw/AdaVGGT), [README](https://github.com/shaoyaoqw/AdaVGGT), [HTML](https://arxiv.org/html/2612.03732v1) |
| **VGGT-Long++** | github.com/ruixu15/vggt-long-plus-plus | NOASSERTION | Python 3.10, torch 2.5.1 + cu118, xformers. Plain image-folder CLI (`vggt-long-plus-plus --images ...`). Dataset prep for KITTI, Oxford Spires, VBR | created 2026-11-24, pushed 2026-12-01; 17 | Paper: 28.86 FPS, **13.85 GiB peak, single RTX 4090**. The README says "RTX 4090 GPU (48 GB VRAM)" | [GitHub API](https://api.github.com/repos/ruixu15/vggt-long-plus-plus), [README](https://github.com/ruixu15/vggt-long-plus-plus), [HTML](https://arxiv.org/html/2611.41137v1) |
| VGGT-Long (no adaptation; the base of ++) | github.com/DengKaiCQ/VGGT-Long | NOASSERTION | — | 2026-12-02; 917 | — | [GitHub API](https://api.github.com/repos/DengKaiCQ/VGGT-Long) |
| Test3R | github.com/nopQAQ/Test3R | NOASSERTION | — | 2025-06-17; 130 | "nearly cost-free" | [GitHub API](https://api.github.com/repos/nopQAQ/Test3R), [arXiv](https://arxiv.org/abs/2506.13750) |
| TTT3R | github.com/Inception3D/TTT3R | NOASSERTION | — | 2026-05-11; 744 | — | [GitHub API](https://api.github.com/repos/Inception3D/TTT3R), [arXiv](https://arxiv.org/abs/2509.26645) |
| ORB-SfMLearner | github.com/PeaceNeil/ORB-SfMLearner | GPL-3.0 | — | 2025-12-29; 12 | — | [GitHub API](https://api.github.com/repos/PeaceNeil/ORB-SfMLearner), [arXiv](https://arxiv.org/abs/2409.11692) |
| Re-Depth Anything | github.com/anantarb/Re-Depth-Anything | none detected | — | 2026-04-24; 12 | — | [GitHub API](https://api.github.com/repos/anantarb/Re-Depth-Anything) |
| SAGE (offline) | github.com/aim-uofa/SAGE | none detected | (no language detected, possibly a placeholder) | 2026-10-15; 5 | — | [GitHub API](https://api.github.com/repos/aim-uofa/SAGE) |
| Depth rescaling TTA | github.com/ENSTA-U2IS-AI/depth-rescaling | Apache-2.0 | — | 2025-11-28; 9 | — | [GitHub API](https://api.github.com/repos/ENSTA-U2IS-AI/depth-rescaling) |
| Spade-SLAM | "code will be made publicly available" at github.com/JulianPSchmitt/Spade-SLAM | — | — | — | — | [arXiv 2611.01937](https://arxiv.org/abs/2611.01937) |
| CVD (offline TTT) | github.com/facebookresearch/consistent_depth | MIT, **archived** | — | 2023-07-23; 1635 | — | [GitHub API](https://api.github.com/repos/facebookresearch/consistent_depth) |
| Robust CVD | github.com/facebookresearch/robust_cvd | NOASSERTION, **archived** | C++ | 2021-06-26; 309 | — | [GitHub API](https://api.github.com/repos/facebookresearch/robust_cvd) |
| Loo et al. | **No code release mentioned.** Built on SVO edgelet (github.com/HeYijia/svo_edgelet, GPL-2.0, last push 2021) | — | — | — | 250 ms/iteration, GTX 1070 | [ar5iv](https://ar5iv.labs.arxiv.org/html/2111.04096), [svo_edgelet API](https://api.github.com/repos/HeYijia/svo_edgelet) |
| GeoRefine | **No code release mentioned** (uses ROS + public RAFT weights) | — | — | — | about 11 fps total | [ar5iv](https://ar5iv.labs.arxiv.org/html/2205.01656) |
| Li 2020 / Li 2021 / LPF | **No repository URL in the papers** (only PyTorch links) | — | — | — | Li 2020: 32 FPS on 1080Ti. Li 2021: 2080Ti, 2 iterations per step | [Li 2020](https://arxiv.org/pdf/2005.06136), [Li 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Li_Generalizing_to_the_Open_World_Deep_Visual_Odometry_With_Online_CVPR_2021_paper.pdf), [LPF](https://openaccess.thecvf.com/content_CVPR_2020/papers/Zhang_Online_Depth_Learning_Against_Forgetting_in_Monocular_Videos_CVPR_2020_paper.pdf) |
| LoRA3D | No official repo found by a GitHub repository search for "LoRA3D" | — | — | — | about 5 min per scene, 1 GPU, 18 MB adapter | [arXiv](https://arxiv.org/abs/2412.07746) |
| Non-adaptive context repos | DeepV2D (BSD-3, last push 2020-10, 680 stars); DF-VO (MIT, 2023-11, 615); DeepFactors (C++, NOASSERTION, 2022-10, 641); TANDEM (C++, no licence, 2022-12, 951); HI-SLAM2 (BSD-3, 2026-10, 277) | | | | | [DeepV2D](https://api.github.com/repos/princeton-vl/DeepV2D), [DF-VO](https://api.github.com/repos/Huangying-Zhan/DF-VO), [DeepFactors](https://api.github.com/repos/jczarnowski/DeepFactors), [TANDEM](https://api.github.com/repos/tum-vision/tandem), [HI-SLAM2](https://api.github.com/repos/Willyzw/HI-SLAM2) |

- CL-SLAM omits KITTI seq 03 because its IMU data "has not been released". The velocity loss therefore makes the method depend on a speed sensor — [CL-SLAM PDF](https://arxiv.org/pdf/2203.01578)
- CoVIO's asynchronous learner drops images when an update takes longer than the frame interval. Weights are transferred to the predictor after a set number of cycles — [CoVIO PDF](https://arxiv.org/pdf/2303.10149)

### Inferences
- **Running directly on our sequences.** Judgements per method:
  - **VGGT-Long++: high feasibility.**
    - It takes an image folder of uncalibrated monocular RGB.
    - By its own report it fits in about 14 GiB on a 4090.
    - It contains an online-adaptation switch, so its ablation (adaptation on vs off) is a ready-made "foundation-model online adaptation" baseline on RELLIS, M2DGR, BotanicGarden and KITTI.
    - It is not a DROID/HI-SLAM tracker. The comparison is system-level, not "same tracker, different adaptation".
    - The torch 2.5.1/cu118 pin conflicts with the CUDA 13 / PyTorch 2.9 env, so a separate venv is needed. cu118 wheels should still run on the 580 driver: inference, not tested.
  - **AdaVGGT: medium feasibility.**
    - The code is public and KITTI-ready.
    - Its reported peak allocation (26.42 GiB) exceeds a 24 GB 4090 that is also shared. A smaller window (e.g. w = 30, as it uses for ScanNet++) or fewer frames per chunk would probably be needed, which changes the method.
    - It needs SAM3 sky masks and loop caches.
    - It ships a modified VGGT, so it cannot just be dropped into ada-slam's VGGT.
  - **CL-SLAM / CoVIO: medium on KITTI, low elsewhere.**
    - The PyTorch 1.10 / Python 3.8 stack is old but installable in a separate venv. Whether CUDA 13 / sm_89 works with torch 1.10 wheels is doubtful: those wheels target CUDA ≤ 11.3, so sm_89 support is uncertain.
    - They need per-frame speed (CL-SLAM drops KITTI 03 for lack of IMU). On RELLIS/M2DGR/BotanicGarden a speed signal would have to come from GNSS/IMU/wheel odometry, which is an extra sensor ada-slam does not use. That makes the comparison not purely monocular.
    - Their self-supervised Monodepth2 VO at 192x640 is a much weaker base system than HI-SLAM2.
  - **SOL-SLAM: low-medium.**
    - Code exists, but there is no licence, no README detail on ORB-SLAM3 build/versions, a DDAD-pretrained checkpoint is needed, and semantic segmentation is needed.
    - It is a pseudo-RGB-D ORB-SLAM3 system, not a dense tracker.
  - **CoMoDA, MADNet: not meaningful to run.** They are depth-only, and MADNet is stereo on TensorFlow 1.x.
  - **Loo, GeoRefine, Li 2020/2021, LPF, LoRA3D:** cannot be run (no code).
- **Re-implementing their adaptation strategy inside ada-slam.** Most strategies are cheap to graft onto the existing VGGT-LoRA trainer because HI-SLAM2 already provides poses, keyframes and refined depth:
  1. **AdaVGGT-style loss** (photometric reprojection SSIM + L1 + cross-frame depth consistency with HI-SLAM2 poses, LoRA on depth head only) in place of ada-slam's gauge-normalised depth-L1 on SLAM depth. This isolates "self-supervised photometric vs SLAM-pseudo-depth" with the same model and schedule.
  2. **CL-SLAM/CoVIO-style schedule**: update on every keyframe (c steps each) with a fixed-size diversity replay buffer (cosine similarity on VGGT features, θ = 0.95, |B| = 100). This isolates ada-slam's sparse unit schedule against dense continual updates. The expert/generalizer dual copy would double the LoRA memory only (rank-8 adapters are small), but VGGT forward/backward passes would also double.
  3. **Loo-style**: latest keyframe + 1 random old keyframe per step + EWC on LoRA weights, with photometric + sparse-depth losses.
  4. **GeoRefine-style**: keyframe queue of 11, 3 steps per keyframe, photometric + SLAM-depth + consistency losses.
  5. **SOL-SLAM-style**: ‖1/D − 1/D_target‖₁ on SLAM-derived depth with a stop-learning rule (EMA loss-variance plateau). This is closest to ada-slam already, so it serves as a "naive always-on until convergence" schedule baseline.
  6. **CoMoDA-style replay of source data** is not directly reproducible, because VGGT's training data is not replayed in ada-slam. Replaying early-route frames is the nearest proxy, and ada-slam's anchor replay already does that.

### Gaps
- I did not install or test any repository. "Still runs" is judged from READMEs and dependency pins only.
- AdaVGGT's GPU model is not stated in the text read, so its memory figure may be inflated by caching choices (its README says it "caches frozen aggregator features").
- I did not verify whether the CL-SLAM repo ships pretrained Cityscapes weights, or whether its dataloaders accept datasets other than Cityscapes/KITTI/RobotCar.
- VGGT-Long++'s README says the 4090 has "48 GB VRAM", which conflicts with a standard 24 GB 4090. The paper's 13.85 GiB peak suggests 24 GB suffices, but this is unverified.
- The licences of AdaVGGT and SOL-SLAM are undeclared (no licence file detected). Reuse terms are unclear.

## Q4. Which would be the most meaningful baseline for ada-slam, and why?

### Takeaway
Ranked by closeness of model, supervision and online setting:
1. **AdaVGGT** (arXiv, 2 Dec 2026). It is the same foundation model (VGGT) with the same adapter type and rank (LoRA r = 8), online and GT-free. It differs in supervision (photometric + depth consistency vs SLAM-refined depth), what adapts (depth *and* pose heads), and schedule (every chunk, 70 steps, no replay vs sparse units with replay). It is the most meaningful comparison, both as an external system on KITTI (published numbers exist) and as an in-pipeline loss ablation.
2. **VGGT-Long++** (30 Nov 2026). It is the most practical external baseline to *run* on RELLIS/M2DGR/BotanicGarden. It has an adaptation on/off ablation and fits a 4090.
3. **SOL-SLAM** (IEEE TIM 2025). It is the closest *classic* method in supervision: a SLAM-derived depth pseudo-label, L1 on inverse depth, low-rank refiners, a frozen backbone and a stop rule.
4. **CL-SLAM / CoVIO**. They are the canonical "continual SLAM" baselines that reviewers in this line will expect. They are best cited with their KITTI t_err and their replay-buffer schedule re-implemented inside ada-slam, not run as systems.
5. **Loo et al. / GeoRefine**. These are the original "SLAM as teacher for depth CNN" papers (EWC + replay; sparse map points + photometric). They should be cited and their strategy re-implemented, since no code exists.

### Cited Findings
- AdaVGGT: frozen VGGT backbone, rank-8 LoRA in depth and camera heads, photometric + depth-consistency supervision, chunk-sequential with carried-over Adam state, KITTI mean ATE 18.09 → 6.15 m — [AdaVGGT HTML](https://arxiv.org/html/2612.03732v1), [abs](https://arxiv.org/abs/2612.03732)
- VGGT-Long++: rank-64 LoRA in global-attention blocks 10-15, consistency + epipolar supervision, KITTI 15.40 → 10.55 m with adaptation, 13.85 GiB on an RTX 4090, monocular uncalibrated RGB input — [VGGT-Long++ HTML](https://arxiv.org/html/2611.41137v1), [README](https://github.com/ruixu15/vggt-long-plus-plus)
- SOL-SLAM: frozen DepthNet + low-rank refiners, L1 inverse-depth loss against densified ORB-SLAM3 sparse depth, stop-learning rule, KITTI mean t_err 3.75 → 2.64 with online learning — [SOL-SLAM PDF](https://arxiv.org/pdf/2504.11698)
- CL-SLAM: dual expert/generalizer network with a replay buffer, velocity supervision, KITTI and RobotCar continual protocol — [CL-SLAM PDF](https://arxiv.org/pdf/2203.01578). CoVIO: diversity replay buffer (|B| = 100), decoder-only updates — [CoVIO PDF](https://arxiv.org/pdf/2303.10149)
- Loo et al.: SVO keyframes, latest + 1 replayed keyframe, EWC, photometric + sparse-depth loss — [ar5iv](https://ar5iv.labs.arxiv.org/html/2111.04096). GeoRefine: RAFT-SLAM poses + sparse map points + photometric, DPT encoder updated — [ar5iv](https://ar5iv.labs.arxiv.org/html/2205.01656)
- LoRA3D also builds pseudo-labels from the model's own globally aligned predictions and trains LoRA, but per scene (about 5 min) rather than streaming — [arXiv 2412.07746](https://arxiv.org/abs/2412.07746)

### Inferences
- **Novelty positioning relative to the closest works.** As far as these searches show, ada-slam is the only method that does all of the following together:
  - (i) uses a *dense, BA-refined* depth from the SLAM back end (HI-SLAM2, with a lag of 45 keyframes) as the regression target;
  - (ii) gauge-normalises that target to the map's drifting scale;
  - (iii) feeds the adapted prior back into the tracker's *scale alignment* (JDSA) rather than into the poses directly;
  - (iv) trains *sparsely*, with event-triggered units (domain, anchor, turn) plus replay and quality gates.
  
  AdaVGGT and VGGT-Long++ adapt VGGT online but use photometric or epipolar/consistency self-supervision, adapt pose prediction too, and update on every chunk. SOL-SLAM uses SLAM depth as its target but with a small CNN, sparse ORB-SLAM3 points and no gauge handling.
- **Recommended baseline set for a paper:**
  - (a) **Frozen VGGT** and **frozen Omnidata**, which ada-slam already has.
  - (b) **An in-pipeline "AdaVGGT loss" arm**: photometric + depth consistency with HI-SLAM2 poses, LoRA r = 8, same schedule. This tests the supervision choice.
  - (c) **An in-pipeline "dense continual" arm**: every keyframe, CoVIO diversity buffer, no gates. This tests the sparse schedule and corresponds to CL-SLAM/CoVIO/GeoRefine-style schedules. ada-slam's earlier "full adaptation" arms may already approximate it.
  - (d) **VGGT-Long++ with adaptation on and off**, run as an external system on the same sequences, to show where a VGGT-only pipeline stands.
  - (e) Optionally, **AdaVGGT run on KITTI** if memory permits, or its published KITTI numbers quoted with the protocol caveat (calibrated intrinsics + loop closure).
- **Why not CL-SLAM/CoVIO as the main baseline.**
  - Their base VO (Cityscapes Monodepth2 + PoseNet) is far weaker than HI-SLAM2.
  - They need a speed sensor.
  - Their metric is t_err.
  
  Running them would mostly show the tracker gap, not the value of the adaptation strategy. Their *strategy* belongs in (c).
- **Caveat on KITTI.** AdaVGGT's large KITTI gains suggest reviewers may ask why ada-slam gains little on KITTI. The likely answer is that the pose source differs (DROID tracker vs VGGT camera head) and that VGGT was trained on Virtual KITTI, but this should be checked, e.g. by running the AdaVGGT-loss arm on KITTI.

### Gaps
- No head-to-head comparison exists between SLAM-pseudo-depth supervision and photometric self-supervision for adapting the *same* foundation model. That comparison is exactly the proposed arm (b), and no published evidence predicts its outcome.
- AdaVGGT and VGGT-Long++ appeared days before this note (30 Nov and 2 Dec 2026). They are unreviewed preprints, and their numbers may change in later versions.
- I could not confirm whether VGGT-Long++'s adaptation can be switched off from its CLI without code changes. Its paper ablation implies it can, but the README text read did not show a flag.
