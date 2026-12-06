# Non-adaptive ways to fix monocular scale drift with depth / 3D foundation-model priors (2023-2026), as baselines for ada-slam

Scope note: researched 2026-12-04 from arXiv HTML pages, project pages, GitHub READMEs and the GitHub API. Nothing large was downloaded. "ATE" means RMSE in metres after Sim(3) alignment unless stated otherwise. TL = tracking lost, OOM = out of memory, "LC" = loop closure. Licence and last-push dates come from the GitHub API on 2026-12-04. The starting point was `research_notes/Candidate datasets for depth adaptation/prior_work_benchmarks.md`; every number reused from it was re-checked against a source fetched today, or else it is cited to the paper it came from.

**Important finding up front:** two of the "VGGT-family" systems the brief lists as non-adaptive actually adapt the model at test time. **VGGT-Align** (ACM MM '26) runs LayerNorm test-time adaptation per chunk. **VGGT-Long++** (arXiv 30 Nov 2026) adds "camera-guided online adaptation". Both are direct competitors to ada-slam's claim, not non-adaptive baselines (see Q1, family H).

## Q1. What are the current non-adaptive foundation-prior SLAM/VO systems, how do they use the prior, and what do they report on KITTI and other outdoor data?

### Takeaway
The 2023-2026 non-adaptive systems fall into seven families. The ones that most directly answer "why not use a metric prior?" are the **frozen metric depth inside a DROID/DPVO-style BA** family:
- **DROID+Metric3D:** KITTI ATE 100.28 → 21.26 m, and t_rel on 00 from 33.9 % → 1.44 %.
- **ViPE / MetricTrail:** Apache-2.0 code with a long-sequence mode.
- **RoMeO:** KITTI ATE 3.81 m without scale alignment.
- **Scalix:** Metric3Dv2 plus learned scale uncertainty in an OKVIS2-style backend. Best KITTI average found: 4.60 m (3.87 m with full BA). No code.

The chunked 3D-foundation-model family (VGGT-Long, Pi-Long, DA3-Long, VGGT-Motion, AMB3R-SLAM) reaches KITTI averages of 13-28 m. Feed-forward SLAM (MASt3R-SLAM, VGGT-SLAM 1/2) breaks on KITTI.

**No paper in any family runs HI-SLAM2, Splat-SLAM or GLORIE-SLAM outdoors.** The relative-prior "scale-and-shift alignment" family (HI-SLAM v1, GLORIE-SLAM, Splat-SLAM, DROID-Splat) is evaluated indoors only, and Splat-SLAM and MonoGS crash on KITTI.

### Cited Findings

#### A. Frozen metric depth used inside a DROID/DPVO-style bundle adjustment (closest to ada-slam's unpublished `ba_prior`)

- **DROID-SLAM + Metric3D v2 (Metric3D v2 paper, T-PAMI line, arXiv 2404.15506)**
  - Setup: per-frame metric depth is "naively" fed into DROID-SLAM "without any tuning".
  - KITTI t_rel (%) / r_rel (°/100 m), DROID-SLAM → DROID+Metric3Dv2:
    - 00: 33.9 → 1.44 (r_rel 0.29 → 0.37)
    - 02: 34.88 → 2.64
    - 05: 23.4 → 1.44
    - 06: 17.2 → 0.6
    - 08: 39.6 → 2.2
    - 09: 21.7 → 1.63
    - 10: 7.0 → 2.73
  - Rotational drift is mixed (worse on 00).
  - ETH3D average trajectory error drops, e.g. 4.7 → 1.5 on the "Einstein/global" scene and 5.64 → 4.03 on "sfm_house_loop". DROID with GT depth gets 0.7 / 0.96. Indoor gains are smaller than on KITTI.
  - The page does not state whether DROID ran in RGB-D mode, nor which Metric3Dv2 size was used.
  - Model sizes: ViT-S 22M, ViT-L 306M, ViT-giant 1011M parameters.
  - Sources: [Metric3D v2 arXiv HTML](https://arxiv.org/html/2404.15506v2); code [YvanYin/Metric3D](https://github.com/YvanYin/Metric3D) (BSD-2-Clause, last push 2025-03-13).
- **DROID+M3D re-run by Scalix authors (KITTI ATE, m, Sim(3))**
  - Per sequence: 00 12.84, 01 150.44, 02 20.03, 03 2.08, 04 0.83, 05 7.78, 06 3.19, 07 18.32, 08 9.73, 09 3.76, 10 4.83.
  - Average 21.26, against DROID-SLAM's 100.28.
  - Under SE(3) (metric, no scale fit) the average is 51.06, with 01 at 430.75. Excluding failures it is 12.07.
  - Scalix reports that DROID+M3D is worse than plain DROID-SLAM indoors (search snippet of the same paper).
  - Sources: [Scalix HTML](https://arxiv.org/html/2608.17553); indoor claim via [Scalix PDF](https://arxiv.org/pdf/2608.17553).
- **ViPE: Video Pose Engine (NVIDIA, arXiv 2508.10934, 12 Aug 2025)**
  - Architecture: a DROID-SLAM-style keyframe BA (DROID flow term and network) plus a metric-depth regularisation term e_depth. The term pulls each keyframe depth toward a Metric3Dv2, UniDepthV2 or UniK3D prior, weighted by an uncertainty mask. Priors are re-predicted after intrinsics are optimised.
  - Afterwards, Video Depth Anything depth is affine-aligned to the BA depth per frame.
  - No test-time training.
  - Reported pose ATE: KITTI 9.2 m vs MASt3R-SLAM 122.2 (21.3 on keyframes), VGGT 23.8, MegaSaM 25.4. TUM fr1 3.6 cm vs DROID-SLAM 4.4 cm.
  - Speed: 3-5 FPS at 640x480 on an RTX 5090.
  - Source: [ViPE arXiv HTML](https://arxiv.org/html/2508.10934)
  - Code [nv-tlabs/vipe](https://github.com/nv-tlabs/vipe): Apache-2.0, last push 2026-11-24, about 2.2k stars. README changelog:
    - 2026/09: a `pose_only_long` pipeline "for arbitrarily long videos, with GPU/CPU memory bounded by a sliding keyframe window"; default keyframe prior MoGe-2.
    - 2026/01: Depth Anything 3 integration.
    - 2026/11: Depth Pro 2 support and "ViPE-Long" / MetricTrail.
    - Installs with `uv`.
    - Source: [ViPE README](https://raw.githubusercontent.com/nv-tlabs/vipe/HEAD/README.md)
- **MetricTrail (NVIDIA whitepaper 2026; code inside ViPE)**
  - Architecture: a DPVO-based streaming system. Metric predictions initialise patch depths and "remain as soft constraints" in optimisation. No long-sequence training; no test-time training.
  - Evaluated on KITTI, Oxford Spires and VBR. Only Oxford Spires numbers are exposed as text: MetricTrail 5.71 m vs LingBot-Map 27.27 m — [project page](https://research.nvidia.com/labs/sil/projects/metrictrail/)
  - MetricTrail weights are to be released on Hugging Face under the NVIDIA One-Way **Non-commercial** licence ("release planned") — [ViPE README](https://raw.githubusercontent.com/nv-tlabs/vipe/HEAD/README.md)
- **RoMeO: Robust Metric Visual Odometry (Intel Labs et al., arXiv 2412.11530 v3, Apr 2025)**
  - Architecture: a DPVO/DROID-style VO. Each new frame's depth is initialised from a monocular metric depth model (DPT-Hybrid main; DepthAnythingV2 and Metric3Dv2 ablated). A BA depth term (λ = 0.05) is **gated on/off** by photometric error. An MVS prior (MaGNet) is added.
  - The flow network is fine-tuned offline on TartanAir; there is no test-time training.
  - KITTI average RTE / ATE (ATE *without* scale alignment): RoMeO 2.71 / 3.81 vs DPVO 46.04 / 140.28 vs DROID-VO 47.53 / 137.33.
  - **4Seasons: RoMeO RTE 19.59 is *worse* than DPVO 9.95** (ATE 42.56 vs 141.36).
  - Speed: 3.54 FPS on KITTI (RTX 3090).
  - Code repo [Junda24/RoMeO](https://github.com/Junda24/RoMeO); the paper says "will be released upon acceptance".
  - Source: [RoMeO HTML](https://arxiv.org/html/2412.11530)
- **SG-Init: Self-Supervised Geometry-Guided Initialization (Toyota, IROS 2025, arXiv 2406.00929)**
  - Architecture: frozen LeReS / Omnidata teachers train a ResNet18 DepthNet + PoseNet **offline on KITTI 00-08**. These initialise DROID-SLAM's first keyframes; the DROID weights stay off-the-shelf.
  - KITTI ATE: 09 8.37 / 10 9.76 vs DROID-SLAM 77.73 / 15.87.
  - DDAD ATE: 0.451 vs DROID-SLAM 6.007.
  - Cost: 0.32 s/frame, 10.1 GB (RTX A6000).
  - No code link (project page only).
  - Source: [SG-Init HTML](https://arxiv.org/html/2406.00929v2)
- **MegaSaM (Google/Cornell/Berkeley, arXiv 2412.04463, CVPR 2025)**
  - Architecture: disparity is initialised from DepthAnything aligned to UniDepth (per-video scale/shift); focal comes from the UniDepth median. A mono-disparity regulariser is switched on by the Hessian when parallax is weak.
  - Tested on 20-600-frame videos, about 1 s/frame tracking.
  - Waymo average ATE 2.776 (in SCE-SLAM's table).
  - Sources: [MegaSaM HTML](https://arxiv.org/html/2412.04463v2); [SCE-SLAM](https://arxiv.org/html/2601.09665); code [mega-sam/mega-sam](https://github.com/mega-sam/mega-sam) (Apache-2.0, last push 2026-01-05).
- **DropD-SLAM (TUM, arXiv 2510.06216, Oct 2025)**
  - Architecture: UniDepthV2 / DepthAnythingV2 depth at Key.Net keypoints, fed to **unmodified ORB-SLAM3 RGB-D**. Depth enters BA as a fixed unary prior; there is no uncertainty modelling. DepthPro, Metric3Dv2 and VideoDepthAnything are ablated; range clipping is most stable.
  - Evaluated on TUM only: 7.4 cm static mean vs MASt3R-SLAM 3.0 and DROID-SLAM 3.8.
  - 22 FPS on an RTX 4090.
  - No code link.
  - This is the closest thing found to a published "UniDepth + ORB-SLAM3" system — [DropD-SLAM HTML](https://arxiv.org/html/2510.06216v1)
  - No peer-reviewed UniDepth + ORB-SLAM3 KITTI evaluation was found. A community fork, ORB_SLAM3_Monodepth, feeds learned metric depth into ORB-SLAM3 — [GitHub](https://github.com/jan9419/ORB_SLAM3_Monodepth)
- **PRISM-SLAM (KakaoMobility, arXiv 2605.19257 v5, Nov 2026)**
  - Architecture: Depth Anything 3 metric depth enters as a Plücker ray-distance factor with an uncertainty proxy. Per-frame scale is estimated by log-domain WLS plus a 1-D Kalman filter, inside an ORB tracker.
  - KITTI evaluated only on the first 500 frames of 03 (SE(3) ATE 4.30 m).
  - No code link — [PRISM-SLAM HTML](https://arxiv.org/html/2605.19257)
- **MTDv2 / "Midas Touch for Metric Depth" (arXiv 2610.16749, Oct 2026)**
  - Reports that DROID-SLAM with MTDv2 depth reduces average ATE on KITTI 07-10 by 66.2 % vs RGB-only. This is from a search snippet only; the PDF text was not extractable — [arXiv 2610.16749](https://arxiv.org/pdf/2610.16749)

#### B. Relative (affine-invariant) prior with per-keyframe scale/shift alignment (same family as HI-SLAM2 JDSA)

- **HI-SLAM v1 (RA-L 2024, arXiv 2310.04787)**
  - JDSA estimates a per-keyframe scale s_i and offset o_i for the Omnidata prior, with poses fixed, alternating with BA.
  - Datasets: Replica, ScanNet, NICE-SLAM Apartment (all indoor). About 25 / 15 FPS on an RTX 4090.
  - HI-SLAM2 replaced the per-frame scale/offset with the 2x2 scale grid described in the brief.
  - Source: [HI-SLAM HTML](https://arxiv.org/html/2310.04787v2)
  - HI-SLAM2 code [Willyzw/HI-SLAM2](https://github.com/Willyzw/HI-SLAM2) (BSD-3, last push 2026-10-15)
- **GLORIE-SLAM (arXiv 2403.19549, 3DV 2025 per common citation; the page lists no venue)**
  - DSPO (disparity, scale and pose optimisation) alternates with DBA. A per-keyframe Omnidata scale θ and shift γ are fit on low-error disparities; high-error disparities are regularised toward the prior. The first two keyframe poses are fixed "to prevent global scale drift".
  - The neural point cloud is re-anchored on pose/depth updates.
  - Indoor only (Replica, TUM, ScanNet). 15.22 GiB and 0.23 FPS on Replica (RTX 3090).
  - Source: [GLORIE-SLAM HTML](https://arxiv.org/html/2403.19549)
  - Code [zhangganlin/GlORIE-SLAM](https://github.com/zhangganlin/GlORIE-SLAM) (Apache-2.0, last push 2025-08-01)
- **Splat-SLAM (Google/ETH, arXiv 2405.16544)**
  - Same DSPO with per-keyframe scale θ_i and shift γ_i on an Omnidata relative prior. Gaussians are deformed along the optical axis when keyframe depth changes. Depth Anything was "marginally worse".
  - Indoor only. 17.57 GiB, 1.24 FPS on Replica.
  - Sources: [Splat-SLAM HTML](https://arxiv.org/html/2405.16544v1); code [google-research/Splat-SLAM](https://github.com/google-research/Splat-SLAM) (Apache-2.0, last push 2025-01-05)
  - On KITTI, as run by GigaSLAM:
    - 00 83.07×, 03 3.40, 04 1.72, 05 33.01×, 06 130.75, 07 14.35, 08 52.07×, 09 27.42×, 10 63.55; 01 and 02 failed.
    - × = tracking-only values from crashed runs.
    - MonoGS fails on 9 of 11 sequences.
    - Source: [GigaSLAM HTML](https://arxiv.org/html/2503.08071)
- **DROID-Splat (Heidelberg, arXiv 2411.17660)**
  - "Pseudo-RGBD" mode: Metric3D, ZoeDepth, DepthAnything or Lotus depth is a regularisation target, with per-frame scale and offset optimised by block-coordinate descent.
  - Findings:
    - Temporal consistency of the prior matters more than single-image accuracy.
    - Diffusion depth (Lotus) has "strong scale differences across a video" and gave no SLAM gain.
    - Metric3D was chosen as the most temporally consistent prior.
  - Indoor only. TUM ATE is almost identical across Metric3D / Zoe / DA (1.93 / 1.97 / 1.91).
  - Source: [DROID-Splat HTML](https://arxiv.org/html/2411.17660)
  - Code [ChenHoy/DROID-Splat](https://github.com/ChenHoy/DROID-Splat); licence not checked because of the GitHub rate limit.

#### C. Probabilistic scale / uncertainty-aware use of a metric prior

- **Scalix (TUM SRL / Leutenegger group, arXiv 2608.17553, 18 Aug 2026)**
  - Prior: Metric3Dv2-S, **frozen**, plus trained heads for per-frame global-scale uncertainty and per-pixel depth uncertainty. The heads were trained on ScanNet + Waymo in about one day on an L40s.
  - Backend: scale is a state with a prior toward 1.0; a depth factor ties landmark depth to predicted depth / scale.
  - Tracker: OKVIS2-based with BRISK + DBoW2. **Not DROID.**
  - KITTI ATE Sim(3), w/o BA: 00 2.85, 01 10.72, 02 15.04, 03 1.90, 04 1.04, 05 1.84, 06 1.62, 07 0.91, 08 7.30, 09 4.76, 10 2.57; **avg 4.60**. Full BA avg 3.87.
  - SE(3) avg 7.19 (7.22 with BA).
  - Ablations: without scale optimisation the avg is 12.78 (Sim(3)) / 58.01 (SE(3)). The "direct" uncertainty variant gives 10.18 / 62.67.
  - No other outdoor dataset. No prior-model ablation.
  - Timing (i7 + RTX 3080): 79 ms network, 59 ms backend.
  - **No code** ("upon acceptance").
  - Source: [Scalix HTML](https://arxiv.org/html/2608.17553)

#### D. Chunked 3D foundation model + Sim(3)/SE(3) chunk alignment (+ loop closure)

- **VGGT-Long (ICRA 2026, arXiv 2507.16443)**
  - Method: VGGT-1B chunks, IRLS Sim(3) overlap alignment, loop closure. Calibration-free, no retraining.
  - KITTI avg 26.36 (chunk 60) / 22.72 (chunk 90) in its own paper, versus 27.64 / 28.38 / 29.41 / 25.94 when re-run by others.
  - Waymo 1.996.
  - On 4Seasons / Complex Urban / A2D2: 280.25 m (7.16 %) / 475.59 m (8.20 %) / 182.93 m (5.69 %), from VGGT-Motion.
  - Sources: [VGGT-Long v2](https://arxiv.org/html/2507.16443v2); [Scalix](https://arxiv.org/html/2608.17553); [VGGT-Motion](https://arxiv.org/html/2602.05508v1); [VGGT-Align](https://arxiv.org/html/2608.15260); [AMB3R-SLAM](https://arxiv.org/html/2609.19518)
  - Code [DengKaiCQ/VGGT-Long](https://github.com/DengKaiCQ/VGGT-Long): **VGGT License** (non-commercial weights; a commercial VGGT-1B checkpoint exists). Last push 2026-12-02. Runs in pure Python on an RTX 4090 24 GB.
  - Disk: "approximately 50GiB for 4500-frame KITTI 00", with intermediates stored on disk.
  - Since Dec 2025 the repo supports VGGT, Pi3 and MapAnything backbones. "Map-Long" uses MapAnything's metric output with SE(3) alignment.
  - The README warns that dense, low-motion input increases drift and suggests subsampling to about 1 fps.
  - Source: [VGGT-Long README](https://raw.githubusercontent.com/DengKaiCQ/VGGT-Long/HEAD/README.md)
- **Pi-Long / DA3-Streaming / π³-Long / DA3-Long**
  - The same framework with the π³ or Depth Anything 3 backbone.
  - Pi-Long runs at about 8 FPS on KITTI at 504x154 and has no dedicated paper — [Pi-Long README](https://raw.githubusercontent.com/DengKaiCQ/Pi-Long/HEAD/README.md)
  - DA3-Streaming has been in the DA3 repo since Nov 2025 — [DA3-Streaming README](https://raw.githubusercontent.com/ByteDance-Seed/Depth-Anything-3/HEAD/da3_streaming/README.md); DA3 is Apache-2.0 ([GitHub](https://github.com/ByteDance-Seed/Depth-Anything-3)).
  - KITTI averages from AMB3R-SLAM's table: **π³-Long 21.17, DA3-Long 16.83**, VGGT-Long 25.94 — [AMB3R-SLAM](https://arxiv.org/html/2609.19518)
  - Pi3 is BSD-3 ([GitHub](https://github.com/yyfz/Pi3)); MapAnything is Apache-2.0 ([GitHub](https://github.com/facebookresearch/map-anything)).
- **VGGT-Motion (HUST/NTU, arXiv 2602.05508, Feb 2026)**
  - Method: motion-aware submaps (static / turning / linear by optical flow; turns kept whole), anchor-pixel Sim(3) registration, SALAD loop anchors, Sim(3) pose graph.
  - KITTI avg 24.17 (00 6.79, 01 83.29, 02 66.48, 08 39.93).
  - Waymo 1.59.
  - **4Seasons 12.22 m (0.32 %), Complex Urban 35.48 m (0.58 %), A2D2 29.80 m (0.93 %)**, with average frame counts of 18,880 / 12,539 / 24,841.
  - Hardware: RTX 3090. **No code.**
  - Source: [VGGT-Motion HTML](https://arxiv.org/html/2602.05508v1)
- **AMB3R-SLAM (UCL, arXiv 2609.19518, Sep 2026)**
  - Method: a DA3-Small front end with a robust scale solver, a DA3-giant backend for overlapping submaps, a Sim(3) pose graph (no BA), and DBoW2 loops verified by 3D occupancy.
  - KITTI mono avg 13.11 (00 3.67, 01 55.91, 02 31.55, 08 23.56); stereo 12.15.
  - Other datasets: VBR 7.42, Oxford Spires 2.32.
  - Monocular runtime: 10-17.6 FPS, **10-14 GB peak on an RTX 4090**.
  - No code link (project page only).
  - The same table gives a KITTI average for every comparison system: Scal3R 14.55 and Glob3R 13.21 (both offline), LingBot-Map 28.63, LoGeR 18.65, DA3-SLAM 73.71, VGGT-SLAM2 92.72 (TL on 00/02/08), MASt3R-SLAM 186.64 (OOM on 00/02/07), AMB3R-VO 104.04.
  - Source: [AMB3R-SLAM HTML](https://arxiv.org/html/2609.19518)
- **HyVGGT-VO (Beihang, RA-L 2026, arXiv 2604.02107)**
  - Method: a KLT/OV2SLAM VO that calls VGGT only on tracking failure, with Umeyama Sim(3) and scale as a pose-graph state.
  - KITTI t_rel avg, 00-05 / 06-10: 15.43 % / 20.12 %, vs DROID-SLAM 17.05 / 18.02, VGGT-Long 12.06 / 13.67, VGGT-SLAM 2.0 28.31 / 23.41.
  - 8.5 GB VRAM on an RTX 4090.
  - Source: [HyVGGT-VO HTML](https://arxiv.org/html/2604.02107)

#### E. Feed-forward 3D-model SLAM (MASt3R-SLAM, VGGT-SLAM 1 / 2.0, F²SLAM)

- **MASt3R-SLAM (CVPR 2025)**
  - Evaluated on indoor data and EuRoC only (EuRoC needed undistortion).
  - TL on all KITTI sequences ("stalled after about 100 frames") in VGGT-Long's run. AMB3R-SLAM's run gives OOM / TL or 18.9-530 m.
  - Waymo 5.56.
  - Sources: [MASt3R-SLAM](https://arxiv.org/html/2412.12392); [VGGT-Long v2](https://arxiv.org/html/2507.16443v2); [AMB3R-SLAM](https://arxiv.org/html/2609.19518); [VGGT-Motion](https://arxiv.org/html/2602.05508v1)
  - Code [rmurai0610/MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM): **CC BY-NC-SA 4.0**, last push 2025-11-09.
- **VGGT-SLAM (NeurIPS 2025) / VGGT-SLAM 2.0 (RSS 2026)**
  - Method: SL(4) submap alignment.
  - VGGT-SLAM KITTI avg 74.23 (VGGT-Motion's run) or 81.22 Sim(3) (F²SLAM's run). Waymo 4.11.
  - 4Seasons / Complex Urban / A2D2: 168.04 / 444.63 / 192.80 m.
  - VGGT-SLAM 2.0 is "designed mainly for indoor or small-scale outdoor scenes" and has only qualitative KITTI 05. Others' runs: TL on KITTI 00/02/08 (AMB3R) and t_rel 23-28 % (HyVGGT-VO). 6.5 GB, 3.9 FPS on Replica (A100).
  - Sources: [VGGT-Motion](https://arxiv.org/html/2602.05508v1); [F²SLAM](https://arxiv.org/html/2610.05207); [VGGT-SLAM 2.0](https://arxiv.org/html/2601.19887); [AMB3R-SLAM](https://arxiv.org/html/2609.19518); [HyVGGT-VO](https://arxiv.org/html/2604.02107)
  - Code [MIT-SPARK/VGGT-SLAM](https://github.com/MIT-SPARK/VGGT-SLAM): BSD-2 (VGGT weights under the VGGT licence), last push 2026-06-29. Venues are from the README.
- **F²SLAM (U. Tokyo / Zaragoza, arXiv 2610.05207, Nov 2026)**
  - Method: Flow3r feed-forward displacements become dense weighted measurements in a DROID-style BA. No loop closure.
  - KITTI avg 30.79 uncalibrated / 65.20 calibrated; VGGT-SLAM++ 64.94.
  - 15.4 GB, 7.4 FPS on Replica (A100).
  - Source: [F²SLAM HTML](https://arxiv.org/html/2610.05207)

#### F. Streaming feed-forward 3D models (no backend)

- **CUT3R**
  - OOM on KITTI except 03 (148.07) and 04 (22.31) in VGGT-Long's runs; KITTI avg 91.62 in Scalix's run; Waymo 9.87.
  - Code: CC BY-NC-SA 4.0 ([GitHub](https://github.com/CUT3R/CUT3R)).
  - Sources: [SCE-SLAM](https://arxiv.org/html/2601.09665); [Scalix](https://arxiv.org/html/2608.17553)
- **TTT3R (ICLR 2026)**
  - Treats CUT3R's state as fast weights updated at test time. Training-free: no parameter update, but state "learning".
  - CC BY-NC-SA 4.0. [GitHub](https://github.com/Inception3D/TTT3R); [arXiv](https://arxiv.org/html/2509.26645v2)
- **LoGeR (Google DeepMind / Berkeley, arXiv 2603.03269)**
  - Learned hybrid-memory chunk model, trained on 128-frame clips. Reported on VBR (up to 19k frames).
  - KITTI avg 18.64-18.65 in Scalix's and AMB3R's tables.
  - Sources: [search result for arXiv 2603.03269](https://arxiv.org/abs/2603.03269); [Scalix](https://arxiv.org/html/2608.17553)
- **LingBot-Map (arXiv 2604.14141)**
  - Streaming geometric context transformer. About 20 FPS at 518x378 for >10k frames per its model card.
  - KITTI avg 31.91 (Scalix) / 28.63 (AMB3R).
  - Sources: [LingBot-Map](https://arxiv.org/pdf/2604.14141); [Scalix](https://arxiv.org/html/2608.17553); [AMB3R](https://arxiv.org/html/2609.19518)
- **StreamVGGT and SLAM3R**: code under CC BY-NC-SA 4.0 ([StreamVGGT](https://github.com/wzzheng/StreamVGGT), [SLAM3R](https://github.com/PKU-VCL-3DV/SLAM3R)). No KITTI numbers were collected.

#### G. Learned VO / SLAM trained offline with foundation features or priors (non-adaptive at test time, but not plug-in priors)

- **SCE-SLAM (Beihang, arXiv 2601.09665, Jan 2026)**
  - Method: DPVO plus learned scene-coordinate embeddings, with DINOv3 features. No external metric depth. Trained on TartanAir.
  - KITTI avg 25.79 w/o LC / 14.07 w/ LC.
  - Waymo 0.915; Virtual KITTI 0.280.
  - 4Seasons qualitative only. 36 FPS on EuRoC (RTX 4090). No code.
  - Source: [SCE-SLAM HTML](https://arxiv.org/html/2601.09665)
- **ZeroVO (Boston U., CVPR 2025)**
  - Method: a transformer VO using Metric3Dv2 depth conditioned on estimated intrinsics, plus language priors. Semi-supervised training on pseudo-labels.
  - Evaluated on KITTI, nuScenes, Argoverse 2 and GTA, claiming ">30 %" improvement.
  - No code link found.
  - Sources: [CVPR open access](https://openaccess.thecvf.com/content/CVPR2025/html/Lai_ZeroVO_Visual_Odometry_with_Minimal_Assumptions_CVPR_2025_paper.html); [arXiv](https://arxiv.org/abs/2506.08005)
- **GigaSLAM (Nankai, arXiv 2503.08071 v2, Jun 2025)**
  - Method: a DF-VO-style tracker (DISK + LightGlue) with **UniDepth metric depth**. RANSAC uses the depth to correct inter-frame scale, PnP uses it when the essential matrix is unreliable, and it seeds the voxels. Hierarchical Gaussian voxel map; DBoW2 + Sim(3) pose-graph LC. No test-time training.
  - KITTI ATE avg 15.58 (00 6.83, 01 127.39, 02 11.30, 05 4.36, 08 7.04, 09 3.94, 10 2.18).
  - **KITTI-360 avg 47.11** vs DROID-SLAM 193.31.
  - **4Seasons avg 92.95** (Business Campus 7.33, Office Loop 21.12, Old Town 67.89, Neighborhood 6.28, City Loop 362.13). DROID-SLAM OOM except Office Loop 175.63 and Neighborhood 158.19.
  - Hardware: RTX 4090 for most runs; **L20 48 GB + 128 GB RAM for >4,000-frame sequences**. Peak GPU on KITTI 06 is 8.6-22.5 GiB depending on LoD.
  - Source: [GigaSLAM HTML](https://arxiv.org/html/2503.08071)
  - Code [DengKaiCQ/GigaSLAM](https://github.com/DengKaiCQ/GigaSLAM): MIT, last push 2025-06-12. Pinned to torch 2.2.0 / cu118 / xformers 0.0.24; built on MonoGS. UniDepth weights are CC BY-NC 4.0 ([UniDepth](https://github.com/lpiccinelli-eth/UniDepth)). Source: [GigaSLAM README](https://raw.githubusercontent.com/DengKaiCQ/GigaSLAM/HEAD/README.md)
- **DPV-SLAM / DPV-SLAM++ (ECCV 2024)**: no depth prior; the reference DPVO-family numbers.
  - KITTI avg 53.03 / 25.75.
  - DPV-SLAM++ is 8.30 on 00, but 110.90 on 08 and 76.70 on 09.
  - Code [princeton-vl/DPVO](https://github.com/princeton-vl/DPVO): MIT, last push 2026-09-20.
  - Source: [SCE-SLAM table](https://arxiv.org/html/2601.09665)

#### H. Not non-adaptive: recent VGGT-family systems that *do* adapt at test time (competitors, not baselines)

- **VGGT-Align (NWPU, ACM MM '26, arXiv 2608.15260)**
  - Scale from scene invariants: per-chunk camera-to-ground height and road width from fitted planes replace the IRLS scale.
  - **Plus test-time adaptation**: only LayerNorm parameters, with photometric + geometric + temporal self-supervision, 3 Adam steps per chunk at lr 1e-4. It runs on 3 frames at 336 px, and the adapted weights apply to the next chunk.
  - KITTI avg 19.99 vs VGGT-Long 29.41 (its own re-run); Waymo 1.849.
  - Scale σ on 08: 0.157 → 0.065; on 10: 0.184 → 0.079.
  - Code [WZ-CS/VGGT-Align](https://github.com/WZ-CS/VGGT-Align): VGGT licence, last push 2026-08-22.
  - Source: [VGGT-Align HTML](https://arxiv.org/html/2608.15260)
- **VGGT-Long++ (arXiv 2611.41137, 30 Nov 2026; π³-based per the Pi-Long README)**
  - Adds scale-wise graph optimisation, layer-wise depth + chunk affine alignment, and "camera-guided online adaptation" with consistency + epipolar supervision.
  - Avg ATE: KITTI 10.55, Oxford Spires 1.41, VBR 3.59.
  - Code linked from the project page ([ruixu15/vggt-long-plus-plus](https://github.com/ruixu15/vggt-long-plus-plus)).
  - Sources: [arXiv abs](https://arxiv.org/abs/2611.41137); [VGGT-Long README](https://raw.githubusercontent.com/DengKaiCQ/VGGT-Long/HEAD/README.md)

#### Consolidated KITTI odometry ATE table (m, Sim(3) unless noted)

| Method (family) | 00 | 01 | 02 | 05 | 06 | 08 | 09 | 10 | Avg (00-10) | Source |
|---|---|---|---|---|---|---|---|---|---|---|
| DROID-SLAM (no prior) | 92.10 | 344.60 | 107.61 | 118.50 | 62.47 | 161.60 | 72.32 | 118.70 | 100.28 | [Scalix](https://arxiv.org/html/2608.17553) |
| DPVO (no prior) | 113.21 | 12.69 | 123.40 | 58.96 | 54.78 | 115.90 | 75.10 | 13.63 | 53.61 | [SCE-SLAM](https://arxiv.org/html/2601.09665) |
| DPV-SLAM++ (no prior, LC) | 8.30 | 11.86 | 39.64 | 5.74 | 11.60 | 110.90 | 76.70 | 13.70 | 25.75 | [SCE-SLAM](https://arxiv.org/html/2601.09665) |
| **DROID+Metric3D (A)** | 12.84 | 150.44 | 20.03 | 7.78 | 3.19 | 9.73 | 3.76 | 4.83 | **21.26** (SE(3): 51.06) | [Scalix](https://arxiv.org/html/2608.17553) |
| RoMeO (A; ATE w/o scale alignment) | 5.88 | – | – | 7.84 | – | – | – | – | 3.81 (RTE 2.71) | [RoMeO](https://arxiv.org/html/2412.11530) |
| **Scalix w/o BA (C)** | 2.85 | 10.72 | 15.04 | 1.84 | 1.62 | 7.30 | 4.76 | 2.57 | **4.60** (full BA 3.87; SE(3) 7.19) | [Scalix](https://arxiv.org/html/2608.17553) |
| GigaSLAM (G; UniDepth, LC) | 6.83 | 127.39 | 11.30 | 4.36 | 2.11 | 7.04 | 3.94 | 2.18 | 15.58 | [GigaSLAM](https://arxiv.org/html/2503.08071) |
| SCE-SLAM w/ LC (G) | 8.11 | 9.82 | 31.04 | 5.40 | 11.17 | 41.21 | 30.38 | 12.66 | 14.07 | [SCE-SLAM](https://arxiv.org/html/2601.09665) |
| VGGT-Long (D) | 8.67 | 121.20 | 32.08 | 8.31 | 5.34 | 53.10 | 41.99 | 18.37 | 27.64 | [Scalix](https://arxiv.org/html/2608.17553) |
| π³-Long (D) | 5.55 | 114.83 | 50.29 | 3.48 | 2.88 | 24.25 | 7.38 | 17.61 | 21.17 | [AMB3R](https://arxiv.org/html/2609.19518) |
| DA3-Long (D) | 5.13 | 78.76 | 35.64 | 3.04 | 2.83 | 26.55 | 8.86 | 13.42 | 16.83 | [AMB3R](https://arxiv.org/html/2609.19518) |
| VGGT-Motion (D) | 6.79 | 83.29 | 66.48 | 7.63 | 4.06 | 39.93 | 28.77 | 15.35 | 24.17 | [VGGT-Motion](https://arxiv.org/html/2602.05508v1) |
| AMB3R-SLAM mono (D) | 3.67 | 55.91 | 31.55 | 2.68 | 3.33 | 23.56 | 9.03 | 5.96 | 13.11 | [AMB3R](https://arxiv.org/html/2609.19518) |
| LoGeR (F) | 30.47 | 47.91 | 36.32 | 26.34 | 6.60 | 24.41 | 10.12 | 10.11 | 18.64 | [Scalix](https://arxiv.org/html/2608.17553) |
| LingBot-Map (F) | 24.24 | 83.63 | 65.75 | 74.77 | 7.51 | 19.45 | 42.55 | 19.69 | 31.91 | [Scalix](https://arxiv.org/html/2608.17553) |
| VGGT-SLAM (E) | 82.73 | 96.73 | 211.26 | 56.01 | 9.47 | 176.41 | 93.54 | 49.10 | 74.23 | [VGGT-Motion](https://arxiv.org/html/2602.05508v1) |
| VGGT-SLAM 2.0 (E) | TL | 163.65 | TL | 159.58 | 46.35 | TL | 167.96 | 76.99 | 92.72 (excl. TL) | [AMB3R](https://arxiv.org/html/2609.19518) |
| MASt3R-SLAM (E) | TL | TL | TL | TL | TL | TL | TL | TL | – | [VGGT-Motion](https://arxiv.org/html/2602.05508v1) |
| *VGGT-Align (H, adaptive)* | 7.74 | 65.11 | 47.04 | 4.97 | 4.21 | 43.98 | 23.11 | 11.66 | 19.99 | [VGGT-Align](https://arxiv.org/html/2608.15260) |
| *VGGT-Long++ (H, adaptive)* | – | – | – | – | – | – | – | – | 10.55 | [arXiv abs](https://arxiv.org/abs/2611.41137) |

- **SG-Init** (KITTI 09/10 only): 8.37 / 9.76 vs DROID-SLAM 77.73 / 15.87 — [SG-Init](https://arxiv.org/html/2406.00929v2)
- **ViPE**: "KITTI" ATE 9.2, with the sequence subset not stated in the fetched text — [ViPE](https://arxiv.org/html/2508.10934)

#### Other outdoor datasets

| Dataset | Numbers |
|---|---|
| Waymo (9 x ~200 frames) | SCE-SLAM 0.915, VGGT-Motion 1.59, VGGT-Align 1.849 (adaptive), VGGT-Long 1.996, MegaSaM 2.776, DPV-SLAM++ 3.874, VGGT-SLAM 4.11, DROID-SLAM 4.40, MASt3R-SLAM 5.56, CUT3R 9.87 — [SCE-SLAM](https://arxiv.org/html/2601.09665); [VGGT-Motion](https://arxiv.org/html/2602.05508v1) |
| 4Seasons | VGGT-Motion 12.22 m; GigaSLAM 92.95 m; VGGT-SLAM 168.04 m; VGGT-Long 280.25 m; DROID-SLAM mostly OOM; RoMeO RTE 19.59 vs DPVO 9.95 — [VGGT-Motion](https://arxiv.org/html/2602.05508v1); [GigaSLAM](https://arxiv.org/html/2503.08071); [RoMeO](https://arxiv.org/html/2412.11530) |
| KITTI-360 | GigaSLAM 47.11 vs DROID-SLAM 193.31 — [GigaSLAM](https://arxiv.org/html/2503.08071) |
| Oxford Spires / VBR | AMB3R-SLAM 2.32 / 7.42; VGGT-Long++ 1.41 / 3.59 (adaptive); MetricTrail Oxford Spires 5.71 — [AMB3R](https://arxiv.org/html/2609.19518); [VGGT-Long++](https://arxiv.org/abs/2611.41137); [MetricTrail](https://research.nvidia.com/labs/sil/projects/metrictrail/) |
| DDAD | SG-Init 0.451 vs DROID-SLAM 6.007 — [SG-Init](https://arxiv.org/html/2406.00929v2) |

### Inferences
- A frozen metric prior is the dominant non-adaptive fix in the literature, and on KITTI it is very strong. DROID+Metric3D alone cuts DROID-SLAM's KITTI ATE about 5x (100.28 → 21.26), and a well-weighted version (Scalix) reaches 4.6 m. A reviewer who asks "why not a metric prior?" will point to these numbers. ada-slam's null result on KITTI (per the brief) is consistent with KITTI being a domain where frozen priors already work. Whether Metric3Dv2's training data include KITTI was not verified; see Gaps.
- There is published evidence that frozen metric priors do **not** transfer cleanly off-domain. That evidence is the main argument for adaptation:
  - RoMeO's metric prior makes 4Seasons RTE worse than plain DPVO (19.59 vs 9.95).
  - Scalix reports DROID+M3D worse than DROID-SLAM indoors.
  - DROID+M3D still fails on KITTI 01 (150 m Sim(3), 431 m SE(3)).
  - DROID-Splat finds temporal scale consistency of the prior matters more than per-image accuracy.
  - Scalix needed *trained* uncertainty heads to make Metric3Dv2 safe; without scale optimisation its error rises 2.8x (Sim(3)) / 8x (SE(3)).
- The relative-prior alignment family (HI-SLAM JDSA, GLORIE/Splat-SLAM DSPO, DROID-Splat P-RGBD) is effectively the "better alignment scheme" reviewers mean. All of these use per-keyframe scale+shift, so like ada-slam's JDSA they cannot use absolute scale. None has outdoor evidence, and Splat-SLAM / MonoGS crash or drift by 30-130 m on KITTI. They are weak external baselines, but they show that "align better" without metric information has not been shown to fix outdoor scale drift.
- The chunked-VGGT family has moved toward adaptation in 2026 (VGGT-Align TTA, VGGT-Long++ online adaptation). That supports the premise that frozen VGGT drifts in scale on long sequences. It also means ada-slam's novelty claim must be framed against these two specifically: they adapt the chunk model with photometric / epipolar / consistency self-supervision, whereas ada-slam adapts with SLAM depth pseudo-labels, sparse unit selection, and inside a dense-BA SLAM.

### Gaps
- MTDv2's DROID-SLAM table (KITTI 07-10) could not be extracted from the PDF.
- ViPE's KITTI subset and per-sequence numbers were not in the fetched text.
- MetricTrail's KITTI / VBR numbers are only in figures or the PDF, which was too large to fetch.
- ZeroVO's per-dataset numbers and its code availability were not confirmed.
- I did not verify whether KITTI, or other driving data, is in the Metric3Dv2 / UniDepth / MoGe-2 / DA3 training sets. This matters for arguing that KITTI is "in-domain" for metric priors.
- No source reports DROID + UniDepthV2, DepthPro, MoGe-2 or DA3-metric as an RGB-D input on full KITTI. Only Metric3D(v2) has a published DROID-on-KITTI table.
- The GLORIE-SLAM venue (3DV 2025) is from memory, not from a fetched page.
- Licences for DROID-Splat, RoMeO, Splat-SLAM (eriksandstroem fork) and VGGT-Long++ were not checked because the GitHub API rate limit was hit.

## Q2. Which of these could be run on our sequences (RELLIS-3D, M2DGR, BotanicGarden, KITTI) with reasonable effort (code, dependencies, 24-48 GB GPU, up to ~18k frames, monocular RGB only)?

### Takeaway
Seven are realistically runnable now, all monocular RGB-only:
1. **ViPE** (`pose_only_long`, DROID + metric prior; Apache-2.0, uv, bounded memory).
2. **VGGT-Long** and its **Pi-Long / DA3-Streaming / Map-Long** variants (pure Python, 24 GB; but about 50 GiB disk per 4.5k frames).
3. **DPV-SLAM++** (MIT; no prior, a reference point).
4. **DROID+metric depth** built *inside our own HI-SLAM2 code*. This is essentially ada-slam's `ba_prior` with a metric model instead of VGGT.
5. **GigaSLAM** (MIT, but pinned to torch 2.2 / cu118, and needs 48 GB + 128 GB RAM above 4,000 frames).
6. **MASt3R-SLAM** and **VGGT-SLAM 2.0**. Both run but are known to break outdoors.

Not runnable for lack of code: Scalix, VGGT-Motion, SCE-SLAM, AMB3R-SLAM, PRISM-SLAM, DropD-SLAM, SG-Init. RoMeO's code was promised "upon acceptance". MetricTrail's weights are a planned non-commercial release. MegaSaM is designed for ≤600-frame videos.

### Cited Findings

| Method | Code / licence / last push | Compute reported | Long-sequence behaviour | Mono RGB-only? | Source |
|---|---|---|---|---|---|
| ViPE / ViPE `pose_only_long` | [nv-tlabs/vipe](https://github.com/nv-tlabs/vipe), Apache-2.0, 2026-11-24 | 3-5 FPS at 640x480 (RTX 5090) | `pose_only_long`: memory "bounded by a sliding keyframe window"; priors MoGe-2 (default), Metric3Dv2, UniDepthV2, UniK3D, DA3, DepthPro2 | Yes; estimates intrinsics or accepts given ones | [ViPE paper](https://arxiv.org/html/2508.10934), [README](https://raw.githubusercontent.com/nv-tlabs/vipe/HEAD/README.md) |
| MetricTrail (DPVO + metric depth) | Inside ViPE; weights under the NVIDIA non-commercial licence, HF release "planned" | – | Designed for long streaming | Yes (stereo optional) | [README](https://raw.githubusercontent.com/nv-tlabs/vipe/HEAD/README.md), [project](https://research.nvidia.com/labs/sil/projects/metrictrail/) |
| VGGT-Long / Pi-Long / Map-Long / DA3-Streaming | [VGGT-Long](https://github.com/DengKaiCQ/VGGT-Long) VGGT licence, 2026-12-02; DA3 Apache-2.0; Pi3 BSD-3; MapAnything Apache-2.0 | RTX 4090 24 GB; Pi-Long about 8 FPS on KITTI at 504x154 | About 50 GiB disk for 4,500 frames, so roughly 200 GiB for 18k frames (extrapolated); README advises frame subsampling | Yes, calibration-free | [VGGT-Long README](https://raw.githubusercontent.com/DengKaiCQ/VGGT-Long/HEAD/README.md), [Pi-Long README](https://raw.githubusercontent.com/DengKaiCQ/Pi-Long/HEAD/README.md) |
| GigaSLAM | [DengKaiCQ/GigaSLAM](https://github.com/DengKaiCQ/GigaSLAM) MIT, 2025-06-12; UniDepth weights CC BY-NC | 8.6-22.5 GiB on KITTI 06; >4,000 frames needed an L20 48 GB + 128 GB RAM | Proven on KITTI-360 / 4Seasons (up to about 18k frames) | Yes (needs intrinsics) | [GigaSLAM](https://arxiv.org/html/2503.08071), [README](https://raw.githubusercontent.com/DengKaiCQ/GigaSLAM/HEAD/README.md) |
| DPV-SLAM / ++ | [princeton-vl/DPVO](https://github.com/princeton-vl/DPVO) MIT, 2026-09-20 | not collected | Runs on all KITTI | Yes | [SCE-SLAM table](https://arxiv.org/html/2601.09665) |
| DROID-SLAM (+ metric depth via RGB-D mode) | [princeton-vl/DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM) BSD-3, 2025-05-05; Metric3D BSD-2 | – | DROID-SLAM OOMs on most 4Seasons sequences | Yes, plus a depth network | [GigaSLAM](https://arxiv.org/html/2503.08071), [Metric3D](https://github.com/YvanYin/Metric3D) |
| MASt3R-SLAM | [rmurai0610/MASt3R-SLAM](https://github.com/rmurai0610/MASt3R-SLAM) CC BY-NC-SA 4.0, 2025-11-09 | – | TL or OOM on KITTI and on 4Seasons / Complex Urban / A2D2 | Yes, calibration optional | [VGGT-Motion](https://arxiv.org/html/2602.05508v1) |
| VGGT-SLAM / 2.0 | [MIT-SPARK/VGGT-SLAM](https://github.com/MIT-SPARK/VGGT-SLAM) BSD-2, 2026-06-29 | 6.5 GB, 3.9 FPS (Replica, A100) | Diverges or TL on KITTI | Yes | [F²SLAM](https://arxiv.org/html/2610.05207), [AMB3R](https://arxiv.org/html/2609.19518) |
| GLORIE-SLAM / Splat-SLAM | Apache-2.0 ([GLORIE](https://github.com/zhangganlin/GlORIE-SLAM) 2025-08-01; [Splat](https://github.com/google-research/Splat-SLAM) 2025-01-05) | 15.2 / 17.6 GiB on Replica; 0.23 / 1.24 FPS | Splat-SLAM crashes on most KITTI sequences | Yes | [GLORIE](https://arxiv.org/html/2403.19549), [Splat](https://arxiv.org/html/2405.16544v1), [GigaSLAM](https://arxiv.org/html/2503.08071) |
| MegaSaM | [mega-sam](https://github.com/mega-sam/mega-sam) Apache-2.0 | About 1 s/frame tracking | Tested on 20-600 frames; global BA over all frames | Yes | [MegaSaM](https://arxiv.org/html/2412.04463v2) |
| CUT3R / TTT3R / StreamVGGT / SLAM3R | All CC BY-NC-SA 4.0 | – | CUT3R OOM on most KITTI | Yes | [GitHub](https://github.com/CUT3R/CUT3R), [SCE-SLAM](https://arxiv.org/html/2601.09665) |
| VGGT-Align (adaptive) | [WZ-CS/VGGT-Align](https://github.com/WZ-CS/VGGT-Align) VGGT licence, 2026-08-22 | RTX 4090; TTA about 1.2 s per chunk | Full KITTI 00 (4,542 frames) in about 2.3 min | Yes | [VGGT-Align](https://arxiv.org/html/2608.15260) |
| No code (cannot run) | Scalix, VGGT-Motion, SCE-SLAM, AMB3R-SLAM (project page only), PRISM-SLAM, DropD-SLAM, SG-Init, HyVGGT-VO (project page) | | | | [Scalix](https://arxiv.org/html/2608.17553), [VGGT-Motion](https://arxiv.org/html/2602.05508v1), [SCE-SLAM](https://arxiv.org/html/2601.09665), [AMB3R](https://arxiv.org/html/2609.19518), [PRISM](https://arxiv.org/html/2605.19257), [DropD](https://arxiv.org/html/2510.06216v1), [SG-Init](https://arxiv.org/html/2406.00929v2) |

### Inferences
- **Cheapest and most informative: build it in-house.** HI-SLAM2 already sits on DROID backends, and ada-slam already has a DROID-RGBD-style `ba_prior` path. Swapping in a frozen *metric* model (Metric3Dv2, UniDepthV2, MoGe-2, DA3-metric or DepthPro) as the BA depth prior reproduces "DROID+Metric3D" on our own sequences, with no new dependencies. This is the single comparison a reviewer is most likely to ask for. The inference rests on the brief's description of `ba_prior`; I did not inspect the code.
- **ViPE is the best external, published DROID+metric-prior system to run.** Its Apache-2.0 licence, `uv` install, bounded-memory long mode and pluggable priors make it practical on 18k-frame sequences. Its BA depth term (uncertainty-masked) is close to Scalix / DROID+M3D in spirit. Its kernels must be compiled. Under CUDA 13 / sm_89 this probably follows the same path as the HI-SLAM2 port (not tested).
- **VGGT-Long is the natural "same prior, no adaptation, different usage" baseline,** because it uses the same VGGT-1B weights as ada-slam. Disk is the main cost: extrapolated to about 200 GiB for 18k frames, so it should run from `/storage/user/treh`. Frame subsampling to keyframe-like rates is recommended by the authors. That also changes what is being compared, so report the stride.
- **GigaSLAM is runnable but heavy for 18k frames** (48 GB GPU / 128 GB RAM above 4,000 frames). It needs an old torch 2.2 / cu118 / xformers stack. That should be possible in a separate venv, since the 580 driver runs cu118 wheels, but compiling its extensions would need an 11.8-era nvcc module. CUDA module availability for 11.8 was not checked here.
- **MASt3R-SLAM and VGGT-SLAM 2.0 are runnable but mostly predictable failures outdoors.** They are useful as one "foundation SLAM breaks here" row, not as serious scale-drift competitors.

### Gaps
- DPV-SLAM++, DROID-SLAM, VGGT-Long and ViPE GPU memory on 10-18k-frame sequences is not reported in the sources I fetched.
- Whether ViPE's DROID kernels and VGGT-Long's optional C++ solvers build under CUDA 13 / torch 2.9 was not tested.
- RoMeO's code availability was not confirmed (rate-limited).

## Q3. Which of these isolate the same effect we target (scale drift) and would make a fair comparison, versus systems that differ in too many components?

### Takeaway
**Fair, effect-isolating comparisons** (same tracker family, only the prior's use changes):
1. HI-SLAM2 + frozen VGGT in JDSA. This already exists as "frozen".
2. HI-SLAM2 + frozen metric prior inside BA (DROID+Metric3D-style; this is what the `ba_prior` path enables).
3. HI-SLAM2 + frozen metric prior in JDSA, i.e. a better prior with the same alignment.
4. ViPE, as a published DROID + uncertainty-weighted metric-prior system.

**Same prior, different system:** VGGT-Long (and Pi-Long / DA3-Long). This is fair on "prior" but differs in everything else.

**Too many differences:**
- Scalix: OKVIS2 + trained heads, and no code.
- GigaSLAM: DF-VO + 3DGS voxels.
- AMB3R-SLAM, VGGT-Motion, SCE-SLAM.
- MASt3R-SLAM / VGGT-SLAM.

These are context rows only. VGGT-Align and VGGT-Long++ are *adaptive* competitors and should be discussed as related adaptive work, not as non-adaptive baselines.

### Cited Findings
- DROID+Metric3D isolates "metric prior inside a DROID-style BA". The Scalix authors call it the only baseline they found that reaches metric-scale reconstruction under SE(3) alignment (search snippet) — [Scalix PDF](https://arxiv.org/pdf/2608.17553); numbers in [Scalix HTML](https://arxiv.org/html/2608.17553)
- ViPE uses DROID's flow network and dense flow term, with a metric depth regulariser weighted by an uncertainty mask — [ViPE](https://arxiv.org/html/2508.10934)
- HI-SLAM v1 JDSA (per-keyframe scale+offset, poses fixed) and GLORIE / Splat-SLAM DSPO (per-keyframe scale+shift on low-error disparities) use only relative prior shape. They are the same kind of alignment as HI-SLAM2's scale grid — [HI-SLAM](https://arxiv.org/html/2310.04787v2), [GLORIE-SLAM](https://arxiv.org/html/2403.19549), [Splat-SLAM](https://arxiv.org/html/2405.16544v1)
- Scalix's scale ablation (4.60 → 12.78 Sim(3) without scale optimisation) shows that *how* a metric prior is weighted matters as much as having one — [Scalix](https://arxiv.org/html/2608.17553)
- VGGT-Align's scale fix relies on driving-scene invariants: camera height above a fitted ground plane and road width, assuming a rigid mount and regular geometry — [VGGT-Align](https://arxiv.org/html/2608.15260)
- VGGT-Motion's gains come from motion-aware submap boundaries (turns kept within one submap) and anchor-pixel registration, not from a depth prior — [VGGT-Motion](https://arxiv.org/html/2602.05508v1)
- SCE-SLAM uses no external metric depth model; its gain comes from trained scene-coordinate embeddings in DPVO — [SCE-SLAM](https://arxiv.org/html/2601.09665)
- GigaSLAM changes the tracker (DF-VO + DISK / LightGlue), the map (hierarchical Gaussian voxels) and the loop closure, and adds UniDepth. No GigaSLAM-without-prior ablation is reported — [GigaSLAM](https://arxiv.org/html/2503.08071)

### Inferences

| Candidate | What it isolates | Fairness vs ada-slam | Recommended use |
|---|---|---|---|
| HI-SLAM2 + frozen VGGT (JDSA) | Adaptation on/off | Perfect | Already the main baseline |
| HI-SLAM2 + frozen **metric** prior in BA (Metric3Dv2 / UniDepthV2 / MoGe-2 / DA3-metric) | "Metric prior instead of adaptation" | Very high: same tracker and map | **Must-have.** This directly answers the reviewer question. Report Sim(3) and SE(3), like Scalix |
| HI-SLAM2 + frozen metric or relative prior in JDSA (prior swap only) | "Better prior, same alignment" | Very high | Strongly recommended; shows whether adaptation beats simply choosing a better frozen model |
| ViPE (`pose_only_long`) | Published DROID + uncertainty-weighted metric prior | High: DROID family, different map / intrinsics handling | Strongly recommended as the external non-adaptive row |
| VGGT-Long / Pi-Long / DA3-Long | Same or similar 3D prior, chunk Sim(3) alignment, no adaptation | Medium: entirely different pipeline | Recommended; it is the community's default VGGT long-sequence baseline |
| DPV-SLAM++ | No prior, loop closure | Medium | Optional reference row |
| GigaSLAM | UniDepth metric prior in a classical VO + 3DGS | Low-medium | Optional, if compute allows |
| MASt3R-SLAM, VGGT-SLAM 2.0 | Feed-forward SLAM | Low (they fail outdoors) | One row at most |
| Scalix, VGGT-Motion, SCE-SLAM, AMB3R-SLAM | Various | Not runnable (no code) | Cite their KITTI numbers only |
| VGGT-Align, VGGT-Long++ | *Adaptive* chunked VGGT / π³ | Competitor | Discuss as related adaptive work; VGGT-Align code is available if a head-to-head is wanted |

- The fairest way to answer "why adapt instead of a metric prior" is a 2x2 on our own routes: {relative JDSA, metric-in-BA} x {frozen, adapted}. ada-slam already has three of the four cells in some form, per the brief.
- The literature suggests the metric-in-BA cell may beat frozen-JDSA by a lot on KITTI (DROID+M3D 100 → 21 m). The open question for reviewers is off-domain terrain. There the published hints are that frozen metric priors can hurt (RoMeO 4Seasons, Scalix indoor), which is where adaptation should be argued.

### Gaps
- No published ablation crosses "metric prior in BA" with "online adaptation" on the same tracker. That cell would be new.
- No source compares several metric priors (Metric3Dv2 vs UniDepthV2 vs MoGe-2 vs DA3 vs DepthPro) inside one DROID-style SLAM on outdoor data. DropD-SLAM (TUM only) and RoMeO (DAv2 vs Metric3Dv2) are the closest, and I did not fetch RoMeO's per-prior table.

## Q4. Is there published evidence on RELLIS-3D, M2DGR, BotanicGarden or other off-road / campus data for any of these systems?

### Takeaway
**No.** I found no paper that runs any of the systems above, or DROID-SLAM / DPVO / MASt3R-SLAM / VGGT-SLAM, on RELLIS-3D, M2DGR or BotanicGarden.

The nearest evidence:
- Large off-domain driving / urban sets: 4Seasons, Complex Urban, A2D2, KITTI-360, VBR, Oxford Spires.
- An Aug 2026 UAV benchmark on MARS-LVIG (in the earlier notes file).
- A 2026 off-road navigation stack that rescales Depth Anything V2 with VINS-Mono (inertial, so not RGB-only, and no ATE benchmark).

Any off-road / campus numbers from ada-slam and from the baselines it runs would be the first such published numbers.

### Cited Findings
- Searches combining DROID-SLAM / DPVO / foundation depth with RELLIS-3D, M2DGR or BotanicGarden returned no benchmark results. Queries were run on 2026-12-04 — e.g. [search-surfaced DPVO paper](https://arxiv.org/pdf/2208.04726) and [ROOAD, a RELLIS off-road odometry dataset](https://arxiv.org/abs/2109.08228v2). ROOAD evaluates OpenVINS / VINS-Fusion, not learned VO.
- VSLAM-LAB benchmarks MASt3R-SLAM, DROID-SLAM, DPVO and ORB-SLAM2 on 20 sequences from 12 datasets. The only outdoor sequence is KITTI 04; no off-road or campus data are included — [VSLAM-LAB](https://arxiv.org/html/2504.04457v1)
- An off-road navigation stack (arXiv 2604.03096, Apr 2026) uses zero-shot Depth Anything V2 rescaled with sparse VINS-Mono points. It is evaluated in Isaac Sim and on real unstructured terrain, with no standard benchmark and no ATE — [arXiv 2604.03096](https://arxiv.org/abs/2604.03096); code [LARIAD/Offroad-Nav](https://github.com/LARIAD/Offroad-Nav)
- The longest off-domain outdoor evidence for the candidates:
  - **4Seasons**: VGGT-Motion 12.22 m, GigaSLAM 92.95 m, VGGT-SLAM 168 m, VGGT-Long 280 m. RoMeO's metric prior was *worse* than DPVO in RTE.
  - **Complex Urban**: VGGT-Motion 35.48 m vs VGGT-Long 475.59 m.
  - **KITTI-360**: GigaSLAM 47.1 vs DROID 193.3.
  - **VBR**: AMB3R-SLAM 7.42.
  - Sources: [VGGT-Motion](https://arxiv.org/html/2602.05508v1), [GigaSLAM](https://arxiv.org/html/2503.08071), [RoMeO](https://arxiv.org/html/2412.11530), [AMB3R-SLAM](https://arxiv.org/html/2609.19518)
- Campus-like evidence: SG-Init on DDAD (urban driving), 0.451 m vs DROID 6.007 m — [SG-Init](https://arxiv.org/html/2406.00929v2)

### Inferences
- No published system reports ATE on RELLIS-3D, M2DGR or BotanicGarden. So any baseline numbers ada-slam produces on these routes (ViPE, VGGT-Long, HI-SLAM2 + metric prior) cannot be checked against published values. Running the baselines in-house is unavoidable, and their configs (stride, intrinsics, prior model) should be reported.
- The closest proxies for "frozen prior out of domain" are 4Seasons and Complex Urban, where VGGT-family scale drift is 4.7-8.2 % and RoMeO's metric prior degrades RTE. If a reviewer wants a public off-domain benchmark next to RELLIS / M2DGR / BotanicGarden, 4Seasons is the one these papers share.

### Gaps
- I did not search FusionPortable, MCD, TartanDrive, Wild-Places or FoMo specifically for foundation-prior SLAM results.
- I did not verify whether any 2026 workshop paper (e.g. off-road / field-robotics workshops) reports DROID / MASt3R / VGGT-SLAM numbers on RELLIS-3D. The search engines surfaced none.
