# Prior-work benchmarks: datasets and monocular scale drift in (1) online/continual depth adaptation for VO/SLAM and (2) foundation-prior monocular SLAM

Scope note: research done 2026-11-20 (web pages and arXiv HTML only; no large downloads). ATE is RMSE in metres after Sim(3) alignment unless stated otherwise. "TL" means tracking lost and "OOM" means out of GPU memory, as defined by the source paper. Where two papers report different numbers for the same baseline, both are given.

## Q1. Which datasets do online / test-time / continual depth (and VO) adaptation papers evaluate on?

### Takeaway
This line of work is almost entirely **driving** (Cityscapes, KITTI, Oxford RobotCar, nuScenes, Virtual KITTI, plus Waymo for the 3D-foundation-model LoRA work), with **TUM** as the usual outdoor-to-indoor transfer. **No online/continual depth-adaptation paper for VO/SLAM that I found evaluates on aerial/UAV video.** The only clearly reviewer-established "adaptation target" datasets beyond KITTI are **Oxford RobotCar** (CL-SLAM, CoVIO), **nuScenes** (CoMoDA) and **Waymo** (LoRA3D). The closest UAV evidence is *offline* fine-tuning: VGGT's pose error on UAV imagery drops from 54.29 to 20.57 when it is fine-tuned on UAV data (UAVFF3D, 2026). That shows a large aerial domain gap that adaptation can close.

### Cited Findings

**Classic self-supervised online / continual adaptation (2019-2023)**

| Paper (year, venue) | Pretrain → adaptation target(s) | Metric / headline | Source |
|---|---|---|---|
| CL-SLAM, Vödisch et al. (ISRR 2022) | Monodepth2-style DepthNet+PoseNet, self-supervised on **Cityscapes**, then online on **KITTI odometry 04, 05, 06, 07, 10** and **Oxford RobotCar**. Multi-domain sequence: Cityscapes → KITTI 09 → RobotCar → KITTI 10 → RobotCar | t_err (%), r_err (°/m) | [CL-SLAM PDF](https://arxiv.org/pdf/2203.01578), [project](https://continual-slam.cs.uni-freiburg.de/), [CoVIO PDF](https://arxiv.org/pdf/2303.10149) |
| CoVIO, Vödisch et al. (arXiv Mar 2023) | Cityscapes → **KITTI** (images + raw IMU), **Oxford RobotCar** (RGB + IMU, RTK GT), and an in-house Freiburg dataset (qualitative only, no RTK) | KITTI t_err (%): "only source" → CL-SLAM → CoVIO. Seq 04: 28.94 → 4.37 → 2.11. Seq 05: 46.13 → 4.30 → 2.88. Seq 06: 49.57 → 2.53 → 2.13. Seq 07: 37.75 → 2.10 → 3.19. Seq 10: 30.91 → 11.18 → 3.71. ORB-SLAM (GT-scaled) gets 0.62 / 2.51 / 7.80 / 1.53 / 2.96 | [CoVIO PDF](https://arxiv.org/pdf/2303.10149) |
| Li et al., "Self-Supervised Deep VO with Online Adaptation" (CVPR 2020 oral) | Online meta-learning with ConvLSTM. Evaluated on "unseen outdoor scenes, virtual-to-real, and outdoor-to-indoor" transfer (the abstract does not name the datasets) | Claims to beat self-supervised VO baselines "by a considerable margin" (no numbers in the abstract) | [arXiv 2005.06136](https://arxiv.org/abs/2005.06136) |
| Li et al., "Generalizing to the Open World: Deep VO with Online Adaptation" (CVPR 2021) | **Cityscapes → KITTI** and **KITTI → TUM** (VO). Depth reported on KITTI and NYUv2. Monodepth2 depth net with online-learned uncertainty | SOTA generalisation among self-supervised VO (claimed) | [arXiv 2103.15279](https://arxiv.org/abs/2103.15279v1), [CVF](https://openaccess.thecvf.com/content/CVPR2021/html/Li_Generalizing_to_the_Open_World_Deep_Visual_Odometry_With_Online_CVPR_2021_paper.html) |
| Zhang et al., "Online Depth Learning against Forgetting in Monocular Videos" (CVPR 2020) | Pretrain on **vKITTI**, adapt online to **KITTI** videos (adapter modules, "LPF") | Competitive with, and sometimes better than, models trained offline on KITTI (per a third-party summary) | [CVF](https://openaccess.thecvf.com/content_CVPR_2020/html/Zhang_Online_Depth_Learning_Against_Forgetting_in_Monocular_Videos_CVPR_2020_paper.html) |
| CoMoDA, Kuznietsov et al. (WACV 2021) | **KITTI train → KITTI Eigen test**, plus cross-dataset **KITTI → nuScenes** (depth only, ResNet18, 640x192) | SOTA on Eigen; "15x faster" than test-time refinement methods | [CVF PDF](https://openaccess.thecvf.com/content/WACV2021/papers/Kuznietsov_CoMoDA_Continuous_Monocular_Depth_Adaptation_Using_Past_Experiences_WACV_2021_paper.pdf), [GitHub](https://github.com/Yevkuzn/CoMoDA) |
| Tonioni et al., MADNet/MAD "Real-time self-adaptive deep stereo" (CVPR 2019) | Synthetic pretraining → unsupervised online adaptation on **KITTI** (stereo), ~25 FPS | First real-time self-adapting deep stereo (claimed) | [CVF PDF](https://openaccess.thecvf.com/content_CVPR_2019/papers/Tonioni_Real-Time_Self-Adaptive_Deep_Stereo_CVPR_2019_paper.pdf) |

**2024-2026 test-time adaptation of foundation / geometry models**

| Paper (date) | What adapts, on what | Datasets | Source |
|---|---|---|---|
| LoRA3D, Lu et al. (arXiv Dec 2024) | Self-calibrates DUSt3R-style 3D foundation models using their own multi-view predictions → confidence-reweighted pseudo-labels → **LoRA** (about 5 min on 1 GPU, 18 MB adapter) | **>160 scenes of Replica, TUM, Waymo Open**. "Up to 88%" improvement in reconstruction / pose / NVS | [arXiv 2412.07746](https://arxiv.org/abs/2412.07746) |
| TTT3R (ICLR 2026) | Treats CUT3R's recurrent state as fast weights updated at test time, with a confidence-based learning rate. Training-free | Standard short-sequence benchmarks plus long sequences. Roughly 2x better global pose on long inputs, 20 FPS, 6 GB (specific datasets not confirmed in this pass) | [arXiv 2509.26645](https://arxiv.org/html/2509.26645v2), [ICLR](https://iclr.cc/virtual/2026/poster/10008709) |
| Ji et al., "Online Adaptation Method for Robust Depth Estimation and VO in the Open World" (arXiv Apr 2025) | Depth net with lightweight refiners, self-supervised online from VO output + semantics. Sparse-to-dense pseudo-depth from poses | "urban, in-house datasets and a robot platform" (not named in the abstract) | [arXiv 2504.11698](https://arxiv.org/abs/2504.11698) |
| Weakly-supervised adaptation of depth FM (arXiv Nov 2025, AAAI) | Teacher pseudo-labels + LoRA (rank 8, alpha 16). **Offline**, not online/SLAM | n/a | [arXiv 2511.14238](https://arxiv.org/html/2511.14238) |
| UAVFF3D (arXiv May 2026) | **Offline** fine-tuning of VGGT / Pi3 / MapAnything / Pi3X on UAV data | Average over 4 UAV test sets (units not stated): VGGT pose ATE **54.29 → 20.57**, rotation MAE 11.60 → 3.96, depth AbsRel 0.042 → 0.028. Pi3 ATE 60.39 → 14.52. MapAnything 57.50 → 29.08. DA3 zero-shot 56.21. The authors say "General multi-view datasets typically lack UAV-specific flight altitudes, HFOVs, and nadir/oblique acquisition patterns" | [arXiv 2605.17942](https://arxiv.org/html/2605.17942) |

- Pose-agnostic instance-aware TTA for monocular depth (arXiv Nov 2025) uses CoMoDA, Ada-Depth, ActMAD and CoTTA as TTA baselines, adapting a KITTI-pretrained Monodepth2 to other datasets — [arXiv 2511.05055](https://arxiv.org/pdf/2511.05055)

### Inferences
- The continual-SLAM / online-VO community accepts **Cityscapes → KITTI → Oxford RobotCar** as its canonical "domain shift" protocol. Reporting on **Oxford RobotCar** would connect ada-slam directly to CL-SLAM/CoVIO reviewers. However, those papers start from a weak Cityscapes-only Monodepth2 (t_err 29-50% "only source"), so their gains come from closing a huge gap. A foundation prior starts much closer.
- Self-supervised online adaptation on aerial/UAV video appears to be **unoccupied territory**. An aerial result would be novel, not "yet another KITTI number". The trade-off is that reviewers will want the frozen-prior baselines run by the authors themselves.
- LoRA3D (pseudo-label + LoRA on a 3D foundation model, Waymo) is the closest methodological neighbour to ada-slam's VGGT-LoRA-on-SLAM-pseudo-depth. It is an obvious related-work comparison, and Waymo is its outdoor set.

### Gaps
- I could not open the CoVIO/CL-SLAM Oxford RobotCar numeric tables (two-column PDF extraction was jumbled). The KITTI table above was parsed by row order from extracted text and should be checked against the PDF.
- I did not confirm CoVIO's peer-reviewed venue (arXiv v1, Mar 2023).
- I did not verify the exact datasets of TTT3R, Li et al. 2020, Ji et al. 2025, DynaDepth or "Re-Depth Anything".
- I found **no** 2024-2026 paper that does *online* LoRA adaptation of VGGT or Depth Anything inside a DROID-style SLAM loop and reports ATE. If one exists, it was not surfaced by the searches.

## Q2. Which outdoor datasets do foundation-prior / DROID-family monocular SLAM papers use, what monocular ATE do they report, and where is drift or failure worst?

### Takeaway
The original systems (DROID-SLAM, DPVO, HI-SLAM2, Splat-SLAM, GLORIE-SLAM, MonoGS, MASt3R-SLAM, VGGT-SLAM, FoundationSLAM, AIM-SLAM) are evaluated **indoors or on EuRoC only**. Outdoor evidence comes from **long-sequence follow-ups** (DPV-SLAM, VGGT-Long, GigaSLAM, VGGT-Motion, SCE-SLAM, VGGT-Align, Scalix). Their standard outdoor set is **KITTI 00-10 + Waymo (9 x ~200 frames) + Virtual KITTI**, and the zero-shot long-range set is **4Seasons, KITTI-360, Complex Urban, A2D2**.

The worst monocular scale drift is reported on:
- **KITTI 00/02/05/08/10 and 01** (DROID-SLAM 92-345 m; DPVO 113-123 m on 00/02).
- **KITTI-360** (DROID-SLAM average 193.3 m).
- **4Seasons** (DROID-SLAM OOM on most; 158-176 m where it ran; VGGT-SLAM 168 m; VGGT-Long 280 m).
- **Complex Urban** (VGGT-SLAM 445 m, VGGT-Long 476 m, ~8% drift).
- **A2D2** (~183-193 m).

MASt3R-SLAM loses tracking on every KITTI and Virtual KITTI sequence, and VGGT-SLAM 2.0 diverges on KITTI. Waymo segments are too short (≤ 351 m) for large drift (ATE 1-10 m).

### Cited Findings

**Where each system was originally evaluated**
- HI-SLAM2 (T-RO 2025): **Replica, ScanNet, ScanNet++** (all indoor; no outdoor results) — [arXiv 2411.17982](https://arxiv.org/abs/2411.17982). Scalix notes HI-SLAM2 does not appear in KITTI tables — [Scalix](https://arxiv.org/html/2608.17553)
- MASt3R-SLAM (CVPR 2025): **TUM RGB-D, 7-Scenes, ETH3D-SLAM, EuRoC**. EuRoC average ATE 0.041 (calibrated) / 0.164 (uncalibrated) vs DROID-SLAM 0.022, DPV-SLAM 0.024, DPV-SLAM++ 0.023, GO-SLAM 0.024. TUM 0.030 / 0.060 (uncalibrated) vs DROID-SLAM 0.038 / 0.158 (uncalibrated). EuRoC images had to be undistorted because "the distortion was too significant", and the authors state that "scale is often a large source of inconsistency across predictions" — [arXiv 2412.12392](https://arxiv.org/html/2412.12392)
- VGGT-SLAM 2.0 (Maggio & Carlone, arXiv Jan 2026): quantitative on **TUM RGB-D** only (average 0.041 vs VGGT-SLAM SL(4) 0.053, MASt3R-SLAM uncalibrated 0.060, DROID-SLAM uncalibrated 0.158). **KITTI 05 qualitative only.** The original VGGT-SLAM "diverges" on KITTI because of long distances between loop closures and planar road degeneracy. 2.0 is "designed mainly for indoor or small-scale outdoor scenes" — [arXiv 2601.19887](https://arxiv.org/html/2601.19887)
- Splat-SLAM: **Replica, TUM-RGBD, ScanNet** — [arXiv 2405.16544](https://arxiv.org/html/2405.16544v1). GigaSLAM reports that Splat-SLAM crashes or returns NaN on several KITTI sequences and that MonoGS "crashes after a few hundred frames" on KITTI — [GigaSLAM](https://arxiv.org/html/2503.08071). Flash-Mono reports "frequent failures" of indoor-focused GS-SLAM baselines on KITTI — [arXiv 2604.03092](https://arxiv.org/pdf/2604.03092)
- FoundationSLAM (arXiv Dec 2025 / Jan 2026; FoundationStereo features, trained on TartanAir): **TUM-RGBD, EuRoC, ETH3D-SLAM, 7-Scenes** and qualitative TNT. No outdoor benchmark. EuRoC 0.019 vs DROID-SLAM 0.022 and MASt3R-SLAM 0.041 — [arXiv 2512.25008](https://arxiv.org/html/2512.25008)
- AIM-SLAM (arXiv Mar 2026): **TUM, EuRoC** only. EuRoC: VGGT-SLAM 0.749 (averaged *excluding divergent sequences*), VGGT-Long 0.367, MUSt3R-VO 0.456 (excluding divergent), MASt3R-SLAM 0.041 (calibrated) / 0.164, AIM-SLAM 0.072. The table also lists DROID-SLAM at 0.022 and 0.970 in two blocks, and its grouping is ambiguous — [arXiv 2603.05097](https://arxiv.org/html/2603.05097)
- DPV-SLAM (ECCV 2024): **KITTI, TUM-RGBD, EuRoC, TartanAir**. EuRoC: DPVO 0.105, DROID-SLAM 0.022. TartanAir: DPVO 0.17, DROID-SLAM 0.24, DPV-SLAM 0.16. The authors write: "proximity-based loop detection is insufficient if there is significant scale drift" on KITTI — [arXiv 2408.01654](https://arxiv.org/html/2408.01654v1)

**KITTI odometry 00-10 (monocular ATE, m)**

| Method | 00 | 01 | 02 | 05 | 08 | 09 | 10 | Avg | Source |
|---|---|---|---|---|---|---|---|---|---|
| DROID-SLAM | 92.10 | 344.60 | 107.61 | 118.50 | 161.60 | 72.32 | 118.70 | 100.28 | [VGGT-Long v2](https://arxiv.org/html/2507.16443v2) (DPV-SLAM marks 02 and 09 as failures "X" and gives no average: [DPV-SLAM](https://arxiv.org/html/2408.01654v1)) |
| DROID-VO | 98.43 | 84.20 | 108.80 | 59.27 | 64.55 | 71.80 | 16.91 | 54.19 | [DPV-SLAM](https://arxiv.org/html/2408.01654v1) |
| DPVO | 113.21 | 12.69 | 123.40 | 58.96 | 115.90 | 75.10 | 13.63 | 53.61 | [DPV-SLAM](https://arxiv.org/html/2408.01654v1) |
| DPV-SLAM | 112.80 | 11.50 | 123.53 | 57.80 | 110.49 | 76.66 | 13.65 | 53.03 | [DPV-SLAM](https://arxiv.org/html/2408.01654v1) |
| DPV-SLAM++ (retrieval loop closure) | 8.30 | 11.86 | 39.64 | 5.74 | 110.90 | 76.70 | 13.70 | 25.76 (25.749 in VGGT-Long) | [DPV-SLAM](https://arxiv.org/html/2408.01654v1) |
| LDSO | 9.32 | 11.68 | 31.98 | 5.10 | 129.02 | 21.64 | 17.36 | 22.42 | [DPV-SLAM](https://arxiv.org/html/2408.01654v1) |
| ORB-SLAM2 w/o LC / w/ LC | 40.65 / 6.03 | 502.20 / 508.34 | 47.82 / 14.76 | 29.95 / 4.04 | 43.09 / 38.85 | 38.77 / 8.39 | 5.42 / 6.63 | 69.73 / 54.82 | [VGGT-Long v2](https://arxiv.org/html/2507.16443v2) |
| MASt3R-SLAM | TL | TL | TL | TL | TL | TL | TL | — ("stalled after about 100 frames") | [VGGT-Long v2](https://arxiv.org/html/2507.16443v2) |
| CUT3R | OOM | OOM | OOM | OOM | OOM | OOM | OOM | 03: 148.07, 04: 22.31 | [VGGT-Long v2](https://arxiv.org/html/2507.16443v2) |
| VGGT, Fast3R | OOM on all | | | | | | | — | [VGGT-Long v2](https://arxiv.org/html/2507.16443v2) |
| VGGT-SLAM | 82.73 | 96.73 | 211.26 | 56.01 | 176.41 | 93.54 | 49.10 | 74.23 | [VGGT-Motion](https://arxiv.org/html/2602.05508v1) |
| VGGT-Long (chunk 60 / chunk 90) | 8.06 / 11.97 | 96.96 / 40.51 | 34.16 / 49.85 | 9.15 / 9.88 | 63.15 / 66.27 | 32.24 / 32.27 | 27.87 / 21.33 | 26.36 / 22.72 | [VGGT-Long v2](https://arxiv.org/html/2507.16443v2). Others re-report VGGT-Long at 27.64 ([VGGT-Motion](https://arxiv.org/html/2602.05508v1), [SCE-SLAM](https://arxiv.org/html/2601.09665), [Scalix](https://arxiv.org/html/2608.17553)), 28.38 on a local re-run ([VGGT-Motion](https://arxiv.org/html/2602.05508v1)) and 29.41 ([VGGT-Align](https://arxiv.org/html/2608.15260)) |
| VGGT-Motion | 6.79 | 83.29 | 66.48 | 7.63 | 39.93 | 28.77 | 15.35 | 24.17 | [VGGT-Motion](https://arxiv.org/html/2602.05508v1) |
| VGGT-Align (ACM MM '26) | 7.74 | 65.11 | 47.04 | 4.97 | 43.98 | 23.11 | 11.66 | 19.99 | [VGGT-Align](https://arxiv.org/html/2608.15260) |
| GigaSLAM (w/ LC) | 6.83 | — | 11.30 | — | 7.04 | — | 2.18 | 15.58 | [GigaSLAM](https://arxiv.org/html/2503.08071) |
| SCE-SLAM (w/o LC / w/ LC) | 53.31 / — | | 62.32 / — | | | | | 25.79 / 14.07 | [SCE-SLAM](https://arxiv.org/html/2601.09665) |
| Scalix (Metric3Dv2 scale uncertainty; w/o BA / full BA) | | | | | | | | 4.60 / 3.87 | [Scalix](https://arxiv.org/html/2608.17553) |
| DROID+Metric3D (in Scalix) | | | | | | | | 21.26 | [Scalix](https://arxiv.org/html/2608.17553) |
| ViSTA-SLAM / Lingbot-map / LoGeR* (in Scalix) | | | | | | | | 143.41 / 31.91 / 18.64 | [Scalix](https://arxiv.org/html/2608.17553) |

- Drift mechanism on KITTI: VGGT-Align reports that the VGGT-Long baseline shows "progressive scale compression" on Seq 08, with scale falling to about 0.5 by the end (σ = 0.157 vs 0.065 for VGGT-Align). The largest σ reduction is on Seq 10 (0.184 → 0.079). Seq 01 (highway) is hard for all chunk methods, and Seq 02 error is mostly rotational — [VGGT-Align](https://arxiv.org/html/2608.15260)
- GigaSLAM: DROID-SLAM "exhibits significant scale drift on long sequences" on KITTI — [GigaSLAM](https://arxiv.org/html/2503.08071)
- "Failure or Drift?" (Aug 2026): on clean KITTI, median APE is ORB-SLAM2 8.2 m (518.0 m on Seq 01), DPVO 64.9 m and DROID-SLAM 82.0 m. DPVO and DROID-SLAM never fail outright under corruptions but "silently" degrade (APE > 100 m). Uses **4Seasons** neighbourhood sequences 2/3/4/6 as real-condition references: DROID-SLAM beats DPVO by 16.40 m on rain and 5.15 m on winter, and DPVO is better by 10.85 m on evening — [arXiv 2608.30690](https://arxiv.org/html/2608.30690v1)

**Waymo Open (9 segments x 196-199 frames; 42-351 m per segment)**

| Method | Avg ATE (m) | Source |
|---|---|---|
| DROID-SLAM | 4.396 (TL on 1 segment) | [VGGT-Long v2](https://arxiv.org/html/2507.16443v2) |
| MASt3R-SLAM | 5.560 | [VGGT-Long v2](https://arxiv.org/html/2507.16443v2) |
| CUT3R | 9.872 | [VGGT-Long v2](https://arxiv.org/html/2507.16443v2) |
| DPV-SLAM++ / MegaSaM | 3.874 / 2.776 | [SCE-SLAM](https://arxiv.org/html/2601.09665) |
| VGGT-SLAM | 4.11 | [VGGT-Motion](https://arxiv.org/html/2602.05508v1) |
| VGGT-Long | 1.996 (original); 3.085 when re-run by VGGT-Align | [VGGT-Long v2](https://arxiv.org/html/2507.16443v2); [VGGT-Align](https://arxiv.org/html/2608.15260) |
| VGGT-Motion / SCE-SLAM / VGGT-Align | 1.59 / 0.915 / 1.849 | [VGGT-Motion](https://arxiv.org/html/2602.05508v1); [SCE-SLAM](https://arxiv.org/html/2601.09665); [VGGT-Align](https://arxiv.org/html/2608.15260) |

- The VGGT-Long text says "ten 200-frame segments", but its table lists nine — [VGGT-Long v2](https://arxiv.org/html/2507.16443v2)

**Virtual KITTI (VGGT's training set, so in-domain)**
- All-scene average: DROID-SLAM 1.52, VGGT-Long 2.05, CUT3R 38.02, MASt3R-SLAM TL on every scene. CUT3R reaches 129.50 on Scene 20 Clone (711 m) — [VGGT-Long v2](https://arxiv.org/html/2507.16443v2)

**Zero-shot long-range outdoor (the largest drifts reported)**

| Dataset | DROID-SLAM | VGGT-SLAM | VGGT-Long | MASt3R-SLAM / CUT3R | Best proposed | Source |
|---|---|---|---|---|---|---|
| **4Seasons** (avg ~18,880 frames per VGGT-Motion's table; column mapping inferred) | OOM on most; 175.63 and 158.19 on the two that ran | 168.04 m / 4.72% | 280.25 m / 7.16% | OOM / TL | VGGT-Motion 12.22 m / 0.32%; GigaSLAM avg 92.95 | [VGGT-Motion](https://arxiv.org/html/2602.05508v1); [GigaSLAM](https://arxiv.org/html/2503.08071) |
| **Complex Urban** (KAIST; ~12,539 frames) | — | 444.63 m / 7.73% | 475.59 m / 8.20% | OOM / TL | VGGT-Motion 35.48 m / 0.58% | [VGGT-Motion](https://arxiv.org/html/2602.05508v1) |
| **A2D2** (~24,841 frames) | — | 192.80 m / 6.00% | 182.93 m / 5.69% | OOM / TL | VGGT-Motion 29.80 m / 0.93% | [VGGT-Motion](https://arxiv.org/html/2602.05508v1); contradicted by [GigaSLAM](https://arxiv.org/html/2503.08071), which says A2D2 has "no ground-truth poses" and reports it only qualitatively |
| **KITTI-360** (seqs 0000, 0002-0007, 0009, 0010) | avg 193.307 ("substantial scale drift" on most sequences) | — | — | — | GigaSLAM 47.107 | [GigaSLAM](https://arxiv.org/html/2503.08071) |

- VGGT-Motion: VGGT-Long and VGGT-SLAM "often exhibit severe scale drift" on 4Seasons, Complex Urban and A2D2 — [VGGT-Motion](https://arxiv.org/html/2602.05508v1)
- SCE-SLAM: on **4Seasons**, DPV-SLAM++ fails to close a loop "due to accumulated scale fragmentation" (qualitative Neighborhood / Parking Garage) — [SCE-SLAM](https://arxiv.org/html/2601.09665)
- GigaSLAM attributes DROID-SLAM's outdoor failures to sparse co-visibility and small optimisation windows, plus GPU memory on 4Seasons — [GigaSLAM](https://arxiv.org/html/2503.08071)

**Indoor large-scale scale drift (for contrast)**
- ScaleMaster (Feb 2026; 25 large indoor sequences, average 152.2 m): on LargeHall_01 (884 m), DROID-SLAM 89.35 m and MASt3R-SLAM 80.54 m, while VGGT-SLAM failed. Parking_01: DROID 10.21, MASt3R 32.37. On ARKitScenes the same systems score 0.05-0.32 m, so "strong results on ARKitScenes overstate robustness" — [arXiv 2602.18174](https://arxiv.org/html/2602.18174v1)

### Inferences
- The reviewer-accepted outdoor triple for this line of work in 2025-2026 is **KITTI + Waymo + Virtual KITTI**, with **4Seasons / KITTI-360 / Complex Urban / A2D2** as "zero-shot long-range" stress tests. Two of these overlap with VGGT's training domain: Virtual KITTI is in VGGT training, and KITTI/KITTI-360 resemble it (the user saw no gain on KITTI 00). **4Seasons and Complex Urban are the long-range sets with the largest reported VGGT-family drift (4.7-8.2%) and no VGGT training-set overlap** (based on the training list in the brief).
- Waymo is reviewer-standard but **too short for ada-slam's mechanism**. Segments of ~200 frames give little time to adapt, and ATE is already 1-10 m. It is useful as a "does no harm" check, not as a win.
- No paper runs **HI-SLAM2** outdoors, so any outdoor HI-SLAM2 number from ada-slam is itself a new baseline. The DROID-SLAM rows (same tracker family) are the natural published anchor: KITTI avg 100.28, KITTI-360 avg 193.3, 4Seasons 158-176 m / OOM.
- DROID-SLAM's 4Seasons OOM is a practical warning. ada-slam (HI-SLAM2 on DROID backends) on a shared 24 GB 4090 may need sequence trimming or a keyframe cap on 4Seasons' ~19k-frame routes.

### Gaps
- I did not open the per-sequence 4Seasons, Complex Urban or A2D2 tables (only averages), or their exact sequence lists in VGGT-Motion (the frame-count column mapping is inferred).
- I did not verify which A2D2 ground truth VGGT-Motion used, given GigaSLAM's "no GT poses" statement.
- MegaSaM, CUT3R, π3, MapAnything and VGGT-X: I did not verify their *own* evaluation datasets. They appear here only as baselines (CUT3R OOM/TL on KITTI and long-range sets; MegaSaM Waymo 2.776; π3/MapAnything on UAVFF3D).
- GLORIE-SLAM: no outdoor evaluation found. DPVO's and DROID-SLAM's own dataset lists were not confirmed from their abstract pages; their EuRoC/TartanAir numbers come from the DPV-SLAM and MASt3R-SLAM tables.
- VGGT-SLAM 2.0 KITTI ATE is reported only in third-party papers (F² SLAM 2610.05207, HyVGGT-VO 2604.02107). I did not read those.

## Q3. Has DROID/HI-SLAM-style or foundation-model monocular SLAM been run on aerial/UAV video, and what happens?

### Takeaway
Yes, but only very recently and sparsely.
- An **Aug 2026 preprint** runs ORB-SLAM3, DROID-SLAM, DPVO, MASt3R-SLAM and VGGT-SLAM 2.0 on **MARS-LVIG** (public; 80-130 m nadir), DJI and ALTO flights, and Google-Earth-Studio renders. Horizontal drift is 0.1-6.5% of path length per sequence, vertical is very poor, and long large-area flights remain "highly distorted". The authors explicitly suggest **"aerial-domain adaptation of foundation-model priors"**.
- **UZH-FPV** (low-altitude FPV racing) has a fresh DROID/DPVO/DPV-SLAM table (Cioffi & Scaramuzza 2026): DROID-SLAM 1.9-8.4 m ATE on the outdoor sequences.
- EuRoC (indoor MAV) is saturated for DROID (0.022 m), but VGGT-based pipelines do badly there (VGGT-SLAM 0.749 excluding divergent runs).
- Feed-forward models show a clear UAV domain gap that fine-tuning closes (UAVFF3D).

### Cited Findings

**Nadir / high-altitude UAV: "Evaluation of Monocular SLAM Systems on High-Altitude Nadir UAV Footage" (arXiv 2608.18632, Aug 2026)**
- Data: DJI Mini 3 (5 flights, 110-120 m AGL, own recordings, not stated public); GES synthetic (Ljubljana 83.77 km, Graz 57.21 km, Venice 81.28 km; 150-800 m); ALTO helicopter (full set not public; GPR-competition releases public); **MARS-LVIG** (12 sequences, 80-130 m, RGB only, trimmed to cruise) — [arXiv 2608.18632](https://arxiv.org/html/2608.18632v1)
- The metric is horizontal MAE as a percentage of XY path length, after planar similarity alignment. Vertical RMSE exceeds 100 m in 29 of 34 completed GES and ALTO runs — [same](https://arxiv.org/html/2608.18632v1)
- Dataset means (%): DPVO / DROID / MASt3R / ORB3 / VGGT-SLAM 2.0 are DJI 5.75 / 0.58 / **0.53** / 2.40 / 6.34; GES 1.85 / 1.82 / 3.71 / 4.20 / 3.89; **MARS-LVIG 2.24 / 2.38 / 4.23 / 3.09 / 3.08**; ALTO 8.57 / 8.03 / 18.36 / 6.61 / 8.18; overall DROID best at 2.88 — [same](https://arxiv.org/html/2608.18632v1)
- MARS-LVIG per sequence (DPVO / DROID / MASt3R / ORB3 / VGGT2, %): AMtown01 1.33 / 0.86 / 3.59 / 0.34 / 1.84; AMtown02 2.78 / 2.11 / 2.06 / 4.95 / 3.42; AMtown03 3.62 / 2.82 / 0.58 / 5.33 / 4.25; **AMvalley01 1.29 / 2.25 / 5.28 / 0.96 / 5.46; AMvalley02 4.23 / 6.37 / 5.87 / 5.25 / 5.31; AMvalley03 5.77 / 5.12 / 6.47 / 6.31 / 3.74**; HKairport01 0.07 / 0.24 / 6.22 / 0.65 / 1.04; HKairport02 0.51 / 0.26 / 0.45 / 3.66 / 1.70; HKairport03 1.46 / 0.43 / 6.03 / 3.17 / 0.92; HKisland01 0.60 / 0.68 / 4.92 / 0.08 / 1.74; HKisland02 1.55 / 1.09 / 5.03 / 1.16 / 3.52; **HKisland03 3.67 / 6.35 / failed / 5.24 / 4.05** — [same](https://arxiv.org/html/2608.18632v1)
- On ALTO, "no method yields a usable trajectory" on the long training splits, and DROID-SLAM "drifts progressively on large-area sequences without a discrete failure". MASt3R-SLAM is good on built-up areas and poor over homogeneous valleys ("sensitivity to scene content and depth variation"). Near-planar terrain is "degenerate for two-view pose estimation". VGGT-SLAM rejects 66 of 71 loop candidates on GES — [same](https://arxiv.org/html/2608.18632v1)
- Conclusion quote: "Aerial-domain adaptation of foundation-model priors may improve local geometry", together with "Current monocular SLAM methods are by themselves therefore insufficient for reliable visual-only aerial navigation" — [same](https://arxiv.org/html/2608.18632v1)

**MARS-LVIG dataset facts**
- IJRR 2024 (vol. 43(8), 1114-1127; Li, Zou, ..., Fu Zhang, HKU MaRS). 21 sequences over an aero-model airfield, island, rural town and valley. Speeds 3-12 m/s, area up to 577,000 m², longest single flight 7.148 km. Hardware-synced solid-state LiDAR, global-shutter RGB camera, IMUs and raw GNSS. Localisation GT is on-board RTK. Public at mars.hku.hk — [IJRR-LVIG PDF](https://lawrence-cn.github.io/files/IJRR-LVIG.pdf), [Crossref](https://api.crossref.org/works/10.1177%2F02783649241227968)

**Low-altitude FPV: Cioffi & Scaramuzza, "Why does Deep Learning Improve Visual SLAM?" (arXiv 2607.06023, v2 Sep 2026)**
- UZH-FPV outdoor ATE_T (m), ORB-SLAM3 / DROID-VO / **DROID-SLAM** / DPVO / DPV-SLAM:
  - Out. Forw. 1: 1.50 / 3.23 / **4.29** / 1.04 / 0.29
  - Out. Forw. 3: fail / 8.47 / **8.35** / 3.94 / 2.85
  - Out. Forw. 5: fail / 2.28 / **2.34** / 0.99 / 0.77
  - Out. 45 1: fail / 1.91 / **1.91** / 1.69 / 1.06
  - 10-sequence average (indoor + outdoor): DROID-SLAM 2.87, DPVO 1.38, DPV-SLAM 1.08

  Classical loop closure was disabled for DPV-SLAM. ORB-SLAM3 completes only 1 of 4 outdoor sequences — [arXiv 2607.06023](https://arxiv.org/html/2607.06023)
- TartanAir (15 test sequences; DROID's training domain): DROID-SLAM average 0.28, DPVO 0.24, DPV-SLAM 1.76 — [same](https://arxiv.org/html/2607.06023)
- DEVO (event VO) reports UZH-FPV MPE (%/m) against DPVO and notes that DPVO fails on one sequence — [arXiv 2312.09800](https://arxiv.org/pdf/2312.09800)

**EuRoC (indoor MAV)**
- EuRoC is saturated for DROID-style trackers: DROID-SLAM 0.022, DPV-SLAM++ 0.023, FoundationSLAM 0.019 — [MASt3R-SLAM](https://arxiv.org/html/2412.12392); [FoundationSLAM](https://arxiv.org/html/2512.25008)
- Feed-forward VGGT pipelines do poorly on it: VGGT-SLAM 0.749 (excluding divergent sequences), VGGT-Long 0.367 — [AIM-SLAM](https://arxiv.org/html/2603.05097)

**Feed-forward models on aerial imagery (not SLAM)**
- UAVFF3D: zero-shot VGGT averages ATE 54.29 and rotation 11.60 on 4 UAV test sets, against 20.57 / 3.96 after UAV fine-tuning. Test altitudes are 150-191 m with oblique and nadir views. The authors say "failures ... cannot be explained by appearance shift alone" — [arXiv 2605.17942](https://arxiv.org/html/2605.17942)
- UseGeo aerial blocks: VGGT gives "more reliable camera pose estimation" than DUSt3R/MASt3R, but all degrade with image count and resolution — [arXiv 2507.14798](https://arxiv.org/abs/2507.14798). A search snippet of the journal version says VGGT pose "may exhibit drift of up to 42 m" (not verified on the page) — [T&F](https://www.tandfonline.com/doi/full/10.1080/10095020.2025.2597491)
- UAV3DCrop (2026, crop surveys): VGGT and Pi3 lose pose and point-map accuracy on wheat, and MASt3R depth AbsRel swings fourfold between crops (search snippet) — [arXiv 2608.06404](https://arxiv.org/html/2608.06404v1)
- Indoor UAV robustness study (2026): MASt3R gets 0.026 m ATE at 10-15 lux, 31% better than DROID-SLAM (search snippet; custom indoor data) — [arXiv 2605.03678](https://arxiv.org/html/2605.03678v1)

**Other drone datasets found, with no DROID/foundation-SLAM baselines located**
- NTU VIRAL: outdoor DJI M600, **monochrome** global-shutter cameras, Leica total-station GT, short campus trajectories — [arXiv 2202.00379](https://arxiv.org/pdf/2202.00379)
- Zurich Urban MAV: urban streets flown at 5-15 m altitude, aimed at monocular VO/SLAM benchmarking — [EPFL news](https://actu.epfl.ch/news/release-of-the-zurich-urban-micro-aerial-vehicle-d/)

### Inferences
- **MARS-LVIG is the strongest aerial candidate.** It is public and in IJRR, has RTK GT, covers kilometre-scale RGB flights, and has 2026 baselines from all five relevant monocular systems (DROID-SLAM included). Per-sequence drift reaches about 5-6.5% on AMvalley02/03 and HKisland03, while HKairport is nearly solved. That gives both "room to improve" and "no harm" sequences.
- The nadir caveat matters. At 80-130 m the scene is close to a plane, so the depth prior mostly fixes the **altitude/scale** of a ground plane. That fits ada-slam's mechanism, since scale is the failure mode and vertical error is huge. But homogeneous valleys may break the tracker itself, not just the prior. This is an inference from the authors' failure analysis.
- Their metric (horizontal MAE as % of path, planar similarity alignment) is not ATE. Reporting both ATE and their metric would allow a direct comparison to the 2026 table.
- **UZH-FPV outdoor** is reviewer-familiar and low-altitude, and has DROID-family numbers (DROID-SLAM 1.9-8.4 m). But it is fisheye, high-speed and motion-blurred, which conflicts with the "decent image quality" condition where ada-slam wins. MASt3R-SLAM already needed undistortion for EuRoC.
- **TartanAir** is DROID's training domain and **EuRoC** is saturated at about 2 cm, so neither has room. EuRoC could still serve as a "no harm" check for the VGGT prior.
- **NTU VIRAL** (monochrome) and **Zurich Urban MAV** (low-altitude urban) fit "low-flying drone" well. Neither has published deep-monocular-SLAM baselines, so ada-slam would have to run DROID/HI-SLAM2/MASt3R baselines itself.

### Gaps
- Per-sequence path lengths and durations for the MARS-LVIG sequences used in 2608.18632 were not reported. The paper did not state the GT accuracy of the DJI flights or the frame subsampling.
- I found no paper running HI-SLAM2, Splat-SLAM or GLORIE-SLAM on any aerial dataset.
- I found no DROID/MASt3R results on UseGeo, Mid-Air, Zurich Urban MAV, NTU VIRAL or M3ED drone sequences.
- The UAVFF3D ATE units are unstated. A search snippet quoted "~89 → ~29" for VGGT, which differs from the fetched Table 4 average (54.29 → 20.57) and is probably a per-dataset value.

## Q4. Distillation: which outdoor/aerial/ground datasets beyond KITTI, M2DGR, RELLIS-3D, Replica and TUM are (a) reviewer-accepted and (b) show large monocular drift that a better or adapted depth prior could fix?

### Takeaway
Best pair for a credible generalisation story:
1. **4Seasons** (ground/driving): reviewer-accepted, RTK+VIO cm-level GT, used as the zero-shot long-range test by GigaSLAM, VGGT-Motion, SCE-SLAM and "Failure or Drift?". Reported drift is DROID-SLAM 158-176 m or OOM, VGGT-SLAM 168 m (4.7%), VGGT-Long 280 m (7.2%).
2. **MARS-LVIG** (aerial UAV): IJRR 2024, public, RTK, 2026 monocular baselines including DROID-SLAM and VGGT-SLAM 2.0, with 2-6.5% horizontal drift on valley/island sequences.

**Complex Urban** is the second ground option (VGGT-family 7.7-8.2% drift) and **UZH-FPV outdoor** the second aerial option (low-altitude, DROID baselines, but image quality is poor). **Oxford RobotCar** is the bridge to the continual-SLAM reviewers (CL-SLAM, CoVIO).

### Cited Findings

| Candidate | Type | Reviewer acceptance (who uses it) | Reported monocular drift / failure | VGGT domain overlap* | Source |
|---|---|---|---|---|---|
| **4Seasons** (TUM / Artisense; Munich; >350 km over one year; RTK-GNSS + stereo VIO GT "up to centimeter"; parking garage, urban, tunnels, countryside, highway) | Car | GCPR 2020 + IJCV-style 2023 benchmark. Long-range test in GigaSLAM, VGGT-Motion, SCE-SLAM, Failure-or-Drift (2025-2026) | DROID OOM on most, 175.63 / 158.19 where it ran; VGGT-SLAM 168.04 m (4.72%); VGGT-Long 280.25 m (7.16%); MASt3R-SLAM OOM; CUT3R TL; DPV-SLAM++ loop fails from "scale fragmentation" | Not in the brief's VGGT training list | [4Seasons 2020](https://arxiv.org/html/2009.06364), [4Seasons 2023](https://arxiv.org/pdf/2301.01147), [TUM page](https://cvg.cit.tum.de/data/datasets/4seasons-dataset), [VGGT-Motion](https://arxiv.org/html/2602.05508v1), [GigaSLAM](https://arxiv.org/html/2503.08071), [SCE-SLAM](https://arxiv.org/html/2601.09665) |
| **Complex Urban** (KAIST) | Car, dense high-rise urban | VGGT-Motion long-range set | VGGT-SLAM 444.63 m (7.73%), VGGT-Long 475.59 m (8.20%), MASt3R OOM, CUT3R TL | Not in list | [VGGT-Motion](https://arxiv.org/html/2602.05508v1) |
| **A2D2** (Audi) | Car | VGGT-Motion (ATE), GigaSLAM (qualitative only) | VGGT-SLAM 192.80 m (6.00%), VGGT-Long 182.93 m (5.69%) | Not in list | [VGGT-Motion](https://arxiv.org/html/2602.05508v1); GT conflict: [GigaSLAM](https://arxiv.org/html/2503.08071) |
| **KITTI-360** | Car (Karlsruhe) | GigaSLAM | DROID-SLAM avg 193.3 m; GigaSLAM 47.1 | KITTI-like (Virtual KITTI is in VGGT training) | [GigaSLAM](https://arxiv.org/html/2503.08071) |
| **Waymo Open** (9 x ~200 frames) | Car | VGGT-Long, VGGT-Motion, SCE-SLAM, VGGT-Align, LoRA3D | DROID 4.40, MASt3R 5.56, CUT3R 9.87, VGGT-Long 2.00-3.09 | Not in list, but short | [VGGT-Long v2](https://arxiv.org/html/2507.16443v2), [LoRA3D](https://arxiv.org/abs/2412.07746) |
| **Oxford RobotCar** | Car, one route over a year, RTK GT | CL-SLAM, CoVIO (continual-SLAM line) | Self-supervised baselines only (t_err); no DROID/VGGT numbers found | Not in list | [CoVIO](https://arxiv.org/pdf/2303.10149), [CL-SLAM](https://arxiv.org/pdf/2203.01578) |
| **MARS-LVIG** (21 seqs; 80-130 m; up to 7.148 km; RTK) | UAV, nadir | IJRR 2024 dataset; 2026 monocular SLAM benchmark | Horizontal MAE as % of path, DROID / MASt3R / VGGT-SLAM 2.0: mean 2.38 / 4.23 / 3.08; worst AMvalley02 6.37 (DROID), HKisland03 6.35 (DROID; MASt3R failed); vertical poor | Not in list (aerial nadir) | [arXiv 2608.18632](https://arxiv.org/html/2608.18632v1), [IJRR-LVIG](https://lawrence-cn.github.io/files/IJRR-LVIG.pdf) |
| **UZH-FPV** (outdoor forward / 45°) | Low-altitude racing drone | Standard VIO benchmark; DROID / DPVO / DPV-SLAM table 2026 | DROID-SLAM 4.29 / 8.35 / 2.34 / 1.91 m on 4 outdoor sequences; DPV-SLAM 0.29-2.85 | Not in list | [arXiv 2607.06023](https://arxiv.org/html/2607.06023) |
| **EuRoC** | Indoor MAV | Universal | DROID 0.022 (saturated); VGGT-SLAM 0.749, VGGT-Long 0.367 | Not in list | [MASt3R-SLAM](https://arxiv.org/html/2412.12392), [AIM-SLAM](https://arxiv.org/html/2603.05097) |
| **TartanAir** | Synthetic (incl. aerial-like) | Universal | DROID 0.28 avg | DROID's training set | [arXiv 2607.06023](https://arxiv.org/html/2607.06023) |
| NTU VIRAL / Zurich Urban MAV | Low-altitude drone | VIO/LiDAR community | No deep-monocular SLAM baselines found | Not in list | [NTU VIRAL](https://arxiv.org/pdf/2202.00379), [Zurich MAV](https://actu.epfl.ch/news/release-of-the-zurich-urban-micro-aerial-vehicle-d/) |

*The VGGT overlap column uses the training-set list given in the task brief; it was not re-verified from the VGGT paper here.

- 4Seasons access: registration required, exclusive commercial rights with Artisense, and GT withheld for the benchmark sequences (other recordings have public GT) — [TUM 4Seasons page](https://cvg.cit.tum.de/data/datasets/4seasons-dataset), [4Seasons 2023](https://arxiv.org/pdf/2301.01147)

### Inferences
- **Why 4Seasons fits ada-slam's mechanism.** The routes are long (kilometres), drive through turns and urban/countryside streets, run in daytime conditions (pick the sunny/cloudy daytime recordings over the evening and rain ones), and come from a domain (Munich, car-mounted stereo rig) that is not in the brief's VGGT training list. VGGT-based pipelines show their worst published drift there (4.7-7.2%) and DROID-SLAM is at 158-176 m, so there is plenty of room. Caveats: the size of the sequences (DROID OOM), and possibly loop closures on the loop routes (Office Loop, Neighborhood, City Loop). Choose non-looping or long-arc segments, or report with loop closure disabled, to stay in the regime where ada-slam has shown gains. Whether 4Seasons' cameras are colour or grayscale was **not verified**, and it matters for VGGT.
- **Complex Urban** has the largest reported VGGT-family percentage drift (about 8%) and is a good second ground dataset. Its reviewer footprint in the deep monocular SLAM line is thinner (one 2026 arXiv paper found).
- **MARS-LVIG** is the best aerial choice for "room + credibility + public". The AMvalley01-03 and HKisland02/03 sequences have the most drift across systems, while HKairport and AMtown01 are near-solved, which makes them natural "does no harm" controls. Nadir planarity and homogeneous terrain may cause tracker failures that no prior can fix, so start with AMtown, then AMvalley, then HKisland.
- **For reviewers**, the strongest package is: one ground dataset already used as a long-range stress test by the VGGT-family papers (4Seasons), plus one aerial dataset with a fresh multi-system monocular baseline table (MARS-LVIG). Optionally add Waymo as a short "no harm" check and Oxford RobotCar as the link to the CL-SLAM/CoVIO continual-learning literature.
- **Avoid** KITTI-360 (KITTI-like, so VGGT is close to in-domain, matching the user's KITTI 00 null result), Virtual KITTI (in VGGT training), TartanAir (DROID training) and EuRoC (saturated).

### Gaps
- I found no published DROID/HI-SLAM-style baselines on M2DGR-like **campus ground-robot** datasets (BotanicGarden, FusionPortable, MCD, TartanDrive, Wild-Places). These were not searched in depth and remain unknown.
- The licence and download size of MARS-LVIG and 4Seasons sequences were not checked. Per the constraints, nothing was downloaded.
- I did not verify whether 4Seasons and Complex Urban provide RGB (colour) images, which VGGT needs.
- No source directly measures how much of the 4Seasons or MARS-LVIG drift is *scale* drift rather than rotation drift. The VGGT-Align KITTI 08 scale-compression analysis is the only per-sequence scale evidence found.
