# Test-time adaptation, self-calibration and online/LoRA fine-tuning of depth and 3D geometric foundation models (2023-2026)

Notes compiled 2026-12-04. GitHub star counts, licence files and last-push dates were read from the public GitHub REST API on 2026-12-04 (the `api.github.com/repos/...` URLs cited below). Where a fact comes only from a search-engine snippet of a paper (the full page was not read), this is marked "(search snippet)".

## Q1. Which methods do test-time adaptation / self-calibration of 3D/depth foundation models?

### Takeaway
Since late 2024 there has been a lot of work on adapting 3D/geometric foundation models at test time, and in 2026 several methods target VGGT directly. **AdaVGGT** (Dec 2026) is almost the same recipe as ours: frozen VGGT, rank-8 LoRA, online over the video, no GT, KITTI ATE. **Online3R** (CVPR 2026) is the closest mechanism: prompts updated inside MASt3R-SLAM, using the SLAM's own fused geometry as pseudo-GT. Other VGGT-family methods are per-scene (Free Geometry, Self-Geometry) or LayerNorm-only (VGGT-Align). On the single-image depth side (Depth Anything, UniDepth, Metric3D, MoGe, Marigold, DepthPro), true self-supervised weight adaptation is sparse. Most methods need an external signal (sparse LiDAR/SfM points, known intrinsics, diffusion priors). I found none that fine-tunes Metric3D or UniDepth on SLAM pseudo-labels.

### Cited Findings

#### A. VGGT-family (VGGT, pi3, Depth Anything 3), adapted without GT

**AdaVGGT: Self-Supervised Test-Time Adaptation of VGGT** (Shan, Chen, Xiu, Wang; arXiv 2612.03732, submitted 2 Dec 2026; no venue listed)
- Online TTA of VGGT. The backbone is frozen, and lightweight LoRA parameters in the **depth and camera-pose heads** are optimised during inference on the input video. Losses are multi-view photometric reprojection plus cross-frame depth consistency. No offline training, auxiliary data or optical flow is used. — [arXiv abs](https://arxiv.org/abs/2612.03732)
- LoRA rank r = 8 (an ablation over r = 1 to 64 on KITTI 09 shows no consistent trend). Adapters sit in all Linear/Conv2d/ConvTranspose2d layers of the depth and camera heads, with B initialised to zero. Backbone features are computed once and cached. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- Loss: photometric SSIM+L1 (alpha 0.85) plus a depth-consistency residual (lambda 0.5). Validity masks cover projection, **sky (SAM3 outdoors)**, auto-masking and scale consistency. Frame offsets are {1, 3, 5}. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- Streaming: overlapping chronological chunks (KITTI Odometry w = 60, overlap 30; indoor 30/15). Each chunk inherits the LoRA weights **and the Adam state** from the previous chunk. KITTI uses 70 Adam updates per chunk at LR 3e-4. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- Limitations stated by the authors: it needs **calibrated intrinsics** (with VGGT-predicted intrinsics the gains largely disappear), sliding-window processing is expensive, and outdoor sky masking depends on SAM3. — [arXiv HTML](https://arxiv.org/html/2612.03732)

**Self-Geometry** (Youn, Kye, Bae, Oh; arXiv 2608.10708v1, 11 Aug 2026)
- Per-scene, GT-free, plug-and-play TTA for **VGGT, pi3 and DA3 (Giant/Large/Base/Small)**. LoRA goes only into the QKV weights of the attention blocks, with the pretrained weights frozen. It adds 18.87M parameters (+1.5 %) for VGGT and 1.18M for DA3-Small. — [arXiv HTML](https://arxiv.org/html/2608.10708v1)
- Signal: LightGlue pseudo-correspondences, computed once per scene. It uses a point-to-point multi-view consistency loss and a point-to-line epipolar consistency loss with gradient disentanglement, plus three regularisers against drift. It runs 50 AdamW iterations per scene and keeps the checkpoint that minimises the loss product. — [arXiv HTML](https://arxiv.org/html/2608.10708v1)

**Free Geometry: Refining 3D Reconstruction from Stronger Versions of Itself** (Dai, Yang; arXiv 2604.14048, v1 15 Apr 2026, v2 24 Nov 2026)
- The model is its own teacher. A multi-view consensus prediction over the full scene supervises the same model run on masked partial-view subsets (pose and depth). **Only normalisation layers** are updated. It is per-scene and takes about 2 minutes per scene on one GPU. — [arXiv abs](https://arxiv.org/abs/2604.14048)
- Supported models are VGGT, DA3-Giant, VGGT-Omega, pi3 and DVLT. About 0.3M trainable parameters are updated for 20 steps, and the released weights are restored before the next scene. — [GitHub README](https://github.com/yuhangdai427/Free-Geometry)

**VGGT-Align** (Zhang, Wu, Li, Wang; arXiv 2608.15260, 15 Aug 2026; ACM Multimedia 2026)
- A long-sequence chunked VGGT pipeline whose TTA step "fine-tunes only normalization-layer parameters" with multi-objective self-supervision. It reports up to 32 % ATE reduction. — [arXiv abs](https://arxiv.org/abs/2608.15260)
- The updated parameters are LayerNorm scale and bias. Losses are photometric warping (SSIM+L1), confidence-weighted geometric-centroid consistency and second-order temporal smoothness of translations. (search snippet) — [arXiv PDF](https://arxiv.org/pdf/2608.15260); [Emergent Mind summary](https://www.emergentmind.com/papers/2608.15260)
- Updates take effect in the next chunk's forward pass and are accumulated across chunks by default (search snippet). — [arXiv PDF](https://arxiv.org/pdf/2608.15260)

**GPA-VGGT** (Xu et al.; arXiv 2601.16885, v1 23 Jan 2026, v3 2 Apr 2026)
- Self-supervised adaptation of VGGT to large-scale localisation on unlabeled sequences. It trains the local/global cross-view attention layers and the camera and depth heads (the abstract does not say whether this is full fine-tuning or LoRA), using photometric plus geometric sequence-wise losses. It converges within hundreds of iterations. — [arXiv abs](https://arxiv.org/abs/2601.16885v2)

#### B. DUSt3R / MASt3R / MonST3R adapted without GT

**LoRA3D: Low-Rank Self-Calibration of 3D Geometric Foundation Models** (Lu, Yang, Xu, Li, Ivanovic, Pavone, Wang; arXiv 2412.07746, Dec 2024; ICLR 2025)
- Pipeline: (1) run DUSt3R on calibration pairs; (2) robust global alignment that treats confidence as an optimisable weight with a Geman-McClure-style closed-form update, w = C/(1+‖e‖/mu)^2 with mu = 0.01, over 300 Adam steps; (3) keep points with calibrated weight > 1.5 as pseudo-labels; (4) fine-tune with the original DUSt3R loss. — [arXiv HTML](https://arxiv.org/html/2412.07746v1)
- Rank-16 LoRA on all attention weights. Each adapter is under 18 MB. It uses 10 calibration images per scene at 512x384, AdamW, 10 epochs. Fine-tuning takes under 3.5 min and the whole process about 5 min. — [arXiv HTML](https://arxiv.org/html/2412.07746v1); [arXiv abs](https://arxiv.org/abs/2412.07746)
- It is per-scene and offline: the model is calibrated on a calibration split and then evaluated on test images. Appendix A.5 applies it to MASt3R, with gains the authors call "mostly marginal". — [arXiv HTML](https://arxiv.org/html/2412.07746v1)

**Test3R: Learning to Reconstruct 3D at Test Time** (Yuan, Shen, Wang, Yang, Wang, NUS; arXiv 2506.13750; NeurIPS 2025)
- Visual prompt tuning with the backbone frozen: 32 prompts per encoder layer, +0.79M parameters on a 572M model. The loss is cross-pair consistency over triplets: the reference-view pointmaps from two pairs that share I1 must agree. It runs 1 epoch per scene over up to 165 triplets. It is applied to **DUSt3R**, with MASt3R and MonST3R also shown. It is per-scene. — [arXiv HTML](https://arxiv.org/html/2506.13750v1); [NeurIPS page](https://neurips.cc/virtual/2025/poster/117756)

**Online3R** (Zhou, Yan, Xue, Wu, Deng, Zha; arXiv 2604.09480, 10 Apr 2026; CVPR 2026)
- The base is **MASt3R inside the MASt3R-SLAM pipeline**. Learnable prompts (length 32, dim 1024) are inserted in the MASt3R encoder, and the model stays frozen. — [arXiv HTML](https://arxiv.org/html/2604.09480); [CVPR 2026 poster](https://cvpr.thecvf.com/virtual/2026/poster/36909)
- **Local loss**: L1 between a keyframe's *fused* pointmap and the single-shot prediction. The fused pointmap is a confidence-weighted running average of repeated estimates from later frames, and it serves as pseudo-GT. **Global loss**: L1 between two predictions of the current keyframe, each paired with a random historical keyframe from the buffer. Total loss = 0.5·local + 0.5·global. There is one AdamW step (LR 1e-4) per new keyframe. — [arXiv HTML](https://arxiv.org/html/2604.09480)

**Dark3R adapters inside MASt3R-SLAM** ("Confidently Lost", Rajule, Neelamagam, Bera; arXiv 2611.30173, 23 Nov 2026)
- Uses Dark3R's LoRA on MASt3R cross-attention projections, described as a LoRA distillation of MASt3R on real photon-starved raw images. The adapter is merged offline into a drop-in checkpoint (288 tensors change; the heads are unchanged). This is domain adaptation done offline, not test-time. — [arXiv HTML](https://arxiv.org/html/2611.30173)

#### C. Recurrent/streaming "test-time training" of state, not weights (CUT3R family and others)

**TTT3R: 3D Reconstruction as Test-Time Training** (Chen, Chen, Xiu, Chen, Geiger; arXiv 2509.26645; ICLR 2026)
- Treats CUT3R's memory state as fast weights. The per-token learning rate is a sigmoid of the summed state-observation cross-attention, i.e. a closed-form, confidence-based rate. It is **training-free**: no network weights are trained and no parameters are added. — [arXiv HTML v2](https://arxiv.org/html/2509.26645v2); [ICLR 2026](https://iclr.cc/virtual/2026/poster/10008709)

**Info3R** (Baek, Bae, Kwon, Kim; arXiv 2609.21938, 18 Sep 2026)
- Scales the online state update by how informative each frame is, with a dynamic state reset triggered by cumulative update magnitude and confidence, followed by anchor-to-world alignment. The base model is not named on the abstract page. — [arXiv abs](https://arxiv.org/abs/2609.21938)

**Scal3R** (Xie et al., ZJU; arXiv 2604.08542, 9 Apr 2026; repo says CVPR 2026 Highlight)
- Adds a Global Context Memory to VGGT. Lightweight MLP fast weights (2 to 4M) are updated per chunk with a self-supervised dot-product loss. It **requires end-to-end pretraining** with the VGGT backbone (60k iterations on 32 A800 GPUs, about 3 days), so it is not a plug-in for a frozen VGGT. — [arXiv HTML](https://arxiv.org/html/2604.08542); [GitHub](https://github.com/zju3dv/Scal3R)

**VGGT-X** (Liu et al.; arXiv 2509.25191, Sep 2025)
- A memory-efficient VGGT implementation with adaptive global alignment and robust 3DGS training for dense COLMAP-free NVS. The described pipeline contains **no weight adaptation**, so it is not a TTA method. It reports naive VGGT VRAM growing from 5.6 GB at 20 views to 40.6 GB at 200 views, and scaling to 1000+ images. — [arXiv HTML](https://arxiv.org/html/2509.25191v2); [project page](https://dekuliutesla.github.io/vggt-x.github.io)

#### D. Supervised target-domain fine-tuning of VGGT-class models (for context, not GT-free)

**UAVFF3D** (Yang, Wang, Li, Zhang; arXiv 2605.17942v2, 19 May 2026)
- Fine-tunes VGGT, pi3, MapAnything and pi3X on UAV data with GT-style targets (depth, rays, poses) inside the MapAnything training framework. LoRA is not mentioned. It uses AdamW with LR 5e-6 for 10 epochs at 518 px. VGGT AbsRel goes 0.042 to 0.028 and pose ATE 54.29 to 20.57. — [arXiv HTML](https://arxiv.org/html/2605.17942v2)
- I found no paper that LoRA-fine-tunes VGGT for the UAV domain. The UAV search turned up only UAVFF3D's (apparently full) fine-tuning. — [search result: UAVFF3D](https://arxiv.org/html/2605.17942v2)

#### E. Monocular depth foundation models (Depth Anything v1/v2/3, UniDepth, Metric3D, MoGe, Marigold, DepthPro)

**Re-Depth Anything** (Bhattarai, Rhodin; arXiv 2512.17908, v1 19 Dec 2025; CVPR 2026 Findings)
- Per-image test-time self-supervision for **Depth Anything V2** (also applied on DA3). It updates only intermediate embeddings and decoder weights. The signal is re-lighting of the predicted depth plus Score Distillation Sampling from a 2D diffusion model, a shape-from-shading cue. — [arXiv abs](https://arxiv.org/abs/2512.17908)

**Marsal et al., "A Simple yet Effective Test-Time Adaptation for Zero-Shot Monocular Metric Depth Estimation"** (arXiv 2412.14103; IROS 2025)
- Rescales **Depth Anything** predictions using sparse 3D points from low-res LiDAR, or from SfM with IMU poses. It avoids fine-tuning. — [arXiv abs](https://arxiv.org/abs/2412.14103)

**IntriAdapt** (Chen et al.; arXiv 2610.24607, 17 Oct 2026)
- A LoRA adapter on a frozen geometry foundation model, self-supervised by **known camera intrinsics** used as an output-side verifier: a closed-form residual between the predicted point-cloud rays and the intrinsics rays. Adapting on a short sequence generalises to other sequences from the same camera, and held-out frames are processed feed-forward. Base models are not named on the abstract page. — [arXiv abs](https://arxiv.org/abs/2610.24607)

**CAPA: Depth Completion as Parameter-Efficient Test-Time Adaptation** (Ke, Zhou, Huang, Ren, Shen, Schindler, Leal-Taixe, Huang; arXiv 2602.14751, 16 Feb 2026)
- The foundation-model backbone stays frozen and only PEFT parameters (LoRA or VPT) are updated at inference from sparse observations. For video, parameters are shared across the sequence (all frames adapted jointly). It is described as compatible with "any ViT-based FM". — [arXiv abs](https://arxiv.org/abs/2602.14751)

**WeSTAR** (Huang et al.; arXiv 2511.14238; AAAI 2026)
- LoRA adaptation of the Depth Anything series using a dense self-training objective, pairwise ordinal weak labels, a weight-regularisation loss on the LoRA updates and semantically-aware hierarchical normalisation. This is domain-level adaptation, not streaming. — [arXiv abs](https://arxiv.org/abs/2511.14238)

**EM-ViT** (Chatziparaschis, Georgakis, Ansar, Khattak, Karydis; arXiv 2611.14958, 11 Nov 2026)
- Online adaptation during robot operation. A lightweight ViT predicts a dense disparity refinement and a scalar effective baseline on top of a foundation-model relative-depth prior. Supervision is sparse LiDAR plus optional ego-motion, with a gradient-matching loss to keep structure. — [arXiv abs](https://arxiv.org/abs/2611.14958)
- (search snippet) Uses DAv2 ViT-S. It is evaluated on Garage, **CitrusFarm** and KITTI. Average L1 over 0-10 m is 0.97 m, 32 % (31 cm) better than the strongest online-adapted DAv2 baseline, with 16 % less onboard training time. It beats Marsal et al. except on KITTI 0-10 m. CitrusFarm results stay at about 0.64-0.66 with LiDAR availability between 3 % and 40 %. — [arXiv PDF](https://arxiv.org/pdf/2611.14958)
- Conflict: the abstract page names only KITTI. CitrusFarm and Garage come only from the search snippet of the PDF.

**SOL-SLAM / Ji et al., "An Online Adaptation Method for Robust Depth Estimation and Visual Odometry in the Open World"** (arXiv 2504.11698, 16 Apr 2025)
- Online adaptation of a monocular depth network with lightweight refiner modules. Pseudo-depths come from VO camera poses, with semantic valid masks, in a VO-depth "measure-calibrate-remeasure" loop. The abstract does not say whether the depth network is a foundation model. — [arXiv abs](https://arxiv.org/abs/2504.11698)

**Agriculture-specific, supervised or distilled rather than self-supervised** (search snippets; the MDPI page returned HTTP 403 when fetched)
- SARE-Depth (CitrusFarm metric depth): the student is trained from dataset reference depths and offline Depth Pro targets, then frozen. Full DPTHead fine-tuning gave the lowest AbsRel, 0.220 ± 0.006. — [MDPI Agriculture 16(21):2444](https://www.mdpi.com/2077-0472/16/21/2444)
- AgriLoRA-DA: LoRA on Depth-Anything-V2 plus a LiteFPNHead decoder, supervised. — [MDPI Agronomy 16(10):972](https://www.mdpi.com/2073-4395/16/10/972)

**Other domain PEFT/self-supervised adaptations of Depth Anything** (search snippets / repo descriptions)
- EndoDAC (MICCAI 2024): "Efficient Adapting Foundation Model for Self-Supervised Depth Estimation from Any Endoscopic Camera". — [GitHub](https://github.com/BeileiCui/EndoDAC)
- Endo3DAC: GDV-LoRA layers, convolutional neck and trainable decoder heads on frozen transformer blocks, self-supervised. — [arXiv PDF](https://arxiv.org/pdf/2503.15917)
- StereoAdapter: LoRA in a DA-V2 encoder for self-supervised underwater stereo. — [arXiv PDF](https://arxiv.org/pdf/2509.16415)

**Older non-foundation precursors** (relevant mechanism, pre-2023 or not foundation models)
- SfM-TTR (CVPR 2023): "Using Structure from Motion for Test-Time Refinement of Single-View Depth Networks". The code is GPL-3.0, last pushed 2022-11-18. — [GitHub](https://github.com/serizba/SfM-TTR); [API](https://api.github.com/repos/serizba/SfM-TTR)
- SelfTune: fine-tunes a pretrained depth network using metric-scaled SLAM poses, with no dense GT (arXiv 2203.05332, i.e. 2022). — [arXiv PDF](https://arxiv.org/pdf/2203.05332)
- Li et al., ICRA 2023, test-time domain adaptation for monocular depth: self-training with a self-supervised branch, scale alignment and pseudo-label consistency filtering. — [project page](https://vas.mpi-inf.mpg.de/ttda-depth/)
- Li et al., BMVC 2023, "On-Site Adaptation": pseudo-labels initialised from a monocular depth network, then lightweight online fine-tuning. — [BMVC PDF](https://papers.bmvc2023.org/0901.pdf)
- Metric3D v2 uses its pre-finetuned model's predictions as pseudo-labels during fine-tuning and feeds its metric depth into DROID-SLAM. This is not test-time adaptation. — [arXiv HTML](https://arxiv.org/html/2404.15506)

**Names in the brief that do not match a depth-foundation TTA paper**
- "MonoTTA" is "Fully Test-Time Adaptation for Monocular 3D **Object Detection**", not depth. — [ResearchGate](https://www.researchgate.net/publication/384462580_MonoTTA_Fully_Test-Time_Adaptation_for_Monocular_3D_Object_Detection)
- "VGGT-Long++" does not appear to exist under that name; searches returned only VGGT-Long and related methods. — [VGGT-Long arXiv](https://arxiv.org/html/2507.16443v1)

### Inferences
- The field now splits along four axes: (i) what is adapted (LoRA in heads, LoRA in QKV, LayerNorm only, prompts, or recurrent state); (ii) the signal (photometric, cross-view/epipolar consistency, self-distillation from a stronger multi-view pass, robust-optimisation pseudo-labels, SLAM-fused pseudo-GT, intrinsics, sparse LiDAR/SfM); (iii) per-scene vs streaming; (iv) whether the host system is a SLAM back end or the foundation model's own feed-forward pipeline.
- Our recipe (LoRA on the VGGT aggregator, depth-only L1 against gauge-normalised SLAM-refined depth, sparse keyframe schedule with replay, prior consumed by a DROID-style tracker) has no exact match. AdaVGGT adapts the heads only with photometric/consistency losses inside VGGT's own chunk pipeline. Online3R uses SLAM-fused pseudo-GT, but on MASt3R with prompts and indoor data only.
- LoRA3D's confidence-re-weighted robust alignment is the closest published analogue to our "prefix adaptation" ablation: calibrate on a small subset, then freeze.

### Gaps
- I found no published method that fine-tunes **UniDepth, Metric3D, MoGe, Marigold or DepthPro** at test time from SLAM/SfM pseudo-labels. CAPA and IntriAdapt may cover some of them, but their abstract pages do not name the base models.
- No "DepthTTA" paper and no Depth Anything adaptation for forests was found under those names.
- LoRA3D's MASt3R numbers beyond the appendix examples, VGGT-Align's exact loss weights, and GPA-VGGT's datasets were not read.
- Marigold-specific test-time guidance (e.g. Marigold-DC) was not checked.

## Q2. What do they report, and do any evaluate trajectory accuracy in SLAM/VO?

### Takeaway
Seven of the methods report trajectory ATE. **AdaVGGT** (KITTI Odometry mean ATE 18.09 to 6.15 m), **VGGT-Align** (KITTI 29.41 to 19.99 m vs VGGT-Long), **Scal3R** (KITTI 14.55 m, but needs retraining), **Info3R** (1.68x lower KITTI ATE than LongStream), **Online3R** (TUM RGB-D 0.027 vs MASt3R-SLAM 0.030 m), **LoRA3D** (Waymo/TUM ATE up to −88 % / −68 %, from global alignment rather than SLAM) and **TTT3R** (TUM-dynamics/ScanNet). Only Online3R and the Dark3R study evaluate inside a real SLAM back end (MASt3R-SLAM). None evaluates on off-road, campus or garden datasets like RELLIS, M2DGR or BotanicGarden, and none feeds an adapted depth prior into a DROID-style tracker.

### Cited Findings

#### Trajectory/pose results
- **AdaVGGT**, KITTI Odometry, 11 sequences, Sim(3) ATE after loop closure: raw VGGT in the same chunked pipeline 18.09 m vs AdaVGGT **6.15 m**. Before loop closure: 31.78 vs 8.87 m. AdaVGGT improves all 11 sequences. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- AdaVGGT Table 1 baselines (mean KITTI ATE, m): ORB-SLAM3 16.30, ORB-SLAM2 (w/ LC) 54.82, LDSO 22.43, **DROID-SLAM 100.28**, DPV-SLAM++ 25.75, VGGT-Long(60) 26.36, VGGT-Long(90) 22.72, Scal3R 14.55, VGG-T3 47.95, VGGT-Align 19.99, TTT3R 177.73 (184.18 under its own protocol). CUT3R and VGGT go out of memory on most or all sequences. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- Inconsistency: AdaVGGT lists VGGT-Align at 19.99 m in Table 1 but 18.06 m in its efficiency analysis. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- AdaVGGT also reports VKITTI2 global ATE 1.19 → 1.11 m and local ATE 0.12 → 0.07 m, ScanNet++ AUC@30 0.820 → 0.843 and 7Scenes AUC@30 0.772 → 0.796. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- **VGGT-Align**: up to 32 % ATE reduction on long-sequence benchmarks. — [arXiv abs](https://arxiv.org/abs/2608.15260). KITTI average ATE 29.41 (VGGT-Long) → 19.99 m, but **worse on KITTI 02** (47.04 vs 37.56 m), attributed to rotational drift (search snippet). — [arXiv PDF](https://arxiv.org/pdf/2608.15260)
- **Scal3R**: KITTI Odometry ATE 14.55 m vs VGGT-Long 25.94 m; Virtual KITTI 0.85 m. — [arXiv HTML](https://arxiv.org/html/2604.08542)
- **Info3R**: on average 1.68x lower ATE than LongStream on KITTI Odometry. — [arXiv abs](https://arxiv.org/abs/2609.21938)
- **TTT3R**: about 2x better global pose estimation than baselines. Evaluated with Sim(3) ATE on TUM-dynamics and ScanNet, video depth on KITTI and Bonn, and reconstruction on 7-Scenes. — [arXiv HTML v2](https://arxiv.org/html/2509.26645v2)
- **Online3R** inside MASt3R-SLAM (monocular RGB):
  - TUM RGB-D average ATE 0.027 m vs MASt3R-SLAM 0.030 m (calibrated), and 0.056 vs 0.060 m (uncalibrated).
  - NRGBD 0.076 vs 0.090 m.
  - 7-Scenes accuracy 0.039 vs 0.068.
  - There is **no outdoor or KITTI evaluation**. Test3R appears as an offline dense baseline. — [arXiv HTML](https://arxiv.org/html/2604.09480)
- **LoRA3D**: Waymo ATE reduced by up to 88 % and focal error by up to 79 %, improving 116 of 150 segments. TUM ATE improved by up to 68 %. Pose comes from DUSt3R global alignment, not a SLAM system. There are no depth metrics and no RPE. — [arXiv HTML](https://arxiv.org/html/2412.07746v1)
- **Dark3R in MASt3R-SLAM** (ETH3D-SLAM dark sequences):
  - Usable trajectories go from 1/6 (stock) to 5/6 (adapted). Errors remain at metre scale.
  - einstein_dark 1.522 → 1.639 m, i.e. slightly worse.
  - On one bright raw scene, ATE gets worse: 0.178 → 0.421 m (+137 %). — [arXiv HTML](https://arxiv.org/html/2611.30173)
- **UAVFF3D** (supervised, not GT-free): VGGT pose ATE 54.29 → 20.57 after UAV fine-tuning (units not stated); pi3 60.39 → 14.52. — [arXiv HTML](https://arxiv.org/html/2605.17942v2)

#### Methods that report only pairwise pose AUC, reconstruction or depth (no trajectory)
- **Self-Geometry**: pose AUC@1/3/30 and geometry F1; no AbsRel, ATE or RPE. VGGT on ETH3D AUC@3 0.20 → 0.27 (+37.3 %); DA3-Base HiRoom geometry +85.2 %. It compares against TCO and Free Geometry. — [arXiv HTML](https://arxiv.org/html/2608.10708v1)
- **Free Geometry**: +8.8 % average AUC@3 and +3.9 % point-map inlier ratio across 4 datasets and 5 models. — [arXiv abs](https://arxiv.org/abs/2604.14048). AdaVGGT reports Free Geometry with the best ScanNet++ AbsRel (0.039 vs AdaVGGT 0.041). — [AdaVGGT HTML](https://arxiv.org/html/2612.03732)
- **Test3R**: reconstruction on 7Scenes (Acc/Comp 0.105/0.136 vs DUSt3R 0.146/0.181) and NRGBD. Multi-view depth AbsRel on DTU 3.3 → 2.0 and on ETH3D 3.3 → 3.2. **No camera pose metric.** — [arXiv HTML](https://arxiv.org/html/2506.13750v1)
- **Depth metrics in AdaVGGT**: KITTI Depth AbsRel 0.064 → 0.060 (TTT3R 0.087, VGG-T3 0.067); VKITTI2 0.065 → 0.055; 7Scenes 0.073 → 0.067. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- **Re-Depth Anything, Marsal et al., IntriAdapt, CAPA, WeSTAR**: their abstract pages report depth/geometry improvements but no trajectory evaluation and no numbers. — [Re-Depth](https://arxiv.org/abs/2512.17908); [Marsal](https://arxiv.org/abs/2412.14103); [IntriAdapt](https://arxiv.org/abs/2610.24607); [CAPA](https://arxiv.org/abs/2602.14751); [WeSTAR](https://arxiv.org/abs/2511.14238)
- **SOL-SLAM** says it evaluates depth and VO on "urban, in-house datasets and a robot platform". The abstract gives no metric names. — [arXiv abs](https://arxiv.org/abs/2504.11698)

### Inferences
- AdaVGGT's KITTI gain is measured with VGGT itself as the tracker (chunked VGGT plus pose-graph loop closure). It does not show that a better *depth prior* helps a DROID-style tracker. In our project's own KITTI 01-10 screen (from project memory, not a published source), online adaptation rarely helped in-domain KITTI. AdaVGGT's improvement on all 11 sequences may therefore come mostly from adapting the camera head and chunk poses, which a frozen-depth-prior setup cannot benefit from.
- DROID-SLAM's 100.28 m mean KITTI ATE in AdaVGGT's table shows the host system matters more than the prior on KITTI. Comparisons should be made within one host, i.e. our HI-SLAM2.
- The Dark3R study is a cautionary example for our setting: offline adaptation to a hard domain raised robustness (more usable runs) but worsened ATE on easy scenes.

### Gaps
- No method reports results on RELLIS-3D, M2DGR, BotanicGarden or other off-road/garden sequences. CitrusFarm appears only in EM-ViT, as depth L1 with LiDAR-supervised adaptation (search snippet).
- Per-sequence KITTI numbers for AdaVGGT and VGGT-Align were not extracted, beyond VGGT-Align's seq 02.
- Info3R's base model and other datasets, GPA-VGGT's ATE values and Re-Depth Anything's benchmarks were not found in the pages read.

## Q3. Which have runnable public code and how heavy are they?

### Takeaway
Methods with runnable code: AdaVGGT (very new, 7 stars, no licence file, peak **26-40 GiB**, so too much for a shared 24 GB RTX 4090 without changes), Free Geometry (CC BY 4.0, ~2 min/scene, memory not stated), VGGT-Align (VGGT licence, 12 GiB peak), Test3R (DUSt3R CC BY-NC-SA, ~40 s/scene on a 4090), TTT3R (6 GB, 20 FPS), Scal3R (needs its own pretrained checkpoint) and Re-Depth Anything / Marsal rescaling on the depth side. **No public code was found** for LoRA3D, Online3R ("coming soon"), Self-Geometry (the repo appears to be a project page only), GPA-VGGT (repo 404), IntriAdapt, CAPA, WeSTAR or EM-ViT ("will be released").

### Cited Findings

| Method | Code | Stars / last push (2026-12-04) | Licence | Compute reported | Source |
|---|---|---|---|---|---|
| AdaVGGT | github.com/shaoyaoqw/AdaVGGT | 7 / 2026-12-03 (created 2026-10-04) | No LICENSE file (API 404); vendored third-party licences kept | 0.41 s/update; **peak 26.42 GiB allocated, 40.35 GiB max device**; ~22,200 s for 769 KITTI chunks; KITTI launcher written for 8 GPUs; PyTorch 2.8 / CUDA 12.8 | [repo](https://github.com/shaoyaoqw/AdaVGGT), [API](https://api.github.com/repos/shaoyaoqw/AdaVGGT), [paper](https://arxiv.org/html/2612.03732) |
| Free Geometry | github.com/yuhangdai427/Free-Geometry | 293 / 2026-11-25 | CC BY 4.0 (own code); patches and weights keep upstream licences | ~2 min/scene, one GPU; memory not stated | [repo](https://github.com/yuhangdai427/Free-Geometry), [API](https://api.github.com/repos/yuhangdai427/Free-Geometry) |
| VGGT-Align | github.com/WZ-CS/VGGT-Align | 25 / 2026-08-22 | LICENSE file = Meta "VGGT License v1" | peak 12.36 GiB (as measured by AdaVGGT) | [API](https://api.github.com/repos/WZ-CS/VGGT-Align), [licence](https://api.github.com/repos/WZ-CS/VGGT-Align/license), [AdaVGGT](https://arxiv.org/html/2612.03732) |
| Test3R | github.com/nopQAQ/Test3R | 130 / 2025-06-17 | DUSt3R CC BY-NC-SA 4.0 | ~30 s TTT, ~40 s total vs 10 s DUSt3R, RTX 4090; +0.79M params | [API](https://api.github.com/repos/nopQAQ/Test3R), [licence](https://api.github.com/repos/nopQAQ/Test3R/license), [paper](https://arxiv.org/html/2506.13750v1) |
| TTT3R | github.com/Inception3D/TTT3R | 744 / 2026-05-11 | CUT3R CC BY-NC-SA 4.0 + MIT for TTT3R code | ~20 FPS, 6 GB for thousands of frames; run on a 48 GB GPU | [API](https://api.github.com/repos/Inception3D/TTT3R), [licence](https://api.github.com/repos/Inception3D/TTT3R/license), [paper](https://arxiv.org/html/2509.26645v2) |
| Scal3R | github.com/zju3dv/Scal3R | 555 / 2026-09-15 | "Project Registration License (PRL) v1.0" | 2.53 FPS on RTX 4090 for ~758-frame KITTI seqs; training 32 x A800 for ~3 days | [API](https://api.github.com/repos/zju3dv/Scal3R), [licence](https://api.github.com/repos/zju3dv/Scal3R/license), [paper](https://arxiv.org/html/2604.08542) |
| VGGT-X (not TTA) | github.com/Linketic/VGGT-X | 332 / 2026-11-30 | CC BY-NC 4.0 | scales VGGT to 1000+ images | [API](https://api.github.com/repos/Linketic/VGGT-X), [licence](https://api.github.com/repos/Linketic/VGGT-X/license), [paper](https://arxiv.org/html/2509.25191v2) |
| LoRA3D | none found | n/a | n/a | ~5 min/scene; single RTX 3090, peak < 20 GB; adapter < 18 MB | [project page](https://520xyxyzq.github.io/lora3d/), [paper](https://arxiv.org/html/2412.07746v1) |
| Online3R | "Coming Soon" | n/a | n/a | ~10 FPS vs 13.2 FPS MASt3R-SLAM, single A100 | [project page](https://shunkaizhou.github.io/online3r-1.0/), [paper](https://arxiv.org/html/2604.09480) |
| Self-Geometry | cmlab-korea/Self-Geometry (created 2026-12-03, primary language HTML, 0 stars) | none | n/a | VGGT ~3.29 min/scene (ETH3D), RTX PRO 6000; memory not reported | [API](https://api.github.com/repos/cmlab-korea/Self-Geometry), [paper](https://arxiv.org/html/2608.10708v1) |
| GPA-VGGT | github.com/X-yangfan/GPA-VGGT returns Not Found | n/a | n/a | "hundreds of iterations" | [API](https://api.github.com/repos/X-yangfan/GPA-VGGT), [paper](https://arxiv.org/abs/2601.16885v2) |
| Re-Depth Anything | github.com/anantarb/Re-Depth-Anything | 12 / 2026-04-24 | no LICENSE file (API 404) | per-image optimisation; runtime not on the abstract page | [paper](https://arxiv.org/abs/2512.17908), [API](https://api.github.com/repos/anantarb/Re-Depth-Anything) |
| Marsal depth-rescaling | github.com/ENSTA-U2IS-AI/depth-rescaling | 9 / 2025-11-28 | Apache-2.0 | no fine-tuning (rescaling only) | [API](https://api.github.com/repos/ENSTA-U2IS-AI/depth-rescaling), [paper](https://arxiv.org/abs/2412.14103) |
| SOL-SLAM | github.com/jixingwu/SOL-SLAM | 7 / 2025-04-01 | none | not reported in abstract | [API](https://api.github.com/repos/jixingwu/SOL-SLAM), [paper](https://arxiv.org/abs/2504.11698) |
| UAVFF3D (supervised) | github.com/yanxian-ll/UAVFF3D | 19 / 2026-05-29 | Apache-2.0 | 2 x A6000 or 2 x A100 40 GB | [API](https://api.github.com/repos/yanxian-ll/UAVFF3D), [paper](https://arxiv.org/html/2605.17942v2) |
| EndoDAC (domain, endoscopy) | github.com/BeileiCui/EndoDAC | 97 / 2025-01-23 | none | n/a | [API](https://api.github.com/repos/BeileiCui/EndoDAC) |
| IntriAdapt, CAPA, WeSTAR | no code link on abstract pages | n/a | n/a | n/a | [IntriAdapt](https://arxiv.org/abs/2610.24607), [CAPA](https://arxiv.org/abs/2602.14751), [WeSTAR](https://arxiv.org/abs/2511.14238) |
| EM-ViT | "will be released at emvit-mde.github.io" | n/a | n/a | n/a | [paper](https://arxiv.org/abs/2611.14958) |
| Dark3R / Confidently Lost | code and merge recipe "will be released"; merged checkpoint cannot be shared (base weights CC BY-NC-SA) | n/a | n/a | 2 x RTX 5080; Jetson AGX Orin on the robot | [paper](https://arxiv.org/html/2611.30173) |

Further details on how each method is run:
- AdaVGGT input is an ordered frame list in a JSON manifest with intrinsics K (in original-image pixels), plus a VGGT checkpoint. Sky masks are optional for custom data. It saves raw and adapted window predictions and adapter states. The README does not clearly describe a standalone LoRA weight file. — [AdaVGGT README](https://github.com/shaoyaoqw/AdaVGGT)
- Free Geometry runs `scripts/run_scene.py` on prepared datasets (DTU, ETH3D, 7-Scenes, ScanNet++ through the DVLT benchmark). The README has no recipe for arbitrary image sets. — [Free Geometry README](https://github.com/yuhangdai427/Free-Geometry)

### Inferences
- **AdaVGGT on the shared RTX 4090 (24 GB)**: the reported 26.42 GiB peak allocation exceeds 24 GB. It would need a 48 GB card or smaller chunks (e.g. w = 30 instead of 60), which changes the method. On a 48 GB SLURM node it should fit. Per chunk it costs about 29 s (22,200 s / 769 chunks), so it runs offline-speed, not real time.
- Free Geometry and VGGT-Align are the cheapest VGGT adaptation baselines with code: a few minutes per scene, and about 12 GiB for VGGT-Align.
- Licensing: Test3R and TTT3R inherit CC BY-NC-SA, and VGGT-X is CC BY-NC. All are fine for academic baselines but not for redistribution of merged weights.

### Gaps
- GPU memory was not reported for Free Geometry, Self-Geometry or Test3R (Test3R's "2181.85M" memory column has no units).
- AdaVGGT's GPU model is not stated in the paper.
- I did not test-install any repo. "Runnable" here means "code and README present", not verified.

## Q4. Which are the most meaningful comparison points for our method?

### Takeaway
The best baselines are:
1. **AdaVGGT**: same model, same LoRA rank, online, no GT, KITTI ATE, code available. It is the must-cite and must-compare work.
2. **Online3R**: same idea of adapting the prior inside SLAM from the SLAM's own fused geometry. No code yet, so it can only be re-implemented as a rule.
3. **Free Geometry and VGGT-Align**: cheap code-available VGGT TTA. Free Geometry is a natural "adapt on a prefix, then freeze" competitor to our prefix ablation. VGGT-Align is a LayerNorm-only streaming variant.
4. **LoRA3D**: the conceptual twin of our prefix variant, i.e. robust-optimisation pseudo-labels feeding LoRA. Its rule can be re-implemented on VGGT, since no code was found.

Test3R, TTT3R/Info3R/Scal3R and the single-image depth TTA methods are less direct comparisons.

### Cited Findings
Each method is assessed on fit with our setup: a VGGT-1B prior with LoRA on the aggregator, trained online on HI-SLAM2's own refined depth, then consumed by a DROID-style tracker.

- **AdaVGGT**
  - What matches ours: VGGT, LoRA r = 8, online, no GT, streaming chunks that carry the LoRA and optimiser state forward, KITTI ATE plus depth AbsRel. — [arXiv HTML](https://arxiv.org/html/2612.03732)
  - What differs: LoRA sits in the **depth and camera heads only**, the backbone is frozen and cached, and the signal is photometric plus depth consistency. It needs calibrated K and SAM3 sky masks outdoors. — [arXiv HTML](https://arxiv.org/html/2612.03732)
  - It does not compare against LoRA3D, Test3R, VGGT-SLAM or MASt3R-SLAM. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- **Online3R**
  - What matches ours: adaptation runs *inside a running SLAM* (MASt3R-SLAM). Pseudo-GT is the SLAM's own confidence-fused keyframe pointmap, the update happens per keyframe (one AdamW step), and it adds a cross-keyframe global consistency loss. — [arXiv HTML](https://arxiv.org/html/2604.09480)
  - What differs: indoor only (TUM, NRGBD, 7-Scenes); code "Coming Soon". — [project page](https://shunkaizhou.github.io/online3r-1.0/)
- **Free Geometry**: per-scene self-distillation (full-scene consensus supervising partial views), normalisation layers only, about 2 min per scene, supports VGGT/DA3/pi3, code CC BY 4.0. — [arXiv abs](https://arxiv.org/abs/2604.14048); [README](https://github.com/yuhangdai427/Free-Geometry)
- **VGGT-Align**: LayerNorm-only TTA accumulated across chunks of a VGGT long-sequence pipeline. It is evaluated on KITTI ATE and fails on the rotation-heavy KITTI 02. — [arXiv abs](https://arxiv.org/abs/2608.15260); [arXiv PDF (search snippet)](https://arxiv.org/pdf/2608.15260)
- **LoRA3D**: per-scene LoRA (rank 16, attention) on robust-optimisation pseudo-labels from about 10 calibration images. It has a confidence re-weighting rule, w = C/(1+‖e‖/mu)^2, and reports Waymo driving ATE. — [arXiv HTML](https://arxiv.org/html/2412.07746v1)
- **Self-Geometry**: per-scene LoRA on QKV of VGGT/pi3/DA3 with LightGlue-correspondence multi-view and epipolar losses, at about 3.3 min per VGGT scene. No trajectory metrics. — [arXiv HTML](https://arxiv.org/html/2608.10708v1)
- **IntriAdapt**: LoRA adapted on a short sequence using known intrinsics, then reused feed-forward on other sequences from the same camera. This is structurally our prefix design. No code. — [arXiv abs](https://arxiv.org/abs/2610.24607)
- **TTT3R, Info3R and Scal3R** update recurrent state or fast-weight memories, not the weights of a depth prior. Scal3R needs end-to-end pretraining. — [TTT3R](https://arxiv.org/html/2509.26645v2); [Info3R](https://arxiv.org/abs/2609.21938); [Scal3R](https://arxiv.org/html/2604.08542)

### Inferences
Feasibility of each candidate as a baseline for our project:

1. **AdaVGGT: highest priority.** There are two ways to use it.
   - (a) *Run directly.* Feed our RELLIS, M2DGR, BotanicGarden and KITTI frames plus intrinsics through `run_generic` on a ≥40 GB GPU, collect the adapted depth (the head LoRA state after the run), and plug VGGT plus that head-LoRA into HI-SLAM2 as a frozen prior. Their adapters live in the DPT/camera heads, while our loader expects aggregator LoRA, so a small loader change is needed. Sky masks need SAM3. Cost is about 29 s per 60-frame chunk.
   - (b) *Re-implement inside our online loop* as an ablation. Swap our "L1 to gauge-normalised SLAM depth" target for their photometric plus depth-consistency loss (frames Δ = 1, 3, 5; SSIM+L1), and/or move the LoRA from the aggregator to the heads. This isolates *signal* (SLAM pseudo-GT vs photometric) from *placement* (aggregator vs heads).
   - This is the single most important comparison: it directly answers "why train on SLAM refined depth instead of photometric self-supervision?"
2. **Online3R: re-implement the rule only.** Its local loss (fused-keyframe pseudo-GT, one step per keyframe) is close to ours. Its global loss (consistency of the current keyframe's prediction across two random historical partners) could be added as a regulariser to our depth-only L1. With no code and a MASt3R base, a direct run is not possible.
3. **Free Geometry: run directly, offline, as a "prefix" competitor.** Apply it to the first 6-10 % of frames (or keyframes) with VGGT, freeze, and run HI-SLAM2 with the adapted VGGT. It only touches normalisation layers, so plugging it in is simple. This is a direct external counterpart to our internal prefix-adaptation ablation. Caveat: the README is dataset-oriented and needs a small custom-scene loader.
4. **VGGT-Align: cheap online LayerNorm-only baseline.** It could be re-implemented in our loop as "LayerNorm-only instead of LoRA" (tests capacity), or run directly within its VGGT-Long-style pipeline. The VGGT licence is non-commercial-style but fine for research.
5. **LoRA3D: re-implement its confidence re-weighting** on VGGT (no code found). Use HI-SLAM2's BA residuals or confidences in the Geman-McClure weight to filter our pseudo-GT pixels. This also relates to our reprojection-gate experiments.
6. **Lower priority**:
   - Test3R is DUSt3R pairwise, per-scene, with no pose eval.
   - TTT3R, Info3R and Scal3R are not depth-prior adaptation. They are only relevant as feed-forward long-sequence reconstruction competitors on KITTI.
   - Single-image depth TTA (Re-Depth Anything per-image diffusion SDS; Marsal scale-only rescaling; CAPA and EM-ViT needing sparse depth or LiDAR; WeSTAR needing ordinal labels) either needs external signals or targets a different model family.
   - CAPA's idea of a sparse-cue PEFT TTA, with SLAM's sparse BA points as the "sparse observations", is a possible re-implementation, but no code was found.

### Gaps
- No paper reports an adapted foundation prior plugged into HI-SLAM2, DROID-SLAM, GLORIE-SLAM or Splat-SLAM, so whether these methods' depth gains translate into tracker ATE is untested.
- AdaVGGT's adapted-depth export format, and whether its head-LoRA transfers cleanly into a VGGT used only for depth, needs checking in the code.
- The Online3R release status should be re-checked before the write-up, since the project page says "Coming Soon".
- I could not verify whether LoRA3D code exists. An NVIDIA listing snippet says "code and data are available at our project page", but the project page shows no code link. — [NVIDIA AVG listing](https://research.nvidia.com/labs/avg/publication/lu.yang.etal.iclr2025); [project page](https://520xyxyzq.github.io/lora3d/)
