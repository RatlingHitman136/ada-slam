# VGGT-family LoRA / PEFT / test-time adaptation methods: per-method catalogue (as of 2026-12-06)

Scope: methods that adapt VGGT or close relatives (pi3, MapAnything, CUT3R, StreamVGGT, DUSt3R/MASt3R, DA3, 4RC) with LoRA, adapters, prompts, norm-only or other PEFT, or with test-time / self-supervised / online adaptation. Ages are given relative to 2026-12-06. "(prior survey)" means the paper was opened in the 2026-12-04 survey (`research_notes/Depth adaptation baselines for SLAM/foundation_model_tta.md`) and was not re-opened today. "(snippet)" means the fact comes only from a search snippet. "n.s." means the paper does not say.

Reference point, our recipe: VGGT-1B, rank-8 / alpha-16 LoRA on qkv, proj, fc1 and fc2 of all 24 frame and 24 global aggregator blocks, heads frozen, supervised by HI-SLAM2 bundle-adjusted dense depth. By arithmetic (dim 1024, MLP 4096) this is 6.29 M trainable parameters; the same placement at r = 64 is 50.3 M.

## 1. Catalogue: which methods adapt VGGT-family weights with PEFT/TTA, and exactly how (modules, rank, parameters, signal, regime)

### Takeaway
At least 20 published methods really adapt VGGT-family weights with PEFT or test-time training. Only three adapt online over long outdoor sequences, as our method does: **AdaVGGT** (LoRA on the VGGT heads, photometric loss), **VGGT-Long++** (LoRA r64 on pi3 global-attention QKV, camera and epipolar loss; one AdamW step per chunk pair) and **VGGT-Align** (LayerNorm only, photometric + geometric + smoothness, 3 steps per chunk). **GPA-VGGT** is self-supervised post-training on driving video, and **StreamTTO** is online but needs sparse depth. None of them uses SLAM-refined dense depth as the target. The closest in signal is Online3R (MASt3R prompts inside MASt3R-SLAM, fused pointmaps as pseudo-GT). VGGT-HPE uses exactly our placement and r8/alpha16, but it is supervised head-pose fine-tuning. SEAR and DarkVGGT use the same layer set at r64/alpha128.

### Cited Findings

#### A. Online / streaming adaptation over long sequences (closest to ada-slam)

**A1. AdaVGGT: Self-Supervised Test-Time Adaptation of VGGT** (Shan, Chen, Xiu, Wang; arXiv 2612.03732; submitted 2 Dec 2026, **4 days old**; no venue)
- Modules: the VGGT aggregator is frozen; its features are computed once per chunk and cached. LoRA goes into **all Linear, Conv2d and ConvTranspose2d layers of the depth (DPT) head and the camera head**. Rank r = 8 in all main settings. Alpha, dropout and trainable-parameter count n.s. A is random-normal and B is zero-initialised. The paper gives no ablation of aggregator LoRA against head LoRA. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- Rank ablation on KITTI 09: r = 1 to 64 all beat raw VGGT; r = 2 scores 6.43 m against 6.44 m for r = 8 (post-loop ATE). — [arXiv HTML](https://arxiv.org/html/2612.03732)
- Camera head: only the feedback input is detached, so the loss on the final pose backpropagates through all 4 refinement iterations. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- Loss: photometric rho = (alpha/2)(1 − SSIM) + (1 − alpha)·L1 with alpha = 0.85 and a 3x3 SSIM window, plus a depth-consistency residual |D_warp − D_s(p')| / (D_warp + D_s(p') + 1e-7) with lambda = 0.5. Losses are averaged over valid pixels, then over frame pairs. Pairs are directed with offsets |t − s| in {1, 3, 5} ({1} on KITTI Depth). No smoothness term. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- Masks: a projection-validity mask (3x3 neighbourhood inside the image, positive depth), a **sky mask from SAM3** (outdoors only), a Monodepth2-style auto-mask, and a scale-consistency mask (depth residual < 0.1, eroded with radius 3). No gradient flows through the masks. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- Regime (Table 8):

| Dataset | Window / overlap | Updates per chunk | LR |
|---|---|---|---|
| KITTI Odometry | 60 / 30 | 70 | 3e-4 |
| VKITTI2 | 60 / 30 | 50 | 3e-5 |
| KITTI Depth | 10 / 5 | 50 | 3e-4 |
| ScanNet++ | 30 / 15 | 50 | 1e-4 |
| 7Scenes | 30 / 15 | 50 | 1e-4 |

  The optimiser is functional Adam with betas (0.9, 0.999), one LR shared by both heads. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- Carry-over: by default both the LoRA weights **and the Adam state** carry from chunk to chunk. KITTI post-loop ATE is 6.15 m with full carry, 6.70 m carrying weights only, and 8.25 m when everything is reset per chunk. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- Pose assembly: adjacent chunks are joined by a robust Sim(3) fit on the overlap pointmaps (RANSAC, 500 iterations, seed 0 in ablations), then KITTI runs pose-graph optimisation with loop closure, as in VGGT-Long. Indoor chunks are evaluated directly. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- **Calibrated intrinsics are required.** With VGGT-predicted intrinsics, KITTI mean ATE is only 17.86 m (K frozen) or 14.62 m (K optimised), against 18.09 m raw and 6.15 m with calibrated K. — [arXiv HTML](https://arxiv.org/html/2612.03732)

**A2. VGGT-Long++: Optimize Scale, Align Geometry, and Adapt Online for Globally Consistent Long-Sequence 3D Reconstruction** (Xu, Deng, Gao, Zhang, Xie; arXiv 2611.41137; submitted 30 Nov 2026, **6 days old**)
- Base model: **pretrained pi3, not VGGT**. — [arXiv HTML](https://arxiv.org/html/2611.41137)
- Modules: LoRA in the **QKV projections of global-attention blocks 10-15** only, all pretrained weights frozen. Rank 64. Alpha and trainable-parameter count n.s.; the visible text has no rank or block ablation. — [arXiv HTML](https://arxiv.org/html/2611.41137)
- Loss, "camera-guided online adaptation": L_tune = L_cons + lambda_e·L_epi.
  - L_cons is cross-chunk camera consistency: a geodesic SO(3) rotation term, a translation-direction term weighted by depth-normalised baseline, and a Huber term on intrinsics discrepancy.
  - L_epi is a Huber-robust Sampson residual on SIFT matches verified by RANSAC, taken within a chunk and against ±5-frame neighbours, weighted by depth-normalised baseline.
  - Weights: lambda_R = lambda_t = lambda_e = 1, lambda_K = 0.5. Huber thresholds are 0.1 (intrinsics) and 1/sqrt(H²+W²) (epipolar), and each penalty is divided by its threshold. Median depths and weights gamma are held fixed in the backward pass.
  - The loss **uses no depth or photometric term**.

  — [arXiv HTML](https://arxiv.org/html/2611.41137)
- Regime:
  - Chunks: local chunks of 20 frames with 3 overlap; keyframe chunks of 75 with 25 overlap; loop chunks of 40.
  - Updates: **one forward pass and one AdamW step per pair of local chunks** ((0,1), (2,3), ...).
  - Optimiser: AdamW, LR 5e-4, betas (0.5, 0.999), weight decay 0.01.
  - LoRA is initialised once before the loop and updated across pairs, so it is implicitly carried over; no reset is described.

  — [arXiv HTML, App. A.5 / Alg. S1](https://arxiv.org/html/2611.41137)

**A3. VGGT-Align** (Zhang, Wu, Li, Wang; arXiv 2608.15260; 15 Aug 2026, about 4 months old; ACM MM 2026 per prior survey)
- Modules: **LayerNorm scale and bias only**. Whether these are in the aggregator only or also in the heads, and the parameter count, are n.s. — [arXiv HTML](https://arxiv.org/html/2608.15260)
- Loss: lambda_p·photo + lambda_g·geo + lambda_s·smooth, with lambda_p = 1.0, lambda_g = 0.5, lambda_s = 0.1.
  - photo: 0.85·SSIM + 0.15·L1 over adjacent warped pairs.
  - geo: confidence-weighted centroid discrepancy between neighbouring point clouds (formula n.s.).
  - smooth: mean squared second difference of camera translations.
  - Masks: none specified.

  — [arXiv HTML](https://arxiv.org/html/2608.15260)
- Regime: an n = 3-frame subset at 336 px (inference runs at 518 px), T = 3 Adam steps per chunk after a warm-up, LR 1e-4, gradient clipping. **Updates accumulate across chunks and are never reset**; they take effect on the next chunk. The chunked pipeline uses VGGT-Long-style confidence-weighted IRLS overlap alignment plus optional loop closure. Chunk size and overlap values n.s. — [arXiv HTML](https://arxiv.org/html/2608.15260)

**A4. GPA-VGGT: Adapting VGGT to Large Scale Localization by Self-Supervised Learning with Geometry and Physics Aware Loss** (Xu, Zhang, He, Wu, Wu, Mao; arXiv 2601.16885; v1 23 Jan 2026, v3 2 Apr 2026)
- Modules: the camera and depth heads are re-initialised and trained on the loaded VGGT backbone. Whether the attention layers are frozen, and whether training is full or LoRA, are n.s. in the HTML. The 2026-12-04 survey read the abstract as training "local/global cross-view attention layers and camera and depth heads". — [arXiv HTML v3](https://arxiv.org/html/2601.16885v3); [arXiv abs](https://arxiv.org/abs/2601.16885v2)
- Loss: per-source cost w·photo(SSIM+L1) + lambda_geo·w·geo, where:
  - photo is modulated by (1 − geo loss), the "physics-aware" term;
  - the temporal decay is w = exp(−alpha(|t−s|−1));
  - a per-pixel minimum is taken over sources;
  - confidence weighting comes with a −log(conf) penalty;
  - smoothness, confidence and auxiliary pose terms are added;
  - an auto-mask is used.

  Constant values n.s. — [arXiv HTML v3](https://arxiv.org/html/2601.16885v3)
- Regime: offline self-supervised post-training on "unlabeled driving videos" (dataset not named). Window S = 10 for evaluation; LR, iterations and batch size are deferred to the supplement. — [arXiv HTML v3](https://arxiv.org/html/2601.16885v3)

**A5. StreamTTO: Efficient Online Test-Time Optimization for Video Depth Completion** (Seo, Lee, Jang, Kim; arXiv 2603.01765; v5 stamped 22 Sep 2026; v1 about March 2026)
- Model: a frozen spatio-temporal ViT encoder with causal temporal attention, built on VGGT-1B (24 attention layers) or MoGe-2. — [arXiv HTML v5](https://arxiv.org/html/2603.01765v5)
- What is updated by default: **only the shared depth decoder (full weights) plus its AdamW state**.
- LoRA ablation (CAPA-LoRA style, VGGT, r = 4, alpha = 8, LR 1e-3), RMSE on the TE04 validation sequence:

| Target | RMSE (m) | TFLOPs / frame |
|---|---|---|
| Encoder LoRA | 0.8884 | 145.8 |
| Decoder LoRA | 0.9205 | 5.7 |
| Full LoRA | 0.8706 | 145.9 |
| Full decoder (default) | 0.8694 | 7.0 |

  — [arXiv HTML v5](https://arxiv.org/html/2603.01765v5)
- Signal: **sparse depth**. Scale and shift come from least squares with stop-gradient, then the loss rho(e) = e² + 0.1|e| is applied. — [arXiv HTML v5](https://arxiv.org/html/2603.01765v5)
- Schedule:
  - Bootstrap with 20 updates on frame 1.
  - Then R = 2 passes per incoming frame, each one optimiser step over a window of W = 3 cached feature/depth pairs, with the current frame weighted 2.
  - Causal KV context of 6 frames.
  - AdamW, LR 3e-5, clip 1.0.
  - Weights and optimiser state carry forward. Warm-start 0.8694 m vs reset 1.3725 m on TE04.

  — [arXiv HTML v5](https://arxiv.org/html/2603.01765v5)

**A6. Online3R** (Zhou, Yan, Xue, Wu, Deng, Zha; arXiv 2604.09480; 10 Apr 2026; CVPR 2026)
- Model and modules: frozen MASt3R inside MASt3R-SLAM. **Visual prompts, not LoRA**: a separate set of 32 tokens of dimension 1024 per encoder layer, zero-initialised, with prompt outputs discarded. The number of layers prompted and the parameter count are n.s. — [arXiv HTML](https://arxiv.org/html/2604.09480)
- Signal: SLAM pseudo-GT, total 0.5·L_local + 0.5·L_global.
  - L_local is the L1 between a keyframe's *fused* pointmap (confidence-weighted running average from later frames) and the single-shot prediction.
  - L_global is the L1 between two predictions of the current keyframe, each paired with a different random historical keyframe (uniform over all previous keyframes).

  — [arXiv HTML](https://arxiv.org/html/2604.09480)
- Regime: **one AdamW step (LR 1e-4) per new keyframe**. Prompts persist with no reset. Table 4 lists an unexplained "#iter 32". — [arXiv HTML](https://arxiv.org/html/2604.09480)

#### B. Per-scene test-time adaptation (VGGT-family and DUSt3R-family)

**B1. Self-Geometry** (Youn, Kye, Bae, Oh; arXiv 2608.10708v1; 11 Aug 2026)
- Models: VGGT, pi3, DA3-Giant/Large/Base/Small. LoRA goes **only into the QKV weights of the attention blocks**, following Fin3R; for pi3 it is in the encoder only. Trainable parameters: VGGT 18.87 M (+1.5 %), pi3 6.29 M, DA3-G 15.73 M, DA3-L 6.29 M, DA3-B 2.36 M, DA3-S 1.18 M. Rank and alpha are not in the main text. — [arXiv HTML](https://arxiv.org/html/2608.10708v1)
- Loss:
  - MVC: point-to-point reprojection L2 over LightGlue pseudo-correspondences.
  - EC: sqrt of the Sampson distance under the F derived from predicted poses.
  - Gradient disentanglement: the MVC gradient is projected orthogonal to the EC gradient.
  - Plus three regularisers against drift, given in the supplement.

  LightGlue runs once per scene. — [arXiv HTML](https://arxiv.org/html/2608.10708v1)
- Regime: 50 AdamW iterations per scene; the kept checkpoint minimises sqrt(L_ec·L_mvc). LR is in the supplement. Up to 100 frames per scene (DA3 benchmark protocol). — [arXiv HTML](https://arxiv.org/html/2608.10708v1)

**B2. Free Geometry** (Dai, Yang; arXiv 2604.14048; v1 15 Apr 2026, v2 24 Nov 2026). **The two versions use different PEFT.**
- **v1** ("…from Longer Versions of Itself"):
  - LoRA r = 32, alpha = 32 in the multi-view transformer blocks of the student, plus a trainable camera token; 21.24 M parameters for DA3 at r32.
  - Teacher: the full N = 8-frame pass. Student: 4 even-indexed frames.
  - Loss: Huber + (1 − cos) on tokens plus three KL terms on pairwise-similarity distributions and an angle L1.
  - AdamW, weight decay 1e-5, cosine schedule, FP16.

  — [arXiv HTML v1](https://arxiv.org/html/2604.14048v1)
- **v2** ("…from Stronger Versions of Itself"):
  - **Normalisation-layer affine parameters only**, in the patch encoder, multi-view transformer and heads: **358,400 parameters for VGGT**.
  - Teacher: 16 passes (reordered or near-full subsets) fused by Sim(3) alignment, rotation averaging and medians.
  - Student: 2 partial inputs of M = 16 frames.
  - Loss: log-depth L1, relative rotation and translation direction, Huber relational terms.
  - Optimisation: T = 20 AdamW steps, peak LR 3e-4, 4 warm-up steps, cosine decay, clip 1.0; weights restored after each scene.

  — [arXiv HTML v2](https://arxiv.org/html/2604.14048v2)
- The repo changelog (2026.11.22) confirms "only the normalization layers are trained (about 0.3 M parameters), for 20 steps". **AdaVGGT and Self-Geometry describe the older LoRA version.** — [GitHub](https://github.com/yuhangdai427/Free-Geometry); [Self-Geometry HTML](https://arxiv.org/html/2608.10708v1); [AdaVGGT HTML](https://arxiv.org/html/2612.03732)

**B3. TCO: Learning 3D Reconstruction with Priors in Test Time** (Zhou, Wu, Dave, Samaras, Stony Brook; arXiv 2604.03878; 4 Apr 2026; CVPR 2026)
- Models: VGGT and pi3. LoRA **rank 4 on qkv and the feed-forward layers of the "shared decoder"** (the multi-view transformer); the encoder and all heads are frozen. Ranks 1, 4 and 16 perform similarly. Alpha and parameter count n.s. — [arXiv HTML](https://arxiv.org/html/2604.03878)
- Signal: priors used as constraints.
  - Pose: angular rotation + normalised L1 translation.
  - Focal: L1 on focal length.
  - Depth: L1 after least-squares scale/shift alignment.
  - Plus a self-supervised rendering loss from 2DGS/gsplat: photometric for the pointmap task, depth for the pose task.
  - Weights: lambda_1 = 0.2 (ETH3D, 7-Scenes) or 1.0 (DTU, NRGBD); mu_rot = 1; mu_trans = 2; mu_focal = 0.01.

  The image-only variant (no priors) also exists. — [arXiv HTML](https://arxiv.org/html/2604.03878)
- Regime: Adam, 40-50 iterations per scene (range 5-80), LR 1e-4 to 1e-3 per dataset; one source view is rendered into the others per iteration; resolution 392x518. — [arXiv HTML](https://arxiv.org/html/2604.03878); [CVPR 2026 supplemental](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Zhou_Learning_3D_Reconstruction_CVPR_2026_supplemental.pdf)

**B4. CAPA: Depth Completion as Parameter-Efficient Test-Time Adaptation** (Ke, Zhou, Huang, Ren, Shen, Schindler, Leal-Taixé, Huang; NVIDIA/ETH; arXiv 2602.14751; 16 Feb 2026)
- Models: VGGT (main), MoGe-2, UniDepthV2. LoRA goes on **Wq, Wk, Wv of all 24 attention layers of VGGT's ViT (DINO) encoder**: r = 4 for VGGT, r = 16 for the others, alpha = 2r. VPT alternative: 16 prompt tokens per layer for VGGT. About 0.39 M trainable parameters for VGGT. Only the deep 12 layers gives the same ScanNet AbsRel. — [arXiv HTML](https://arxiv.org/html/2602.14751)
- Signal: sparse depth (SIFT/SfM points, LiDAR-like scan lines). Robust-L1 scale/shift alignment, then L1. — [arXiv HTML](https://arxiv.org/html/2602.14751)
- Regime: one PEFT set shared across a whole video, with each step using a random 10 % of frames. 100 AdamW steps; LR 1e-3 (VGGT LoRA) or 2e-4 (VPT); clip 1.0; bf16 ViT. — [arXiv HTML](https://arxiv.org/html/2602.14751)

**B5. IntriAdapt** (Chen, Yan, Zhuang, Chen, Cui, Chen, Fan; arXiv 2610.24607; 17 Oct 2026)
- Models: **MoGe-2 (main), UniDepthV2 and MapAnything**; VGGT is only an unadapted baseline. Rank-16 LoRA in every attention layer of MoGe-2's DINOv2 encoder, heads not adapted, about 1.57 M parameters. Alpha n.s. — [arXiv HTML](https://arxiv.org/html/2610.24607)
- Signal: **known intrinsics only**. The loss is 1 − cos between predicted ray maps (from the pointmap after a detached shift) and rays from the intrinsics, on a 64x64 grid. — [arXiv HTML](https://arxiv.org/html/2610.24607)
- Regime:
  - Single image: reset per image, 10 AdamW steps, LR 3e-5.
  - "Seq-1": 20 updates on one sequence from the camera (50 % of frames per update, 4 sub-batches); the adapter is then frozen and used feed-forward on held-out sequences from the same sensor.

  — [arXiv HTML](https://arxiv.org/html/2610.24607)

**B6. 3R-Adapter: Retrieval, Rewiring, and Refinement for Efficient Adaptation of 3D Reconstruction Model** (Ai, Cui, Zou, Zhou; arXiv 2611.11964; 9 Nov 2026; repo says NeurIPS 2026 Spotlight)
- Models: DUSt3R, CUT3R and pi3; **VGGT appears only as a frozen baseline**. — [arXiv HTML](https://arxiv.org/html/2611.11964v1); [GitHub API](https://api.github.com/repos/PKU-OV3-LAB/3R-Adapter)
- Adapter type: bottleneck adapters on frozen backbone tokens, **not LoRA**.
  - Structure: down-project to r, then deformable retrieval of K = 4 offsets (bounded at 0.20) in a view window, relational rewiring, and consistency refinement (alpha = 0.10, residual scale gamma = 0.30).
  - Insertion: "eight adapter layers", e.g. pi3 decoder blocks 19-31.
  - Size: 2.5-3.2 M parameters (36.1 M for the human variant).

  — [arXiv HTML](https://arxiv.org/html/2611.11964v1)
- Signal and regime: supervised for low light and humans. For TTA it uses the **Test3R cross-pair pointmap-consistency objective per test scene** (DUSt3R). AdamW; LR and iterations n.s. — [arXiv HTML](https://arxiv.org/html/2611.11964v1)

**B7. Test3R** (Yuan et al., NUS; arXiv 2506.13750; NeurIPS 2025) (prior survey)
- Visual prompt tuning on DUSt3R: 32 prompts per encoder layer, +0.79 M parameters. The loss is cross-pair consistency (reference-view pointmaps from two pairs sharing I1). One epoch per scene over up to 165 triplets, per scene. — [arXiv HTML](https://arxiv.org/html/2506.13750v1)

**B8. LoRA3D: Low-Rank Self-Calibration of 3D Geometric Foundation Models** (Lu et al.; arXiv 2412.07746; ICLR 2025) (prior survey)
- Pipeline:
  - Robust global alignment of DUSt3R outputs, with confidence re-weighted as w = C/(1+‖e‖/mu)² (mu = 0.01, 300 Adam steps).
  - Points with weight > 1.5 become pseudo-labels.
  - The model is fine-tuned with the original DUSt3R loss.
- LoRA: **rank 16 on all attention weights**, adapter under 18 MB.
- Schedule: 10 calibration images at 512x384, AdamW, 10 epochs, under 3.5 min of fine-tuning. Per scene, offline. MASt3R gains are "mostly marginal".

  — [arXiv HTML](https://arxiv.org/html/2412.07746v1)

#### C. Offline PEFT fine-tuning of VGGT-family models (general or non-driving domains)

**C1. Fin3R** (Ren, Wang, Tan, Han; arXiv 2511.22429; NeurIPS 2025)
- Models: DUSt3R, MASt3R, CUT3R, VGGT. **Only the image encoder** gets LoRA (for VGGT, the DINO patch-embed ViT); the decoder and heads are frozen. Rank = alpha = 8. The added "re-normalisation" rescales W + ΔW to the L2 norm of W after each update. Parameter count n.s. — [arXiv HTML](https://arxiv.org/html/2511.22429v1)
- Signal: distillation from the monocular teacher **MoGe**: shift-removed affine-invariant depth, uncertainty-weighted beta·‖D − D̂‖² − lambda·log beta, plus GT pointmap regression on multi-view samples. Data per epoch: 20 k SA-1B, 1 k Hypersim, 1 k TartanAir. — [arXiv HTML](https://arxiv.org/html/2511.22429v1)
- Schedule: 10 epochs, LR 1e-4 with warm-up and decay to 1e-6, effective batch 64; for VGGT, 2-8 views at 518 px. — [arXiv HTML](https://arxiv.org/html/2511.22429v1)
- Usage: a released `vggt_lora.pth` is applied with `model.apply_lora(...)`. — [GitHub](https://github.com/Visual-AI/Fin3R)

**C2. SelfEvo: Self-Improving 4D Perception via Self-Distillation** (arXiv 2604.08532; April 2026)
- Models: VGGT and pi3. The default **freezes the camera decoder and updates the aggregator and depth decoder**; whether this is full or LoRA is n.s. (appears to be full). Freezing only the camera decoder was best in the ablation. — [arXiv HTML](https://arxiv.org/html/2604.08532)
- Signal: an EMA teacher (decay 0.995 for VGGT, 0.99 for pi3) sees 24-64 frames, and the student gets a random 2-12-frame subset. The original VGGT camera and depth losses are applied to the teacher pseudo-targets. — [arXiv HTML](https://arxiv.org/html/2604.08532)
- Schedule: 1,000 steps (20 x 50), LR peak 1e-5, cosine, on unlabeled OmniWorld-Game, BEDLAM2.0 or DROID video. — [arXiv HTML](https://arxiv.org/html/2604.08532)

**C3. Mining Attribute Subspaces for Efficient Fine-tuning of 3D Foundation Models** (Jiang et al.; arXiv 2604.10095v1; 11 Apr 2026)
- Model: VGGT-1B with the DINO encoder frozen. LoRA on **QKV, proj, fc1 and fc2 in both global and frame attention**, i.e. our layer set. Rank 16 per attribute (ablation 64).
- Method: shared subspaces are mined from many per-attribute LoRAs by IRLS/SVD, and only the middle matrix M is trained (3.8-19.3 M parameters vs 853.6 M for full fine-tuning).
- Data and schedule: synthetic MegaSynth renders; 24 k steps, batch 32 images, LR up to 1e-5 cosine, clip 0.5. The loss is not stated.

  — [arXiv HTML](https://arxiv.org/html/2604.10095v1)

**C4. ReconViaGen** (arXiv 2510.23306; 27 Oct 2025)
- VGGT aggregator LoRA on **qkv and attention output projections**, r = 64, alpha = 128, dropout 0. Loss: camera + depth + pointmap. Data: Objaverse renders. AdamW, LR 1e-4. Used for object reconstruction. — [arXiv HTML](https://arxiv.org/html/2510.23306v1)

**C5. VGGT-HPE: Reframing Head Pose Estimation as Relative Pose Prediction** (arXiv 2604.10106; 11 Apr 2026)
- LoRA in the **attention and MLP projections of both frame and global blocks**, rank 8, scaling 16, backbone frozen, camera branch only. This is **exactly our placement and rank/alpha**. — [arXiv HTML](https://arxiv.org/html/2604.10106)
- Supervision: synthetic FLAME renders (about 25 k images), L1 translation + L1 quaternion + 0.5 focal-ratio loss over all refinement stages. AdamW, 200 epochs, one A100 64 GB, about 1 day. — [arXiv HTML](https://arxiv.org/html/2604.10106)
- BIWI MAE: **LoRA 2.82°** vs full fine-tuning 17.00°, from scratch 7.59°, head-only 13.83°. — [arXiv HTML](https://arxiv.org/html/2604.10106)

### Inferences
- **Self-Geometry's rank is almost certainly 64 on the QKV of all 72 VGGT attention blocks** (24 DINO + 24 frame + 24 global). r·(1024 + 3·1024)·72 at r = 64 is exactly 18.87 M. The same formula reproduces every other count it reports: pi3 encoder (24 blocks) 6.29 M, DA3-G (dim 1536, 40 blocks) 15.73 M, DA3-L 6.29 M, DA3-B 2.36 M, DA3-S 1.18 M. This is my arithmetic, not a stated value.
- **SEAR's "about 50 M" parameters matches r = 64 on qkv, proj, fc1 and fc2 of all 48 AA blocks** (50.33 M), i.e. our layer set at 8x the rank. Our r8 is 6.29 M. This is arithmetic, not stated.
- The published long-sequence methods split three ways on what they adapt:
  - heads only: AdaVGGT;
  - mid-depth global-attention QKV only: VGGT-Long++, blocks 10-15 of pi3;
  - LayerNorm only: VGGT-Align.

  None adapts all aggregator linears, as we do. Our placement is common only in **supervised** domain fine-tunes (VGGT-HPE, SEAR, DarkVGGT, Mining Attribute Subspaces).
- Every online method carries state across chunks. AdaVGGT shows that carrying the Adam moments, not only the weights, is worth about 0.55 m of KITTI ATE (6.70 → 6.15 m). StreamTTO's reset ablation shows the same direction (1.37 vs 0.87 m).
- For the user's arm (b), feed-forward LoRA VGGT with no SLAM, there are three published templates:
  - AdaVGGT: head LoRA, VGGT-Long chunk + Sim(3) + PGO loop closure, 60/30 chunks;
  - VGGT-Long++: pi3, so not directly comparable;
  - VGGT-Align: LayerNorm.

  Running our aggregator LoRA (trained online by ada-slam, or trained with AdaVGGT's photometric loss) inside the VGGT-Long chunk pipeline would be the like-for-like comparison. AdaVGGT's raw-VGGT row (18.09 m KITTI mean) is the published "frozen VGGT, no SLAM backend" number for arm (a).

### Gaps
- AdaVGGT: LoRA alpha, dropout, trainable-parameter count and exact head module names are not reported.
- VGGT-Long++: alpha, parameter count, any rank or block ablation, and per-sequence KITTI ATE with and without adaptation are missing. The App. A.5 portion fetched does not give the LR again or the adaptation's own memory or runtime.
- VGGT-Align: chunk size and overlap, the warm-up length, and whether the LayerNorms include the heads are n.s.
- GPA-VGGT: full vs LoRA, trainable layers, training dataset, LR and iterations are all in an unreleased supplement, and the repo returns 404.
- Self-Geometry: rank, alpha and LR are not in the main text (rank inferred above). The regulariser formulas are in the supplement, which I did not read.
- TCO: alpha and the meaning of "shared decoder" for VGGT (aggregator, frame vs global) are not stated.
- Fin3R: exact encoder layers (qkv only or all linears) are not stated in the paper; the code was not inspected.

## 2. Evaluation: datasets and frozen vs adapted numbers (driving / long outdoor emphasis)

### Takeaway
Only four methods report trajectory ATE on KITTI Odometry, and all are feed-forward chunk pipelines without a SLAM backend:
- AdaVGGT: 18.09 → 6.15 m with VGGT;
- VGGT-Long++: 15.40 → 10.55 m with pi3, own pipeline;
- VGGT-Align: 29.41 → 19.99 m vs VGGT-Long;
- GPA-VGGT: KITTI 07/09 only.

Waymo appears only in VGGT-Align (3.09 → 1.85 m). Long outdoor non-KITTI sequences appear in VGGT-Long++ (Oxford Spires, VBR) and GPA-VGGT (Brno Urban, Boreas). No method evaluates TartanAir trajectories, nuScenes pose, RELLIS, M2DGR or BotanicGarden.

### Cited Findings
- **AdaVGGT**, KITTI Odometry post-loop ATE (m):

| | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Raw VGGT | 7.55 | 69.09 | 41.72 | 5.83 | 1.08 | 4.68 | 5.49 | 2.22 | 32.86 | 17.92 | 10.61 | 18.09 |
| AdaVGGT | 2.71 | 35.49 | 6.32 | 1.80 | 0.92 | 1.89 | 1.57 | 1.35 | 6.09 | 6.50 | 3.04 | 6.15 |

  Before loop closure the mean is 31.78 → 8.87 m. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- AdaVGGT median-scaled depth AbsRel: KITTI Depth 0.064 → 0.060, VKITTI2 0.065 → 0.055, ScanNet++ 0.043 → 0.041, 7Scenes 0.073 → 0.067. VKITTI2 global ATE 1.19 → 1.11 m (prior survey). — [arXiv HTML](https://arxiv.org/html/2612.03732)
- **VGGT-Long++** (pi3, scale-graph and loop closure on), ATE RMSE (m):

| Configuration | KITTI mean | Oxford Spires | VBR |
|---|---|---|---|
| No adaptation | 15.40 | 2.05 | 3.81 |
| L_cons only | 10.71 | 1.37 | 4.01 |
| Full (L_cons + L_epi) | 10.55 | 1.41 | 3.59 |
| VGGT-Long (pi3) | 33.29 | 8.49 | 72.20 |

  Adaptation alone is worth about 4.9 m on KITTI. Uncalibrated monocular RGB. — [arXiv HTML](https://arxiv.org/html/2611.41137)
- **VGGT-Align**, KITTI ATE (m), VGGT-Long → VGGT-Align:

| | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VGGT-Long | 9.87 | 111.06 | 37.56 | 4.89 | 3.75 | 9.09 | 7.47 | 4.02 | 62.86 | 47.48 | 25.49 | 29.41 |
| VGGT-Align | 7.74 | 65.11 | **47.04 (worse)** | 5.12 | 2.55 | 4.97 | 4.21 | 4.48 | 43.98 | 23.11 | 11.66 | 19.99 |

  Waymo (9 segments): mean 3.085 → 1.849 m. Virtual KITTI Scene 20 across 6 conditions: e.g. Clone 9.66 → 3.70 m, Fog 8.19 → 6.20 m. The table mixes the effects of SGIA ground alignment and TTA. — [arXiv HTML](https://arxiv.org/html/2608.15260)
- **GPA-VGGT**, ATE / RPE (m), frozen VGGT → GPA-VGGT:

| Sequence | Frozen VGGT | GPA-VGGT |
|---|---|---|
| KITTI 07 | 30.507 / 0.152 | 11.931 / 0.092 |
| KITTI 09 | 98.568 / 0.363 | 19.694 / 0.148 |
| Brno Urban (dynamic) | 70.792 / 1.125 | 24.343 / **1.151 (RPE worse)** |
| Boreas (snow) | 30.258 / 0.654 | 14.801 / **0.736 (RPE worse)** |

  — [arXiv HTML v3](https://arxiv.org/html/2601.16885v3)
- **StreamTTO** (needs sparse depth), video depth RMSE (m), VGGT causal → + StreamTTO: KITTI 3.08 → 1.02, DDAD 12.71 → 7.14, Bonn 0.172 → 0.059, TUM 0.215 → 0.074. — [arXiv HTML v5](https://arxiv.org/html/2603.01765v5)
- **SelfEvo** (VGGT, trained on OmniWorld-Game): KITTI video depth AbsRel 0.074 → 0.047 as an original-domain check; OmniGeo camera AUC@30 72.6 → 87.3; no Waymo or driving pose. — [arXiv HTML](https://arxiv.org/html/2604.08532)
- **Fin3R** (VGGT): KITTI monocular depth Rel 5.83 → 4.59, δ1 94.1 → 97.2; KITTI video depth Rel 0.072 → 0.069; ScanNet pose AUC@5 28.40 → 35.21. — [arXiv HTML](https://arxiv.org/html/2511.22429v1)
- **Online3R** (MASt3R-SLAM), ATE (m):

| Setting | MASt3R-SLAM | Online3R |
|---|---|---|
| TUM RGB-D, calibrated | 0.030 | 0.027 |
| TUM RGB-D, uncalibrated | 0.060 | 0.056 |
| NRGBD, uncalibrated | 0.090 | 0.076 |

  No outdoor or KITTI evaluation. — [arXiv HTML](https://arxiv.org/html/2604.09480)
- **Free Geometry v2** (VGGT, 32 frames): AUC@3 rises on ETH3D 35.3 → 41.3 and ScanNet++ 16.0 → 21.7; Rel L2 on ScanNet++ 0.041 → 0.032. Indoor and object data only. — [arXiv HTML v2](https://arxiv.org/html/2604.14048v2)
- **Self-Geometry** (VGGT, mean of 4 datasets): pose AUC@3 0.38 → 0.39; ETH3D AUC@3 0.20 → 0.27. It reports that TCO collapses on pi3 when fed predicted poses (−91.5 % AUC@3). — [arXiv HTML](https://arxiv.org/html/2608.10708v1)
- **TCO** (VGGT):
  - ETH3D pointmap Acc 0.280 → 0.114 with priors, 0.270 image-only.
  - ScanNet 6-view ATE 0.0094 → 0.0072.

  — [arXiv HTML](https://arxiv.org/html/2604.03878)
- **CAPA** (VGGT, sparse-depth guided), AbsRel %: ScanNet SIFT 2.2 → 1.0; Metropolis 8-line LiDAR-like 10.2 → 7.8. — [arXiv HTML](https://arxiv.org/html/2602.14751)

### Inferences
- AdaVGGT's gain is largest where raw VGGT drifts most (02: 41.7 → 6.3; 08: 32.9 → 6.1). It improves all 11 KITTI sequences inside a feed-forward pipeline. Our project memory says HI-SLAM2 + adaptation improved only KITTI 03 (−46 %). So the AdaVGGT gain is plausibly a *pose-head/chunk-scale* effect that a DROID-style tracker does not need. This is consistent with VGGT-Long++, where a camera-only loss (L_cons) gives most of the 15.4 → 10.6 m gain with no depth term at all.
- VGGT-Align is not uniformly positive (KITTI 02 and 07 get worse). GPA-VGGT worsens RPE on Brno and Boreas while ATE improves. Both fit the scale-wobble view in our project memory: ATE gains come from global scale or drift, not local accuracy.
- Baselines differ: AdaVGGT's raw VGGT (18.09 m) beats VGGT-Align's VGGT-Long baseline (29.41 m) on the same KITTI. Pipeline details (chunk 60/30, PGO, calibrated K) matter as much as the adaptation.

### Gaps
- No method reports nuScenes or Waymo *pose* after LoRA. ReconDrive reports only rendering metrics on nuScenes.
- No method evaluates TartanAir trajectories or off-road/campus/garden sequences.
- VGGT-Long++ per-sequence KITTI with vs without adaptation was not in the text read.
- GPA-VGGT's other KITTI sequences were not found.

## 3. Compute: GPU memory, runtime, and fit on a shared 24 GB RTX 4090

### Takeaway
Three adaptation methods have been run on a 24 GB-class card:
- VGGT-Long++: RTX 4090, 13.85 GiB peak for the full system, 28.9 FPS on KITTI;
- VGGT-Align: RTX 4090, 12.36 GiB peak as measured by AdaVGGT, about 1.2 s TTA per chunk;
- TCO: TITAN RTX 24 GB, 46-162 s per 10-view scene.

**AdaVGGT does not fit as published**: 26.42 GiB allocated, 40.35 GiB max device on KITTI with 60-frame chunks. Free Geometry, Self-Geometry, StreamTTO and CAPA were run on 96 GB or B200 cards without reporting VGGT memory.

### Cited Findings
- AdaVGGT KITTI: peak allocated 26.42 GiB, reserved 39.64 GiB, max device 40.35 GiB; 22,206 s for 769 chunks (about 29 s per chunk, 0.41 s per update); GPU model n.s. — [arXiv HTML](https://arxiv.org/html/2612.03732)
- VGGT-Long++: single RTX 4090 + Core Ultra 7 265K. "Local + Adapt." 19.88 ms per frame; full system peak 13.85 GiB, 28.86 FPS on KITTI. — [arXiv HTML](https://arxiv.org/html/2611.41137)
- VGGT-Align: single RTX 4090. TTA about 1.2 s per chunk, SGIA about 0.3 s per chunk; overhead stated as < 3 % in one place and < 8 % in another; TTA "about 70 % less VRAM" (baseline not stated). — [arXiv HTML](https://arxiv.org/html/2608.15260). AdaVGGT measured VGGT-Align at 12.36 GiB peak allocated and 22,194 s on KITTI. — [AdaVGGT HTML](https://arxiv.org/html/2612.03732)
- Free Geometry v2: about 2 min per scene on an RTX PRO 6000 (96 GB). DA3-G at 32 frames: frozen 10.0 GB / 0.8 s, norm-only 17.4 GB / 125 s, full backbone 51.3 GB / 149 s. VGGT memory n.s. — [arXiv HTML v2](https://arxiv.org/html/2604.14048v2)
- Self-Geometry: VGGT 3.29 min per ETH3D scene (2.2-5.8 min elsewhere) on an RTX PRO 6000; memory n.s. — [arXiv HTML](https://arxiv.org/html/2608.10708v1)
- TCO: TITAN RTX (24 GB). ETH3D 10 views: VGGT 1.30 s; 10 TTT steps 45.6 s; 40 steps 161.5 s. Memory limited some sparse-view evaluations. — [arXiv HTML](https://arxiv.org/html/2604.03878)
- StreamTTO: B200. VGGT 15.73 FPS at 518x392 (7.14 FPS at benchmark resolutions); memory n.s. — [arXiv HTML v5](https://arxiv.org/html/2603.01765v5)
- IntriAdapt (MoGe-2, A100): one-time adaptation 117 s; inference memory 2.58 → 2.64 GB. — [arXiv HTML](https://arxiv.org/html/2610.24607)
- Online3R: about 10 FPS vs 13.2 FPS for MASt3R-SLAM, A100; memory n.s. — [arXiv HTML](https://arxiv.org/html/2604.09480)
- LoRA3D: single RTX 3090, peak < 20 GB, about 5 min per scene (prior survey). — [arXiv HTML](https://arxiv.org/html/2412.07746v1)
- Offline fine-tunes:
  - Fin3R: 4x L20, about 1 day. — [arXiv HTML](https://arxiv.org/html/2511.22429v1)
  - SEAR: 1x A100, about 2 days. — [arXiv HTML](https://arxiv.org/html/2603.18774)
  - DarkVGGT: 4x A100. — [arXiv HTML](https://arxiv.org/html/2606.11326v1)
  - Mining Attribute Subspaces: 1x H200, about 20 h. — [arXiv HTML](https://arxiv.org/html/2604.10095v1)
  - VGGT-HPE: 1x A100 64 GB, about 1 day. — [arXiv HTML](https://arxiv.org/html/2604.10106)
  - Colon3R: 2x L40. — [arXiv HTML](https://arxiv.org/html/2609.23961v3)
  - ReconDrive: H800, about 8 GPU-days. — [arXiv HTML](https://arxiv.org/html/2603.07552)

### Inferences
- **On the shared 4090, AdaVGGT needs changes**: smaller chunks (e.g. 30/15), activation checkpointing in the DPT head, or offloading cached aggregator features to CPU. Smaller chunks change the method, so a faithful AdaVGGT row needs a 48 GB SLURM node. VGGT-Align and VGGT-Long++ (if code appears) fit as published.
- Our aggregator LoRA must backpropagate through the 24 global-attention layers, unlike AdaVGGT's cached-feature head LoRA. A feed-forward arm (b) that trains our LoRA on 60-frame chunks would cost more memory than AdaVGGT, not less. Training on short sub-windows (VGGT-Align uses 3 frames at 336 px; SelfEvo students use 2-12 frames) is the published way to keep backbone-level TTA cheap.

### Gaps
- No method reports the memory of *aggregator-level* LoRA backprop for VGGT-1B at a given frame count. Free Geometry's DA3-G figures (17.4 GB norm-only, 51.3 GB full, 32 frames) are the closest proxy.
- VGGT-Long++ does not split adaptation memory from total memory.

## 4. Code availability and licences

### Takeaway
Code exists for AdaVGGT (no licence), VGGT-Align, Free Geometry (CC BY 4.0), TCO (no licence), Fin3R (follows each base model's licence; VGGT LoRA checkpoint released), 3R-Adapter, SEAR (Zenodo), ReconDrive and Colon3R. There is no code for VGGT-Long++, Online3R, GPA-VGGT (404), Self-Geometry (empty repo), StreamTTO, CAPA, IntriAdapt, DarkVGGT, LoRA3D or 4Sight.

### Cited Findings
GitHub API figures were queried on 2026-12-06. — [GitHub API](https://api.github.com/repos/shaoyaoqw/AdaVGGT)

| Method | Repo | Stars / created / last push | Licence (API) | Source |
|---|---|---|---|---|
| AdaVGGT | github.com/shaoyaoqw/AdaVGGT | 20 / 2026-10-04 / 2026-12-03 | none | [API](https://api.github.com/repos/shaoyaoqw/AdaVGGT) |
| TCO | github.com/cvlab-stonybrook/TCO | 11 / 2026-03-26 / 2026-05-23 | none | [API](https://api.github.com/repos/cvlab-stonybrook/TCO) |
| VGGT-Align | github.com/WZ-CS/VGGT-Align | 25 / 2026-07-11 / 2026-08-22 | NOASSERTION (Meta VGGT licence per prior survey) | [API](https://api.github.com/repos/WZ-CS/VGGT-Align) |
| Free Geometry | github.com/yuhangdai427/Free-Geometry | 293 / 2026-03-12 / 2026-11-25 | CC-BY-4.0 (own code; patches follow upstream) | [API](https://api.github.com/repos/yuhangdai427/Free-Geometry), [README](https://github.com/yuhangdai427/Free-Geometry) |
| Fin3R | github.com/Visual-AI/Fin3R | 68 / 2025-11-25 / 2026-11-23 | NOASSERTION ("follows original license of each method") | [API](https://api.github.com/repos/Visual-AI/Fin3R), [README](https://github.com/Visual-AI/Fin3R) |
| 3R-Adapter | github.com/PKU-OV3-LAB/3R-Adapter | 6 / 2026-11-02 / 2026-11-18 | NOASSERTION | [API](https://api.github.com/repos/PKU-OV3-LAB/3R-Adapter) |
| SEAR | github.com/Schindler-EPFL-Lab/SEAR (code and models also on Zenodo 10.5281/zenodo.21077295) | 21 / 2026-03-13 / 2026-11-20 | NOASSERTION | [API](https://api.github.com/repos/Schindler-EPFL-Lab/SEAR), [paper](https://arxiv.org/html/2603.18774) |
| ReconDrive | github.com/TuojingAI/ReconDrive | 176 / 2026-02-03 / 2026-03-30 | none | [API](https://api.github.com/repos/TuojingAI/ReconDrive) |
| Colon3R | github.com/vglx/Colon3R | 0 / 2026-10-13 / 2026-10-13 | none | [API](https://api.github.com/repos/vglx/Colon3R) |
| Self-Geometry | github.com/cmlab-korea/Self-Geometry | 0 / 2026-12-03 / 2026-12-03 | none (HTML project page only, per prior survey) | [API](https://api.github.com/repos/cmlab-korea/Self-Geometry) |
| GPA-VGGT | github.com/X-yangfan/GPA-VGGT | Not Found | n/a | [API](https://api.github.com/repos/X-yangfan/GPA-VGGT) |

- No code link (project page only, or "will be released"):
  - VGGT-Long++: [project page](https://ruixu15.github.io/vggt-long-plus-plus/). — [arXiv HTML](https://arxiv.org/html/2611.41137)
  - Online3R. — [arXiv HTML](https://arxiv.org/html/2604.09480)
  - StreamTTO. — [arXiv HTML v5](https://arxiv.org/html/2603.01765v5)
  - CAPA. — [arXiv HTML](https://arxiv.org/html/2602.14751)
  - IntriAdapt. — [arXiv HTML](https://arxiv.org/html/2610.24607)
  - DarkVGGT. — [arXiv HTML](https://arxiv.org/html/2606.11326v1)
  - 4Sight. — [arXiv HTML](https://arxiv.org/html/2612.04715)
  - Dark3R. — [arXiv HTML](https://arxiv.org/html/2603.05330)
  - Geometry beneath the Waves. — [arXiv HTML](https://arxiv.org/html/2609.18737)
  - SelfEvo. — [arXiv HTML](https://arxiv.org/html/2604.08532)
  - Mining Attribute Subspaces. — [arXiv HTML](https://arxiv.org/html/2604.10095v1)
- AdaVGGT's README describes a JSON manifest input (ordered frames plus K in original pixels) and optional sky masks (prior survey). — [GitHub](https://github.com/shaoyaoqw/AdaVGGT)

### Inferences
- With no licence file, AdaVGGT is "all rights reserved" by default. It is fine to run as an academic baseline, but code should not be vendored into ada-slam.
- The Meta VGGT licence governs any merged VGGT weights regardless of the adapter code's licence.
- For a quick VGGT TTA baseline with code on a 4090: VGGT-Align (LayerNorm, runs on a 4090), then Free Geometry v2 (norm-only, per-scene, CC BY 4.0), then TCO (LoRA r4, image-only mode, 24 GB card).

### Gaps
- I did not inspect any repo's source to confirm module names (e.g. which `nn.Linear` names AdaVGGT wraps in the VGGT heads, or Fin3R's encoder targets).

## 5. Domain-specific PEFT fine-tunes of VGGT-family models (driving, thermal, low light, underwater, endoscopy)

### Takeaway
LoRA domain fine-tunes of VGGT exist for:
- driving appearance: ReconDrive, nuScenes, r8/alpha32;
- RGB-thermal: SEAR (r64/alpha128, about 50 M parameters) and DarkVGGT (r64/alpha128 on frame + global linears plus thermal-specific modules);
- underwater: aggregator-only LoRA distilled from a clean-image teacher;
- colonoscopy: Colon3R (r16 on the last 12 global blocks, EMA teacher on unlabeled video) and ColonAdapter (DUSt3R LoRA, photometric);
- low light: Dark3R (MASt3R LoRA distillation) and 4Sight (4RC/pi3, r8/alpha16 on encoder qkv/out).

All are offline. The only fully self-supervised ones on real target video are Colon3R (teacher-student) and ColonAdapter (photometric). I found no LoRA fine-tune of VGGT for aerial/UAV, satellite, agriculture, forest, off-road or planetary data.

### Cited Findings
- **ReconDrive** (arXiv 2603.07552; 8 Mar 2026): frozen VGGT + LoRA r = 8, alpha = 32 (placement n.s.).
  - New heads: a Gaussian-centre DPT head and a Gaussian-parameter DPT head.
  - Loss: VGG perceptual + L2 render loss, masked L1 + SSIM warp loss, scale/opacity regularisation.
  - Data and schedule: nuScenes, 700 training scenes. Stage 1: 10 epochs, batch 4, LR 2e-5; stage 2: 2 epochs. AdamW, 8-step accumulation, H800, about 8 GPU-days.
  - Evaluation: rendering and UniAD perception metrics only; no depth or pose and no frozen-vs-LoRA ablation.

  — [arXiv HTML](https://arxiv.org/html/2603.07552)
- **SEAR** (arXiv 2603.18774; v2 5 Aug 2026; repo says ECCV 2026): VGGT-1B.
  - LoRA "into all linear and multi-head attention layers of the alternating-attention module", r = 64, alpha = 128, plus 2 learnable thermal camera tokens; about 50 M trainable parameters (< 5 %). Global-only and frame-only LoRA were ablated.
  - Loss: 5·Huber camera + uncertainty depth. GT mostly comes from VGGT on paired RGB.
  - Schedule: 100 epochs, batch 24, AdamW, LR 5e-5, wd 1e-2, bf16, 1x A100, about 2 days.
  - Result: AUC@30 22.9 → 70.0 on public RGB-T sets.

  — [arXiv HTML](https://arxiv.org/html/2603.18774)
- **DarkVGGT** (arXiv 2606.11326; 9 Jun 2026): VGGT-1B with DINOv2 and backbone frozen.
  - Shared LoRA in the linear layers of frame and global AA blocks, r = 64, alpha = 128.
  - Extra modules: a thermal camera token, a thermal RoPE offset, emissive/reflective gates, and a shared/private decomposition in the last 8 blocks. 124.34 M learnable vs 604.73 M for full AA fine-tuning.
  - Loss: VGGT loss + physics + distillation terms + an RGB-dropout term regressing to a frozen base VGGT.
  - Schedule: 10 x 200 steps, AdamW, LR 5e-5, 4x A100.
  - Result: ViViD++ AbsRel 0.2746 → 0.1274. Slight drop on well-lit ETH3D δ1 (0.9729 → 0.9584).

  — [arXiv HTML](https://arxiv.org/html/2606.11326v1)
- **Geometry beneath the Waves** (arXiv 2609.18737; v2 30 Sep 2026; SIGGRAPH Asia 2026 Posters): VGGT LoRA **only in the aggregator**, heads frozen; rank n.s.
  - Signal: a frozen teacher on clean images, a student on physically-simulated underwater degradations (SyreaNet), loss ‖y_s − y_t‖².
  - Data and schedule: 22 k images (Hypersim, TartanAir, SA-1B), 20 epochs, 8x GH200.
  - Result: rendering only; PSNR +1.4 to +2.6 dB on SeaThru-NeRF, but −1.07 dB with RUSplatting on Submerged3D.

  — [arXiv HTML](https://arxiv.org/html/2609.18737)
- **Colon3R** (arXiv 2609.23961; v3 14 Oct 2026):
  - Stage 1: source-supervised VGGT fine-tuning (4,000 updates on C3VD and simulated data).
  - Stage 2: LoRA r = 16 on the **final 12 global-attention blocks**. The target branch updates LoRA plus the depth head. Loss: a reliability-weighted cross-view depth reprojection residual against an EMA teacher (frozen for 500 updates, then gated EMA 0.996) + 0.05 anchor loss; source:target 3:1; 6,000 updates; AdamW; LoRA LR 2e-5.
  - Result: C3VD AbsRel 0.8542 → 0.0675. A source-only fine-tune scores slightly better on some metrics (0.0608).

  — [arXiv HTML](https://arxiv.org/html/2609.23961v3)
- **ColonAdapter** (arXiv 2511.22250; 27 Nov 2025): **DUSt3R** + LoRA (rank and layers n.s.) + a ResNet-18 detail-restoration module.
  - Loss: confidence-weighted SSIM/L1 photometric (alpha 0.85) + flow/pose geometry consistency, self-supervised on colonoscopy video. 224x224, batch 8, LR 1e-4, H100.
  - Result: SimCol3D AbsRel 0.262 → 0.062.

  — [arXiv HTML](https://arxiv.org/html/2511.22250v1)
- **Dark3R** (arXiv 2603.05330; 5 Mar 2026): MASt3R student fine-tuned with LoRA in the encoder, decoder and head (rank n.s.).
  - Loss: feature L2 to a frozen teacher on clean pairs, L_noisy + 0.3·L_clean.
  - Data and schedule: about 64 k raw images; AdamW, LR 1e-3, 15 epochs, 8x A6000.
  - Result: ATE 0.088 (MASt3R-SfM) → 0.050. Without LoRA the ablation gives 0.476.

  — [arXiv HTML](https://arxiv.org/html/2603.05330)
- **4Sight** (arXiv 2612.04715; 2 Dec 2026, **4 days old**): frozen 4RC (1.52 B; pi3 for generalisation).
  - LoRA r = 8, alpha = 16 on qkv and output projections of each encoder attention block, plus degradation-conditioned modulation and feature-refinement adapters; about 9.6 M parameters.
  - Loss: teacher-student distillation from clean to synthetic low-light, with GT depth.
  - Schedule: 100 k iterations, AdamW, LR 1e-4, 1x GH200.
  - Result: KITTI video depth AbsRel 0.0904 → 0.0661. **Plain LoRA alone** gives 0.0653, and beats the full method on real low-light ATE (0.055 vs 0.059).

  — [arXiv HTML](https://arxiv.org/html/2612.04715)

### Inferences
- Every domain fine-tune is offline with large data. None is a streaming TTA over one target sequence, so these are not like-for-like baselines for ada-slam. They are useful as evidence that frame + global LoRA (r 8-64) is the standard VGGT PEFT placement, and that plain LoRA is often as good as the bespoke module (4Sight, VGGT-HPE).
- Colon3R is the closest *mechanism* to ours among domain papers: self-training on unlabeled target video against reprojected teacher depth, with a scale anchor, LoRA on global attention, and the depth head trained. Its 0.05 anchor loss to the source model is an anti-drift device we lack.

### Gaps
- An OpenReview submission reportedly LoRA-fine-tunes VGGT for 360° images and matches full fine-tuning (snippet); the PDF was behind a browser check and could not be verified. — [OpenReview PDF](https://openreview.net/pdf/c266eaf8ea7ee576e72fa26c8e8447f2950b5dca.pdf)
- "Glass Surface Detection Grounded in 3D Visual Geometry" reportedly uses vanilla LoRA on the VGGT encoder for a segmentation task (snippet, not opened). — [arXiv PDF](https://arxiv.org/pdf/2608.26752)
- I found no LoRA work on VGGT for aerial/UAV, satellite, agriculture, forest, off-road or planetary data (searched). AerialMegaDepth and UAVFF3D use full fine-tuning.

## 6. Methods that only mention or neighbour VGGT-family adaptation (excluded from the PEFT/TTA catalogue)

### Takeaway
Several frequently co-cited papers do **not** adapt weights with PEFT/TTA and should not appear as "adaptation" rows:
- state-update or recurrent TTT: TTT3R, Info3R, Mem3R, ReCal3R, Scal3R;
- input-feature correction with GT: Rev3R;
- a new model's own self-supervised stage: VGGT-Ω;
- full or unspecified fine-tuning: UAVFF3D, AerialMegaDepth, EndoVGGT, the EndoLINA workshop paper, Picture over Parallax;
- engineering: VGGT-X.

### Cited Findings
- **Rev3R** (arXiv 2612.00823; 1 Dec 2026): adds bounded residuals to the saved input features of frozen VGGT or StreamVGGT heads, with no LoRA. Optimisation is GT-guided, or uses rules trained with GT on frames 1-16. The authors do not claim GT-free deployment. LoRA appears only in its TCO baseline. — [arXiv HTML](https://arxiv.org/html/2612.00823)
- **VGGT-Ω** (arXiv 2605.15195; v2 25 Oct 2026; Meta/Oxford): a new model (DINOv3 backbone). Its self-supervised stage (EMA teacher, feature L2 + camera/depth regression, **heads frozen**, about 50 k of 240 k iterations on internal video) is offline pretraining, not PEFT or TTA. — [arXiv HTML](https://arxiv.org/html/2605.15195v2)
- **Picture over Parallax** (arXiv 2612.03965; 2 Dec 2026): a cue-conflict study of VGGT, pi3, MapAnything and DA3. It further trains VGGT on misleading pictures (parallax weight +0.61); the abstract does not say the method is PEFT. — [arXiv abs](https://arxiv.org/abs/2612.03965)
- **EndoVGGT** (arXiv 2603.24577; 25 Mar 2026): adds a DeGAT graph module and trains on surgical data; full vs PEFT n.s.; frozen DINOv2 only. — [arXiv HTML](https://arxiv.org/html/2603.24577v1)
- **"Adapting Generalizable Visual Geometry Models for Endoscopic 3D Reconstruction"** (EndoLINA workshop, MICCAI 2026): supervised depth-pose fine-tuning of VGGT with perturbation and teacher-student consistency; LoRA vs full n.s. — [MICCAI page](https://papers.miccai.org/miccai-2026-sat/EndoLINA_012.html)
- **AerialMegaDepth** fine-tunes DUSt3R/MASt3R fully. **Sky2Ground** reports that naively fine-tuning VGGT on ground/aerial/satellite views hurts (snippet). — [AerialMegaDepth](https://arxiv.org/html/2504.13157v1); [search result](https://arxiv.org/html/2603.13740v1)
- **UAVFF3D** fully fine-tunes VGGT, pi3 and MapAnything (LR 5e-6, 10 epochs); LoRA not mentioned (prior survey). — [arXiv HTML](https://arxiv.org/html/2605.17942v2)
- **TTT3R** (training-free CUT3R state learning rate), **Info3R**, **Mem3R**, **ReCal3R** and **Scal3R** (fast weights that need end-to-end pretraining) update recurrent state or fast weights, not pretrained weights via PEFT (prior survey, plus a search listing for Mem3R and ReCal3R). — [TTT3R](https://arxiv.org/html/2509.26645v2); [Info3R](https://arxiv.org/html/2609.21938v1); [Mem3R](https://arxiv.org/pdf/2604.07279); [ReCal3R](https://arxiv.org/pdf/2607.05356); [Scal3R](https://arxiv.org/html/2604.08542)
- **MapAnything** repo: supports fine-tuning other models (VGGT, pi3, MoGe-2) in its framework; no LoRA recipe is documented (snippet). **StreamVGGT** distils VGGT with full training. — [MapAnything GitHub](https://github.com/facebookresearch/map-anything); [StreamVGGT GitHub](https://github.com/wzzheng/StreamVGGT)
- **Correction to the 2026-12-04 survey**: it said "VGGT-Long++ does not appear to exist". It does: arXiv 2611.41137, 30 Nov 2026, with pi3 + r64 LoRA. — [arXiv abs](https://arxiv.org/abs/2611.41137)

### Inferences
- For a paper's related-work table, the clean split is:
  - (i) weight-space PEFT/TTA online over long sequences: AdaVGGT, VGGT-Long++, VGGT-Align, and Online3R for MASt3R;
  - (ii) per-scene PEFT/TTA: Self-Geometry, Free Geometry, TCO, CAPA, IntriAdapt, Test3R, LoRA3D, 3R-Adapter;
  - (iii) offline PEFT domain fine-tunes;
  - (iv) state-space TTT.

  Ada-slam belongs to (i) and is the only member whose target comes from a dense SLAM backend's BA.

### Gaps
- Rev3R's and Picture over Parallax's full training details were not read.
- Search coverage of non-English venues and of very recent workshop papers (CVPR/ICCV 2026 workshops) is limited. GitHub search for "vggt lora" turned up only Fin3R, not other community repos.
