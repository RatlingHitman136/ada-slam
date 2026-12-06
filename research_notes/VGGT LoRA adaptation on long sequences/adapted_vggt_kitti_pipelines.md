# Pipelines that adapt VGGT-family models at test time and report feed-forward trajectories on KITTI or other long outdoor sequences

Notes compiled 2026-12-06. Paper numbers below come from each paper's own arXiv HTML tables, which I parsed in full. Repo facts come from shallow clones made today:
- AdaVGGT: commit 74cef2d, 2026-12-03
- VGGT-Long++: pushed 2026-12-01
- VGGT-Align: last commit 2026-08-22

Versions:
- AdaVGGT: arXiv 2612.03732v1, 02 Dec 2026
- VGGT-Long++: 2611.41137v1, 30 Nov 2026
- Online3R: 2604.09480v1, 10 Apr 2026
- VGGT-Align: 2608.15260v1, 15 Aug 2026
- GPA-VGGT: 2601.16885v3, 02 Apr 2026
- Free Geometry: 2604.14048v2, 24 Nov 2026

None of these results has been independently reproduced. All are author-reported.

## Q1. AdaVGGT: how it works, numbers, ablations, and code

### Takeaway
AdaVGGT keeps the VGGT aggregator frozen and caches its features. It trains rank-8 LoRA, with no alpha scaling, on every Linear, Conv2d and ConvTranspose2d layer of the depth head and the camera head. Training uses photometric loss (SSIM+L1) plus 0.5 × a cross-frame depth-consistency loss, 70 Adam steps per 60/30 window at LR 3e-4. LoRA weights and Adam moments carry over from window to window. Calibrated K is used, and the predicted focal channels are frozen.

Windows are chained with the VGGT-Align stitcher, which has an undisclosed detail: a ground-plane camera-height prior sets each chunk-to-chunk scale. A pose graph then closes loops on 00/02/05/06/07/09.

The repo gives the frozen-VGGT baseline for free: every window writes `postloop_raw.npy` next to `postloop_ttt.npy`, and both go through the same stitcher. Mean ATE over KITTI 00-10:
- Raw: 31.78 m before loop closure, 18.09 m after
- AdaVGGT: 8.87 m before loop closure, 6.15 m after

Adaptation improves all 11 sequences. As released, it does **not** fit a 24 GB card: everything runs in fp32, with 26.4 GiB allocated and 39.6 GiB reserved at peak.

### Cited Findings

**Paper basics**
- Title "AdaVGGT: Self-Supervised Test-Time Adaptation of VGGT", arXiv:2612.03732v1, 02 Dec 2026. Authors: Yao Shan (Beihang, Partica.ai), Xingyu Chen (Westlake), Yuliang Xiu (Westlake, Partica.ai), Naiyan Wang (Partica.ai). Code at github.com/shaoyaoqw/AdaVGGT. — [AdaVGGT arXiv HTML](https://arxiv.org/html/2612.03732)
- The authors disclose that GPT-5.6 Sol, Claude Opus 5.5 and Gemini 3.8 Flash helped implement parts of the method and evaluation code and draft the paper. — [AdaVGGT](https://arxiv.org/html/2612.03732)

**Adapted layers**
- "We freeze all base weights of VGGT and inject low-rank (LoRA) adapter matrices exclusively into the prediction heads." Rank r=8 goes into "all Linear, Conv2d, and ConvTranspose2d layers of the depth and pose prediction heads". A is initialised from a fixed random normal, B = 0. — [AdaVGGT §3.2, App. A](https://arxiv.org/html/2612.03732)
- In the code (`online/lora.py`), the LoRA is "direct A/B": `delta = (b @ a)`, added to `module.weight`. There is **no alpha/r scaling**, and both A and B are trainable. A is initialised as N(0,1)/sqrt(fan_in) with a per-layer deterministic seed. The adapters are applied through `torch.func.functional_call`, and Adam is hand-written (`adam_step`, β=(0.9,0.999), eps 1e-8). — [AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT) (`online/lora.py`)
- The aggregator is never adapted. `_forward_frozen` runs `model.aggregator` once under `no_grad` and caches its outputs. Only the heads are re-run at each of the 70 steps. — [AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT) (`online/window.py`)
- Modified camera head: VGGT's camera head refines poses over 4 iterations and normally detaches them. AdaVGGT detaches "only the feedback input and preserve[s] the additive residual path", so the final-pose loss backpropagates through all 4 refinements. The README warns: do not swap in a stock VGGT checkout. — [AdaVGGT App. A](https://arxiv.org/html/2612.03732); [README](https://github.com/shaoyaoqw/AdaVGGT)
- The code freezes predicted FoV/focal: `pose_pred = cat(pose_pred[..., :7], stock_pose[..., 7:])`, with the comment "adapts only translation + quaternion channels". Calibrated K is then used for warping and back-projection (`"intrinsics_source": "batch_calibration_full_K"`). — [AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT) (`online/window.py`)

**Loss**
- Photometric residual: ρ = (α/2)(1−SSIM) + (1−α)·L1, with α = 0.85 and a 3×3 SSIM window. Depth-consistency residual: e = |D_warp − D_s(p′)| / (D_warp + D_s(p′) + ε), with ε = 1e-7.
- Per-pair loss: Σ M(ρ + λe) / ΣM, with λ = 0.5. Pairs are weighted equally. Directed pairs use |t−s| ∈ {1,3,5}.
- Predicted depth is clamped to [0.05·median, min(10·median, 200 m)].
- No gradient flows through the masks.
- [AdaVGGT §3.3, App. A](https://arxiv.org/html/2612.03732)
- Code details:
  - `objective(... lambda_depth=0.5, threshold=0.9, erosion_radius=3, min_valid_fraction=0.15)`. The SC mask is `erode((1 − geo) > 0.9)`, which is the paper's τ = 0.1.
  - Pairs with less than 15 % valid pixels are dropped.
  - The auto-mask is computed **once from the raw (frozen) prediction** and then held fixed (`"photo_automask_kind": "fixed_step0_raw"`).
  - [AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT) (`online/window.py`, `online/objective.py`)
- The composite mask is M_proj · M_sky · M_auto · M_sc:
  - Sky comes from SAM3 with the text prompt "sky", outdoors only.
  - The auto-mask follows Monodepth2: keep a pixel if its warped error is below its unwarped error.
  - M_sc keeps pixels with e < τ = 0.1, eroded with radius 3.
  - M_proj requires the whole 3×3 neighbourhood to project inside the image with positive depth.
  - [AdaVGGT §3.3, App. A](https://arxiv.org/html/2612.03732); [docs/kitti.md](https://github.com/shaoyaoqw/AdaVGGT)

**Schedule (Table 8)**

| Dataset | Window/overlap | Steps N_j | LR | Δ | Auto-mask | Sky |
|---|---|---|---|---|---|---|
| KITTI Odometry | 60/30 | 70 | 3e-4 | 1,3,5 | per chunk | SAM3 |
| VKITTI2 | 60/30 | 50 | 3e-5 | – | – | – |
| KITTI Depth | 10/5 | 50 | 3e-4 | 1 | – | – |
| ScanNet++ | 30/15 | 50 | 1e-4 | – | – | – |
| 7Scenes | 30/15 (frame stride 11) | 50 | 1e-4 | – | – | – |

Frame stride is 1 on KITTI. The authors chose a 50 % overlap so the "ample shared 3D pointmaps" give a robust Sim(3). — [AdaVGGT Table 8](https://arxiv.org/html/2612.03732)
- `run_generic` defaults to `--steps 70 --rank 8 --depth-lr 3e-4 --pose-lr 3e-4 --mode crop`. `launch_kitti_8gpu.sh` refuses to run unless `STEPS=70` and `ADAPT_RANK=8` ("the published KITTI recipe"). — [AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT) (`cli/run_generic.py`, `launch_kitti_8gpu.sh`)

**State propagation**
- Each chunk inherits (Φ, m, v, k): the LoRA parameters, Adam's two moments and the step counter. After N_j steps, one forward pass produces that chunk's final depth and poses. — [AdaVGGT §3.4](https://arxiv.org/html/2612.03732)

**Input and resolution**
- Images go through VGGT's `load_and_preprocess_images` in "crop" mode, which sets the width to 518 px and keeps the aspect ratio with height rounded to a multiple of 14. KITTI P2 is rescaled into that grid (`inputs/kitti.py: calibrated_intrinsics`). — [AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT)
- The paper never states the resolution.

**Chunk alignment ("long-sequence backbone")**
- The paper says adjacent chunks are aligned by "a Sim(3) transformation via robust registration [VGGT-Align]" on the overlap pointmaps. On KITTI, "standard pose graph optimization with loop closure" follows. Raw and adapted use "identical RANSAC chunk stitching". — [AdaVGGT §3.4, Table 1](https://arxiv.org/html/2612.03732)
- Code: `post/stitch.py` calls vendored VGGT-Align functions.
  - The IRLS Sim(3) uses delta 0.1 and 5 iterations, with a confidence threshold of 0.1 × the median confidence.
  - It then calls `ScalePriorEstimator(ScalePriorConfig(ground_prior=True, road_width_prior=False, camera_height=1.65, ransac_iters=500, blend_alpha=1.0, adaptive_blend=False))`.
  - [AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT) (`post/stitch.py`)
- What that config does (vendored `third_party/vggt_align/scale_prior.py`):
  - With `blend_alpha=1.0`, the final inter-chunk scale is `s_final = s_prior`, the ratio h_k/h_{k+1} of camera-to-ground heights. Each height comes from a RANSAC plane fit to the bottom 30 % of image rows.
  - The IRLS scale is used only as a fallback when no ground can be found.
  - So the chunk-to-chunk scale in both the raw and AdaVGGT trajectories comes from a **ground-plane / constant-camera-height prior**.
  - I found no mention of this in the AdaVGGT paper: a text search for "ground plane", "camera height" and "1.65" returned nothing.
  - [AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT) (`third_party/vggt_align/scale_prior.py`); [VGGT-Align paper §3.3](https://arxiv.org/html/2608.15260)
- Loop closure:
  - Loops are detected with SALAD + DINOv2 using vendored VGGT-Long code.
  - Loop windows are predicted by VGGT-Long's own (frozen) VGGT with `--half-window 10`.
  - A Sim(3) pose graph (VGGT-Align `Sim3LoopOptimizer`) runs 30 iterations with lambda_init 1e-6.
  - Loops are used only on sequences 00, 02, 05, 06, 07 and 09.
  - [docs/kitti.md, post/loop.py](https://github.com/shaoyaoqw/AdaVGGT)
- The repo vendors VGGT-Long at commit c160869 and VGGT-Align at commit 4fbb1b4 (with the note "upstream URL not recoverable offline"). — [third_party/sources.lock.json](https://github.com/shaoyaoqw/AdaVGGT)

**KITTI Odometry, Table 1 (ATE RMSE in m, Sim(3)-aligned, after loop closure)**

| Method | Calib | LC | Avg | Avg* (excl. 01) | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VGGT-Long (60) | No | ✓ | 26.36 | 19.30 | 8.06 | 96.96 | 34.16 | 6.83 | 4.16 | 9.15 | 4.68 | 2.68 | 63.15 | 32.24 | 27.87 |
| VGGT-Long (90) | No | ✓ | 22.72 | 20.94 | 11.97 | 40.51 | 49.85 | 5.41 | 2.86 | 9.88 | 6.07 | 3.47 | 66.27 | 32.27 | 21.33 |
| VGGT-Align§ | No | ✓ | 19.99 | 15.49 | 7.74 | 65.11 | 47.04 | 5.12 | 2.55 | 4.97 | 4.21 | 4.48 | 43.98 | 23.11 | 11.66 |
| **VGGT (raw, no TTA)**, same pipeline | Req. | ✓ | **18.09** | 12.99 | 7.55 | 69.09 | 41.72 | 5.83 | 1.08 | 4.68 | 5.49 | 2.22 | 32.86 | 17.92 | 10.61 |
| **AdaVGGT** | Req. | ✓ | **6.15** | 3.22 | 2.71 | 35.49 | 6.32 | 1.80 | 0.92 | 1.89 | 1.57 | 1.35 | 6.09 | 6.50 | 3.04 |
| ORB-SLAM3 | Req. | ✓ | 16.30 | 7.55 | 8.94 | 103.76 | 24.90 | 0.76 | 0.79 | 5.33 | 12.87 | 2.55 | 4.45 | 8.39 | 6.57 |
| DPV-SLAM++ | Req. | ✓ | 25.75 | 27.14 | 8.30 | 11.86 | 39.64 | 2.50 | 0.78 | 5.74 | 11.60 | 1.52 | 110.90 | 76.70 | 13.70 |
| TTT3R (their protocol) | No | ✓ | 184.18 | 151.10 | – | – | – | – | – | – | – | – | – | – | – |
| VGG-T3 | Req. | ✓ | 47.95 | 46.59 | – | – | – | – | – | – | – | – | – | – | – |

- Other rows in the same table:
  - Plain VGGT and CUT3R run out of memory on full sequences.
  - Scal3R: Avg 14.55.
  - GPA-VGGT: only 07 = 12.54 and 09 = 21.43.
  - Some baseline rows are copied from VGGT-Motion.
  - [AdaVGGT Table 1](https://arxiv.org/html/2612.03732)
- Per-sequence change versus raw (my arithmetic from Table 1): 00 −64 %, 01 −49 %, 02 −85 %, **03 −69 %**, 04 −15 %, 05 −60 %, 06 −71 %, 07 −39 %, 08 −81 %, 09 −64 %, 10 −71 %. — [AdaVGGT Table 1](https://arxiv.org/html/2612.03732)
- Without loop closure, only means are given: "adaptation lowers mean trajectory error from 31.78 m to 8.87 m". Table 10 gives raw pre 31.7768, adapted pre 8.8685, raw post 18.0937, adapted post 6.1540. The paper has **no per-sequence pre-loop table**. The only per-sequence pre-loop numbers are for Seq 09 (raw 29.19, r=8 adapted 7.48). — [AdaVGGT §4.2, Tables 10-12](https://arxiv.org/html/2612.03732)
- Per-sequence pre-loop ATE can be regenerated: each `seqXX/summary.json` stores `raw_pre_loop_ate_m`, `raw_post_loop_ate_m`, `ttt_pre_loop_ate_m` and `ttt_post_loop_ate_m`. `post/evaluate.py` hard-codes REFERENCE_RAW = 18.093690268539 and REFERENCE_TTT = 6.154025842340 and reports any difference from them. — [AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT) (`cli/run_kitti.py`, `post/evaluate.py`)

**Depth and other benchmarks**
- KITTI Depth (median-scaled AbsRel): VGGT 0.064, TTT3R 0.087, VGG-T3 0.067, AdaVGGT 0.060.
- VKITTI2 (global ATE / local chunk ATE / AbsRel): VGGT 1.19 / 0.12 / 0.065; TTT3R 31.46 / 2.39 / 0.077; VGG-T3 3.61 / 0.46 / 0.061; AdaVGGT 1.11 / 0.07 / 0.055.
- ScanNet++ (AUC@30/15/5/3, AbsRel):
  - VGGT 0.820/0.702/0.443/0.314, 0.043
  - Free Geometry 0.861/0.764/0.546/0.433, 0.039
  - AdaVGGT 0.843/0.741/0.520/0.408, 0.041
- 7Scenes (same metrics):
  - VGGT 0.772/0.618/0.295/0.178, 0.073
  - Free Geometry 0.786/0.638/0.331/0.208, 0.071
  - AdaVGGT 0.796/0.656/0.320/0.188, 0.067
- [AdaVGGT Tables 2, 3, 5, 6](https://arxiv.org/html/2612.03732)

**Ablations actually reported**
- State propagation (Table 10, mean over KITTI 00-10, post-LC; pre-LC in brackets):

| Variant | Post-LC | Pre-LC |
|---|---|---|
| Direct geometry | 17.24 | 30.83 |
| Reset per chunk | 8.25 | 13.03 |
| Carry Φ only | 6.70 | 9.10 |
| Carry Φ + Adam state | 6.15 | 8.87 |

  "Direct geometry" is not defined anywhere I could find in the paper. — [AdaVGGT Table 10](https://arxiv.org/html/2612.03732)
- Rank ablation on Seq 09 (Table 11). Raw: pre 29.19, post 17.92. Every rank lands at 6.4-6.9 m post-LC, so the effect is not monotonic:

| Rank | Pre-LC | Post-LC |
|---|---|---|
| r=1 | 6.77 | 6.85 |
| r=2 | 8.67 | 6.43 |
| r=4 | 9.84 | 6.55 |
| r=8 | 7.48 | 6.44 |
| r=16 | 6.92 | 6.92 |
| r=32 | 9.44 | 6.83 |
| r=64 | 6.84 | 6.72 |

  [AdaVGGT Table 11](https://arxiv.org/html/2612.03732)
- Mask ablation on Seq 09 (Table 12):

| Masks | Pre-LC | Post-LC |
|---|---|---|
| All | 7.48 | 6.44 |
| Sky only | 6.95 | 6.93 |
| Dynamic-SC only | 10.88 | 7.19 |
| Auto-mask only | 5.22 | 6.69 |

  [AdaVGGT Table 12](https://arxiv.org/html/2612.03732)
- Intrinsics (Table 9, mean over 11 sequences):
  - Calibrated K: raw 18.09, adapted 6.15.
  - Predicted K: raw **15.69**, adapted with frozen predicted K 17.86, adapted with optimised predicted K 14.62.
  - Per sequence, predicted-K raw is 00 8.47, 01 35.21, 02 40.94, 03 5.43, 04 1.00, 05 6.09, 06 4.86, 07 4.03, 08 34.22, 09 21.59, 10 10.73.
  - VGGT's predicted focal is off by 11.48 % on average across 23,201 KITTI frames, and 66.4 % of frames are off by more than 10 %.
  - "Lower loss coincides with higher ATE" in 28/55 windows (frozen predicted K) and 40/55 windows (optimised predicted K).
  - [AdaVGGT App. B, Table 9, Fig. 8](https://arxiv.org/html/2612.03732)
- Iterations per chunk: Fig. 7(a) plots mean post-LC ATE against updates per chunk for carry versus reset. The numbers exist only in the figure. With carry, the reset run's 70-step residual is reached in a median of 50 updates. — [AdaVGGT §4.5, Fig. 7](https://arxiv.org/html/2612.03732)
- Under a matched time budget with calibrated K, VGGT-Align's LayerNorm TTA gets 18.06 m, against raw 18.09 m. — [AdaVGGT Table 4](https://arxiv.org/html/2612.03732)
- Free Geometry plus 10 AdaVGGT steps per chunk: ScanNet++ AUC@30 goes 0.861 → 0.875 and 7Scenes 0.786 → 0.804. — [AdaVGGT Table 7](https://arxiv.org/html/2612.03732)

**Runtime and memory (KITTI, w60/o30, Table 4)**

| Metric | AdaVGGT | VGGT-Align |
|---|---|---|
| Total measured time, 769 chunks | 22,206 s | 22,194 s |
| Mean updates per chunk | 70 | – |
| Peak allocated | 26.42 GiB | 12.36 GiB |
| Peak reserved | 39.64 GiB | 13.04 GiB |
| Max device memory | 40.35 GiB | 13.73 GiB |

Amortised cost is about 0.41 s per update. — [AdaVGGT Table 4](https://arxiv.org/html/2612.03732)
- No `autocast`, bf16 or fp16 appears anywhere in `online/`, `inputs/` or `cli/`, so the whole model and the adaptation run in fp32. The depth head is called with `frames_chunk_size=None`, so all 60 frames go through it at once with gradients. The README says the KITTI runs used PyTorch 2.8 + CUDA 12.8, and the launcher expects exactly 8 GPUs. — [AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT) (`online/window.py`, `launch_kitti_8gpu.sh`, README)

**Stated limitations**
- "Our sliding-window approach remains computationally expensive for long videos. It also requires calibrated camera intrinsics." — [AdaVGGT §5, App. B](https://arxiv.org/html/2612.03732)

**Frozen baseline for free**
- The paper: "The VGGT (raw) baseline uses the same chunked pipeline and stitcher as AdaVGGT with zero adapter corrections (B_ℓ=0) and identical calibration, data splits, and metric code." — [AdaVGGT §4.1](https://arxiv.org/html/2612.03732)
- The code: `WindowAdapter.adapt` writes `postloop_raw.npy` (frozen prediction with calibrated K) and `postloop_ttt.npy` (adapted). `run_kitti` stitches both modes (`for mode in ("raw","ttt")`) and writes both ATEs to `summary.json`. — [AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT) (`online/window.py`, `cli/run_kitti.py`)

### Inferences
- AdaVGGT's 18.09 m "raw" baseline is a strong frozen setup, not plain VGGT-Long (26.36 m). It uses calibrated K, VGGT-Align IRLS and the ground-height scale prior.
- The gain attributable to adaptation is therefore 18.09 → 6.15 post-LC and 31.78 → 8.87 pre-LC. Even so, the best frozen variant in the paper is predicted-K raw at 15.69, so measured against the best frozen configuration the gain is 15.69 → 6.15.
- KITTI 03 improves −69 % here. The user's HI-SLAM2 online adaptation helps only on KITTI 03. A likely explanation is that the raw VGGT trajectories here (pure feed-forward with Sim(3) chaining) have much more room to improve than a BA-backed SLAM.
- That fits AdaVGGT's own finding that "direct geometry" barely helps (17.24 m) while accumulating corrections in weights helps a lot. It suggests the head adaptation mainly fixes chunk-to-chunk scale and pose consistency, which a SLAM backend already partly provides.
- Because the inter-chunk scale is set by ground-plane height ratios, any improvement in road-surface depth and pose directly stabilises chunk scale. Part of the KITTI gain may come from this interaction, since ground height is sensitive to near-field depth at the bottom of the image, which is exactly where the photometric loss is densest. This is my hypothesis; the paper does not test it.
- On a 24 GB RTX 4090 the released configuration (60-frame windows, fp32) will very likely run out of memory at about 26 GiB allocated. Options:
  - run the cached aggregator and heads under bf16 autocast;
  - use smaller windows, e.g. 40/20, or chunk the depth head (`frames_chunk_size`);
  - accept that results will differ from the published recipe.
- KITTI at 518 px width gives about 518×154 inputs (VGGT crop mode, my calculation). RELLIS-3D at 1920×1200 would become about 518×322, roughly 2× the tokens per frame, so memory would grow further.
- Throughput is about 29 s per 60/30 window (70 × 0.41 s), roughly 1 new frame per second. KITTI 00 (151 chunks) would take about 73 min.

### Gaps
- The paper has no ablation of **LoRA placement** (heads versus aggregator), and the code supports heads only (`collect_specs(model.depth_head)`, `collect_specs(model.camera_head)`).
- There is no **loss-term ablation**: no photometric-only versus depth-consistency-only run, and no sweep of λ.
- Iterations per chunk appear only as a plot (Fig. 7a), with no table.
- No per-sequence pre-loop-closure table for all 11 sequences.
- Nothing on non-driving or off-road outdoor data.
- GitHub issues could not be checked (no `gh` CLI; the API was not queried for issues). The repo had 20 stars on 2026-12-06.

## Q2. VGGT-Long++ (π3 + rank-64 LoRA) and Online3R

### Takeaway
**VGGT-Long++** adapts π3, not VGGT, using rank-64, alpha-64 LoRA on the QKV of global-attention blocks 10-15. It takes **one AdamW step per pair of local chunks**. The loss is cross-chunk camera consistency (rotation, translation direction, intrinsics) plus a Sampson epipolar loss on SIFT+RANSAC matches. Input is uncalibrated.

The pipeline around it is heavy: scale-graph optimisation, loop closure, global Sim(3), and depth/affine alignment. On KITTI the mean is 10.55 m with adaptation and 15.40 m without. Peak memory is 13.85 GiB at 28.86 FPS, and adaptation can be switched off from the config.

**Online3R** is not VGGT and not outdoor. It tunes 32 visual prompts in MASt3R inside MASt3R-SLAM and reports only TUM RGB-D, NRGBD and 7-Scenes. It does not fit a "no SLAM backend, KITTI" baseline.

### Cited Findings

**VGGT-Long++**
- Title "VGGT-Long++: Optimize Scale, Align Geometry, and Adapt Online for Globally Consistent Long-Sequence 3D Reconstruction", arXiv 2611.41137v1, 30 Nov 2026. Authors: Rui Xu, Kai Deng, Siyuan Gao, Yigong Zhang, Jin Xie. Code at github.com/ruixu15/vggt-long-plus-plus. — [VGGT-Long++ arXiv](https://arxiv.org/html/2611.41137); [repo README](https://github.com/ruixu15/vggt-long-plus-plus)
- "We use pretrained π3 as the foundation model. Local chunks contain 20 frames, with a 3-frame overlap… keyframes τ_kf=0.1 rad… 75-keyframe chunks with a 25-keyframe overlap… We insert rank-64 LoRA adapters into global attention blocks 10–15 and optimize them with AdamW at a learning rate of 5×10⁻⁴. The loss weights are λ_R=λ_t=λ_e=1 and λ_K=0.5." Seed 42. Single RTX 4090 with a Core Ultra 7 265K. — [VGGT-Long++ §4.1](https://arxiv.org/html/2611.41137)
- `configs/base.yaml` sets `online_adaptation.enabled: true` and `lora.global_blocks: [10..15]`, `rank: 64`, `alpha: 64`. Optimiser: `learning_rate: 0.0005`, `weight_decay: 0.01`, `beta1: 0.5`, `beta2: 0.999`. Loss weights: `lambda_rotation 1.0`, `lambda_translation 1.0`, `lambda_intrinsic 0.5`, `lambda_epipolar 1`, `epipolar_huber_delta_px 1.0`.
- The same config sets `model.image_width: 504` and `frame_order_mode: random_shuffle`. `keyframe_chunk.input_width: 336` and `use_adapted_weights: true` apply to both keyframe and loop chunks. `install_pi3_lora` wraps `layer.attn.qkv`.
- [VGGT-Long++ repo](https://github.com/ruixu15/vggt-long-plus-plus) (`vggt_long_plus_plus/configs/base.yaml`, `reconstruction/lora.py`)
- Loss and schedule:
  - L_tune = L_cons + λ_e·L_epi.
  - L_cons combines the geodesic distance between relative rotations that two adjacent chunks predict for the same overlapping frames, 1 − cosine between their translation directions (weighted by a depth-normalised baseline), and a Huber loss on intrinsics.
  - L_epi is a Huber Sampson residual on SIFT matches verified by RANSAC, taken within a chunk among overlap frames and their ±5-frame neighbours.
  - Algorithm S1: for chunk pairs (0,1), (2,3), …, run both chunks with the current LoRA, evaluate the loss, take **one AdamW step**, and output those chunk predictions.
  - Small-baseline pairs are down-weighted with τ = 0.01.
  - [VGGT-Long++ §3.5, App. A.5](https://arxiv.org/html/2611.41137)
- Input widths: 504 px for KITTI and VBR, 518 px for Oxford Spires, 7-Scenes and NeuralRGBD. Keyframe chunks run at 336 px. — [VGGT-Long++ App. A.3, B.1](https://arxiv.org/html/2611.41137)
- KITTI, Table 1 (uncalibrated, ATE RMSE in m):

| Sequence | VGGT-Long++ | VGGT-Long (π3), reproduced | VGGT-Long (VGGT), as reported |
|---|---|---|---|
| 00 | 4.50 | 12.95 | 8.63 |
| 01 | 34.14 | 111.96 | 58.37 |
| 02 | 20.04 | 82.96 | 52.79 |
| 03 | 1.49 | 10.12 | 8.83 |
| 04 | 0.50 | 1.36 | 4.23 |
| 05 | 3.09 | 9.16 | 9.83 |
| 06 | 3.91 | 5.75 | 4.65 |
| 07 | 3.32 | 3.44 | 2.67 |
| 08 | 22.39 | 68.65 | 73.12 |
| 09 | 12.09 | 26.33 | 31.84 |
| 10 | 10.53 | 33.45 | 27.67 |
| Mean | **10.55** | 33.29 | 25.69 |

  [VGGT-Long++ Table 1](https://arxiv.org/html/2611.41137)
- Ablation that isolates adaptation (Table 4, mean ATE in m):

| SG | LC | L_cons | L_epi | KITTI | Oxford | VBR |
|---|---|---|---|---|---|---|
| ✓ | ✓ | ✗ | ✗ | 15.40 | 2.05 | 3.81 |
| ✓ | ✓ | ✓ | ✗ | 10.71 | 1.37 | 4.01 |
| ✓ | ✓ | ✓ | ✓ | 10.55 | 1.41 | 3.59 |
| ✗ | ✗ | ✓ | ✓ | 52.80 | 9.91 | 72.60 |
| ✓ | ✗ | ✓ | ✓ | 16.80 | 1.93 | 27.69 |
| ✗ | ✓ | ✓ | ✓ | 31.35 | 7.46 | 7.24 |

  The paper gives no per-sequence no-adaptation numbers. — [VGGT-Long++ Table 4](https://arxiv.org/html/2611.41137)
- Seeds 0-4 on KITTI: 10.81, 10.36, 10.53, 10.39, 10.67 (10.55 ± 0.19). Oxford Spires 1.42 ± 0.08; VBR 3.88 ± 0.15. — [VGGT-Long++ Table S3](https://arxiv.org/html/2611.41137)
- Adaptation lowers the mean depth-normalised 3D discrepancy between overlapping chunks on KITTI from 5.42 % to 3.76 %. Depth adjustment brings it to 2.67 % and the affine step to 1.82 %. — [VGGT-Long++ Table S5](https://arxiv.org/html/2611.41137)
- Runtime: 28.86 FPS on average across KITTI, peak 13.85 GiB allocated. Per frame, "Local + Adapt." costs 19.88 ms out of about 35.7 ms. — [VGGT-Long++ §4.5, Table 6](https://arxiv.org/html/2611.41137)
- The README lists "Ubuntu 26.04, Python 3.10, CUDA 11.8, and an NVIDIA RTX 4090 GPU (48 GB VRAM)", torch 2.5.1 and xformers 0.0.28.post3.
- Usage: `vggt-long-plus-plus --images /path/to/images --output outputs/x`, which writes `trajectory.txt` with one camera-to-world pose per frame. KITTI runs use `--benchmark kitti --sequence 04 --data-root …`, and `eval trajectory kitti` evaluates them with evo-based metrics.
- [VGGT-Long++ README](https://github.com/ruixu15/vggt-long-plus-plus)

**Online3R**
- Title "Online3R: Online Learning for Consistent Sequential Reconstruction Based on Geometry Foundation Model", arXiv 2604.09480v1, 10 Apr 2026.
- Learnable visual prompts are inserted into the frozen **MASt3R** encoder. A local loss uses fused past pointmaps as pseudo ground truth. A global loss enforces keyframe-geometry invariance to the reference view.
- An update fires whenever a new keyframe is created.
- [Online3R](https://arxiv.org/html/2604.09480)
- Implementation: "built upon the official public release of MASt3R-SLAM". N_p = 32 prompts of D = 1024. AdamW at LR 1e-4, λ = 0.5. Single A100, about 10 FPS (MASt3R-SLAM alone runs at 13.2 FPS). Evaluation covers TUM RGB-D, NRGBD and 7-Scenes. — [Online3R §3.3, §4](https://arxiv.org/html/2604.09480)
- A GitHub repo `ShunkaiZhou/online3r-1.0` exists, last pushed 2026-03-09 with 3 stars. I did not inspect its contents. — [GitHub](https://github.com/ShunkaiZhou/online3r-1.0)

### Inferences
- VGGT-Long++ comes closest to the user's design in where it adapts: LoRA in the transformer trunk rather than the heads. But its adaptation signal is cross-chunk consistency plus epipolar geometry, not depth.
- Its schedule is very light (one step per chunk pair), unlike AdaVGGT's 70 steps per window.
- Setting `online_adaptation.enabled: false` (or using its Table-4 configuration) should give the frozen-π3 baseline through the identical pipeline. I have not tried this.
- At 13.85 GiB it should fit a 24 GB 4090, though the README machine had a 48 GB 4090.
- It is not "no backend". Scale-graph, loop closure and depth/affine alignment are substantial, and without SG and LC KITTI is 52.80 m even with adaptation.
- Online3R is out of scope for a KITTI or long-outdoor feed-forward baseline.

### Gaps
- VGGT-Long++ has no per-sequence with/without-adaptation table on KITTI.
- There is no ablation of LoRA rank or blocks, and no number of steps beyond one per pair.
- I did not verify that `enabled: false` reproduces the 15.40 m row.
- Online3R has no outdoor or KITTI results at all.

## Q3. Other pipelines found: VGGT-Align, GPA-VGGT, Free Geometry, Self-Geometry, TTT3R/Info3R

### Takeaway
Only VGGT-Align is also an online TTA of VGGT weights on KITTI. It tunes LayerNorm parameters only, for 3 steps per chunk on 3 frames at 336 px. Its gain from TTA is tiny, and with calibrated K under AdaVGGT's protocol it is null (18.06 versus 18.09 m).

GPA-VGGT is offline self-supervised post-training on driving data, not test-time, and reports KITTI 07 and 09 only.

Free Geometry and Self-Geometry are per-scene TTA evaluated on short indoor or object sets. TTT3R and Info3R update a recurrent state, not weights.

### Cited Findings

**VGGT-Align**
- arXiv 2608.15260v1, 15 Aug 2026.
- "Fine-tunes only normalization-layer parameters (LayerNorm scale and bias)". The loss is L_photo (0.85 SSIM + 0.15 L1 on adjacent pairs) + 0.5·L_geo (centroid discrepancy) + 0.1·L_smooth (second derivative of translation).
- "T gradient steps (default T=3)… learning rate 10⁻⁴, Adam… gradient clipping… a subset of n frames (default n=3) at reduced resolution (336px vs. 518px)".
- Adapt-then-infer: the update affects only the next chunk, and parameters accumulate across chunks.
- [VGGT-Align §3.4](https://arxiv.org/html/2608.15260)
- SGIA scale anchoring: camera-to-ground height from the bottom ρ fraction of rows, with an optional road-width prior. With α = 1 "the 7-DoF Sim(3) alignment degenerates into 6-DoF SE(3)". — [VGGT-Align §3.3](https://arxiv.org/html/2608.15260)
- KITTI Table 1 (VGGT-Align): Avg 19.99; 00 7.74, 01 65.11, 02 47.04, 03 5.12, 04 2.55, 05 4.97, 06 4.21, 07 4.48, 08 43.98, 09 23.11, 10 11.66. In the same table VGGT-Long scores 29.41.
- The only TTA ablation is on Waymo: GP+RW+AB 1.856 → +TTA 1.849.
- TTA adds about 1.2 s per chunk, about 72 s in total on KITTI 00 (RTX 4090).
- [VGGT-Align Tables 1, 5, 6](https://arxiv.org/html/2608.15260)
- The repo `run_kitti.sh` uses `--ground_prior --camera_height 1.65 --tta --tta_steps 3`. `configs/kitti.yaml` sets chunk_size 75 and overlap 30. — [VGGT-Align repo](https://github.com/WZ-CS/VGGT-Align)

**GPA-VGGT**
- arXiv 2601.16885v3. It is self-supervised **post-training**: pretrained VGGT weights are loaded, the prediction heads are re-initialised, and the model is trained with sequence-wise photometric plus geometric losses.
- Inference chains overlapping windows of S = 10.
- KITTI ATE: Seq 07 30.507 → 11.931 m and Seq 09 98.568 → 19.694 m (VGGT → GPA-VGGT, same chaining protocol).
- "Our code will be released at github.com/X-yangfan/GPA-VGGT". That repo returned 404 on 2026-12-06.
- [GPA-VGGT Tables I, II](https://arxiv.org/html/2601.16885); [GitHub API check](https://github.com/X-yangfan/GPA-VGGT)

**Free Geometry**
- arXiv 2604.14048v2, 24 Nov 2026. The v2 title is "Refining 3D Reconstruction from Stronger Versions of Itself".
- Teacher: a consensus of the frozen model's predictions over longer inputs. Student: masked subsets. Per scene, 20 AdamW steps in fp16 at peak LR 3e-4 on the normalisation layers (v2 text), evaluated on short indoor and object benchmarks.
- AdaVGGT describes "Free Geometry's released aggregator LoRA weights", which suggests the parameterisation changed between versions.
- [Free Geometry](https://arxiv.org/html/2604.14048); [AdaVGGT §4.4](https://arxiv.org/html/2612.03732)

**Self-Geometry**
- arXiv 2608.10708. GT-free, plug-and-play TTA using 2D correspondences, evaluated on VGGT, π3 and DA3 over 7Scenes, ETH3D, ScanNet++ and HiRoom (no driving data).
- This comes from a search snippet only; the arXiv HTML was not available.
- [Self-Geometry PDF](https://arxiv.org/pdf/2608.10708)

**State-update methods**
- TTT3R (CUT3R state updates as test-time training) and Info3R (information-adaptive per-frame learning rates and state resets; "outperforms TTT3R and LongStream on long-sequence KITTI") do not adapt weights.
- Under AdaVGGT's protocol TTT3R scores 184.18 m mean on KITTI.
- [TTT3R](https://arxiv.org/html/2509.26645v4); [Info3R](https://arxiv.org/html/2609.21938); [AdaVGGT Table 1](https://arxiv.org/html/2612.03732)

### Inferences
- For a "LoRA-adapted VGGT without SLAM" baseline on long outdoor sequences, the only published, code-released, VGGT-1B LoRA pipeline with a per-sequence KITTI table is **AdaVGGT**.
- VGGT-Long++ is the π3 / trunk-LoRA alternative.
- VGGT-Align's LayerNorm TTA is a weak comparator, close to null on KITTI.

### Gaps
- I found no paper that LoRA-adapts VGGT's **aggregator** online with a **depth-supervision** target (as ada-slam does) and reports feed-forward trajectories.
- I found no published test-time adaptation results for VGGT-family models on RELLIS-3D, BotanicGarden or M2DGR. The closest off-road-like sets are VBR and Oxford Spires (VGGT-Long++).
- I did not check LoRA3D or Test3R for long outdoor results.

## Q4. What do the ablations say about adaptation versus pipeline, and scale consistency versus per-frame depth?

### Takeaway
Both main papers run the frozen model through the identical pipeline:
- AdaVGGT: 18.09 → 6.15 post-LC and 31.78 → 8.87 pre-LC.
- VGGT-Long++: 15.40 → 10.55 on KITTI.

The evidence points mostly to **cross-chunk consistency and scale** as the source of the gain, not per-frame depth accuracy:
- Depth AbsRel moves only 0.064 → 0.060 on KITTI Depth, while ATE drops by two-thirds.
- VKITTI2 global ATE barely moves (1.19 → 1.11) while local chunk ATE nearly halves (0.12 → 0.07).
- Carrying LoRA and optimiser state across chunks matters most.
- VGGT-Long++'s adaptation directly targets cross-chunk consistency.

### Cited Findings
- AdaVGGT: "Even before loop closure, adaptation lowers mean trajectory error from 31.78 m to 8.87 m, demonstrating that the primary gain stems from locally consistent geometry rather than subsequent pose-graph stitching." — [AdaVGGT §4.2](https://arxiv.org/html/2612.03732)
- KITTI Depth AbsRel moves 0.064 → 0.060. — [AdaVGGT Table 2](https://arxiv.org/html/2612.03732)
- VKITTI2 local chunk ATE goes 0.12 → 0.07 ("test-time adaptation directly resolves chunk-level metric drift"), global ATE 1.19 → 1.11, AbsRel 0.065 → 0.055. — [AdaVGGT §4.3](https://arxiv.org/html/2612.03732)
- Carrying state across chunks drives the gain:
  - Reset per chunk: 8.25 m. Carry Φ: 6.70 m. Carry Φ + Adam state: 6.15 m.
  - Direct geometry: 17.24 m, barely below raw (18.09 m).
  - [AdaVGGT Table 10](https://arxiv.org/html/2612.03732)
- With uncalibrated (predicted, frozen) K, adaptation makes the trajectory worse than raw (17.86 versus 15.69 m), and a lower self-supervised loss often coincides with higher ATE. — [AdaVGGT Table 9, App. B](https://arxiv.org/html/2612.03732)
- VGGT-Long++: adaptation lowers the cross-chunk 3D discrepancy from 5.42 % to 3.76 % and KITTI ATE from 15.40 to 10.55 m. Consistency loss alone gives 10.71 m, so the epipolar loss adds little on KITTI. — [VGGT-Long++ Tables 4, S5](https://arxiv.org/html/2611.41137)
- The AdaVGGT stitcher sets inter-chunk scale from ground-height ratios (`blend_alpha=1.0`), not from overlap IRLS. — [AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT) (`post/stitch.py`, `third_party/vggt_align/scale_prior.py`)

### Inferences
- The authors claim adaptation improves "locally consistent geometry". Combined with the ground-height scale prior, this is best read as making each chunk's ground plane and short-range geometry and motion consistent, which stabilises chunk scale. Per-frame depth accuracy changes only marginally.
- This matches the user's own finding that ATE tracks local Sim(3) scale wobble more than prior accuracy.
- For the user's comparison to be fair, the "LoRA-adapted VGGT without SLAM" baseline must also be reported with its own frozen arm, using the same stitcher, the same K and the same windows. AdaVGGT's repo provides this automatically.
- The ground-prior stitcher should be logged as a variable, since it may not hold off-road (non-planar terrain, vegetation in the bottom 30 % of rows).

### Gaps
- No paper disentangles "better chunk scale" from "better relative pose" directly, for example by holding the stitch scale fixed at frozen values while using adapted poses.
- No AdaVGGT run without the ground prior.

## Q5. Practical replication notes: running AdaVGGT and VGGT-Long++ on the user's data

### Takeaway
**AdaVGGT** has a generic entry point (`python -m AdaVGGT.cli.run_generic --manifest m.json`) that takes ordered images plus K in original pixels and runs adaptation. However, trajectory composition (stitching, loop closure, ATE) is only wired up for KITTI. For RELLIS-3D, BotanicGarden or M2DGR, you call `post/stitch.stitch()` yourself, give it a pose file of 12 or 16 values per line, decide whether to keep the ground-height scale prior, and supply SAM3 sky masks. Memory requires either about 40 GB of GPU memory or changes such as bf16 and smaller windows.

**VGGT-Long++** runs on any image folder (`--images`) without intrinsics, writes `trajectory.txt`, fits in about 14 GiB, and has an adaptation on/off switch in its config.

### Cited Findings

**AdaVGGT install and weights**
- Install: Python 3.10+, `pip install -e ".[dev]"`, plus `.[preprocess]` for sky and loop caches. Dependencies: torch≥2.4, torchvision≥0.19, numpy<2, einops, scipy, numba, pypose, omegaconf, trimesh. Preprocess extras: timm, faiss-cpu, opencv<4.12, pytorch-lightning, pytorch-metric-learning. — [AdaVGGT pyproject.toml / README](https://github.com/shaoyaoqw/AdaVGGT)
- Checkpoints go in `ckpt/`: `model.pt` (VGGT-1B), `sam3.pt`, `dino_salad.ckpt`, `dinov2_vitb14_pretrain.pth`. Use only the bundled `vggt/` with its modified camera head. — [AdaVGGT README, third_party/README.md](https://github.com/shaoyaoqw/AdaVGGT)

**AdaVGGT KITTI workflow**
1. `pre.kitti_windows` writes w60/o30 manifests.
2. `pre.sam3_cache --sam3-checkpoint ckpt/sam3.pt` (prompt "sky", `--original-size-order wh`) writes sky masks.
3. `pre.loop_cache --mode detect`, then `--mode predict --window 60 --overlap 30 --half-window 10`, for sequences 00, 02, 05, 06, 07 and 09.
4. `python -m AdaVGGT.cli.run_kitti --sequence 00 …` runs a sequence; `--preflight-only` validates the caches first.
5. Results land in `outputs/kitti/seqXX/summary.json`, with raw and adapted ATE both pre- and post-LC.

Completed windows resume automatically. — [docs/kitti.md, README](https://github.com/shaoyaoqw/AdaVGGT)
- `post/stitch.py` writes `poses_pre_loop.txt` and `poses_pre_loop_aligned.txt` as flattened 4×4 camera-to-world matrices, 16 values per line. `post/evaluate.py` loads ground truth with 12 values (KITTI) or 16 values per line. It computes Umeyama Sim(3) on positions and reports ATE RMSE plus mean, median and max translation error. It is self-written, not evo. — [AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT)

**AdaVGGT on custom data**
- Manifest: `{"scene":…, "images":[…], "K":[[fx,0,cx],[0,fy,cy],[0,0,1]]}`, with K in original-image pixels.
- Flags: `--window 60 --overlap 30` (default overlap 0), `--mode crop|pad`, `--steps 70 --rank 8 --depth-lr 3e-4 --pose-lr 3e-4`.
- The generic loader also accepts `sky_masks` and `K.npy`/`K.txt`/`camera.json`.
- The README: it "saves raw/adapted window predictions and adapter states. Optional sky masks can be added with `AdaVGGT.pre.sam3_cache`; trajectory composition is dataset-specific."
- [AdaVGGT README, cli/run_generic.py, inputs/generic.py](https://github.com/shaoyaoqw/AdaVGGT)
- Hardware: peak 26.42 GiB allocated, 39.64 GiB reserved, 40.35 GiB device on KITTI w60/o30, all in fp32. The published runs used 8 GPUs, one sequence or group of sequences per GPU, since state cannot be split. — [AdaVGGT Table 4; launch_kitti_8gpu.sh](https://github.com/shaoyaoqw/AdaVGGT)

**VGGT-Long++**
- Install: `pip install torch==2.5.1 torchvision==0.20.1 xformers==0.0.28.post3` (cu118) plus `requirements.txt`; `bash scripts/download_weights.sh` fetches π3 and SALAD.
- Run: `vggt-long-plus-plus --images DIR --output OUT [--config cfg.yaml]`.
- Outputs: `trajectory.txt` (one camera-to-world pose per frame), `final_map.ply`, and a per-chunk `local/` folder with depth, confidence and camera data.
- Built-in loaders and evaluators cover KITTI, Oxford Spires, VBR, 7-Scenes and NRGBD; trajectory metrics are evo-based.
- [VGGT-Long++ README](https://github.com/ruixu15/vggt-long-plus-plus)
- Peak memory 13.85 GiB at 28.86 FPS on KITTI (RTX 4090). — [VGGT-Long++ §4.5](https://arxiv.org/html/2611.41137)

**VGGT-Align**
- Runs from an image folder: `python vggt_align.py --image_dir … --ground_prior --camera_height 1.65 --tta --tta_steps 3`. Its optional C++ Sim(3) solver and DBoW2 need `apt` packages (`libopencv-dev`), but a pure-Python path exists. — [VGGT-Align README / run_kitti.sh](https://github.com/WZ-CS/VGGT-Align)

### Inferences
- **Environment.** The user's env is CUDA 13 / PyTorch 2.9 with no root. AdaVGGT has no custom CUDA extensions (numba only), so it should install into a separate uv venv with cu130 wheels; this is untested. VGGT-Long++ pins torch 2.5.1 + xformers 0.0.28 (cu118), so on this machine a separate env with cu118 wheels is needed, or unpin torch and drop or upgrade xformers (untested).
- **Fitting AdaVGGT on 24 GB.**
  - Wrap `_forward_frozen` and the head calls in `torch.autocast("cuda", dtype=torch.bfloat16)`, keeping LoRA parameters and Adam in fp32.
  - And/or reduce the window to 40/20 and pass a `frames_chunk_size` to the depth head.
  - Report any such change as a deviation. The published recipe is enforced at 60/30, 70 steps, rank 8.
  - Alternatively, run on the SLURM cluster's ≥40 GB GPUs if available.
- **Custom datasets (RELLIS-3D, BotanicGarden, M2DGR).**
  - Build one manifest per sequence with the colour camera's undistorted images and K. AdaVGGT assumes pinhole K and does no undistortion, which matters for the AMtown and fisheye cases.
  - Generate SAM3 sky masks. Under forest canopy (BotanicGarden) the "sky" prompt may be noisy.
  - Write a small driver that stitches `postloop_raw.npy` and `postloop_ttt.npy` with `post.stitch.stitch(cache_dir, output, seq, gt_path, overlap=30)` (no loop args, i.e. no LC). Convert ground truth to 12 or 16 values per line, one per image, in frame order.
  - The `camera_height` value (1.65) only sets absolute scale; the inter-chunk ratio is height-invariant. But the bottom-30 %-rows ground-plane RANSAC assumes visible, roughly planar ground. That holds for ground robots (Warthog, BotanicGarden platform, M2DGR) and is questionable in tall grass or vegetation. Consider also running with `ground_prior=False` (pure IRLS) as a sensitivity arm.
  - To compare with ada-slam's numbers, export both trajectories to TUM format and evaluate with the user's existing evo Sim(3) pipeline, not AdaVGGT's own `evaluate()` (same Umeyama maths, but timestamps and association must match).
- **Frame rate and stride.** AdaVGGT uses stride 1 on 10 Hz KITTI with Δ ∈ {1,3,5}. Higher-rate datasets probably need subsampling so that Δ = 5 still gives parallax. The paper says stride "is tuned to native camera motion".
- **Runtime.** About 29 s per 30 new frames on the authors' GPU (about 1 fps). A 4,000-frame sequence would take about 65-70 min per run, and runs are deterministic (`torch.manual_seed(0)`, stitching seed 0).

### Gaps
- No public report of AdaVGGT on a 24 GB card, under bf16, or on non-KITTI outdoor sequences.
- The `run_generic` path has not been demonstrated end-to-end with stitching on any dataset.
- I did not test whether VGGT-Long++'s `online_adaptation.enabled: false` exactly matches its Table-4 "no adaptation" row.
- I did not check GitHub issues for any of the repos.
