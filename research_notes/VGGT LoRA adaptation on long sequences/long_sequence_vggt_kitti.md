# Frozen VGGT-family pipelines on long sequences (KITTI odometry and other long outdoor runs)

Scope: frozen (non-adapted) VGGT / VGGT-family feed-forward models run on thousands of frames. Adaptation methods (AdaVGGT, VGGT-Align's TTA) are mentioned only where they report a frozen baseline. Numbers were read from the papers' own HTML tables (arXiv HTML, downloaded and parsed locally) or from repo READMEs and figures, unless marked "unverified". All ATE values are ATE RMSE in metres. "Avg" means the mean over KITTI 00-10 (11 sequences). "Avg*" means the mean without 01.

## Q1. Which pipelines run VGGT-family models on long sequences, and how (chunking, alignment, loop closure, resolution, intrinsics, memory, speed)?

### Takeaway
Nearly every "VGGT on KITTI" number comes from the VGGT-Long chunk-and-align recipe or a variant of it:
- overlapping chunks of 60-120 frames at about 518 px width;
- a Sim(3) fit on the overlap pointmaps, weighted by VGGT confidence;
- optional VPR loop closure and a global Sim(3) optimisation.

Follow-ups change only the alignment (single-step Umeyama, skip edges, scale anchors, pose graphs) or the backbone (pi3, DA3, MapAnything, VGGT-Omega). The streaming models (StreamVGGT, InfiniteVGGT, TTT3R, CUT3R, LongStream, LoGeR, LingBot-Map) are a different family. Most of them are retrained networks rather than frozen VGGT.

### Cited Findings

**Why chunking is needed (VGGT memory)**
- VGGT "can just process 60 to 80 images on a 24 GiB RTX 4090". KITTI 00 (about 4,600 frames) "would require unreachable GPU memory" — [VGGT-Long v2](https://arxiv.org/html/2507.16443v2). VGGT-SLAM 2.0 says the same thing: "VGGT is limited to about 60 frames on an RTX 4090 with 24 GB" — [VGGT-SLAM 2.0](https://arxiv.org/html/2601.19887).
- Plain VGGT, Fast3R and CUT3R run on full KITTI sequences give "OOM" on all 11 sequences on a single RTX 4090. CUT3R is the exception: 148.07 on 03 and 22.31 on 04 — [VGGT-Long v2 Table 1](https://arxiv.org/html/2507.16443v2). The same OOM rows are copied in [VGGT-Motion](https://arxiv.org/html/2602.05508), [VGGT-Align](https://arxiv.org/html/2608.15260) and [AdaVGGT](https://arxiv.org/html/2612.03732).

**VGGT-Long (Deng et al.; arXiv 2507.16443; code DengKaiCQ/VGGT-Long)**
- Chunking: K overlapping chunks of size L with overlap O. Each chunk goes through VGGT independently and outputs poses, pointmaps and confidence — [VGGT-Long v2](https://arxiv.org/html/2507.16443v2).
- Chunk alignment: a Sim(3) fit between adjacent chunks from 3D point correspondences in the overlap. It uses IRLS with a Huber loss. The weights are VGGT confidence × the Huber robustness term. Each step is solved in closed form with weighted Umeyama, so low-confidence sky and dynamic objects drop out — [VGGT-Long v2](https://arxiv.org/html/2507.16443v2).
- Loop closure:
  - Global image descriptors (VPR) and a cosine-similarity threshold, with |i-j| > Δt_min and NMS.
  - For each loop, a "loop-centric" chunk is built from frames around i and j and run through VGGT. It is Sim(3)-aligned to both original chunks.
  - A global Sim(3) Levenberg-Marquardt optimisation over all chunk transforms (sequential plus loop edges) converges in about 3 iterations.
  - Source: [VGGT-Long v2](https://arxiv.org/html/2507.16443v2).
- Resolution and intrinsics: images are downsampled to 518-px width, keeping the aspect ratio. No calibration is used; intrinsics are not given — [VGGT-Long v2](https://arxiv.org/html/2507.16443v2). On KITTI this is 518×154 — [Pi-Long README memory figure](https://github.com/DengKaiCQ/Pi-Long).
- Chunk size and GPUs:
  - v1 used chunk size 75 on KITTI and vKITTI and 60 on Waymo, "nearly saturating the whole capacity of RTX 4090 24GiB VRAM" — [VGGT-Long v1](https://arxiv.org/html/2507.16443v1).
  - v2 sweeps chunk sizes 30/60/90/120 with overlap = half the chunk. Runs with chunk ≥ 90 used an NVIDIA L20 48 GiB GPU — [VGGT-Long v2](https://arxiv.org/html/2507.16443v2).
- Repo default config ([base_config.yaml](https://github.com/DengKaiCQ/VGGT-Long/blob/main/configs/base_config.yaml)):
  - `chunk_size: 60`, `overlap: 30`, `loop_chunk_size: 20` (loop chunk = 40 images), `loop_enable: True`;
  - SALAD VPR at 336×336 with `similarity_threshold: 0.85` (raised from 0.7), `top_k: 5`, NMS 25; DBoW optional;
  - IRLS `delta 0.1`, `max_iters 5`;
  - `using_sim3: True` (SE(3) option for metric models); `model:` VGGT / Pi3 / Mapanything.
- Runtime (chunk 75, RTX 4090, from [VGGT-Long v2 Table 5](https://arxiv.org/html/2507.16443v2)):
  - VPR 17-21 ms/frame; chunk processing about 2.6-2.8 s/chunk; chunk alignment about 0.27-0.28 s/chunk;
  - LM 0.4-1.3 ms/iter in C++ or 3.5-13 ms/iter in Python.
  - Results are written to disk after each chunk to save CPU RAM.
  - The README warns that about 50 GiB of free disk is needed for the 4,500-frame KITTI 00 — [VGGT-Long README](https://github.com/DengKaiCQ/VGGT-Long).
- Measured GPU memory for VGGT-Long at 518×154 (peak allocated / peak reserved, GB) — [Pi-Long README memory figure](https://github.com/DengKaiCQ/Pi-Long):

  | Chunk | Peak allocated | Peak reserved |
  |---|---|---|
  | 30 | 9.40 | 10.82 |
  | 60 | 11.77 | 14.37 |
  | 90 | 14.40 | 15.78 |
  | 120 | 17.07 | 18.39 |

- Throughput by third parties:
  - KITTI 00 + 05 + 08 (11,373 frames) on an A100: VGGT-Long 65 min 08 s (2.91 FPS), Pi-Long 3.15 FPS, DA3-Streaming 8.51 FPS — [DA3-Streaming README](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/da3_streaming/README.md).
  - VGGT-Long total 7,611 s over KITTI 00-10 at 3.0 FPS on a 4090 — [VGGT-Bridge Table 6](https://arxiv.org/html/2610.06594).
  - 6.91 FPS — [SwiftVGGT Table 2](https://arxiv.org/html/2511.18290).
  - On KITTI 00 the released VGGT-Long spends 794.6 s on chunk inference and 2,228.8 s on Sim(3) IRLS alignment — [HiP3R Table 12](https://arxiv.org/html/2610.31635).
- Backbones: in a 12 Dec 2025 refactor the repo added Pi3 and MapAnything backends ("Map-Long" uses SE(3) at metric scale). DA3-Streaming was released by the same authors on 11 Dec 2025 — [VGGT-Long README](https://github.com/DengKaiCQ/VGGT-Long).

**Pi-Long / Pi3X-Long / DA3-Streaming (VGGT-Long framework with other backbones)**
- Pi-Long = VGGT-Long + pi3. It has no dedicated paper. Overlap is chunk/2; Pi3 is Sim(3) and Pi3X is SE(3); resolution 504×154 — [Pi-Long README](https://github.com/DengKaiCQ/Pi-Long).
- Peak memory at 504×154: Pi-Long 5.8-7.2 GB allocated (6.1-7.8 GB reserved) for chunks 30-120. Pi3X-Long 9.3-12.5 GB allocated (12.8-18.4 GB reserved) — [Pi-Long README](https://github.com/DengKaiCQ/Pi-Long). Since 16 Apr 2026, Pi-Long runs at about 8 FPS on KITTI using the GPU code from DA3-Streaming — [Pi-Long README](https://github.com/DengKaiCQ/Pi-Long).
- DA3-Streaming (Depth Anything 3 backbone) at 504×154 on KITTI without 01 — [DA3-Streaming README](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/da3_streaming/README.md):

  | Chunk | Peak VRAM (GB) | ATE |
  |---|---|---|
  | 120 | 15.9 | 10.42 |
  | 90 | 14.3 | 9.38 |
  | 60 | 12.7 | 10.64 |
  | 30 | 11.5 | 19.39 |

**SwiftVGGT (arXiv 2511.18290)**
- Built on VGGT-Long. All depth maps are first normalised to the first frame's intrinsics. The single Umeyama SVD step then uses only "reliable" overlap points, with depth-difference threshold 0.2 and confidence threshold 0.5 (this replaces IRLS).
- Loop detection uses VGGT's own DINO tokens with PCA whitening (top r = 1 component removed) instead of an external VPR model.
- Only the depth head is used (no point head). Chunk B = 75 on KITTI and 60 on Waymo, overlap O = 30. Single RTX 4090 with 128 GB RAM.
- Source: [SwiftVGGT](https://arxiv.org/html/2511.18290).
- On KITTI 00, chunk alignment takes 293.14 s for VGGT-Long vs 23.18 s for SwiftVGGT; loop detection 52.68 s vs 1.19 s. Speed is 20.73 FPS vs 6.91 FPS for VGGT-Long — [SwiftVGGT Tables 1-2](https://arxiv.org/html/2511.18290).
- VGGT-Bridge says SwiftVGGT's own paper reports a "full-transformation metric", while VGGT-Bridge reports translation ATE — [VGGT-Bridge](https://arxiv.org/html/2610.06594).

**VGGT-Bridge (arXiv 2610.06594)**
- Adds coarse-stride "skip edges" to the chunk pose graph: VGGT is run on frames subsampled at stride 3 (chunks 35/14) and stride 5 (25/10).
- Fine chunks are B = 75 / O = 30 on KITTI and vKITTI, 60/24 on Waymo. Coarse chunks are fed in reverse order in loop-free regions to counter a "first-frame anchor bias".
- Uses the official VGGT checkpoint and PCA-whitened DINO loop detection, on a single RTX 4090.
- Metric: Sim(3) Umeyama translation ATE RMSE "following VGGT-Long".
- Speed: 6.0 FPS (3,883 s over KITTI 00-10).
- Source: [VGGT-Bridge](https://arxiv.org/html/2610.06594).

**VGGT-Motion (arXiv 2602.05508; ICML 2026)**
- Three stages: motion-aware submap construction (avoids cuts during stop-and-go and turns), anchor-driven direct Sim(3) registration, and lightweight pose-graph optimisation — [VGGT-Motion](https://arxiv.org/html/2602.05508).

**VGGT-SLAM (MIT-SPARK; arXiv 2505.12549)**
- Keyframes are selected by Lucas-Kanade disparity (τ_disparity = 25 px). Submaps are aligned on the SL(4) manifold (15-DoF projective) or with Sim(3).
- SALAD descriptors for loop closure; 300 RANSAC iterations; RTX 4090.
- The paper evaluates only 7-Scenes and TUM, using evo.
- Source: [VGGT-SLAM](https://arxiv.org/html/2505.12549).
- A follow-up describes VGGT-SLAM submaps as finalised at w = 32 keyframes — [VGGT-SLAM++](https://arxiv.org/html/2604.06830).

**VGGT-SLAM 2.0 (arXiv 2601.19887; RSS 2026)**
- A new factor graph removes the 15-DoF drift and the planar degeneracy. Submaps are 32 frames.
- Designed "primarily for indoor datasets or small scale outdoor scenes". The only KITTI result is a qualitative figure of sequence 05 (42 submaps of 32 frames, more than 2.2 km). It states that the original VGGT-SLAM "diverges on the Kitti dataset".
- Source: [VGGT-SLAM 2.0](https://arxiv.org/html/2601.19887).

**VGGT-SLAM++ (arXiv 2604.06830)**
- VGGT submaps plus a Sim(3) front-end.
- DEM (digital elevation map) tiles with DINOv2 embeddings and FAISS-HNSW build a covisibility graph; AnyLoc VPR; high-cadence local Sim(3) optimisation.
- Source: [VGGT-SLAM++](https://arxiv.org/html/2604.06830).

**HiP3R (arXiv 2610.31635)**
- Two stages on frozen predictions: a chunk-level Sim(3) pose graph (overlap edges plus loop edges introduced progressively), then a frame-level shared-camera SE(3) refinement.
- Defaults: VGGT-Omega 1B with chunk 60 / overlap 30; LingBot-MAP with 120/32.
- Metric: ATE after a per-sequence Sim(3) alignment.
- Its "Native" baseline "sequentially stitches chunks through their overlaps without coarse or fine graph optimization".
- Source: [HiP3R](https://arxiv.org/html/2610.31635).

**Other chunk-based variants**
- VGGT-Align:
  - Chunked VGGT with IRLS Sim(3), plus "Scene Geometric Invariant Anchoring" (ground plane and road-width scale anchors). With full anchoring the scale is fixed, so the alignment reduces to SE(3).
  - Optionally adds test-time adaptation of normalisation layers: 3 steps per chunk, lr 1e-4, on 3 frames at 336 px instead of 518 px.
  - KITTI 00 = 60 chunks on a 4090.
  - Source: [VGGT-Align](https://arxiv.org/html/2608.15260).
- Embodied-VGGT:
  - Builds on Scal3R's global-context memory ("Memory-Augmented Grounded Chunks") plus ground conditioning.
  - All chunk methods in its benchmark are run at chunk 60 / overlap 30, on all frames.
  - Source: [Embodied-VGGT](https://arxiv.org/html/2611.33964).
- Keyframe-Based Feed-Forward VO:
  - VGGT with an RL keyframe policy and window size 8 on an RTX 4090.
  - VGGT-Long and VGGT-SLAM are re-run "with the same window size … and disabling their loop closure modules".
  - InfiniteVGGT is run with an 8 GB memory cap. StreamVGGT and FastVGGT are run through VGGT-Long's chunk-and-align because they OOM otherwise.
  - Source: [Keyframe-VO](https://arxiv.org/html/2601.16020).

**AMB3R and AMB3R-SLAM**
- AMB3R uses frozen VGGT weights as its front-end, plus a trained metric-scale head and a sparse-voxel backend — [AMB3R](https://arxiv.org/html/2511.20343).
- AMB3R-SLAM switches to a DA3-Small front-end and a DA3-giant backend (or VGGT-Omega as an alternative backend). Submaps every Δ = n/3 frames, sparse long-context mapping, DBoW2 loops, and a Sim(3) pose graph.
- It runs at 10.2-17.6 FPS with about 10-14 GB peak on one RTX 4090, and memory does not grow with sequence length.
- Source: [AMB3R-SLAM](https://arxiv.org/html/2609.19518).

**Streaming family**

| Model | What it is | Memory / speed | Source |
|---|---|---|---|
| StreamVGGT | Causal VGGT with a KV cache; memory grows, OOMs on long runs | — | [TTT3R](https://arxiv.org/html/2509.26645), [Keyframe-VO](https://arxiv.org/html/2601.16020) |
| InfiniteVGGT (2601.02281) | Training-free StreamVGGT variant with a bounded "rolling" KV cache | 7.30 FPS, 15.95 GB on an H100 on KITTI-02 | [InfiniteVGGT](https://arxiv.org/abs/2601.02281), [AMAP Table 6](https://arxiv.org/html/2608.27529) |
| TTT3R | CUT3R state update reframed as test-time training; constant memory | 25.53 FPS, 4.65 GB | [TTT3R](https://arxiv.org/html/2509.26645), [AMAP](https://arxiv.org/html/2608.27529) |
| FastVGGT | Training-free acceleration of VGGT; still OOMs on KITTI 00/02/05/08 | — | [LoGeR Table 2](https://arxiv.org/html/2603.03269), [Embodied-VGGT](https://arxiv.org/html/2611.33964) |
| LongStream (MIT licence) | Retrained, gauge-decoupled streaming model | Claims 18 FPS; 10.36 FPS on an H100 per AMAP | [LongStream](https://arxiv.org/html/2602.13172), [AMAP](https://arxiv.org/html/2608.27529) |
| LoGeR | Retrained pi3-based model with SWA + TTT memory; chunks overlap by one frame; periodic reset | — | [LoGeR](https://arxiv.org/html/2603.03269) |
| CLoSeR | LoGeR + SALAD loop closure + SE(3) pose graph | — | [CLoSeR](https://arxiv.org/html/2610.01927) |

**Models with no KITTI odometry number in their own papers**
- The parsed HTML of VGGT-X (2509.25191) and SLAM-Former (2509.16909) contains no "KITTI" string. pi3, MapAnything and DA3 mention KITTI only for depth benchmarks — [VGGT-X](https://arxiv.org/html/2509.25191), [SLAM-Former](https://arxiv.org/html/2509.16909), [pi3](https://arxiv.org/html/2507.13347), [MapAnything](https://arxiv.org/html/2509.13414), [DA3](https://arxiv.org/html/2511.10647).

**ATE protocols**
- Sim(3) Umeyama on the full trajectory, translation ATE RMSE, all frames (stride 1): [VGGT-Bridge](https://arxiv.org/html/2610.06594), [HiP3R](https://arxiv.org/html/2610.31635), [AMAP](https://arxiv.org/html/2608.27529), [MetricTrail](https://arxiv.org/html/2611.07555), [Embodied-VGGT](https://arxiv.org/html/2611.33964), [HorizonStream](https://arxiv.org/html/2605.23889) ("evaluated at full length without subsampling").
- VGGT-Long says only "ATE metric [29]" (the TUM metric) and does not spell out the alignment — [VGGT-Long v2](https://arxiv.org/html/2507.16443v2).
- AFG also reports TTT3R at input stride 3 in an appendix — [AFG](https://arxiv.org/html/2605.16981).

### Inferences
- The "pure VGGT" baseline the user wants is VGGT-Long with `loop_enable: False`. A cheaper variant is SwiftVGGT-style single-step Umeyama.
- At the repo default of 60/30 and 518 px, VGGT-Long needs about 12-14 GB, so it fits on the shared 4090 with headroom. Chunk 120 needs about 18 GB reserved and may collide with other users' jobs.
- Alignment strategy matters as much as the backbone. On identical VGGT-Omega predictions for KITTI 00, HiP3R reports 77.42 for native stitching, 110.3 for VGGT-Long without loops, 10.19 for VGGT-Long with loops and 9.73 for HiP3R. Pure-VGGT numbers are therefore only meaningful together with a stated stitching rule.

### Gaps
- The exact chunk size behind VGGT-Long's 4-row ablation (00: 58.69 m without LC; full 8.67 m) is not stated. Its full-system numbers equal v1's chunk-75 row, which suggests chunk 75.
- VGGT-SLAM's own KITTI configuration is not published; every KITTI number for it is a third-party run.
- Licences of facebookresearch/vggt, StreamVGGT, TTT3R, FastVGGT and MASt3R-SLAM show as "NOASSERTION" (custom licence file) in the GitHub API, so I could not confirm their terms.

## Q2. Per-sequence KITTI odometry ATE (00-10) for frozen VGGT-based pipelines; protocols and disagreements

### Takeaway
VGGT-Long's KITTI mean ranges from 22.72 to 27.64 in its own versions and from 24.85 to 29.41 in faithful third-party re-runs with loop closure. Outlier protocols give 31.89 (LingBot-Map), 48.84 on 00 alone (HiP3R) and 135.2 with an 8-frame window and no loop closure (Keyframe-VO). Sequence 01 (fast highway, 2.23 m/frame) swings from 40.5 to 121 m and dominates the mean, so always quote Avg* and per-sequence values too.

### Cited Findings

**KITTI frame counts.** 00 = 4541/4542, 01 = 1101, 02 = 4661, 03 = 801, 04 = 271, 05 = 2761, 06 = 1101, 07 = 1101, 08 = 4071, 09 = 1591, 10 = 1201 — [VGGT-Long v2](https://arxiv.org/html/2507.16443v2). Loops: 00, 02, 05, 06, 07, 09.

**Table A — VGGT-Long, as reported by its authors and by others.** All rows are frozen VGGT-1B at about 518 px with no intrinsics given.

| Source / setting | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | Avg | Avg* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| [VGGT-Long v1](https://arxiv.org/html/2507.16443v1), chunk 75, LC | 8.67 | 121.17 | 32.08 | 6.12 | 4.23 | 8.31 | 5.34 | 4.63 | 53.10 | 41.99 | 18.37 | 27.64 | 18.28 |
| [VGGT-Long v2](https://arxiv.org/html/2507.16443v2), chunk 30, ov 15, LC | 9.06 | 96.20 | 99.95 | 19.76 | 11.36 | 10.20 | 10.04 | 4.00 | 139.79 | 50.53 | 40.94 | 44.71 | 39.56 |
| v2, chunk 60, ov 30, LC | 8.06 | 96.96 | 34.16 | 6.83 | 4.16 | 9.15 | 4.68 | 2.68 | 63.15 | 32.24 | 27.87 | 26.36 | 19.30 |
| v2, chunk 90, ov 45, LC (48 GB GPU) | 11.97 | 40.51 | 49.85 | 5.41 | 2.86 | 9.88 | 6.07 | 3.47 | 66.27 | 32.27 | 21.33 | 22.72 | 20.94 |
| v2, chunk 120, ov 60, LC (48 GB GPU) | 16.13 | 53.43 | 51.98 | 4.37 | 2.15 | 12.69 | 11.33 | 3.60 | 70.29 | 34.55 | 21.05 | 25.60 | 22.81 |
| [SwiftVGGT](https://arxiv.org/html/2511.18290) re-run, 75/30 (same row reused in [VGGT-Align](https://arxiv.org/html/2608.15260)) | 9.87 | 111.06 | 37.56 | 4.89 | 3.75 | 9.09 | 7.47 | 4.02 | 62.86 | 47.48 | 25.49 | 29.41 | – |
| [VGGT-Motion](https://arxiv.org/html/2602.05508) "VGGT-Long*" local re-run, paper settings | 9.37 | 93.30 | 60.14 | 5.87 | 4.05 | 13.61 | 6.01 | 4.04 | 60.64 | 31.72 | 23.44 | 28.38 | 21.89 |
| [VGGT-Bridge](https://arxiv.org/html/2610.06594) re-run, 75/30, Sim(3) translation ATE | 10.81 | 66.46 | 56.00 | 5.56 | 3.93 | 10.11 | 6.90 | 2.83 | 57.45 | 31.17 | 22.11 | 24.85 | – |
| [AMAP](https://arxiv.org/html/2608.27529) re-run, stride 1, Umeyama Sim(3) | 8.63 | 58.37 | 52.79 | 8.83 | 4.23 | 9.83 | 4.65 | 2.67 | 73.12 | 31.84 | 27.67 | 25.69 | – |
| [Embodied-VGGT](https://arxiv.org/html/2611.33964) re-run, 60/30, all frames | 8.64 | 58.37 | 52.80 | 8.82 | 4.23 | 9.85 | 4.67 | 2.66 | 73.12 | 31.85 | 27.71 | 25.70 | – |
| [HorizonStream](https://arxiv.org/html/2605.23889) = [AMB3R-SLAM](https://arxiv.org/html/2609.19518) = [MetricTrail](https://arxiv.org/html/2611.07555) (identical row; origin not stated) | 8.64 | 61.21 | 52.72 | 8.78 | 4.20 | 9.88 | 4.67 | 2.66 | 72.98 | 31.84 | 27.71 | 25.94 | – |
| [LoGeR](https://arxiv.org/html/2603.03269), [CLoSeR](https://arxiv.org/html/2610.01927) (quote v1) | 8.67 | 121.17 | 32.08 | 6.12 | 4.23 | 8.31 | 5.34 | 4.63 | 53.10 | 41.99 | 18.37 | 27.64 | – |
| [LingBot-Map Table 5](https://arxiv.org/html/2604.14141) (mean only) | – | – | – | – | – | – | – | – | – | – | – | 31.89 | – |
| [HiP3R](https://arxiv.org/html/2610.31635) "VGGT-Long (released)", seq 00 only | 48.84 | – | – | – | – | – | – | – | – | – | – | – | – |
| [Keyframe-VO](https://arxiv.org/html/2601.16020): window 8, LC disabled | 181.9 | 232.2 | 262.8 | 30.5 | 23.8 | 147.2 | 71.8 | 58.6 | 247.7 | 159.5 | 71.2 | 135.2 | – |

- VGGT-Long's own ablation on KITTI 00 / 05 — [VGGT-Long v2 Table 6](https://arxiv.org/html/2507.16443v2):
  - without loop closure: 58.69 / 36.01;
  - without IRLS: 12.29 / 10.98;
  - without confidence weighting: 11.28 / 10.13;
  - full system: 8.67 / 8.31.

**Table B — other frozen-VGGT chunk and SLAM pipelines on KITTI.** Rows are taken from the cited paper's own table.

| Method (source) | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SwiftVGGT, own ([SwiftVGGT](https://arxiv.org/html/2511.18290)) | 8.17 | 102.53 | 36.49 | 8.12 | 4.88 | 11.94 | 8.88 | 5.01 | 64.68 | 44.13 | 26.18 | 29.18 |
| SwiftVGGT, re-run ([VGGT-Bridge](https://arxiv.org/html/2610.06594)) | 9.92 | 114.96 | 55.45 | 10.38 | 5.48 | 12.50 | 8.38 | 3.50 | 69.74 | 30.92 | 25.55 | 31.53 |
| SwiftVGGT, re-run 60/30 ([Embodied-VGGT](https://arxiv.org/html/2611.33964)) | 7.79 | 146.38 | 50.32 | 13.44 | 5.79 | 11.04 | 8.40 | 2.80 | 79.28 | 28.85 | 30.87 | 35.00 |
| VGGT-Bridge ([VGGT-Bridge](https://arxiv.org/html/2610.06594)) | 13.74 | 56.34 | 48.70 | 9.33 | 4.00 | 11.02 | 6.93 | 3.15 | 47.15 | 26.24 | 22.05 | 22.61 |
| VGGT-Motion ([VGGT-Motion](https://arxiv.org/html/2602.05508)), Avg* 18.26 | 6.79 | 83.29 | 66.48 | 7.08 | 2.78 | 7.63 | 4.06 | 3.72 | 39.93 | 28.77 | 15.35 | 24.17 |
| VGGT-Align (includes norm-layer TTA) ([VGGT-Align](https://arxiv.org/html/2608.15260)) | 7.74 | 65.11 | 47.04 | 5.12 | 2.55 | 4.97 | 4.21 | 4.48 | 43.98 | 23.11 | 11.66 | 19.99 |
| VGGT-Align, re-run ([Embodied-VGGT](https://arxiv.org/html/2611.33964)) | 7.68 | 65.26 | 46.99 | 5.04 | 1.73 | 4.92 | 4.23 | 4.47 | 44.10 | 23.24 | 11.77 | 19.95 |
| Embodied-VGGT ([Embodied-VGGT](https://arxiv.org/html/2611.33964)) | 3.80 | 19.19 | 14.02 | 1.79 | 1.02 | 2.49 | 1.29 | 1.20 | 17.66 | 12.57 | 5.25 | 7.30 |
| VGGT-SLAM, Sim(3) ([VGGT-SLAM++](https://arxiv.org/html/2604.06830)) | 125.11 | 120.96 | 288.82 | 5.16 | 0.96 | 29.92 | 15.03 | 14.58 | 235.80 | 38.44 | 18.60 | 81.22 |
| VGGT-SLAM, SL(4) ([VGGT-SLAM++](https://arxiv.org/html/2604.06830)) | – | 157.01 | – | 28.82 | 0.98 | – | – | – | 250.72 | – | 122.32 | n/a (does not converge) |
| VGGT-SLAM ([VGGT-Motion](https://arxiv.org/html/2602.05508), [VGGT-Bridge](https://arxiv.org/html/2610.06594)) | 82.73 | 96.73 | 211.26 | 13.59 | 3.84 | 56.01 | 9.47 | 23.83 | 176.41 | 93.54 | 49.10 | 74.23 |
| VGGT-SLAM ([AMAP](https://arxiv.org/html/2608.27529), [MetricTrail](https://arxiv.org/html/2611.07555)) | 27.99 | 214.23 | 260.88 | 53.50 | 26.02 | 99.61 | 23.62 | 64.52 | 243.87 | 169.10 | 80.13 | 114.86 |
| VGGT-SLAM ([HorizonStream](https://arxiv.org/html/2605.23889), from [LongStream](https://arxiv.org/html/2602.13172)) | fail | 607.16 | fail | 169.83 | 13.12 | fail | fail | fail | fail | fail | 211.82 | 250.48 (valid only) |
| VGGT-SLAM, window 8, no LC ([Keyframe-VO](https://arxiv.org/html/2601.16020)) | 190.8 | 793.3 | 303.8 | 167.8 | 4.9 | 167.7 | 149.9 | 90.2 | 271.51 | 218.1 | 221.2 | 234.5 |
| VGGT-SLAM++ ([VGGT-SLAM++](https://arxiv.org/html/2604.06830)) | 119.00 | 109.64 | 223.21 | 4.50 | 0.95 | 25.21 | 13.65 | 12.17 | 155.00 | 35.26 | 15.71 | 64.94 |
| VGGT-SLAM 2.0 ([AMB3R-SLAM](https://arxiv.org/html/2609.19518)) | TL | 163.65 | TL | 50.04 | 19.38 | 159.58 | 46.35 | 57.80 | TL | 167.96 | 76.99 | 92.72 (valid only) |
| VGGT-SLAM 2.0 ([CLoSeR](https://arxiv.org/html/2610.01927)) | 108.39 | 155.00 | 140.15 | 13.45 | 2.87 | 10.12 | 29.17 | 17.27 | 75.33 | 27.70 | 24.09 | 54.87 |
| AMB3R-VO (frozen VGGT front-end) ([AMB3R-SLAM](https://arxiv.org/html/2609.19518)) | 167.38 | 276.12 | 157.07 | 22.06 | 6.91 | 149.11 | 55.94 | 37.25 | 85.68 | 134.73 | 52.15 | 104.04 |
| Keyframe-VO, VGGT + RL keyframes, window 8 ([Keyframe-VO](https://arxiv.org/html/2601.16020)) | 138.1 | 179.1 | 153.5 | 12.0 | 13.2 | 131.6 | 73.0 | 45.9 | 86.5 | 97.5 | 26.8 | 87.0 |

**Table C — same chunk-and-align framework with non-VGGT backbones.** Reference rows; overlap = chunk/2, about 504 px, loop closure on, similarity threshold 0.85.

| Method (source) | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | Avg | Avg* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pi-Long chunk 120 ([DA3-Streaming README](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/da3_streaming/README.md); same row in [AMB3R-SLAM](https://arxiv.org/html/2609.19518) and [MetricTrail](https://arxiv.org/html/2611.07555)) | 5.55 | 114.83 | 50.29 | 1.63 | 1.11 | 3.48 | 2.88 | 3.92 | 24.25 | 7.38 | 17.61 | 21.17 | 11.81 |
| Pi-Long chunk 120 ([Pi-Long README figure](https://github.com/DengKaiCQ/Pi-Long), newer) | 5.51 | 137.07 | 50.46 | 1.62 | 1.10 | 3.48 | 2.89 | 3.92 | 24.41 | 7.35 | 17.68 | 23.23 | 11.84 |
| Pi3X-Long SE(3) chunk 60 ([Pi-Long README](https://github.com/DengKaiCQ/Pi-Long)) | 8.58 | 53.33 | 37.83 | 3.81 | 4.74 | 13.15 | 4.53 | 3.35 | 21.10 | 14.17 | 14.57 | 16.29 | 12.58 |
| DA3-Streaming chunk 60 ([DA3-Streaming README](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/da3_streaming/README.md)) | 5.13 | 78.76 | 35.64 | 5.38 | 3.18 | 3.04 | 2.83 | 2.32 | 26.55 | 8.86 | 13.42 | 16.83 | 10.64 |
| Pi3-Chunk, no LC ("proposed baseline", [LoGeR](https://arxiv.org/html/2603.03269)) | 26.65 | 196.04 | 157.92 | 5.13 | 1.09 | 12.79 | 27.66 | 5.94 | 61.26 | 56.31 | 21.96 | 52.07 | – |

**Table D — streaming VGGT-derived models on KITTI (frozen or training-free variants).** The same method scores very differently across papers.

| Method | Means reported (source) |
|---|---|
| StreamVGGT | 226.15 ([LongStream](https://arxiv.org/html/2602.13172), [HorizonStream](https://arxiv.org/html/2605.23889), [MetricTrail](https://arxiv.org/html/2611.07555)); 233.3 with chunk-and-align ([Keyframe-VO](https://arxiv.org/html/2601.16020)) |
| InfiniteVGGT | 206.78 ([LoGeR](https://arxiv.org/html/2603.03269), [CLoSeR](https://arxiv.org/html/2610.01927), [AFG](https://arxiv.org/html/2605.16981)); 207.71 ([AMAP](https://arxiv.org/html/2608.27529)); 207.9 with an 8 GB cap ([Keyframe-VO](https://arxiv.org/html/2601.16020)); 183.85 ([HorizonStream](https://arxiv.org/html/2605.23889), [MetricTrail](https://arxiv.org/html/2611.07555)) |
| FastVGGT | 87.9 with chunk-and-align ([Keyframe-VO](https://arxiv.org/html/2601.16020)); 189.29 over valid sequences ([LongStream](https://arxiv.org/html/2602.13172)); OOM on 00/02/05/08 ([LoGeR](https://arxiv.org/html/2603.03269)); OOM on 4/11 ([Embodied-VGGT](https://arxiv.org/html/2611.33964)); OOM ([SwiftVGGT](https://arxiv.org/html/2511.18290)) |
| TTT3R with reset/refresh | 72.86 ([LoGeR](https://arxiv.org/html/2603.03269)); 68.54 ([AFG](https://arxiv.org/html/2605.16981)); 68.44 ([AMAP](https://arxiv.org/html/2608.27529)) |
| TTT3R without reset | 177.73 ([LongStream](https://arxiv.org/html/2602.13172)); 181.11 ([AMAP](https://arxiv.org/html/2608.27529)); 181.78 ([Embodied-VGGT](https://arxiv.org/html/2611.33964)); 184.18 ([AdaVGGT](https://arxiv.org/html/2612.03732)); 171.63 ([LingBot-Map](https://arxiv.org/html/2604.14141)) |

- Trained long-context models for reference: LingBot-Map 24.12 own; 24.08-29.13 in others — [LingBot-Map](https://arxiv.org/html/2604.14141), [CLoSeR](https://arxiv.org/html/2610.01927), [AMAP](https://arxiv.org/html/2608.27529). LoGeR* 18.65; LongStream 51.90; CLoSeR 12.79 — [CLoSeR](https://arxiv.org/html/2610.01927). AMB3R-SLAM (DA3 backbone) 13.11 — [AMB3R-SLAM](https://arxiv.org/html/2609.19518).

**Disagreements to flag**
- VGGT-Long, KITTI 00 only: 8.06-16.13 in its own paper vs 48.84 for the "released" code in [HiP3R](https://arxiv.org/html/2610.31635). HiP3R also gives VGGT-Align 69.80 on 00, against 7.74 in VGGT-Align's own paper.
- VGGT-SLAM 2.0: tracking lost on 00/02/08 per [AMB3R-SLAM](https://arxiv.org/html/2609.19518) vs a complete 54.87 mean per [CLoSeR](https://arxiv.org/html/2610.01927).
- VGGT-SLAM: means of 74.23, 81.22, 114.86 and 250.48 in four papers.
- Pi-Long chunk 120: 21.17 vs 23.23 in two README versions, differing mainly on 01 (114.83 vs 137.07).
- VGGT-Align's "VGGT-Long" row (29.41) is the SwiftVGGT re-run, not VGGT-Long's own number — [VGGT-Align](https://arxiv.org/html/2608.15260), [SwiftVGGT](https://arxiv.org/html/2511.18290).

### Inferences
- A defensible literature range for "VGGT-Long (frozen VGGT-1B, loop closure on, about 518 px, no intrinsics)" on KITTI 00-10:
  - mean about 25-29 m with loop closure;
  - Avg* (without 01) about 18-22 m;
  - per-sequence spread up to about 2× on 01, 02 and 08.
- The user's earlier survey figures (22.72-26.36 own; 25.94-29.41 by others) fall inside this range. The own-paper minimum of 22.72 needed a 48 GB GPU (chunk 90).
- Sequence 08 (no real loop; revisits in the opposite direction) and 01 (highway) are where every VGGT pipeline fails. A baseline without loop closure will be roughly 2× worse on loop sequences (VGGT-Long ablation: 00 8.67 → 58.69).
- When quoting a literature number, state:
  1. the chunk and overlap sizes;
  2. loop closure on or off;
  3. the source paper (own vs re-run);
  4. whether 01 is included.

### Gaps
- No paper gives KITTI numbers for VGGT-SLAM 2.0 by its own authors (their KITTI result is qualitative only).
- The origin of the widely copied "25.94" VGGT-Long row and the "21.17" Pi-Long row: both match the DA3-Streaming README for Pi-Long and DA3, but the 25.94 VGGT-Long row does not appear there. The HorizonStream (May 2026) copy is the earliest one found.
- The exact protocol for HiP3R's "VGGT-Long (released)" run, which might explain its 48.84 on 00, is not given beyond "released configuration".
- SLAMFormer-∞ = 23.01 average is quoted (‡) in [AMAP](https://arxiv.org/html/2608.27529), but the SLAM-Former HTML I parsed (2509.16909) has no KITTI table. Unverified.

## Q3. Numbers on other long outdoor and driving sequences (Waymo, vKITTI, VBR, Oxford Spires, nuScenes, off-road)

### Takeaway
VGGT-family pipelines have been evaluated on Waymo (about 200-frame segments, so not really long), Virtual KITTI, VBR Rome (8.8k-18.8k frames, 1-5.2 km), Oxford Spires, nuScenes-mini and KITTI 11-21 (pseudo ground truth). I found no published VGGT-family trajectory numbers on RELLIS-3D, BotanicGarden or M2DGR. One off-road VGGT-backbone paper (Ground4D) uses RELLIS-3D, but for 4D reconstruction.

### Cited Findings

**Waymo Open v1.4.1 (about 198-frame segments, 42-351 m)**
- VGGT-Long average 1.996 m; DROID-SLAM 4.396; MASt3R-SLAM 5.560; CUT3R 9.872; VGGT and Fast3R OOM — [VGGT-Long v2 Table 2](https://arxiv.org/html/2507.16443v2). The text says "ten 200-frame segments", but the table lists nine segment IDs.
- Re-runs: VGGT-Long 3.085, SwiftVGGT 2.854, VGGT-Align 1.849 — [VGGT-Align Table 2](https://arxiv.org/html/2608.15260).
- The same paper's ablation lists the VGGT-Long baseline at 2.154 — [VGGT-Align Table 5](https://arxiv.org/html/2608.15260). That conflicts with its own 3.085.

**Virtual KITTI (v1.3.1) Scene 20 (837 frames, 711 m)**
- VGGT-Long by condition — clone 9.66, fog 8.19, morning 6.34, overcast 4.56, rain 6.50, sunset 4.85. DROID-SLAM 3.59-5.08 (calibrated); CUT3R 66.70-129.50 — [VGGT-Align Table 3](https://arxiv.org/html/2608.15260).
- VGGT-SLAM Sim(3) mean 6.39 vs DROID-SLAM 4.16 — [VGGT-SLAM++ Table 4](https://arxiv.org/html/2604.06830).
- Five-scene average: VGGT-Long 2.054, SwiftVGGT re-run 2.495, VGGT-Bridge 2.027 — [VGGT-Bridge Table 3](https://arxiv.org/html/2610.06594).
- Embodied-VGGT reports a mean of 5.34 for VGGT-Long on Scene 20 — [Embodied-VGGT](https://arxiv.org/html/2611.33964).

**VBR Rome (7 sequences, 8.8k-18.8k frames, 1.0-5.2 km)**

| Method | Mean ATE | Source |
|---|---|---|
| VGGT-Long | 91.23 | [AMB3R-SLAM](https://arxiv.org/html/2609.19518), [CLoSeR](https://arxiv.org/html/2610.01927) |
| VGGT-Long | 89.82 | [AMAP](https://arxiv.org/html/2608.27529) |
| VGGT-Long (released) | 99.83 | [HiP3R](https://arxiv.org/html/2610.31635) |
| VGGT, native stitching | 44.12 | [HiP3R](https://arxiv.org/html/2610.31635) |
| VGGT-SLAM | 88.38 / 81.81 | [CLoSeR](https://arxiv.org/html/2610.01927) / [AMAP](https://arxiv.org/html/2608.27529) |
| VGGT-SLAM 2.0 | 49.39 | [CLoSeR](https://arxiv.org/html/2610.01927) |
| pi3-Long | 70.09 | [AMB3R-SLAM](https://arxiv.org/html/2609.19518) |
| DA3-Long | 52.65 | [AMB3R-SLAM](https://arxiv.org/html/2609.19518) |
| InfiniteVGGT | 102.9-103.0 | [AMAP](https://arxiv.org/html/2608.27529), [CLoSeR](https://arxiv.org/html/2610.01927) |
| TTT3R | 70.81 | [CLoSeR](https://arxiv.org/html/2610.01927) |
| TTT3R with reset | 66.61 | [AMAP](https://arxiv.org/html/2608.27529) |
| HiP3R (VGGT-Omega) | 22.44 | [HiP3R](https://arxiv.org/html/2610.31635) |

**Oxford Spires**
- VGGT-SLAM 2.0 mean 21.62 over 11 sequences (0.26-0.80 km, 4.0k-13.5k frames) — [AMB3R-SLAM Table 3](https://arxiv.org/html/2609.19518).
- On a subsample of about 320 frames: VGGT-Long released 9.451, plain VGGT native 21.40 — [HiP3R](https://arxiv.org/html/2610.31635).

**nuScenes mini (10 scenes, mean ATE)**
- VGGT-Long 1.72, SwiftVGGT 1.55, VGGT-Align 1.45, FastVGGT 2.38, TTT3R 3.10, CUT3R 8.20 — [Embodied-VGGT Table 3](https://arxiv.org/html/2611.33964).

**KITTI 13/15/16/18/19 (PIN-SLAM pseudo ground truth)**
- VGGT-Long 7.76 / 6.33 / 18.71 / 6.84 / 118.10, average 31.55. SwiftVGGT average 29.72 — [SwiftVGGT Table 4](https://arxiv.org/html/2511.18290).

**Off-road and other**
- Ground4D (arXiv 2605.04435) uses VGGT as the backbone for pose-free 4D off-road reconstruction on ORAD-3D and RELLIS-3D — [Ground4D](https://arxiv.org/pdf/2605.04435). I did not verify any trajectory ATE in it.
- VGGT-SLAM++ reports 18 ± 2 m ATE on a custom 406.8 m GoPro route (GPS ground truth, 2 m precision) — [VGGT-SLAM++](https://arxiv.org/html/2604.06830).

### Inferences
- For the user's RELLIS-3D, BotanicGarden and M2DGR street_01/02, there is no literature number for pure VGGT. The baseline must be produced locally.
- VBR is the closest public analogue: long, outdoor, few clean loops. There, VGGT chunk methods sit around 90 m mean, while native stitching of plain VGGT (44 m per HiP3R) beats the released VGGT-Long. Pure-VGGT drift on multi-km routes is therefore highly protocol-dependent.

### Gaps
- No VGGT-family trajectory results found for 4Seasons, Oxford RobotCar, RELLIS-3D (trajectory), BotanicGarden, M2DGR or other agricultural or off-road sequences.
- Not verified whether Ground4D reports camera ATE on RELLIS-3D.

## Q4. Is there a "naive" pure-VGGT KITTI baseline, and how do papers handle VGGT OOM?

### Takeaway
Yes, several:
- AdaVGGT's "raw VGGT": frozen VGGT-1B, 60/30 chunks, RANSAC Sim(3) stitching from predicted pointmaps. Mean 31.78 before loop closure and 18.09 after, with ground-truth intrinsics; 15.69 after loop closure with predicted intrinsics.
- HiP3R's "native" sequential stitching: VGGT 79.87 on KITTI 00 alone.
- LoGeR's pi3-Chunk with no loop closure: mean 52.07.
- VGGT-Long's own ablation without loop closure: 00 = 58.69, 05 = 36.01.

Papers handle OOM in only two ways: report "OOM", or chunk and align.

### Cited Findings

**AdaVGGT "VGGT (raw, no TTA)" (frozen VGGT)**
- Setup — [AdaVGGT](https://arxiv.org/html/2612.03732):
  - chunks w = 60, o = 30;
  - adjacent chunks aligned by a Sim(3) from predicted 3D pointmaps of shared frames ("robust registration", "RANSAC chunk stitching"), accumulated as G_j = G_{j-1} ∘ T_j;
  - "standard pose graph optimization with loop closure" on KITTI;
  - ATE after Sim(3) alignment.
- Post-loop-closure per sequence, ground-truth intrinsics — [AdaVGGT Table 1](https://arxiv.org/html/2612.03732):

  | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | Avg | Avg* |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 7.55 | 69.09 | 41.72 | 5.83 | 1.08 | 4.68 | 5.49 | 2.22 | 32.86 | 17.92 | 10.61 | 18.09 | 12.99 |

- Mean before loop closure: 31.78 — [AdaVGGT Table 10](https://arxiv.org/html/2612.03732).
- With predicted intrinsics (post-loop-closure), mean 15.69 — [AdaVGGT Table 9](https://arxiv.org/html/2612.03732):

  | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 8.47 | 35.21 | 40.94 | 5.43 | 1.00 | 6.09 | 4.86 | 4.03 | 34.22 | 21.59 | 10.73 |

- AdaVGGT notes the raw baselines differ with K "because trajectory stitching uses point clouds reconstructed from predicted depth and poses" — [AdaVGGT](https://arxiv.org/html/2612.03732).
- For context only (adaptation): AdaVGGT reaches 6.15 after loop closure and 8.87 before; its peak memory during adaptation is 26.42 GiB — [AdaVGGT](https://arxiv.org/html/2612.03732).

**HiP3R native baselines**
- Plain VGGT on KITTI 00: ATE 79.87, RPE_rot 2.186°, RPE_trans 4.708 — [HiP3R Tables 13-15](https://arxiv.org/html/2610.31635). Native = sequential stitching through overlaps with no graph optimisation; the table also lists VGGT-Omega 77.42 and pi3 68.22.
- The chunk size for the plain-VGGT row is not stated explicitly. The paper's default is 60/30 for VGGT-Omega.

**Other naive baselines**
- LoGeR proposes "Pi3-Chunk" as a baseline. Its mean is 52.07, with 01 = 196.04 and 02 = 157.92 — [LoGeR Table 2](https://arxiv.org/html/2603.03269). It drifts on long trajectories but is slightly better on short TUM sequences — [LoGeR](https://arxiv.org/html/2603.03269).
- Keyframe-VO ablation on KITTI — [Keyframe-VO Table IV](https://arxiv.org/html/2601.16020):
  - "VGGT-SW" (sliding-window VGGT, poses chained via the anchor frame): 88.3;
  - "VGGT-LK" (Lucas-Kanade keyframes): 109.9;
  - RL keyframes: 87.0.
- HiP3R on VGGT-Omega predictions for KITTI 00: VGGT-Long without loops 110.3 vs with loops 10.19 — [HiP3R Table 2](https://arxiv.org/html/2610.31635).

**OOM handling**
- VGGT-Long, VGGT-Motion, VGGT-Align and AdaVGGT mark full-sequence VGGT as OOM on a single RTX 4090 for all 11 KITTI sequences — [VGGT-Long v2](https://arxiv.org/html/2507.16443v2), [VGGT-Motion](https://arxiv.org/html/2602.05508), [VGGT-Align](https://arxiv.org/html/2608.15260), [AdaVGGT](https://arxiv.org/html/2612.03732).
- Keyframe-VO runs StreamVGGT and FastVGGT through VGGT-Long chunk-and-align because they OOM — [Keyframe-VO](https://arxiv.org/html/2601.16020).
- Embodied-VGGT processes one chunk at a time and offloads results to CPU or disk "following the offloading strategy of VGGT-Long" — [Embodied-VGGT](https://arxiv.org/html/2611.33964).

### Inferences
- The closest published analogue of the user's planned "pure VGGT" baseline is AdaVGGT's raw row: frozen VGGT-1B, 60/30 chunks, pointmap Sim(3) stitching.
- Expected KITTI mean without loop closure is about 32 m (with ground-truth K). With loop closure it is about 16-18 m. Even with loop closure, 01 stays around 35-70 m and 02/08 around 33-42 m.
- These raw numbers beat several re-runs of the full VGGT-Long (24.85-29.41). That suggests stitching details (RANSAC vs IRLS, pointmaps vs depth + K) move the mean by roughly 10 m.
- A pure-VGGT baseline in the user's thesis should report both pre-loop-closure and post-loop-closure means. Pre-loop is the natural comparison for a HI-SLAM2 run whose loop closure is off.

### Gaps
- AdaVGGT does not report per-sequence pre-loop-closure values for the raw model in the parsed tables (mean only).
- AdaVGGT's RANSAC parameters and its loop-detector type are not given in the main text (they are in its supplement, not checked).
- No paper reports a "VGGT camera head only" chaining baseline (relative poses from the camera token chained without pointmap alignment) on full KITTI, apart from Keyframe-VO's VGGT-SW at window 8 (88.3).

## Q5. Which have code that runs on a single 24 GB GPU, and under what licence?

### Takeaway
- **Runs on a single 24 GB RTX 4090 at the published settings:** VGGT-Long, Pi-Long, SwiftVGGT, VGGT-Bridge, VGGT-SLAM / VGGT-SLAM 2.0 and AMB3R-SLAM. For VGGT-Long, chunk ≤ 75 fits; chunk 120 peaks at about 18.4 GB reserved. AMB3R-SLAM peaks at about 10-14 GB.
- **Licences:**
  - VGGT-Long and Pi-Long inherit the VGGT licence; commercial use needs VGGT-1B-Commercial.
  - VGGT-SLAM is BSD-2-Clause, pi3 BSD-3-Clause, MapAnything and InfiniteVGGT Apache-2.0, LongStream MIT.
  - VGGT, StreamVGGT, TTT3R, FastVGGT and MASt3R-SLAM show "NOASSERTION" (custom licence) in the GitHub API.

### Cited Findings
- VGGT-Long:
  - Tested on an RTX 4090 (24 GiB); default chunk 60 / overlap 30. The codebase "follows VGGT's license", and commercial use requires the VGGT-1B-Commercial weights — [VGGT-Long README](https://github.com/DengKaiCQ/VGGT-Long).
  - Measured peak at 518×154: about 11.8 GB allocated / 14.4 GB reserved at chunk 60; 17.1 / 18.4 GB at chunk 120 — [Pi-Long README](https://github.com/DengKaiCQ/Pi-Long).
  - Needs about 50 GiB of free disk for KITTI 00 — [VGGT-Long README](https://github.com/DengKaiCQ/VGGT-Long).
- Pi-Long: RTX 4090, follows VGGT's licence — [Pi-Long README](https://github.com/DengKaiCQ/Pi-Long).
- DA3-Streaming: 11.5-15.9 GB peak at 504×154 on KITTI (A100 timing) — [DA3-Streaming README](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/da3_streaming/README.md).
- SwiftVGGT, VGGT-Bridge and VGGT-Align: all experiments on a single RTX 4090 — [SwiftVGGT](https://arxiv.org/html/2511.18290), [VGGT-Bridge](https://arxiv.org/html/2610.06594), [VGGT-Align](https://arxiv.org/html/2608.15260).
- VGGT-SLAM: RTX 4090 — [VGGT-SLAM](https://arxiv.org/html/2505.12549). Repo licence BSD-2-Clause per the GitHub API — [MIT-SPARK/VGGT-SLAM](https://github.com/MIT-SPARK/VGGT-SLAM). VGGT-SLAM 2.0 code is in the same repo per the RSS proceedings — [RSS 2026 p051](https://roboticsproceedings.org/rss22/p051.html).
- AMB3R-SLAM: 10-14 GB peak, 10.2-17.6 FPS on a single RTX 4090 — [AMB3R-SLAM](https://arxiv.org/html/2609.19518).
- Streaming models (peak GB on an H100, KITTI-02) — [AMAP Table 6](https://arxiv.org/html/2608.27529):

  | Model | Peak GB |
  |---|---|
  | InfiniteVGGT | 15.95 |
  | TTT3R | 4.65 |
  | CUT3R | 3.16 |
  | LongStream | 6.62 |
  | LingBot-Map | 18.87 |
  | HorizonStream (chunk mode) | 26.62 |

  HorizonStream peaks at 25.08 GB on an A100 — [MetricTrail Table 7](https://arxiv.org/html/2611.07555).
- Repo licences from the GitHub API (checked 2026-12-06):

  | Repo | Licence |
  |---|---|
  | yyfz/Pi3 | BSD-3-Clause |
  | facebookresearch/map-anything | Apache-2.0 |
  | AutoLab-SAI-SJTU/InfiniteVGGT | Apache-2.0 |
  | 3dagentworld/longstream | MIT |
  | facebookresearch/vggt, DengKaiCQ/VGGT-Long, wzzheng/StreamVGGT, Inception3D/TTT3R, mystorm16/FastVGGT, rmurai0610/MASt3R-SLAM | NOASSERTION (custom) |

  Sources: [GitHub pi3](https://github.com/yyfz/Pi3), [GitHub map-anything](https://github.com/facebookresearch/map-anything), [GitHub InfiniteVGGT](https://github.com/AutoLab-SAI-SJTU/InfiniteVGGT), [GitHub LongStream](https://github.com/3dagentworld/longstream).

### Inferences
- The fastest route to a pure-VGGT baseline on the user's sequences:
  1. clone VGGT-Long (it supports VGGT, Pi3 and MapAnything);
  2. set `loop_enable: False` for the "no backend" arm and keep `chunk_size 60 / overlap 30`;
  3. pass the user's image folders;
  4. evaluate with Sim(3) Umeyama ATE RMSE on all frames.

  Optionally run an arm with loop closure on to match the papers.
- On the shared 4090, budget about 14-15 GB VRAM and about 50 GB of scratch disk per 4.5k frames. Put the scratch dir on `/storage/user/treh/`, not home.
- For academic, non-commercial thesis use, the VGGT-1B licence is not a blocker. The commercial-weights caveat matters only for redistribution.

### Gaps
- I did not read the custom LICENSE texts of VGGT, StreamVGGT, TTT3R, FastVGGT and MASt3R-SLAM, so their exact terms are unconfirmed.
- Whether VGGT-SLAM 2.0 fits KITTI-length runs in 24 GB was not checked. Its paper reports real-time operation and a Jetson Thor demo but gives no KITTI memory figure — [VGGT-SLAM 2.0](https://arxiv.org/html/2601.19887).
