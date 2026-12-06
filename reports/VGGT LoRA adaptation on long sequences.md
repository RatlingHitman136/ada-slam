# Feed-forward VGGT beats HI-SLAM2 threefold on KITTI

Only one published method adapts VGGT-1B online over long outdoor sequences in a way that can be compared directly with ada-slam: **AdaVGGT**. It puts rank-8 LoRA on the **depth and camera heads only**, freezes and caches the aggregator, trains with a photometric loss plus a depth-consistency loss for **70 Adam steps per 60-frame window**, and carries both the LoRA weights and the Adam state from window to window. Inside a chunked feed-forward pipeline with no SLAM tracker, this lowers KITTI 00-10 mean ATE from **31.78 to 8.87 m before loop closure and from 18.09 to 6.15 m after it** ([AdaVGGT](https://arxiv.org/html/2612.03732)). Its frozen arm, at **18.09 m**, is the best-matched "pure VGGT" number: calibrated intrinsics, Sim(3) Umeyama ATE over all frames, loop closure on. That is **3.3x lower than HI-SLAM2 with a frozen VGGT prior (59.0 m)**, and 10x lower once adapted. On KITTI, then, ada-slam cannot win on absolute ATE. Its adaptation can only be judged by the within-host change it produces, and on the off-road routes, where no published VGGT number exists. The published evidence also says *why* feed-forward adaptation helps: the gains come from cross-chunk scale and pose consistency, not per-frame depth (KITTI AbsRel moves only 0.064 to 0.060). AdaVGGT's stitcher also contains an undisclosed ground-plane scale prior. A depth-only, single-frame aggregator adapter like ada-slam's targets a different mechanism. Both baselines can be built cheaply. Fold ada-slam's saved LoRA into an ordinary VGGT checkpoint and run it, alongside the stock checkpoint, through VGGT-Long on the shared 4090: about 12-14 GB, deterministic, about 2 hours per KITTI pass. Then run AdaVGGT unmodified on a 48 GB SLURM node, which writes the frozen and adapted trajectories from the same job.

## Each published recipe adapts a different part of the network

Three methods adapt VGGT-family weights online over long outdoor sequences. A fourth adapts offline. None of them supervises with dense depth from a SLAM backend, and none puts LoRA on every aggregator linear as ada-slam does. The table compares them with ada-slam. The ada-slam row comes from the saved adapter configs (`outputs/final/adapt/<seq>_s<seed>/live_ours/config.json`).

| | AdaVGGT | VGGT-Long++ | VGGT-Align | GPA-VGGT | ada-slam |
|---|---|---|---|---|---|
| Backbone | VGGT-1B | **π3** | VGGT-1B | VGGT-1B | VGGT-1B |
| What adapts | r8 LoRA, no alpha scaling, on every Linear/Conv2d/ConvTranspose2d of the DPT depth head and camera head; aggregator frozen and cached; predicted focal channels frozen | r64/α64 LoRA on the QKV of global-attention blocks 10-15 | LayerNorm scale and bias only | Heads re-initialised and post-trained (full vs LoRA not stated) | r8/α16 LoRA on qkv, proj, fc1, fc2 of all 24 frame + 24 global blocks (6.29 M params); heads frozen |
| Signal | Photometric 0.85·SSIM + 0.15·L1 at offsets {1,3,5} + 0.5 × depth consistency; sky (SAM3), auto, scale-consistency and projection masks | Cross-chunk consistency of rotation, translation direction and intrinsics + Sampson epipolar loss on SIFT/RANSAC matches; no depth or photometric term | Photometric + 0.5·geometric + 0.1·smoothness | Photometric + geometric, offline on driving video | Masked L1 to gauge-normalised HI-SLAM2 BA depth |
| Schedule | 70 Adam steps per window, LR 3e-4; LoRA and Adam moments carried over | 1 AdamW step per pair of local chunks, LR 5e-4 | 3 Adam steps per chunk on 3 frames at 336 px, LR 1e-4; applies to the next chunk | Offline | Sparse units; on KITTI **105-1,150 steps on 17-39 keyframes** per sequence |
| Chunking / poses | 60/30 windows, ~518×154, calibrated K; Sim(3) stitch; pose graph with loops on 6 sequences | 20/3 local chunks, 75/25 keyframe chunks, 504 px input; scale graph + loop closure; uncalibrated | 75/30 chunks, IRLS + ground-plane/road-width scale anchors | 10-frame windows chained | Single-frame prior at 196×518; poses from HI-SLAM2 |
| Compute | fp32; **26.4 GiB allocated, 40.4 GiB device**; ~29 s per window | **13.85 GiB, 28.9 FPS on an RTX 4090** | 12.36 GiB; ~1.2 s TTA per chunk | n.s. | — |
| Code | Public, no licence file | Public, torch 2.5.1/cu118 | Public, VGGT licence | Repo 404 | — |

Sources: [AdaVGGT paper](https://arxiv.org/html/2612.03732) and [repo](https://github.com/shaoyaoqw/AdaVGGT); [VGGT-Long++ paper](https://arxiv.org/html/2611.41137) and [repo](https://github.com/ruixu15/vggt-long-plus-plus); [VGGT-Align paper](https://arxiv.org/html/2608.15260) and [repo](https://github.com/WZ-CS/VGGT-Align); [GPA-VGGT](https://arxiv.org/html/2601.16885v3).

**AdaVGGT is the template for "LoRA-adapted VGGT, poses from the transformer."** It runs the aggregator once per window under `no_grad` and caches the output, then re-runs only the heads for each of the 70 steps. The LoRA is "direct A/B": `delta = b @ a` is added to the weight with no alpha/r factor, and A is initialised from a seeded N(0,1)/sqrt(fan_in) ([AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT)). Its bundled camera head is modified. VGGT normally detaches the pose between its 4 refinement iterations. AdaVGGT detaches only the feedback input and keeps the residual path, so the final-pose loss reaches all 4 iterations. The README warns against swapping in a stock VGGT checkout ([AdaVGGT](https://arxiv.org/html/2612.03732)).

The auto-mask is computed once from the frozen prediction and then held fixed. Predicted depth is clamped to [0.05·median, min(10·median, 200 m)]. The KITTI launcher refuses to run unless the step count is 70 and the rank is 8, and it expects 8 GPUs ([AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT)).

**VGGT-Long++** sits closest to ada-slam in *where* it adapts: LoRA inside the transformer trunk rather than the heads. But it adapts π3 rather than VGGT, and its signal is camera consistency between chunks. Its schedule is almost minimal: one AdamW step per chunk pair, with betas (0.5, 0.999) and seed-to-seed spread of ±0.19 m on KITTI. Adaptation can be switched off with `online_adaptation.enabled` in `configs/base.yaml` ([VGGT-Long++](https://arxiv.org/html/2611.41137), [repo](https://github.com/ruixu15/vggt-long-plus-plus)). **VGGT-Align** is the cheapest of the three and, as the next section shows, close to inert.

Outside long sequences, the per-scene methods split the same way. Self-Geometry puts LoRA on attention QKV only; 18.87 M parameters implies rank 64 across all 72 VGGT attention blocks, which is my arithmetic, not a stated value ([Self-Geometry](https://arxiv.org/html/2608.10708v1)). Free Geometry v2 tunes only 358,400 normalisation parameters for 20 steps ([Free Geometry](https://arxiv.org/html/2604.14048v2)). TCO uses r4 LoRA on the decoder's qkv and feed-forward layers ([TCO](https://arxiv.org/html/2604.03878)). CAPA uses r4 LoRA on the DINO encoder's Wq/Wk/Wv with sparse-depth supervision ([CAPA](https://arxiv.org/html/2602.14751)).

ada-slam's exact placement and rank, r8/α16 on frame + global attention and MLP projections, appears only in supervised fine-tunes. VGGT-HPE uses it, and there LoRA beat full fine-tuning (2.82° vs 17.00° MAE) ([VGGT-HPE](https://arxiv.org/html/2604.10106)). The nearest *signal* is Online3R, which tunes MASt3R prompts against MASt3R-SLAM's fused pointmaps, one step per keyframe. It is indoor-only and is not a VGGT method ([Online3R](https://arxiv.org/html/2604.09480)). ada-slam therefore occupies an empty cell, with an aggregator-wide LoRA trained on SLAM BA depth. The cost is that no published recipe predicts how its adapter will behave when moved into a feed-forward pipeline.

## Adaptation gains come from chunk consistency, not depth accuracy

Every ablation that separates the two points the same way. Feed-forward adaptation improves trajectories by making neighbouring chunks agree on scale and motion. It does not do it by making each depth map more accurate.

AdaVGGT moves KITTI depth AbsRel only from **0.064 to 0.060**, yet cuts ATE by two-thirds. On VKITTI2, *local* chunk ATE nearly halves (0.12 → 0.07 m) while *global* ATE barely moves (1.19 → 1.11 m) ([AdaVGGT](https://arxiv.org/html/2612.03732)). Carrying state across chunks matters more than any loss detail: resetting per chunk gives 8.25 m, carrying LoRA weights gives 6.70 m, and carrying weights plus Adam moments gives 6.15 m. Rank is irrelevant: on KITTI 09, every rank from 1 to 64 lands between 6.43 and 6.92 m after loop closure ([AdaVGGT Tables 10-11](https://arxiv.org/html/2612.03732)). In VGGT-Long++, the camera-consistency loss alone gives 10.71 m of the full 10.55 m. Adaptation cuts the depth-normalised 3D discrepancy between overlapping chunks from 5.42 % to 3.76 % ([VGGT-Long++](https://arxiv.org/html/2611.41137)).

Two failure results sharpen the picture. With VGGT's predicted intrinsics, AdaVGGT adaptation makes the trajectory *worse* (15.69 → 17.86 m). A lower self-supervised loss coincides with a higher ATE in 28 of 55 windows, or 40 of 55 when K is optimised ([AdaVGGT App. B](https://arxiv.org/html/2612.03732)). The self-supervised objective is therefore not a reliable proxy for trajectory quality. ada-slam's notes reached the same conclusion for depth-prior accuracy versus ATE.

The most important detail is not in the AdaVGGT paper at all. Its stitcher calls VGGT-Align's `ScalePriorEstimator` with `ground_prior=True, camera_height=1.65, blend_alpha=1.0`. That setting makes each chunk-to-chunk scale **the ratio of camera-to-ground heights**, from RANSAC plane fits to the bottom 30 % of image rows. Overlap IRLS is used only as a fallback when no ground plane is found. A text search of the paper for "ground plane", "camera height" and "1.65" returns nothing ([AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT), [VGGT-Align §3.3](https://arxiv.org/html/2608.15260)). Both AdaVGGT's raw 18.09 m and its adapted 6.15 m therefore include a constant-camera-height scale prior, which suits KITTI's flat roads.

A plausible reading, untested by the authors, is that head adaptation sharpens near-field road geometry. The photometric loss is densest there, and better road geometry directly stabilises the ground-height scale. This also explains why "direct geometry" (17.24 m, undefined in the paper) barely beats raw. The paper never runs AdaVGGT with the ground prior off.

For ada-slam, this means its adapter attacks a different quantity. Its loss is median-aligned per sample (`normalize_target: true`), so it trains relative depth shape, not scale consistency between frames. It never sees multi-frame input (`context_kf: 0`), and it never supervises the camera head (`lambda_pose: 0.0`). In a feed-forward pipeline, the adapter can change the trajectory only indirectly: through the overlap pointmaps that set the stitch scale, and through whatever its aggregator deltas do to the camera tokens. The hypothesis worth testing is that the adapter moves feed-forward KITTI ATE little, as the AbsRel evidence predicts, and helps off-road only where the frozen prior's geometry was badly wrong.

## Frozen VGGT lands at 18-32 m and adapted at 6-9 m

The published KITTI 00-10 numbers disagree mainly because their protocols differ, not because the models do. Once each number is tied to its chunking, intrinsics, stitch rule and loop closure, the spread becomes interpretable.

| Arm (KITTI 00-10 mean ATE, m) | K | Loop closure | Mean | Avg* (excl. 01) | Source |
|---|---|---|---|---|---|
| AdaVGGT raw (frozen), 60/30, ground-prior stitch | Calibrated | Off | **31.78** | – | [AdaVGGT Table 10](https://arxiv.org/html/2612.03732) |
| AdaVGGT raw (frozen) | Calibrated | On | **18.09** | 12.99 | [AdaVGGT Table 1](https://arxiv.org/html/2612.03732) |
| AdaVGGT raw (frozen) | Predicted | On | **15.69** | 13.74 | [AdaVGGT Table 9](https://arxiv.org/html/2612.03732) |
| VGGT-Long, own paper, chunk 60 / 75 / 90 / 120 | Predicted | On | 26.36 / 27.64 / 22.72 / 25.60 | 19.30 / 18.28 / 20.94 / 22.81 | [VGGT-Long v2](https://arxiv.org/html/2507.16443v2), [v1](https://arxiv.org/html/2507.16443v1) |
| VGGT-Long, faithful re-runs | Predicted | On | 24.85-29.41 | – | [VGGT-Bridge](https://arxiv.org/html/2610.06594), [SwiftVGGT](https://arxiv.org/html/2511.18290), [Embodied-VGGT](https://arxiv.org/html/2611.33964) |
| VGGT-Long without loop closure (00 / 05 only) | Predicted | Off | 58.69 / 36.01 | – | [VGGT-Long v2 Table 6](https://arxiv.org/html/2507.16443v2) |
| Plain VGGT, native sequential stitch (00 only) | Predicted | Off | 79.87 | – | [HiP3R](https://arxiv.org/html/2610.31635) |
| VGGT-SW, window 8, chained | Predicted | Off | 88.3 | – | [Keyframe-VO](https://arxiv.org/html/2601.16020) |
| **AdaVGGT (adapted)** | Calibrated | Off / On | **8.87 / 6.15** | – / 3.22 | [AdaVGGT](https://arxiv.org/html/2612.03732) |
| AdaVGGT, frozen / optimised predicted K | Predicted | On | 17.86 / 14.62 | – | [AdaVGGT Table 9](https://arxiv.org/html/2612.03732) |
| VGGT-Long++ (π3), adaptation off / on | Predicted | On | 15.40 / 10.55 | – | [VGGT-Long++ Table 4](https://arxiv.org/html/2611.41137) |
| VGGT-Align (LayerNorm TTA + ground anchors) | Predicted | On | 19.99 | 15.49 | [VGGT-Align](https://arxiv.org/html/2608.15260) |
| GPA-VGGT, offline post-trained (07 / 09 only) | n.s. | n.s. | 30.51 → 11.93 / 98.57 → 19.69 | – | [GPA-VGGT](https://arxiv.org/html/2601.16885v3) |

Three apparent conflicts in the sources resolve once each number is tied to its protocol.

The first is VGGT-Align's gain. VGGT-Align reports KITTI 29.41 → 19.99 m. But its 29.41 m "VGGT-Long" row is SwiftVGGT's re-run, not VGGT-Long's own number. And the 19.99 m includes ground-plane and road-width scale anchoring as well as LayerNorm TTA ([VGGT-Align](https://arxiv.org/html/2608.15260), [SwiftVGGT](https://arxiv.org/html/2511.18290)). The paper's only TTA-isolating ablation is on Waymo, 1.856 → 1.849 m. AdaVGGT ran VGGT-Align's TTA inside its own calibrated-K pipeline under a matched time budget and measured **18.06 m against 18.09 m raw**. That pipeline already uses VGGT-Align's ground-prior stitcher ([AdaVGGT Table 4](https://arxiv.org/html/2612.03732)). So the two numbers do not conflict: the 9.4 m gain is anchoring plus a weaker reference row, and the TTA itself is null. Embodied-VGGT's independent re-run (19.95 m) confirms the 19.99 m figure ([Embodied-VGGT](https://arxiv.org/html/2611.33964)).

The second is AdaVGGT with predicted intrinsics. The three figures are three different arms, not three measurements of one thing. Frozen VGGT with predicted K scores **15.69 m**. Adaptation with predicted K frozen scores 17.86 m, and with predicted K optimised, 14.62 m ([AdaVGGT Table 9](https://arxiv.org/html/2612.03732)). Comparing 17.86 or 14.62 against the calibrated-K raw 18.09 m, as the earlier survey did, is a mismatch. The matched reading is that, with predicted K, adaptation either hurts (+14 %) or helps slightly (−7 %). Frozen VGGT is actually *better* with its own predicted K than with calibration, because the stitch uses pointmaps unprojected from predicted depth, and predicted depth and predicted K are mutually consistent. VGGT's predicted focal is off by 11.5 % on average across all 23,201 KITTI frames.

The third is the spread of VGGT-Long. Its "KITTI mean" runs from 22.72 m (chunk 90, needs a 48 GB GPU) to 29.41 m. Its own paper gives 44.71 m at chunk 30. Outlier protocols are much worse: 48.84 m on KITTI 00 alone with the released code in HiP3R, and 135.2 m with an 8-frame window and no loop closure ([HiP3R](https://arxiv.org/html/2610.31635), [Keyframe-VO](https://arxiv.org/html/2601.16020)). Sequence 01 swings from 40.5 to 121 m and dominates every mean, so Avg* belongs in every table. The VGGT-Long++ comparison carries a similar caveat: its own reproduction of VGGT-Long with π3 scores 33.29 m, against 21.17-23.23 m in the Pi-Long READMEs ([VGGT-Long++](https://arxiv.org/html/2611.41137), [Pi-Long](https://github.com/DengKaiCQ/Pi-Long)). Its 15.40 m no-adaptation row is the fair internal reference.

There is one useful by-product. AdaVGGT closes loops only on 00, 02, 05, 06, 07 and 09 ([AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT)). So its Table 1 values for 01, 03, 04, 08 and 10 should equal the pre-loop values. That is an inference: the pose graph has no loop edges to add on those sequences. The paper gives no per-sequence pre-loop table, but the repo's `summary.json` stores `raw_pre_loop_ate_m` and `ttt_pre_loop_ate_m` for every sequence, so a local run recovers them. No paper reports a VGGT-family trajectory on RELLIS-3D, BotanicGarden or M2DGR. The nearest long, loop-poor outdoor analogue is VBR Rome, where chunked VGGT sits near 90 m and plain native stitching scores 44 m ([HiP3R](https://arxiv.org/html/2610.31635), [AMB3R-SLAM](https://arxiv.org/html/2609.19518)). Off-road, feed-forward VGGT may be no better than HI-SLAM2. That can only be settled by running it.

## HI-SLAM2 trails by 3.3x, so only within-host deltas compare

Set the user's KITTI runs against the matched feed-forward rows and the gap is plain. HI-SLAM2 with frozen VGGT averages **59.0 m**, against **18.09 m** for frozen VGGT stitched feed-forward with the same calibration and loop closure on. ada-slam's adapted prior averages **61.4 m**, against **6.15 m** for AdaVGGT. Even VGGT-Long *without* loop closure scores 58.69 m on KITTI 00 ([VGGT-Long v2](https://arxiv.org/html/2507.16443v2)). HI-SLAM2 with PGBA loop closure scores 100.95 m on the same sequence.

| Seq | Frames | Loops closed by AdaVGGT | HI-SLAM2 + frozen VGGT | HI-SLAM2 + Ours | AdaVGGT raw | AdaVGGT adapted | VGGT-Long c60 |
|---|---|---|---|---|---|---|---|
| 00 | 4541 | yes | 100.95 | 102.07 | 7.55 | 2.71 | 8.06 |
| 01 | 1101 | no | 176.45 | 172.06 | 69.09 | 35.49 | 96.96 |
| 02 | 4661 | yes | 73.47 | 78.70 | 41.72 | 6.32 | 34.16 |
| 03 | 801 | no | 2.31 | **1.24** | 5.83 | 1.80 | 6.83 |
| 04 | 271 | no | 0.27 | **0.26** | 1.08 | 0.92 | 4.16 |
| 05 | 2761 | yes | 64.09 | 65.15 | 4.68 | 1.89 | 9.15 |
| 06 | 1101 | yes | 33.06 | 42.28 | 5.49 | 1.57 | 4.68 |
| 07 | 1101 | yes | 24.86 | 35.76 | 2.22 | 1.35 | 2.68 |
| 08 | 4071 | no | 86.20 | 86.76 | 32.86 | 6.09 | 63.15 |
| 09 | 1591 | yes | 77.65 | 80.85 | 17.92 | 6.50 | 32.24 |
| 10 | 1201 | no | 10.11 | 10.64 | 10.61 | 3.04 | 27.87 |
| **Mean** | | | **59.0** | **61.4** | **18.09** | **6.15** | **26.36** |
| Avg* (excl. 01) | | | 47.3 | 50.4 | 12.99 | 3.22 | 19.30 |
| Loop sequences (6) | | | 62.4 | 67.5 | 13.3 | 3.4 | – |
| Loop-free sequences (5) | | | 55.1 | 54.2 | 23.9 | 9.5 | – |

HI-SLAM2 columns are the user's 5-seed means. Published columns: [AdaVGGT Table 1](https://arxiv.org/html/2612.03732), [VGGT-Long v2](https://arxiv.org/html/2507.16443v2). Subset means are my arithmetic.

The pattern says the gap is the host, not the prior. On the two short, slow, loop-free sequences, HI-SLAM2 beats *every* feed-forward arm. ada-slam's 1.24 m on 03 and 0.26 m on 04 are better than AdaVGGT's 1.80 and 0.92 m. On 10 it ties raw VGGT. The losses pile up on the long sequences: 4.7x on the loop sequences, even though PGBA is on, and 2.3x on the loop-free ones. HI-SLAM2's local geometry is excellent, but its scale drifts over kilometres, and that is exactly what chunked pipelines bound with overlap Sim(3) and, in AdaVGGT, a camera-height prior. The prior's identity barely matters inside HI-SLAM2: swapping Omnidata for VGGT moves the mean only from 66.1 to 59.0 m. That fits the earlier project finding that ATE tracks local scale wobble rather than prior accuracy. HI-SLAM2 at 100.95 m on 00 with loop closure on, against VGGT-Long at 58.69 m with loop closure off, also suggests PGBA is not closing 00's loops in a way that corrects scale. Check whether loop edges are actually added before the KITTI rows are finalised.

Three statements follow for the write-up. First, ada-slam cannot claim KITTI accuracy. Any table that sets it beside AdaVGGT, VGGT-Long or VGGT-Align ranks it last by a factor of 3-10. KITTI serves as an in-domain check, where adaptation is roughly neutral (+4 % on the mean, −46 % on 03, +28 % and +44 % on 06 and 07). Second, the adaptation result that *is* comparable across systems is the relative change within each host: AdaVGGT −66 % in a feed-forward host, ada-slam +4 % in HI-SLAM2. That contrast is a finding, not an embarrassment, but it is confounded by supervision, placement, schedule and host all at once. Only the transplant arms in the plan below separate host from adapter. Third, the paper's claim has to rest on RELLIS, BotanicGarden and M2DGR. There, ada-slam's gains are large (for example M2DGR street_02 127.49 → 46.30 m and RELLIS 00001 14.88 → 9.96 m), but nobody has published a feed-forward VGGT number. If VGGT-Long or AdaVGGT also beats HI-SLAM2 off-road, the story changes, and that must be known before submission.

Not every factor in these comparisons is matched. The table lists each factor that differs and whether it biases the comparison.

| Factor | ada-slam runs | AdaVGGT raw / adapted | VGGT-Long | Matched? |
|---|---|---|---|---|
| Sequences, frames | KITTI 00-10, all frames | Same, stride 1 | Same, all frames | Yes |
| ATE | evo_ape Sim(3) Umeyama, RMSE | Own Umeyama Sim(3) on positions, RMSE ([repo](https://github.com/shaoyaoqw/AdaVGGT)) | "ATE" unspecified in own paper; re-runners use Sim(3) Umeyama | Yes for AdaVGGT; probably for VGGT-Long |
| Intrinsics | Calibrated | Calibrated, predicted focal frozen | Predicted | AdaVGGT yes. VGGT-Long no, but predicted K *helps* frozen VGGT (15.69 vs 18.09) |
| Loop closure | PGBA on | Sim(3) pose graph on 6 loop sequences; pre-loop means 31.78 / 8.87 | VPR loop closure on | Roughly. HI-SLAM2 without PGBA has no KITTI numbers |
| Scale prior | None beyond the depth prior in JDSA | **Ground-plane camera height, 1.65 m** | None (confidence-weighted IRLS) | **No**: KITTI-specific advantage for AdaVGGT |
| Repeatability | 5-seed mean; runs not repeatable | Deterministic, single run | Single run | Report seed spread for ada-slam only |
| VGGT input | 196×518, single frame | ~518×154 crop, 60-frame windows | 518×154, 60-90-frame chunks | No |

## Fold the adapter into a checkpoint, then run two pipelines

The cheapest way to get "LoRA-adapted VGGT without HI-SLAM2" from ada-slam's own adapters is to merge each adapter into the base weights. Every external pipeline then loads it as an ordinary VGGT checkpoint, with no code changes.

ada-slam's `LoRALinear` computes W0·x + (B·A·x)·α/r with α/r = 2 (`adaslam/adapt/lora.py`). A merge script therefore sets `W ← W0 + 2·B·A` for each of the 192 wrapped linears: 48 blocks, 4 targets each, 6,291,456 LoRA parameters, as recorded in each `config.json`. It then writes the result under the stock key names. A merged checkpoint must reproduce `LoRAVGGT.predict_depth` on a test frame to bf16 tolerance before it is trusted. This is roughly 30 lines and should be checked carefully. The merged weights fall under the VGGT licence. Run AdaVGGT, which has no licence file, as an external tool rather than vendoring it into ada-slam ([AdaVGGT repo](https://github.com/shaoyaoqw/AdaVGGT)).

The own-adapter arm, "Ours-FF", carries five caveats that must travel with every number it produces.

**The training budget is small.** On KITTI the adapters saw only 105-1,150 optimiser steps on 17-39 keyframes. AdaVGGT spends about 10,600 steps on KITTI 00 alone (about 151 windows × 70). The every-keyframe adapters (`live_fulladapt`) are the budget-matched variant: 58,020 steps on 2,328 keyframes for KITTI 00. On disk they exist only for KITTI 00 and the off-road routes, not for KITTI 01-10.

**The adapter has never seen multi-frame input.** It was trained with `context_kf: 0`, so its global-attention deltas never saw cross-frame attention, which a 60-frame chunk exercises.

**The camera head was never supervised.** Any change in pose is a side effect of the depth-trained deltas.

**The end-of-run adapter is transductive.** On sequences with turn units (00, 02 and 08 have 16-22 each), it has seen keyframes from the whole route. On 03 and 04 all training happens in the first ~20 keyframes, so the adapter is nearly causal. A causal variant needs a re-run with `checkpoint_every_kf > 0`, swapping in checkpoints as the chunk front passes them.

**Resolution differs on KITTI only.** The adapters were trained at 196×518, while VGGT's crop mode gives 518×154. On RELLIS and BotanicGarden (322×518) and M2DGR (392×518), ada-slam's recorded `vggt_hw` equals what crop mode produces: that is my arithmetic from the image sizes, so the off-road arms are resolution-matched for free.

GPU fit decides where each arm runs. The shared 4090 typically has about 16 GB free.

| Workload | Input | Peak GPU memory | Fits the shared 4090? |
|---|---|---|---|
| Frozen or merged VGGT, VGGT-Long, chunk 60 / 90 / 120 | 518×154 | 11.8 / 14.4 / 17.1 GB allocated (14.4 / 15.8 / 18.4 GB reserved) ([Pi-Long](https://github.com/DengKaiCQ/Pi-Long)) | Yes / marginal / no |
| Same, chunk 60 | 196×518 (ada-slam KITTI) | ~13 GB (est.) | Probably |
| Same, chunk 60 / 40 / 30 | 322×518 (RELLIS, BotanicGarden) | ~17.4 / 13.9 / 12.1 GB (est.) | No / tight / yes |
| Same, chunk 60 / 30 | 392×518 (M2DGR) | ~19.7 / 13.2 GB (est.) | No / yes |
| AdaVGGT as published, fp32, 60/30 | ~518×154 | 26.4 GiB allocated, 39.6 GiB reserved, 40.4 GiB device ([AdaVGGT](https://arxiv.org/html/2612.03732)) | No: 48 GB SLURM node |
| AdaVGGT off-road, fp32, 60/30 | 322-392 × 518 | Roughly 2x the KITTI tokens (est.) | Likely not even 48 GB; needs bf16 or 30/15 windows |
| VGGT-Long++ (π3) | 504 px | 13.85 GiB ([VGGT-Long++](https://arxiv.org/html/2611.41137)) | Yes |
| VGGT-Align | 518 px | 12.36 GiB ([AdaVGGT Table 4](https://arxiv.org/html/2612.03732)) | Yes |

The estimates assume activation memory grows linearly with tokens per frame, fitted to the VGGT-Long figures. ada-slam's own wrapper drops the point and track heads and caches only 4 aggregator layers, so it should sit lower.

The arms below are ordered by information per GPU-hour. VGGT-Long runs at about 3 FPS on a 4090: KITTI 00-10 (23,201 frames) took 7,611 s ([VGGT-Bridge](https://arxiv.org/html/2610.06594)). It needs about 50 GiB of scratch disk per 4,500 frames, so write intermediates to `/storage/user/treh` and delete them after exporting the trajectory ([VGGT-Long](https://github.com/DengKaiCQ/VGGT-Long)). AdaVGGT takes about 29 s per window, roughly 6 GPU-hours for all of KITTI, and is deterministic ([AdaVGGT](https://arxiv.org/html/2612.03732)).

| Priority | Arm | KITTI 00-10 | RELLIS 00000/00001/00004, BotanicGarden 1005-01, M2DGR street_01/02 | Hardware, runs |
|---|---|---|---|---|
| **1** | **Pure VGGT**: VGGT-Long, stock VGGT-1B, chunk 60/30, loop closure off *and* on (`loop_enable`). Validate against v2's 26.36 m | All 11 | All 6; chunk 30-40 on the 4090, or 60 on SLURM | 4090; 1 run each (deterministic); ~2 h per KITTI pass |
| **2** | **Ours-FF**: same VGGT-Long settings with the merged `live_ours` adapters s0-s4; `live_fulladapt` where it exists | All 11 × 5 seeds | All 6 × 5 seeds; fulladapt for RELLIS 00000, BotanicGarden, M2DGR s01/s02 | 4090; ~10 h per loop-closure setting on KITTI |
| **3** | **AdaVGGT as published**: raw and adapted, pre- and post-loop, from one job; check against the repo's hard-coded 18.0937 / 6.1540 m | All 11 | — | 48 GB SLURM node; 1 run; ~6 h |
| **4** | **AdaVGGT off-road**: `run_generic` with per-sequence manifests and SAM3 sky masks, plus a small driver calling `post.stitch.stitch` without loop arguments; ground prior on *and* off; bf16 and/or 30/15 windows declared as deviations | — | All 6 | SLURM; 1 run per configuration; ~1 frame/s |
| **5** | **In-repo diagnostic**: a chunk script on `LoRAVGGT.forward(all_frames=True)` (adapter=None vs path) at the adapter's own 196×518, comparing pointmap-IRLS stitching with camera-centre-only Umeyama stitching | 00, 03, 06, 07 | One RELLIS route, street_02 | 4090; separates depth-path from pose-path effects |
| **6** | **Cross-host transplants**: the merged ada-slam checkpoint as AdaVGGT's base (its raw path = Ours-FF under AdaVGGT's protocol; its adapted path = AdaVGGT on top of ours), and AdaVGGT's saved depth-head adapter served as HI-SLAM2's prior | 03, 06, 07, 00 | street_02, RELLIS 00001 | SLURM for AdaVGGT; existing pipeline for HI-SLAM2 |
| 7 | Context rows: VGGT-Long++ with adaptation on/off (π3); VGGT-Align (KITTI only: its road priors assume flat lanes) | All 11 | VGGT-Long++ only | 4090; separate cu118 venv |

**Arms 1 and 2 come first** because they run on the machine already available, they are deterministic apart from the five adapters, and together they give the paired frozen-versus-own-adapter comparison the user asked for, in a pipeline whose frozen numbers can be checked against the authors' own figures and several independent re-runs (24.85-29.41 m). **Arm 3 ranks third** even though it is the named rival: it needs a separate venv (no custom CUDA extensions, so cu130 wheels should work, though this is untested) and a 48 GB node, and its published numbers already exist. Its value is the matched-protocol reproduction and the per-sequence pre-loop values. **Arm 4 carries the novelty**, as the first feed-forward VGGT trajectories, frozen and adapted, on these routes. The ground-prior toggle is mandatory there, because the bottom-30 %-rows plane fit assumes visible, roughly planar ground, which is doubtful in tall grass and under canopy.

**Arms 5 and 6 are the interpretive core.** If Ours-FF moves ATE through the pointmap stitch but not through camera-centre stitching, the adapter acts via depth. If AdaVGGT's adapter does nothing inside HI-SLAM2 while ada-slam's does nothing feed-forward, the KITTI contrast is a host effect, not a recipe effect. Training ada-slam's aggregator LoRA online with AdaVGGT's photometric loss inside the chunk pipeline would be a new method, not a baseline. It would also cost more memory than AdaVGGT, because gradients must pass through the aggregator. It belongs after these arms, on short sub-windows like VGGT-Align's 3 frames at 336 px.

Every arm should be exported to TUM format with the HI-SLAM2 timestamps and scored with the same `evo_ape` Sim(3) command, rather than with AdaVGGT's own evaluator. Report per-sequence values, the mean and Avg*, both before and after loop closure. State the intrinsics source, chunk and overlap, input size, stitch rule and ground-prior setting for each row. AdaVGGT (4 days old) and VGGT-Long++ (6 days old) are unreviewed, and neither has been independently reproduced. Re-check both before submission.

## Conclusion

The literature redraws the comparison ada-slam faces. Published VGGT adaptation works because it repairs what chunked feed-forward pipelines lack, namely consistency between chunks, aided by a road-height scale prior that the AdaVGGT paper never mentions. It does not work by improving per-frame depth, which is what ada-slam's adapter optimises. HI-SLAM2 already delivers better local geometry than any of these pipelines (KITTI 03/04). It loses on KITTI because of long-range scale, which neither a frozen nor an adapted single-frame prior entering through JDSA has been able to fix. The honest framing is therefore that ada-slam adapts the prior of a DROID-style SLAM system for domain shift. Feed-forward pipelines are a different system class: on KITTI they currently dominate, and off-road they are unmeasured.

The two baselines turn that framing into evidence. A merged-checkpoint run answers whether ada-slam's adapter carries any value outside its host. AdaVGGT on the off-road routes answers whether ada-slam's off-road gains survive against the strongest published alternative. If HI-SLAM2 with Ours beats both off-road, the paper has a defensible niche. If feed-forward VGGT wins there too, the contribution shifts from accuracy to the mechanism of SLAM-supervised adaptation, and it is better to learn that now than from a reviewer.
