# Sample selection, replay and anti-forgetting strategies for online / continual / test-time adaptation (dense regression focus, 2019-2026)

Notes compiled 2026-12-04. Facts come from full-text reads (arXiv PDFs, CVF open access, GitHub configs) unless marked as abstract-level. "Ours" means the ada-slam schedule described in the assignment brief: VGGT-1B + LoRA, SLAM dense depth as pseudo-labels, gauge-normalised L1, a domain unit, 7 anchor units, turn-onset units, full replay of anchor and turn keyframes, and loss and reprojection gates. Project facts from the brief carry no URL and appear only under Inferences.

## Q1. Which TTA and continual methods have well-defined sample selection and anti-forgetting mechanisms that transfer to dense depth?

### Takeaway
Three families have explicit, reusable mechanisms:
- **Classification TTA** (EATA, SAR, RoTTA, NOTE, SoTTA, CoTTA, RDumb, PeTTA). These give reliability and redundancy filters, memory banks, EMA teachers and restore or reset rules. Their selection scores are entropy-based, so for a depth regressor they must be re-expressed as loss, uncertainty or consistency.
- **Dense continual TTA** (CoTTA and ViDA on Cityscapes-to-ACDC, SVDP on depth, HAMLET, Li et al. ICRA 2023). These add uncertainty-driven EMA rates, shift-triggered training and pixel-level pseudo-label consistency masks.
- **VO/SLAM online learning** (CoMoDA, CL-SLAM, CoVIO, CoDEPS, Loo et al., GeoRefine, the 2025 LoRA-refiner SLAM paper). These are the closest analogues to ours: replay buffers (uniform, per-environment or diversity-based), motion-based frame skipping, keyframe train/validation splits with early stopping, and online EWC.

None of them uses geometric "event" units such as our turn-onset units. Only CoVIO and CoDEPS do content-aware buffer selection, and both use image-feature diversity.

### Cited Findings

#### A. Classification-born TTA methods (selection and anti-forgetting rules)
- **TENT (ICLR 2021 spotlight).** Minimises prediction entropy online on every batch. It re-estimates normalisation statistics and optimises only channel-wise affine parameters. There is no selection and no anti-forgetting mechanism. — [arXiv 2006.10726](https://arxiv.org/abs/2006.10726); code [DequanWang/tent](https://github.com/DequanWang/tent)
- **TENT run continually collapses on dense prediction.** On Cityscapes-to-ACDC with Segformer-B5 (4 conditions repeated 10 times), TENT-continual averages 52.3 mIoU against 56.7 for the frozen source model. CoTTA reaches 58.6. — [CoTTA, arXiv 2203.13591](https://arxiv.org/abs/2203.13591)
- **MEMO (NeurIPS 2022).** Works on a single test point. It augments the point and adapts all parameters to minimise the entropy of the marginal (augmentation-averaged) output. It reports 1-8 % accuracy gains. Its paper distinguishes continual "online" adaptation from "episodic" adaptation, in which the model is reset after each test batch. — [arXiv 2110.09506](https://arxiv.org/abs/2110.09506); code [zhangmarvin/memo](https://github.com/zhangmarvin/memo)
- **DUA (CVPR 2022).** Continuously adapts only batch-norm statistics, forming a small batch by augmenting each incoming sample. With less than 1 % of the unlabelled target data it is competitive with strong baselines. No gradients are used. — [arXiv 2112.00463](https://arxiv.org/abs/2112.00463); code [jmiemirza/DUA](https://github.com/jmiemirza/DUA)
- **EATA / ETA (ICML 2022). Selection rule:**
  - Reliability: a sample is used only if its entropy E(x) < E0, with E0 = 0.4·ln C (0.4·ln 1000 on ImageNet). It is weighted by 1/exp(E − E0).
  - Non-redundancy: a sample is used only if cos(f(x), m_{t−1}) < ε, where m is a moving average of recent predictions; ε = 0.4 on CIFAR-10 and 0.05 on ImageNet.
  - Backward passes run only for selected samples, and only BN affine parameters are updated.
- **EATA anti-forgetting.** A Fisher (EWC-style) regulariser. The Fisher information is computed once, before adaptation, from 2,000 unlabelled in-distribution samples pseudo-labelled by the source model. β = 1 on CIFAR-10 and 2,000 on ImageNet. — [arXiv 2204.02610](https://arxiv.org/abs/2204.02610); code [mr-eggplant/EATA](https://github.com/mr-eggplant/EATA)
- **SAR (ICLR 2023, notable top 5 %).**
  - Selection: drops samples with entropy ≥ E0 = 0.4·ln 1000, which removes the large, noisy gradients that cause collapse.
  - Loss: minimises the sharpness of the entropy loss with ρ = 0.05.
  - Model Recovery: keeps a moving average e_m of the entropy loss and resets the adapted parameters to the original model when e_m < e0, because a collapsed model produces very small entropy.
  - Setting: adapts GN/LN affine parameters, including at batch size 1. — [arXiv 2302.12400](https://arxiv.org/abs/2302.12400); code [mr-eggplant/SAR](https://github.com/mr-eggplant/SAR)
- **NOTE (NeurIPS 2022).** Targets temporally correlated (non-i.i.d.) streams such as driving. It combines Instance-Aware BN with Prediction-Balanced Reservoir Sampling (PBRS), which simulates an i.i.d. class-balanced stream from a correlated one. Detail is abstract-level only. — [arXiv 2208.05117](https://arxiv.org/abs/2208.05117); code [TaesikGong/NOTE](https://github.com/TaesikGong/NOTE)
- **RoTTA (CVPR 2023).**
  - Memory bank: capacity N = 64, category-balanced.
  - Admission: each candidate gets a heuristic score combining age (timeliness) and normalised entropy (uncertainty), with λt = λu = 1.0. A new sample replaces the highest-score instance of its class only if its own score is lower; otherwise it is discarded.
  - Training: an EMA teacher (ν = 0.001) trains a student on the bank, with time-aware reweighting that favours fresh samples. Only robust-BN affine parameters are trained. — [arXiv 2303.13899](https://arxiv.org/abs/2303.13899); code [BIT-DA/RoTTA](https://github.com/BIT-DA/RoTTA)
- **SoTTA (NeurIPS 2023).** Screens out noisy test samples with "high-confidence uniform-class sampling" into memory. It adds entropy-sharpness minimisation for robustness against large gradients from noisy samples. — [arXiv 2310.10074](https://arxiv.org/abs/2310.10074); code [taeckyung/SoTTA](https://github.com/taeckyung/SoTTA)
- **CoTTA (CVPR 2022).**
  - Pseudo-labels: a weight-averaged EMA teacher. Augmentation-averaged teacher predictions (32 augmentations) are used only when the teacher's confidence is below a threshold p_th.
  - Stochastic restore: after each step, every weight element is reset to its source value with Bernoulli probability p = 0.01.
  - Scope: all trainable parameters are updated.
  - Default CIFAR-10 config: EMA 0.999, restore 0.01, augmentation threshold 0.92. — [arXiv 2203.13591](https://arxiv.org/abs/2203.13591); [CoTTA config](https://github.com/qinenergy/cotta/blob/main/cifar/cfgs/cifar10/cotta.yaml); code [qinenergy/cotta](https://github.com/qinenergy/cotta)
- **ROID (WACV 2024).** Uses certainty and diversity weighting of samples. It continually weight-averages the source and adapted models to keep generalisation and prevent forgetting, and adds prior correction. — [arXiv 2306.00650](https://arxiv.org/abs/2306.00650); code [mariodoebler/test-time-adaptation](https://github.com/mariodoebler/test-time-adaptation)
- **RDumb (2023).** On the 10x-longer Continually Changing Corruptions (CCC) benchmark, all but one state-of-the-art method eventually collapses below a non-adapting model. RDumb is ETA plus a hard reset to the pretrained weights every T = 1,000 steps. T was chosen from {125, 250, 500, 1000, 1500, 2000} on a holdout set. RDumb matches or beats prior state of the art on every benchmark considered. — [arXiv 2306.05401](https://arxiv.org/abs/2306.05401); code [oripress/CCC](https://github.com/oripress/CCC)
- **RDumb++ (arXiv, Jan 2026).** Replaces the fixed reset period with entropy-based and KL-divergence drift scores that trigger adaptive resets. It reports about 3 % absolute accuracy over RDumb on CCC-medium (9 runs of 1M samples). Its ablations say drift-aware resetting is essential to prevent collapse. — [arXiv 2601.15544](https://arxiv.org/abs/2601.15544)
- **PeTTA (NeurIPS 2024).**
  - Collapse sensing: measures divergence as the Mahalanobis distance of class-prototype feature embeddings from the source statistics.
  - Adaptive control: scales the regularisation λt = γ̄t·λ0 and the EMA update rate αt = (1 − γ̄t)·α0 with that divergence.
  - Anchor loss: KL(source prediction ‖ current prediction).
  - It notes that RDumb's reset frequency is hard to pick in practice. — [arXiv 2311.18193](https://arxiv.org/abs/2311.18193); code [hthieu166/petta](https://github.com/hthieu166/petta)
- **DPCore (ICML 2025).** Keeps a coreset of visual prompts. Its dynamic update adjusts an existing prompt for a similar domain or creates a new prompt for a substantially different one. It reports 99 % fewer trainable parameters and 64 % less compute than prior CTTA methods. — [arXiv 2406.10737](https://arxiv.org/abs/2406.10737); code [yunbeizhang/DPCore](https://github.com/yunbeizhang/DPCore)
- **SNAP (NeurIPS 2025).** A sparse-TTA wrapper with a class- and domain-representative memory (CnDRM) and inference-only memory normalisation. Wrapped around five TTA algorithms, it keeps the accuracy drop below 3.3 % at adaptation rates of 1-50 % of incoming batches and cuts latency by up to 93.12 %. — [arXiv 2511.15276](https://arxiv.org/abs/2511.15276); [NeurIPS 2025 poster](https://neurips.cc/virtual/2025/poster/119633); code [chahh9808/snap](https://github.com/chahh9808/snap)
- **Surveys.**
  - Online-TTA survey (IJCV): benchmarking with ViT finds that many OTTA methods depend on large batch sizes, and that optimisation stability matters most at batch size 1. — [arXiv 2310.20199](https://arxiv.org/abs/2310.20199); toolkit [Jo-wang/OTTA_ViT_survey](https://github.com/Jo-wang/OTTA_ViT_survey)
  - Comprehensive TTA survey with a maintained paper list. — [arXiv 2303.15361](https://arxiv.org/abs/2303.15361); [awesome-test-time-adaptation](https://github.com/tim-learn/awesome-test-time-adaptation)

#### B. Dense-prediction continual TTA (segmentation and depth)
- **ViDA (ICLR 2024).**
  - Adapters: injects a low-rank adapter (domain-shared knowledge) and a high-rank adapter (domain-specific knowledge).
  - Teacher and uncertainty: an EMA teacher on augmented inputs; uncertainty U(x) is the spread of m augmented teacher predictions.
  - Homeostatic Knowledge Allotment: if U ≥ Θ = 0.2, λh = 1 + U and λl = 1 − U; otherwise the reverse.
  - Result on Cityscapes-to-ACDC: mean mIoU rises over three rounds (61.1 → 62.2 → 62.3), 3.3 mIoU above CoTTA. — [arXiv 2306.04344](https://arxiv.org/abs/2306.04344); code [Yangsenqiao/vida](https://github.com/Yangsenqiao/vida)
- **SVDP (AAAI 2024).** Places sparse visual prompts (about 0.1 % trainable parameters) on high-uncertainty pixels, using MC-dropout uncertainty from the teacher. Domain Prompt Updating sets a per-sample EMA update rate from the image-level uncertainty. It is evaluated on segmentation CTTA and on depth CTTA (KITTI-to-DrivingStereo). — [arXiv 2303.09792](https://arxiv.org/abs/2303.09792); [project page](https://senqiaoyang.com/project/svdp). No public GitHub repo found under the author's handle.
- **HAMLET (ICCV 2023).**
  - Shift detector: a lightweight domain detector produces a bin-averaged signal, discretised into steps B. A new domain is declared when |ΔB| > z.
  - Least Training: training runs only when a new domain is detected, for L = K_l·|ΔB|/z iterations, with a linearly decaying learning rate.
  - Modular back-propagation (HAMT): limits backward passes to part of the network.
  - Teachers and replay: EMA teacher plus static teacher; source replay buffer filled by rare-class sampling.
  - Result: these strategies give over 5x speed for less than 2.6 mIoU loss, and adaptation runs at about 29 FPS. — [arXiv 2307.15063](https://arxiv.org/abs/2307.15063); code [marcbotet/hamlet](https://github.com/marcbotet/hamlet)
- **Li, Shi, Schiele, Dai, "Test-time Domain Adaptation for Monocular Depth Estimation" (ICRA 2023).** Online adaptation of a supervised depth branch.
  - Pseudo-labels come from a self-supervised branch, median-scaled to the supervised prediction, and from a frozen "regularisation branch" (a copy of the source model).
  - Per-pixel consistency mask: M = [((Ds − γDp)/(γDp))² < σ] with σ = 0.4.
  - The supervised prediction comes from an EMA copy (α = 0.99), trained with a SILog loss.
  - The frozen-source pseudo-label is the stated anti-forgetting mechanism. — [paper PDF](https://malefikus.github.io/data/ICRA2023.pdf); [dblp](https://dblp.org/rec/conf/icra/LiSSD23)
- **Sójka, Masana, Twardowski, Cygert, "Adaptive Monocular Depth Estimation with Masked Image Consistency" (ICML 2025 PUT workshop).** Argues that existing CTTA for depth needs auxiliary source models or adjacent frames. It proposes masked-vs-unmasked prediction consistency with scale alignment. Abstract-level only. — [ICML virtual page](https://icml.cc/virtual/2025/48062)
- **PITTA (arXiv, Nov 2025).** Pose-agnostic TTA for monocular depth, with instance-aware masking of dynamic objects from a panoptic segmenter. Evaluated on DrivingStereo and Waymo. — [arXiv 2511.05055](https://arxiv.org/abs/2511.05055)
- **RobIA (NeurIPS 2025).** CTTA for stereo depth. It routes inputs to frozen experts through a lightweight attention mixture-of-experts, and a PEFT-based teacher provides dense pseudo-supervision that complements sparse handcrafted labels. — [arXiv 2511.10107](https://arxiv.org/abs/2511.10107); code [0ju-un/RobIA](https://github.com/0ju-un/RobIA)
- **Depth completion (adjacent task).**
  - ProxyTTA (2024): single-pass online TTA via a sparse-depth-to-image feature proxy; average improvement 21.1 %. — [arXiv 2402.03312](https://arxiv.org/abs/2402.03312); code [seobbro/TTA-depth-completion](https://github.com/seobbro/TTA-depth-completion)
  - ProtoDepth (CVPR 2025): keeps the pretrained model frozen and learns per-domain prototype sets, chosen at test time by learned domain descriptors; forgetting falls by 52.2 % indoor and 53.2 % outdoor. — [arXiv 2503.12745](https://arxiv.org/abs/2503.12745)
- **MonoDepthCL (WACV 2024).** A rehearsal-based dual-memory method for continual unsupervised monocular depth (CUDE benchmark). It is offline, task-sequential continual learning, not online TTA. — [arXiv 2311.02393](https://arxiv.org/abs/2311.02393); code [NeurAI-Lab/CUDE-MonoDepthCL](https://github.com/NeurAI-Lab/CUDE-MonoDepthCL)

#### C. Online adaptation inside VO / SLAM / stereo pipelines
- **MADNet / MAD++ (CVPR 2019 oral; TPAMI extension).**
  - Each frame updates one network module, sampled from softmax(H).
  - The reward is γ = (loss linearly extrapolated from t−1 and t−2) − (actual loss). Updates: H ← δH, then H[φ] += λγ, with δ = 0.99 and λ = 0.01.
  - MAD++ uses proxy disparities from SGM or Block Matching, filtered by a confidence threshold.
  - The authors "find no evidence of catastrophic forgetting in any experiments". — [arXiv 1810.05424](https://arxiv.org/abs/1810.05424); [arXiv 2007.05233](https://arxiv.org/abs/2007.05233); code [Real-time-self-adaptive-deep-stereo](https://github.com/CVLAB-Unibo/Real-time-self-adaptive-deep-stereo)
- **CoMoDA (WACV 2021).**
  - Batch: the current triplet plus 3 samples drawn at random from a replay buffer. The buffer holds the whole pretraining set (39,810 KITTI samples).
  - Skipping: no update if any neighbouring translation is ≤ 0.2 m.
  - Other settings: BN layers frozen; moving objects masked with YOLOv5 boxes plus auto-masking.
  - Ablation on the KITTI Eigen test set (AbsRel): no adaptation 0.129; naive per-frame baseline 0.266; without the replay buffer 0.164; CoMoDA 0.117 (no rescaling); 0.103 with median rescaling.
  - The replay buffer "stabilizes the adaptation substantially". — [CoMoDA paper (CVF)](https://openaccess.thecvf.com/content/WACV2021/papers/Kuznietsov_CoMoDA_Continuous_Monocular_Depth_Adaptation_Using_Past_Experiences_WACV_2021_paper.pdf); code [Yevkuzn/CoMoDA](https://github.com/Yevkuzn/CoMoDA)
- **Li et al. 2020 (CVPR oral).** Online meta-learning for self-supervised VO with a convLSTM and online feature alignment. — [arXiv 2005.06136](https://arxiv.org/abs/2005.06136)
- **Li et al. 2021 (CVPR).** Bayesian refinement of DepthNet's prior keyframe depth using predicted depth and photometric uncertainties. The optimised depth and pose then serve as pseudo ground truth for online learning. A new keyframe is created when the mean flow of robust correspondences exceeds 30. — [arXiv 2103.15279](https://arxiv.org/abs/2103.15279)
- **Khan et al. 2021, "Towards Continual, Online, Self-Supervised Depth".**
  - Soft task boundaries: D_t is the squared Mahalanobis distance of the current loss from a running mean and standard deviation of past losses.
  - Regulariser: weighted γ·D_t, with parameter importance Ω = |θ_{t−1}|.
  - Replay: a sample enters the fixed-size memory if D_t > 1; replay and online samples are fed with equal probability. — [arXiv 2103.00369](https://arxiv.org/abs/2103.00369)
- **CL-SLAM (ISRR 2022).** A dual network:
  - The expert trains only on online data.
  - The generalizer trains on each online triplet plus one random triplet from each previously seen environment, excluding the current one.
  - Every frame is added to an unbounded replay buffer. The encoders are frozen, with c = 5 update cycles per frame.
  - Frames with driven distance < 0.2 m are skipped.
  - Replay-only (CoMoDA-like) helps retention but adapts worse than the expert. — [arXiv 2203.01578](https://arxiv.org/abs/2203.01578); code [robot-learning-freiburg/CL-SLAM](https://github.com/robot-learning-freiburg/CL-SLAM)
- **CoVIO (2023).**
  - Buffer: fixed size, diversity-based. A triplet is added if its maximum cosine similarity to the buffer (frozen DepthNet encoder features) is < θ = 0.95. When full, the sample with the largest summed similarity to the rest is evicted.
  - Batch: the current triplet plus N uniform samples without replacement, with colour augmentation. Defaults: |B| = 100, batch 3, c = 5; decoders only are updated.
  - Asynchronous variant: a predictor serves every frame while a learner trains and drops frames when it falls behind. Weights are copied to the predictor after a set number of cycles.
  - Ablations (KITTI t_err %): batch 1 (no replay) gives 3.56 / 2.30 on seq 04 / 06, against 2.79 / 1.98 with replay. Diversity buffer at |B| = 100 gives 2.11 vs 2.62 on seq 04, but 2.13 vs 1.75 on seq 06 (worse there). More update cycles lower the error. — [arXiv 2303.10149](https://arxiv.org/abs/2303.10149); [code / project](http://continual-slam.cs.uni-freiburg.de)
- **CoDEPS (RSS 2023).**
  - Buffers: a fixed source buffer filled by rare-class sampling, and a target buffer with cosine-diversity admission and eviction (size 300).
  - Pseudo-labels: from an EMA model (α = 0.99), used "to mitigate ... class collapse".
  - Skipping: the depth loss is dropped when predicted motion is below a threshold.
  - Depth results (Cityscapes → KITTI-360, AbsRel at adapt / held-out / source-retention): online image only 0.27 / 0.33 / 0.57; with target replay 0.19 / 0.15 / 0.44; adding source replay 0.22 / 0.15 / 0.21. — [arXiv 2303.10147](https://arxiv.org/abs/2303.10147); code [robot-learning-freiburg/CoDEPS](https://github.com/robot-learning-freiburg/CoDEPS)
- **Loo et al., "Online Mutual Adaptation of Deep Depth Prediction and Visual SLAM" (2021).**
  - Keyframe split: SLAM (SVO) keyframes are classified as training or validation.
  - Training batch: while not converged, the most recent keyframe plus one random old keyframe. The loss is photometric + sparse SLAM depth + smoothness.
  - Regulariser: an online EWC variant whose Fisher information is consolidated after every batch.
  - Early stopping: validation every m keyframes on the sparse-depth loss, with τ_val = 0.2 and patience n = 3.
  - Ablation (percentage of correct depth): "most recent keyframes only" is worst. Replay plus regularisation is best on 6 of 9 sequences; replay alone is best on ICL/office0, office1 and TUM/seq3. EWC, MAS and SI perform similarly. — [arXiv 2111.04096](https://arxiv.org/abs/2111.04096)
- **GeoRefine (ECCV 2022).**
  - Data: a fixed-size keyframe queue for refinement.
  - Failure handling: the queue is cleared on a SLAM-failure signal.
  - Degenerate cases: refinement is skipped for small camera translation and for (near-)pure rotation, where photometric self-supervision degenerates.
  - Loss: occlusion-aware min-over-neighbours depth consistency.
  - Reported absolute relative depth error goes as low as 5 %. — [arXiv 2205.01656](https://arxiv.org/abs/2205.01656)
- **Pseudo RGB-D (2020).** A self-improving loop: CNN depth feeds RGB-D SLAM, and bundle-adjusted structure and poses feed back through wide-baseline losses in iterative rounds. — [arXiv 2004.10681](https://arxiv.org/abs/2004.10681)
- **"An Online Adaptation Method for Robust Depth Estimation and VO in the Open World" (Apr 2025).** The closest published design to ours.
  - Model: a frozen DepthNet with LoRA-style low-rank "refiners"; rank r = 8 is best.
  - Targets: pseudo-depth densified from ORB-SLAM3 points using semantics.
  - Stop-learning rule: after N = 300 steps, training stops when the variance of the EMA-smoothed loss (smoothing 0.6) over L = 50 steps falls below τ = 0.1. The refiner converges within about 200 steps. — [arXiv 2504.11698](https://arxiv.org/abs/2504.11698)
- **SfM-TTR (2022).** Uses sparse SfM point clouds as test-time supervision to fine-tune the depth encoder, and beats photometric test-time refinement. — [arXiv 2211.13551](https://arxiv.org/abs/2211.13551); code [serizba/SfM-TTR](https://github.com/serizba/SfM-TTR)
- **Online-LoRA (WACV 2025).** Task-free online continual learning for ViTs with LoRA. An online weight regulariser consolidates important parameters, and the training dynamics of the loss are used to detect distribution shifts automatically. This is supervised continual learning, not TTA. — [arXiv 2411.05663](https://arxiv.org/abs/2411.05663)

#### D. Compact catalogue

| Method (year) | Selection rule | Anti-forgetting | Corrupted-label handling | Code |
|---|---|---|---|---|
| TENT (2021) | every batch | none | none | [repo](https://github.com/DequanWang/tent) |
| EATA/ETA (2022) | entropy < 0.4 ln C, cos-redundancy filter | Fisher reg. (EATA) | entropy gate | [repo](https://github.com/mr-eggplant/EATA) |
| SAR (2023) | entropy < E0 | reset when EMA-entropy < e0 | gate + sharpness | [repo](https://github.com/mr-eggplant/SAR) |
| NOTE (2022) | PBRS class-balanced reservoir | memory | IABN | [repo](https://github.com/TaesikGong/NOTE) |
| RoTTA (2023) | bank N = 64, age + uncertainty score | EMA teacher, timeliness weights | uncertainty eviction | [repo](https://github.com/BIT-DA/RoTTA) |
| SoTTA (2023) | high-confidence uniform-class memory | sharpness | confidence screen | [repo](https://github.com/taeckyung/SoTTA) |
| CoTTA (2022) | every batch | EMA 0.999 + restore p = 0.01 | aug-avg when conf < 0.92 | [repo](https://github.com/qinenergy/cotta) |
| RDumb (2023) | every batch (ETA) | reset every 1,000 steps | ETA gate | [repo](https://github.com/oripress/CCC) |
| PeTTA (2024) | every batch | divergence-scaled reg. + anchor loss | prototype divergence | [repo](https://github.com/hthieu166/petta) |
| ViDA (2024) | every batch | low-rank shared adapter + EMA | aug-uncertainty Θ = 0.2 | [repo](https://github.com/Yangsenqiao/vida) |
| SVDP (2024) | every batch, uncertain pixels | EMA, uncertainty-adaptive rate | MC-dropout | [page](https://senqiaoyang.com/project/svdp) |
| HAMLET (2023) | only on detected shift | EMA + static teacher, source buffer | n/a | [repo](https://github.com/marcbotet/hamlet) |
| Li ICRA'23 (depth) | every frame | frozen-source branch + EMA 0.99 | pixel mask σ = 0.4 | [pdf](https://malefikus.github.io/data/ICRA2023.pdf) |
| MAD/MAD++ (2019/21) | every frame, one module (reward) | none needed | confidence-filtered proxies | [repo](https://github.com/CVLAB-Unibo/Real-time-self-adaptive-deep-stereo) |
| CoMoDA (2021) | skip if t ≤ 0.2 m | +3 random replay from pretrain set | motion masks | [repo](https://github.com/Yevkuzn/CoMoDA) |
| CL-SLAM (2022) | skip if < 0.2 m | generalizer: 1 random/past env | none | [repo](https://github.com/robot-learning-freiburg/CL-SLAM) |
| CoVIO (2023) | every frame; buffer admits if cos < 0.95 | diversity buffer (100), 2 replays | none | [site](http://continual-slam.cs.uni-freiburg.de) |
| CoDEPS (2023) | every frame; diversity target buffer | source RCS buffer + EMA 0.99 | EMA vs class collapse | [repo](https://github.com/robot-learning-freiburg/CoDEPS) |
| Loo et al. (2021) | SLAM keyframes; early stop | 1 random old kf + online EWC | validation kfs | none found |
| LoRA-refiner SLAM (2025) | until loss variance < τ | frozen base + LoRA | n/a | none found |
| Khan et al. (2021) | store if loss Mahalanobis D_t > 1 | |θ|-importance reg. | n/a | none found |

### Inferences
- **Selection scores need translating for our depth regressor.** Entropy has no direct analogue for a depth regressor trained with L1 against SLAM targets. The transferable signals are:
  - the per-keyframe loss against the target (our loss gate already does this, as SAR and EATA do with entropy);
  - prediction variance under augmentation or MC-dropout (CoTTA, ViDA, SVDP);
  - teacher-vs-target or source-vs-target pixel disagreement (Li ICRA'23);
  - multi-view or reprojection consistency (our reprojection gate; GeoRefine).
- **BN-statistics methods do not transfer.** TENT, DUA, NOTE's IABN and RoTTA's robust BN act on batch-norm layers, while VGGT is a ViT-style LayerNorm model. Only their selection or memory components are reusable (based on the cited methods' BN dependence; VGGT architecture from general knowledge).
- **Class balancing needs a regression stratum.** In RoTTA, NOTE and SoTTA it could become motion type (straight vs turn), depth-range bins or appearance clusters. A "turn-balanced memory" is close to what our turn units do implicitly.
- **Methods closest to our setting** (SLAM-derived pseudo-depth plus LoRA or partial fine-tuning, online) are Loo et al. 2021, the 2025 LoRA-refiner paper, Li et al. 2021 and GeoRefine. None reports an anchor-style fixed early replay set; all use either recent-plus-random replay or adapt-then-stop.
- **Our "every anchor/turn unit replays all earlier anchor/turn keyframes" is a growing, event-selected buffer.** The literature's closest analogues are CL-SLAM's unbounded buffer (random per environment) and CoVIO/CoDEPS's fixed diversity buffer.

### Gaps
- NOTE's PBRS and SoTTA's sampling details were taken from abstracts, not full text.
- No full text was read for the Sójka et al. ICML 2025 workshop paper; OpenReview blocked automated access.
- No code was found for Loo et al., the 2025 LoRA-refiner SLAM paper, or SVDP.
- The CoVIO project site was not opened; its GitHub repo name was not found under robot-learning-freiburg.
- No published CTTA method was found that adapts a large feed-forward 3D foundation model (VGGT, DUSt3R/MASt3R family) online on SLAM targets with an explicit replay policy. The closest is CAPA (Feb 2026), which adapts 3D foundation models for depth completion via parameter-efficient TTO ([arXiv 2602.14751](https://arxiv.org/abs/2602.14751)); its selection and replay details were not read.

## Q2. Which mechanisms specifically address self-training collapse on degraded pseudo-labels (confidence gating, teacher-student, restore-to-source)?

### Takeaway
Five families of countermeasures:
- **Reliability gating:** drop high-loss or high-uncertainty samples or pixels (EATA, SAR, SoTTA, CoTTA, Li ICRA'23, MAD++).
- **Teacher-student with a slow EMA teacher:** CoTTA, RoTTA, ViDA, SVDP, CoDEPS, Li ICRA'23, HAMLET.
- **Explicit pull-back to the source:** stochastic restore (CoTTA), hard resets periodic or triggered (RDumb, RDumb++, SAR recovery), source/adapted weight averaging (ROID), Fisher or EWC anchors (EATA, Loo), anchor KL to source predictions (PeTTA), frozen-source pseudo-labels (Li ICRA'23).
- **Collapse sensing:** low running entropy (SAR), drift scores (RDumb++), prototype divergence (PeTTA), loss-distribution Mahalanobis distance (Khan; Online-LoRA uses loss dynamics).
- **Geometric validity checks in SLAM pipelines:** motion thresholds, pure-rotation skip, SLAM-failure queue flush.

RDumb's long-horizon benchmark shows that most regularisation-based defences still collapse eventually. Periodic or triggered resets are the most robust simple fix.

### Cited Findings
- **Confidence / reliability gating.**
  - EATA keeps samples with entropy < 0.4·ln C and down-weights near-threshold ones. — [arXiv 2204.02610](https://arxiv.org/abs/2204.02610)
  - SAR shows that samples with large gradients cause collapse, approximates them by high entropy and filters them with the same E0. — [arXiv 2302.12400](https://arxiv.org/abs/2302.12400)
  - SoTTA screens noisy samples with high-confidence uniform-class sampling. — [arXiv 2310.10074](https://arxiv.org/abs/2310.10074)
- **Pixel-level pseudo-label consistency for depth.** Li et al. (ICRA 2023) mask target pixels where the relative squared difference between the adapted prediction and a (median-aligned) pseudo-label exceeds σ = 0.4. They state this "filter[s] out erroneous pixels in the pseudo labels". — [ICRA 2023 PDF](https://malefikus.github.io/data/ICRA2023.pdf)
- **Confidence-filtered proxy labels for stereo.** MAD++ filters SGM/BM proxy disparities with a confidence threshold before using them as targets. — [arXiv 2007.05233](https://arxiv.org/abs/2007.05233)
- **EMA teachers.**
  - CoTTA's EMA teacher (0.999) and augmentation averaging "reduce error accumulation". — [arXiv 2203.13591](https://arxiv.org/abs/2203.13591); [config](https://github.com/qinenergy/cotta/blob/main/cifar/cfgs/cifar10/cotta.yaml)
  - CoDEPS uses an EMA model (α = 0.99) "to mitigate the decline in performance commonly associated with self-iterative training on predicted pseudo-labels, often resulting in class collapse". — [arXiv 2303.10147](https://arxiv.org/abs/2303.10147)
  - Li ICRA'23 uses EMA α = 0.99 for depth. — [PDF](https://malefikus.github.io/data/ICRA2023.pdf)
  - RoTTA uses a teacher with ν = 0.001. — [arXiv 2303.13899](https://arxiv.org/abs/2303.13899)
  - HAMLET combines an EMA teacher with a static (frozen) teacher. — [arXiv 2307.15063](https://arxiv.org/abs/2307.15063)
- **Uncertainty-adaptive teacher update.**
  - SVDP sets each sample's EMA rate from image-level MC-dropout uncertainty. — [arXiv 2303.09792](https://arxiv.org/abs/2303.09792)
  - ViDA re-weights domain-specific vs domain-shared adapters by augmentation uncertainty (Θ = 0.2). — [arXiv 2306.04344](https://arxiv.org/abs/2306.04344)
- **Stochastic restore.** CoTTA resets each weight element to its source value with p = 0.01 per step, "explicitly" restoring source knowledge to avoid forgetting. — [arXiv 2203.13591](https://arxiv.org/abs/2203.13591)
- **Hard resets.**
  - RDumb resets every 1,000 steps and matches or beats the then state of the art. — [arXiv 2306.05401](https://arxiv.org/abs/2306.05401)
  - SAR resets when the moving-average entropy drops below e0, because collapsed models output very low entropy. — [arXiv 2302.12400](https://arxiv.org/abs/2302.12400)
  - RDumb++ triggers resets from entropy or KL drift scores and gains about 3 % over RDumb. — [arXiv 2601.15544](https://arxiv.org/abs/2601.15544)
- **Weight-space anchoring.**
  - ROID continually weight-averages the source and adapted models. — [arXiv 2306.00650](https://arxiv.org/abs/2306.00650)
  - EATA adds a Fisher regulariser computed from source-model pseudo-labels. — [arXiv 2204.02610](https://arxiv.org/abs/2204.02610)
  - Loo et al. use an online EWC whose Fisher is consolidated after each batch. — [arXiv 2111.04096](https://arxiv.org/abs/2111.04096)
  - Khan et al. scale an |θ|-importance regulariser by a loss-surprise score D_t. — [arXiv 2103.00369](https://arxiv.org/abs/2103.00369)
- **Prediction-space anchoring with collapse sensing.** PeTTA computes a divergence score from feature-prototype Mahalanobis distances to the source. It increases regularisation and lowers the EMA update rate as divergence grows, and adds an anchor loss equal to KL(source prediction ‖ current). — [arXiv 2311.18193](https://arxiv.org/abs/2311.18193)
- **Long-horizon defences fail without resets.** On CCC, all but one evaluated state-of-the-art TTA method, including methods designed against collapse, ends up below a non-adapting model. — [arXiv 2306.05401](https://arxiv.org/abs/2306.05401)
- **Per-frame stream adaptation alone degrades depth.**
  - CoMoDA's naive per-frame baseline doubles AbsRel (0.129 → 0.266); replay is the "crucial element". — [CoMoDA](https://openaccess.thecvf.com/content/WACV2021/papers/Kuznietsov_CoMoDA_Continuous_Monocular_Depth_Adaptation_Using_Past_Experiences_WACV_2021_paper.pdf)
  - CoDEPS's online-image-only setting has the worst source retention (AbsRel 0.57 vs 0.21 with source replay). — [arXiv 2303.10147](https://arxiv.org/abs/2303.10147)
- **Geometry-based detection of bad targets in SLAM pipelines.**
  - GeoRefine clears its keyframe queue on SLAM failure and skips low-translation and pure-rotation cases, both degenerate for self-supervision. — [arXiv 2205.01656](https://arxiv.org/abs/2205.01656)
  - CoMoDA, CL-SLAM and CoVIO skip updates when translation is ≤ 0.2 m. — [CoMoDA](https://openaccess.thecvf.com/content/WACV2021/papers/Kuznietsov_CoMoDA_Continuous_Monocular_Depth_Adaptation_Using_Past_Experiences_WACV_2021_paper.pdf); [CL-SLAM](https://arxiv.org/abs/2203.01578); [CoVIO](https://arxiv.org/abs/2303.10149)
  - Loo et al. validate on held-out keyframes against sparse SLAM depth and stop fine-tuning once validation error stays below τ. — [arXiv 2111.04096](https://arxiv.org/abs/2111.04096)
- **Dynamic-object masking** removes a common source of corrupted photometric or pseudo targets: CoMoDA uses YOLO boxes, PITTA uses instance masks. — [CoMoDA](https://openaccess.thecvf.com/content/WACV2021/papers/Kuznietsov_CoMoDA_Continuous_Monocular_Depth_Adaptation_Using_Past_Experiences_WACV_2021_paper.pdf); [arXiv 2511.05055](https://arxiv.org/abs/2511.05055)

### Inferences
- **Our feedback loop is tighter than any studied in TTA.** Classification TTA collapse is driven by the model's own predictions; ours runs model → SLAM → targets → model. Two mechanisms break the loop directly:
  - Serve an EMA teacher (CoTTA, Li ICRA'23) or the frozen source (HAMLET's static teacher, Li's regularisation branch) to SLAM, while the student trains on SLAM targets.
  - Compute targets for a keyframe only after SLAM has used a slow or frozen prior for it.

  Neither changes our selection schedule, so both are clean add-on baselines.
- **SAR's collapse signal may invert for us.** SAR flags collapse when the loss is very low. If SLAM simply follows the prior, the L1 between prior and SLAM depth can also become very low (self-consistency) while ATE grows. A SAR-style "suspiciously low loss" trigger, or a PeTTA-style divergence from the frozen source prediction, should be tested as a collapse detector alongside our high-loss gate and unit-level breaker.
- **Our anchor replay is a data-space anchor** (old keyframes with their targets). CoTTA restore, ROID weight averaging, EATA/Loo Fisher and PeTTA's KL-to-source are parameter- or prediction-space anchors. These are independent axes: a fair question is whether a parameter-space anchor can replace anchor-keyframe replay.
- **Li ICRA'23's per-pixel mask is the closest literature analogue to our reprojection gate,** but it operates per pixel against a frozen-source or EMA prediction rather than per keyframe against neighbouring keyframes.

### Gaps
- No paper was found that analyses collapse of a monocular-depth prior adapted on SLAM depth that the same prior produced (a closed loop), or that proposes a detector for it. Pseudo RGB-D, Loo et al. and the 2025 LoRA-refiner paper are closed-loop but do not report collapse analyses in the parts read.
- RDumb's evidence is on classification (CCC); no long-horizon reset study for depth or SLAM was found.

## Q3. What evidence exists that sparse or selected updates beat updating on every frame?

### Takeaway
Evidence that filtered updates beat updating on everything is solid in classification TTA. EATA/ETA uses about half the backward passes of TENT and has lower error on all 15 ImageNet-C corruptions; SAR and SoTTA show that removing unreliable samples prevents collapse. In depth and VO, "stream-only, every frame" is clearly worse than adding replay (CoMoDA, CoDEPS, Loo et al.), and degenerate frames (static, pure rotation) should be skipped.

Temporal sparsity itself (adapting on a subset of time steps) is mostly shown to be near-lossless (SNAP at 1-50 % of batches, HAMLET's shift-triggered training, DUA on less than 1 % of data), not better. One study (Alfarra et al.) finds that methods forced to skip samples lose accuracy. Adapt-then-stop (Loo et al., the 2025 LoRA-refiner paper) and periodic resets (RDumb) are the strongest published hints that less accumulated adaptation can be better.

### Cited Findings
- **EATA/ETA vs TENT (ImageNet-C, ResNet-50).** TENT runs 50,000 backward passes; ETA runs 26,031 and EATA 25,150. Error is lower for ETA on every corruption, e.g. Gaussian noise 71.6 % (TENT) vs 64.9 % (ETA) and contrast 74.9 % vs 55.0 %. — [arXiv 2204.02610](https://arxiv.org/abs/2204.02610)
- **SAR.** Filtering high-entropy (large-gradient) samples plus sharpness-aware updates stabilises TTA in "wild" settings: batch size 1, mixed shifts, label imbalance. — [arXiv 2302.12400](https://arxiv.org/abs/2302.12400)
- **SNAP.** Adapting on only 1-50 % of incoming batches costs less than 3.3 % accuracy across five TTA algorithms and remains competitive at 1 %. — [arXiv 2511.15276](https://arxiv.org/abs/2511.15276)
- **HAMLET.** Training only when the domain detector fires gives over 5x speed for less than 2.6 mIoU loss. — [arXiv 2307.15063](https://arxiv.org/abs/2307.15063)
- **DUA.** Fewer than 1 % of target samples suffice for competitive BN-statistic adaptation. — [arXiv 2112.00463](https://arxiv.org/abs/2112.00463)
- **Counter-evidence (Alfarra et al., ICML 2024).** When slower methods must skip stream samples, simple fast methods win; for example SHOT (2020) beats SAR (2023). For a given method, fewer adapted samples hurt. — [arXiv 2304.04795](https://arxiv.org/abs/2304.04795)
- **RDumb.** Resetting to the pretrained model every 1,000 steps (discarding accumulated adaptation) matches or beats continuously adapting state-of-the-art methods on all benchmarks considered. — [arXiv 2306.05401](https://arxiv.org/abs/2306.05401)
- **CoMoDA.** Per-frame adaptation on the stream alone is harmful (AbsRel 0.129 → 0.266, or 0.164 with motion handling). Adding 3 replayed samples per step gives 0.117. Static frames (≤ 0.2 m) are skipped. — [CoMoDA](https://openaccess.thecvf.com/content/WACV2021/papers/Kuznietsov_CoMoDA_Continuous_Monocular_Depth_Adaptation_Using_Past_Experiences_WACV_2021_paper.pdf)
- **CoVIO.** Replay lowers translation error (seq 04: 3.56 → 2.79; seq 06: 2.30 → 1.98). The diversity-selected buffer helps on seq 04 (2.62 → 2.11) but hurts on seq 06 (1.75 → 2.13), so diversity selection is not uniformly better than plain FIFO-like admission. More update cycles per frame lower the error (seq 04: 3.13 with c = 1 vs 2.11 with c = 5). — [arXiv 2303.10149](https://arxiv.org/abs/2303.10149)
- **Loo et al.** Training on the most recent keyframes only gives the worst depth accuracy. Adding one random old keyframe plus EWC improves it on most sequences. Fine-tuning stops once held-out keyframes validate below τ. — [arXiv 2111.04096](https://arxiv.org/abs/2111.04096)
- **2025 LoRA-refiner SLAM paper.** Stops online learning once the smoothed loss variance falls below τ (after at least 300 steps). The refiner converges within about 200 steps, i.e. adaptation is front-loaded and then frozen. — [arXiv 2504.11698](https://arxiv.org/abs/2504.11698)
- **CL-SLAM.** The per-frame expert adapts better than the replay-only generalizer on new environments; replay helps on revisits. Continual stream training is good for plasticity and weak for retention. — [arXiv 2203.01578](https://arxiv.org/abs/2203.01578)
- **MAD/MAD++.** Updating one sampled sub-module per frame keeps most of the accuracy of full back-propagation at a fraction of the cost. This is sparsity in parameters, not in time. — [arXiv 1810.05424](https://arxiv.org/abs/1810.05424)

### Inferences
- Our finding that training on every 20-30th keyframe beats training on every keyframe (from the brief) is stronger than most published results. The literature mostly reports parity under sparsity, not gains. The likely mechanism, consistent with RDumb and CoMoDA, is fewer opportunities to absorb corrupted, temporally correlated targets rather than a better choice of samples. A random-rate control (SNAP-style random X % of keyframes) at matched gradient-step budget would separate "how many" from "which".
- "Adapt early, then stop" (Loo et al.; the 2025 LoRA-refiner paper) is close to our prefix-adaptation baseline but uses a convergence criterion rather than a fixed prefix. It is a natural principled variant of that baseline.

### Gaps
- No head-to-head was found, in depth, VO or SLAM, of temporal subsampling (every k-th frame or keyframe) against every-frame adaptation at matched compute. CoVIO and CL-SLAM vary update cycles, not frame rate.
- SNAP and HAMLET are classification and segmentation results; transfer to depth regression is unverified.

## Q4. Which would be the most informative extra baselines for our schedule, and how hard is each to implement in an online PyTorch LoRA training loop?

### Takeaway
Five baselines are both cheap and diagnostic, each targeting a distinct claim of our schedule (all inferred from the cited mechanisms):
- **Random-rate sparse adaptation** (SNAP/Alfarra-style): tests whether placement matters or only rate.
- **Uniform-random replay** (CoMoDA / CL-SLAM / Loo): tests whether anchors and turn units beat any replay.
- **CoVIO-style diversity buffer:** tests whether event-based selection beats content-diversity selection.
- **CoTTA-style EMA-teacher serving plus stochastic restore to the frozen source:** tests a weight-space alternative to data-space anchors and breaks the SLAM feedback loop.
- **RDumb / SAR-style resets:** test whether long-run accumulated adaptation is worth anything.

Second tier: EATA-style reliability + redundancy selection with a Fisher anchor; Loo et al. or the 2025 stop-learning rule as a principled prefix baseline; Li ICRA'23 pixel masks against a frozen source; HAMLET-style shift-triggered units (appearance trigger vs our geometric turn trigger). Architecture-changing methods (ViDA dual adapters, SVDP prompts, DPCore/ProtoDepth coresets, MAD module sampling) are not schedule-only baselines and cost much more.

### Cited Findings
Settings to reproduce, from the sources:
- Random sparse adaptation rates of 1-50 % of batches. — [SNAP](https://arxiv.org/abs/2511.15276); [SNAP code (adaptation-rate flag)](https://github.com/chahh9808/snap)
- Uniform replay: current + 3 random past samples per step (CoMoDA); current + 1 random old keyframe (Loo et al.); current + 1 random triplet per previous environment (CL-SLAM). — [CoMoDA](https://openaccess.thecvf.com/content/WACV2021/papers/Kuznietsov_CoMoDA_Continuous_Monocular_Depth_Adaptation_Using_Past_Experiences_WACV_2021_paper.pdf); [Loo et al.](https://arxiv.org/abs/2111.04096); [CL-SLAM](https://arxiv.org/abs/2203.01578)
- Diversity buffer: admit if max cosine similarity of frozen-encoder features < 0.95; evict the sample with maximal summed similarity; |B| = 100; batch = current + 2 uniform replays; c = 5 steps; colour-augment replays. — [CoVIO](https://arxiv.org/abs/2303.10149)
- EMA teacher 0.999, restore probability 0.01, augmentation-averaged pseudo-labels below confidence 0.92. — [CoTTA config](https://github.com/qinenergy/cotta/blob/main/cifar/cfgs/cifar10/cotta.yaml); [CoTTA](https://arxiv.org/abs/2203.13591)
- Reset period T = 1,000 steps, tuned on a holdout grid of 125-2,000. — [RDumb](https://arxiv.org/abs/2306.05401)
- Reset when the moving-average loss falls below e0. — [SAR](https://arxiv.org/abs/2302.12400)
- Drift-triggered resets. — [RDumb++](https://arxiv.org/abs/2601.15544)
- Reliability threshold E0 with weight 1/exp(E − E0); redundancy filter cos(pred, moving-average pred) < ε; Fisher from source pseudo-labels on 2,000 samples. — [EATA](https://arxiv.org/abs/2204.02610)
- Early stopping: validation every m keyframes on sparse SLAM depth, τ_val = 0.2, patience 3; online EWC. — [Loo et al.](https://arxiv.org/abs/2111.04096)
- Stop-learning: N = 300, L = 50, τ = 0.1, loss EMA 0.6, LoRA rank 8. — [arXiv 2504.11698](https://arxiv.org/abs/2504.11698)
- Pixel mask ((Ds − γDp)/(γDp))² < 0.4, frozen-source regularisation branch, EMA 0.99. — [Li ICRA'23](https://malefikus.github.io/data/ICRA2023.pdf)
- Shift trigger: discretised detector signal with jump threshold z; iterations L = K_l·|ΔB|/z; linearly decayed learning rate. — [HAMLET](https://arxiv.org/abs/2307.15063)
- Memory bank N = 64 with age + uncertainty admission score and timeliness-weighted loss. — [RoTTA](https://arxiv.org/abs/2303.13899)
- Loss-surprise trigger: store a sample or raise regularisation when the squared Mahalanobis distance of the loss from its running mean and std exceeds 1. — [Khan et al.](https://arxiv.org/abs/2103.00369)
- Divergence-scaled regularisation and KL-to-source anchor loss. — [PeTTA](https://arxiv.org/abs/2311.18193)
- Source/adapted weight averaging. — [ROID](https://arxiv.org/abs/2306.00650)

### Inferences
Baseline designs. Keep fixed: VGGT-1B + LoRA, SLAM target generation, gauge normalisation, L1 loss, optimiser, learning rate, steps per unit. Change only which keyframes train, what is replayed, and how drift is controlled. Wherever possible, **match the total number of gradient steps (or keyframe-visits) to our schedule**, since sparse-vs-dense comparisons are otherwise confounded by compute (cf. [Alfarra et al.](https://arxiv.org/abs/2304.04795)). Effort is a rough estimate for an existing online LoRA loop.

| # | Baseline (source) | Replaces in our schedule | What it tests | Effort |
|---|---|---|---|---|
| 1 | **Random-rate** (SNAP / Alfarra) | Anchor and turn placement → train on a random X % of keyframes (e.g. 3-5 %, matching our unit count), several seeds, same replay rule | Is placement a lottery (as our memory notes suggest) or does event placement add value? Gives a variance estimate for free | Trivial (~10 lines): Bernoulli draw per keyframe with a seeded RNG |
| 2 | **Uniform-random replay** (CoMoDA / Loo / CL-SLAM) | Anchor + turn replay set → every trained keyframe replays K uniform random earlier keyframes (K = 1-3) | Does keeping *specific* early anchors in every update matter, or is any replay enough? | Trivial-small: keep a list of past keyframe IDs and targets; sample K |
| 3 | **Diversity buffer** (CoVIO / CoDEPS) | Anchor and turn selection → fixed-size buffer (e.g. 10-100) admitting keyframes whose max cosine similarity of frozen VGGT features (pooled tokens with LoRA disabled) is < θ; evict the most redundant; train current + N replays every k-th keyframe | Content diversity vs geometric events as the selection signal | Small (~60-100 lines): pooled features already come from the forward pass; O(|B|²) similarity matrix is trivial at |B| ≤ 100 |
| 4 | **EMA-teacher serving + stochastic restore** (CoTTA; Li ICRA'23) | Our unit replay is kept or dropped (two arms). SLAM receives depth from an EMA copy of the LoRA weights (decay ~0.99-0.999); after each step each LoRA element is restored to init with p = 0.01 | Can a weight-space anchor replace data-space anchors, and does decoupling SLAM from the student stop the feedback collapse? | Small (~40 lines): EMA copy of LoRA tensors; Bernoulli mask on LoRA A/B. Restoring B entries to 0 restores the source map for that rank component |
| 5 | **Periodic / triggered reset** (RDumb; SAR; RDumb++) | Accumulating adapter → reset LoRA to init every T keyframes (T grid around our route lengths), or when a drift score fires (loss far below its running mean, or adapted-vs-frozen depth divergence) | Is long-run accumulation useful, or only recent adaptation? Directly probes the street_02-type collapse | Trivial (periodic, ~10 lines); small (triggered, ~40 lines) |
| 6 | **EATA-style selection + Fisher anchor** (EATA) | Our loss gate → reliability weight exp(−(L − L0)) with L < L0, plus a redundancy filter on predicted-depth or feature moving average; Fisher from the domain-unit keyframes as the regulariser instead of anchor replay | Weighted reliability + redundancy + parameter anchor vs our hard gates + data anchors | Small-medium (~80-120 lines): diagonal Fisher over LoRA parameters only is cheap |
| 7 | **Adapt-then-stop** (Loo et al.; arXiv 2504.11698) | Fixed prefix → adapt on every (or every k-th) keyframe with uniform replay until a convergence test passes (loss-variance < τ, or held-out-keyframe L1 vs SLAM depth < τ for 3 checks), then freeze | A principled version of our prefix baseline; tests whether "domain + anchors" is just a well-timed stop | Small (~50 lines); online EWC optional (+40 lines) |
| 8 | **Pixel-consistency mask vs frozen source** (Li ICRA'23) | Keyframe-level reprojection gate → per-pixel mask where (D_target − D_frozen)² / D_frozen² > σ after gauge alignment | Pixel-level vs keyframe-level target rejection | Small (~30 lines): needs one extra frozen forward pass (LoRA disabled) per trained keyframe |
| 9 | **Shift-triggered units** (HAMLET; Khan; Online-LoRA) | Turn detector → trigger a unit when an appearance or loss-surprise signal jumps (discretised feature distance to the running mean, or loss Mahalanobis > threshold), iterations ∝ jump size | Geometric (turn) trigger vs appearance or loss trigger | Medium (~100-150 lines plus threshold tuning) |
| 10 | **RoTTA-style memory bank** (RoTTA / NOTE) | Growing anchor+turn replay set → fixed bank (e.g. 32-64) with an age + uncertainty admission score, stratified by motion type (straight / turn) instead of class; timeliness-weighted replay loss | A bounded, freshness-aware memory vs our unbounded anchor+turn memory | Medium (~120 lines); needs an uncertainty proxy (e.g. LoRA-on vs LoRA-off disagreement) |

Not recommended as schedule baselines, because they change the architecture and confound the comparison: ViDA (two adapters plus HKA), SVDP (pixel prompts), DPCore/ProtoDepth (prompt or prototype coresets per domain), MAD (module sampling). They could become a separate "architecture" ablation later.

Further notes:
- **Priority order for information per GPU-hour: 1 → 2 → 5 → 4 → 3 → 7**, then 6, 8, 9, 10.
  - Baselines 1, 2 and 5 are near-zero code and answer whether gains come from placement, from anchors, or from not accumulating.
  - Baseline 4 is the main literature answer to self-training collapse.
  - Baseline 3 is the main literature answer to "which samples".
- **Adapting runs are not repeatable** (from project memory), so each arm needs at least 2-3 runs. Baselines 1 and 3 are especially seed- or phase-sensitive and need seed sweeps.
- **Target staleness affects every replay baseline.** In our pipeline, SLAM depth for an old keyframe can change after later bundle adjustment or loop closure. Decide whether replay uses the target stored at insertion time (as CoVIO, CoMoDA and CL-SLAM store raw data) or re-queries current SLAM depth. Keep that choice identical to our schedule's.

### Gaps
- None of the cited methods reports results with a ViT foundation model plus LoRA trained on SLAM-derived dense depth, so the hyperparameters (EMA decay, restore probability, reset period, similarity threshold) are taken from classification, segmentation or small-CNN depth and will need short sweeps.
- No published comparison of "event-triggered" (turn) vs "diversity-triggered" vs "loss-triggered" replay selection for depth or SLAM was found, so baselines 3 and 9 would be new evidence rather than reproductions.
- Effort estimates are engineering judgement, not measured.
