# Woodland robots, not vineyard drones, extend ada-slam's wins

The two best additions are **BotanicGarden** and **M2UD's campus, park and rural sequences**. Both are ground-robot datasets that reproduce the conditions of ada-slam's two wins: a slow robot, terrain VGGT never trained on, 0.5-2 km daylight routes with corners for the turn detector, and GT far more accurate than the ATE differences being measured. BotanicGarden is an SJTU robot in woods, riversides and trails. It has a global-shutter colour camera and TLS-map ground truth checked to 0.6-2.3 cm. M2UD is a Chinese six-wheel robot on campus, park and rural routes, with a global-shutter RealSense colour camera and RTK GT. Monocular DSO already drifts 32-39 m on it. The WUR item at edepot.wur.nl/691876 is **GrapeSLAM**, a 40.4 GB CC BY 4.0 set of 24 hand-flown DJI Phantom 4 RTK videos shot 1-3 m above vineyard rows. Most clips are roughly 50 m straight passes with no camera calibration and RTK synced from log timestamps only. It cannot show the turn-scale effect ada-slam exploits, so it is at most a short domain-shift check. **MARS-LVIG** is the best aerial option and the strongest novelty play: public RTK, 1.8-7.1 km flights, and fresh 2026 DROID and VGGT-SLAM baselines with mean horizontal drift of 2-3 % and up to 6.4 % per sequence. But nadir imagery at 80-130 m is a depth regime this project has never tested, and its longest routes run 3-5x longer than any run so far. Driving datasets (4Seasons, Boreas, Oxford RobotCar) mostly replay the KITTI null. None of the top candidates is on the CVAI mirror. The zero-download options are the unused RELLIS-3D sequences in the local images.zip, the local MultiFly aerial set (dense revisits, unclear publication rights) and in-domain controls. If M2UD's bags cannot be obtained, **CitrusFarm** is the fallback second dataset: CC BY-SA, on AWS, with downloads split by sensor.

## Update 2026-11-21: calibration filter

Datasets that release no camera calibration (intrinsics) are dropped. Each remaining candidate was checked against its own release pages:

| Dataset | Calibration released | Where |
|---|---|---|
| BotanicGarden | Yes: pinhole intrinsics + distortion (verified values) | GitHub `calib/camera_intrinsics/dalsa_rgb0.yaml` |
| M2UD | Yes: intrinsics, distortion, LiDAR-camera extrinsics (verified values) | GitHub `calibration/6wheel-outdoor.yaml` |
| MARS-LVIG | Yes: per-sequence intrinsics + distortion (verified values) | UAVScenes `calibration_results.py` (the MARS site only describes it) |
| CitrusFarm | Yes: Kalibr intrinsics + distortion (verified values) | `Calibration/results/01-multi-cam-result.yaml` |
| Rosario v2 | Yes: Kalibr | release calibration folder (values read from the paper appendix) |
| FusionPortableV2 | Yes (files not opened) | `fusionportable/calibration_files/20230426_calib` (UGV) |
| MCD | Yes (YAMLs not opened) | Download page, per sensor suite |
| FoMo | Yes | `calib/` folder per recording |
| GEODE | Yes (alpha device verified) | GitHub `cali/alpha_config.yaml` |
| MUN-FRL | Bell 412 only; the DJI M600 sequences have none | readthedocs Calibration page |
| MultiFly (local) | Yes | local `calibration.json` |
| Boreas, 4Seasons | Yes (files not opened) | per-sequence `calib/`; `calibration.zip` |
| **GrapeSLAM (WUR)** and its 2024 sister set | **No - dropped** | neither paper nor Zenodo release has intrinsics |

Unverified, so treat as dropped until checked: MAgro (camera model not found) and TEMPO-VINE (release unclear). The ranking below is otherwise unchanged; the GrapeSLAM section is kept for the record only.

## Every win so far came from a slow robot on unfamiliar ground

The project's record sorts cleanly. Adaptation improved ATE on two datasets:
- RELLIS-3D, an off-road Warthog;
- M2DGR street_01 and street_02, a campus ground robot on 752 m and 1,485 m routes with four and two sharp corners and essentially no revisits ([local SEQUENCES.md](file:///storage/user/treh/data/M2DGR/_raw/SEQUENCES.md); turn counts computed from the local GT).

Each null maps onto a selection filter:

| Null result | Why it failed | Filter it implies |
|---|---|---|
| Replica, TUM | short and indoor | km-scale outdoor routes |
| KITTI | in-domain: VGGT's training mix includes Virtual KITTI ([VGGT paper](https://arxiv.org/html/2503.11651)) | terrain VGGT has not seen |
| M2DGR street_03 | dense revisits, so loop closure dominates | few revisits |
| M2DGR street_04 | night imagery broke the tracker | daylight imagery |

Night is a tracker risk, not an absolute ban, since M2DGR's README labels street_01 itself "night" ([M2DGR GitHub](https://github.com/SJTU-ViSYS/M2DGR)). But tracker failure is the one failure adaptation cannot repair.

The three-phase schedule adds one more requirement. The turn-triggered phase only acts where the corner detector fires, so a straight trail tests warm-up and anchors and nothing else. VGGT also needs a colour image. That rules out 4Seasons' monochrome cameras without a photometric confound. It also rules out using M2DGR street_09/010 directly, because they lack the D435i colour stream.

Two practical limits sit on top of these filters.

**GPU memory.** The longest run proven on the shared 24 GB 4090 is street_02: 1,238 s of GT, about 18.6k frames at 15 Hz ([local GT](file:///storage/user/treh/data/M2DGR/_raw/)). DROID-SLAM itself runs out of memory on most 4Seasons routes ([GigaSLAM](https://arxiv.org/html/2503.08071)). DROID, MASt3R-SLAM and VGGT-SLAM 2.0 reached about 30 GB on nadir UAV footage ([arXiv 2608.18632](https://arxiv.org/html/2608.18632)).

**Baselines.** Online depth adaptation for VO/SLAM has been evaluated almost only on driving: Cityscapes → KITTI → Oxford RobotCar for CL-SLAM and CoVIO ([CL-SLAM](https://arxiv.org/pdf/2203.01578); [CoVIO](https://arxiv.org/pdf/2303.10149)). HI-SLAM2 was evaluated only indoors, on Replica, ScanNet and ScanNet++ ([HI-SLAM2](https://arxiv.org/abs/2411.17982)). Every candidate below therefore yields a first outdoor HI-SLAM2 baseline, but only some have published monocular numbers to anchor against.

| Rank | Dataset | Platform, domain | Camera | GT | Routes | Revisits | Size, access, licence | Mirror | Published baseline |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **BotanicGarden** | Wheeled robot; woods, riversides, trails, bridges | DALSA colour, global shutter, 1920x1200 @ 40 Hz (bags: 960x600 @ 10 Hz) | 6-DoF from TLS map, 0.6-2.3 cm | 33 seqs, 17.1 km; samples 115-766 m | Loops designed in; visual loop detection 8/21 | 13-83 GB/seq; OneDrive, Baidu, SJTU SciData; academic use | No | VINS-Mono 1.8-8.6 m; ORB-SLAM3 stereo lost 2/7 |
| 2 | **M2UD** campus / park / rural | Six-wheel robot; Shenyang, Xinjiang | D455 colour, global shutter, 720x480 @ 10 Hz | RTK ±(8 mm + 1 ppm) | 6 / 6 / 2 seqs = 3.15 / 3.21 / 3.84 km | Not published | Download and licence unverified | No | DSO 32.3 m (campus_05), 38.8 m (park_02) |
| 3 | **MARS-LVIG** | DJI M300, nadir, 80-130 m, 3-12 m/s | Global shutter, 2448x2048 @ 10 Hz | RTK position, 1 cm + 1 ppm; 6-DoF via UAVScenes | 1.8-7.1 km, each route at 3 speeds | Overlapping survey strips | Google Drive; CC BY-NC-SA 4.0 | No | DROID 2.38 % horizontal MAE mean, up to 6.37 % |
| 4 | **CitrusFarm** | Jackal; citrus orchard | ZED2i colour, rolling shutter, 1280x720 @ 10 Hz | RTK position, 10 Hz, cm | 7 seqs, 0.36-2.0 km | 4 of 7 retrace | 4 GB modality blocks; AWS; CC BY-SA 4.0 | No | None |
| 5 | **Rosario v2** | Weeding robot; soybean rows | D435i colour, rolling shutter, 1280x720 @ 15 Hz | 6-DoF PPK + IMU | 6 seqs, 0.70-2.25 km | Adjacent rows; false loops | Size and licence unstated | No | ORB-SLAM3 stereo-inertial 1.0-7.9 m, lost 4/6 |
| 6 | **FusionPortableV2** ugv_campus00 | UGV; HKUST campus | FLIR colour, global shutter, 1024x768 @ 20 Hz | RTK-INS 6-DoF, ~1.4 cm | 898 m, 333 s | — | Google Drive, Baidu; no licence stated | No | DROID-SLAM mono 43.9 m |
| 7 | **MultiFly** | UAV, 45° oblique, 30/50 m | Blackfly S, 2048x1536 @ 10 Hz | 6-DoF RTK-INS, 100 Hz | 1.1-2.4 km | 41-71 % | 502 GB local; internal copy, rights unclear | **Yes** | None |
| 8 | **4Seasons** | Car; Munich | **Monochrome**, 800x400 @ 30 Hz | RTK + VIO, cm where RTK fixed | Multi-km | Multiple loops | TUM registration; CC BY-NC-SA 4.0 | No | DROID 158-176 m or OOM; VGGT-SLAM 168 m |
| 9 | **GrapeSLAM** (WUR) | DJI P4 RTK, 1-3 m AGL in vine rows | 1" 20 MP; 4K @ 30 fps likely; no calibration | RTK + IMU log, 10 Hz, timestamp sync | 24 clips; ~50 m typical | 2 loop flights | 40.4 GB Zenodo; CC BY 4.0 | No | DROID "87 %" lower error; numbers paywalled |

Sources for the table: [BotanicGarden paper](https://arxiv.org/abs/2306.14137), [BotanicGarden GitHub](https://github.com/robot-pesg/BotanicGarden), [M2UD](https://arxiv.org/html/2503.12387v1), [MARS-LVIG IJRR](https://chennan.site/files/IJRR-LVIG.pdf), [MARS-LVIG site](https://mars.hku.hk/dataset.html), [UAVScenes](https://arxiv.org/html/2507.22412v1), [nadir SLAM benchmark](https://arxiv.org/html/2608.18632), [CitrusFarm](https://arxiv.org/html/2309.15332v1), [Rosario v2](https://arxiv.org/html/2508.21635), [FusionPortableV2](https://arxiv.org/abs/2404.08563), [MultiFly](https://arxiv.org/html/2610.10359) plus a local measurement, [4Seasons](https://arxiv.org/pdf/2009.06364), [VGGT-Motion](https://arxiv.org/html/2602.05508v1), [GrapeSLAM](https://edepot.wur.nl/691876), [Zenodo 14658376](https://zenodo.org/records/14658376).

Ranks 1-2 answer the stated goal of adding improved trajectories at the highest odds. Rank 3 is the right second pick only if a new platform class matters more to the write-up than the odds of success.

## BotanicGarden and M2UD replicate the RELLIS and M2DGR conditions

**BotanicGarden** is the closest match to RELLIS-3D, ada-slam's off-road win, and it has the best ground truth of any candidate.

- **Site and size:** 33 sequences totalling 17.1 km, driven by a wheeled robot through 48,000 m² of thick woods, riversides, narrow trails, bridges and grassland. They were recorded in October 2022 under cloudy and sunny skies ([BotanicGarden paper](https://arxiv.org/abs/2306.14137)).
- **Ground truth:** it does not come from SLAM. LiDAR scans are ICP-registered into a Leica RTC360 terrestrial-laser-scanner map with 11 mm overall accuracy, and a total-station cross-check measured **0.6 cm in normal and 2.3 cm in dense vegetation** ([BotanicGarden paper](https://arxiv.org/abs/2306.14137)).
- **Camera:** hardware-triggered, global-shutter colour at 1920x1200 and 40 Hz. The rosbags carry a 960x600, 10 Hz stream that is close to M2DGR's 640x480 at 15 Hz ([BotanicGarden GitHub](https://github.com/robot-pesg/BotanicGarden)).
- **Route lengths:** four public sample sequences are 591-766 m long (1005-00, 1005-07, 1006-01 and 1008-03), the same scale as street_01. A fifth, 1005-01, is 480 m ([BotanicGarden paper](https://arxiv.org/abs/2306.14137)).
- **Headroom:** visual methods struggle here. VINS-Mono reaches 1.8-8.6 m ATE even with inertial scale. ORB-SLAM3 stereo lost tracking on 2 of 7 sequences "due to the indistinct textures and large view change at sharp corners" ([BotanicGarden paper](https://arxiv.org/abs/2306.14137)).

Two risks need checking before download:

- **Designed loops.** Every sequence contains a loop, although visual loop detection succeeded in only 8 of 21 tests. Compute the revisit fraction from the GT first, and run with loop closure off to stay out of the street_03 regime.
- **Tracking and frames.** The sharp-corner view changes that broke ORB-SLAM3 are exactly where the turn-triggered phase acts, so they are both the opportunity and the street_04-style tracker risk. Poses are given in the VLP-16 frame, so a camera-to-LiDAR hand-eye transform is needed ([BotanicGarden GitHub](https://github.com/robot-pesg/BotanicGarden)).

The four long samples total about 281 GB. They fit under `/storage/user/treh`, which had 9.5 TB free on a 94 %-full NAS at the time of writing (local `df`). Access is OneDrive, Baidu or SJTU SciData, academic use only, with extra sequences by email.

**M2UD** is the most literal replica of the M2DGR success.

- **Platform and site:** a Chinese ground robot on campus and park routes around Shenyang, plus rural routes in Xinjiang.
- **Camera:** a global-shutter RealSense D455 colour stream at 720x480 and 10 Hz. This is the same camera family as the D435i that ada-slam's M2DGR pipeline already reads, so the preprocessing can be reused.
- **Ground truth:** RTK smoothed to ±(8 mm + 1 ppm) horizontal ([M2UD](https://arxiv.org/html/2503.12387v1)).
- **Relevant sequences:** 6 campus (3,152 m), 6 park (3,205 m) and 2 rural (3,836 m). That is about 0.5 km per campus or park sequence and 1.9 km per rural one, which gives up to **14 candidate trajectories** inside the proven memory envelope.
- **Headroom is documented:**
  - visual-only DSO drifts 32.28 m on campus_05 and 38.82 m on park_02, and fails on rural_01;
  - VINS-Mono fails on both campus_05 and park_02;
  - even ORB-SLAM3 RGB-D, which has metric depth, reaches 9.32 m on campus_05 ([M2UD](https://arxiv.org/html/2503.12387v1)).

The weaknesses are practical. The download route and dataset licence were not verified. Per-sequence turn and revisit structure is not published. The dataset deliberately includes darkness, smoke, snow and post-rain reflections, so night and degraded sequences have to be screened out before running anything.

**CitrusFarm** is the fallback if M2UD cannot be obtained, chosen for certain access more than for fit.

- **Access:** CC BY-SA 4.0, mirrored on the AWS Open Data registry. Its 1.3 TB of rosbags are split into 4 GB blocks by sensor, so the ZED2i colour stream and the GPS can be fetched without the rest ([CitrusFarm](https://arxiv.org/html/2309.15332v1); [AWS registry](https://registry.opendata.aws/citrus-farm/)).
- **Sequences:** seven, 0.36-2.0 km, flown in lawn-mower and every-other-row patterns. Sequence 01 is 1,534 m with no loop.
- **Weaknesses:** the camera runs at only 10 Hz with a rolling shutter, the GT is RTK position only, and no SLAM baseline has been published.

**Rosario v2** has better GT and the most convenient camera of the agricultural sets, but more tracking risk.

- **Ground truth:** 6-DoF from PPK plus IMU fusion. PPK σ is about 5 mm, and the fused trajectory agrees with it to 4-8 cm.
- **Camera:** the same D435i colour sensor family as M2DGR.
- **Sequences:** six, 0.70-2.25 km ([Rosario v2](https://arxiv.org/html/2508.21635)).
- **Risks:** stereo-inertial ORB-SLAM3 already lost tracking on 4 of 6 sequences and closed 7 false loops on #1 among adjacent soybean rows ([Rosario v2](https://arxiv.org/html/2508.21635)). The ground-dominated, repetitive texture and the 69° rolling-shutter view raise the tracker-break risk above any ground candidate's.

Both agricultural sets share a scheduling hazard specific to ada-slam. A lawn-mower pattern produces a 180° headland turn at the end of every row. The turn trigger could then fire far more often than the every-20-30-keyframe dose the project found optimal on M2DGR, so it needs a rate limit before these runs mean anything.

Three single-route probes complement the main picks.

- **FusionPortableV2 ugv_campus00** is the cleanest single-sequence go/no-go test. It is an 898 m, 333 s campus drive with global-shutter colour at 20 Hz and RTK-INS GT at about 1.4 cm. It also carries a published DROID-SLAM monocular ATE of **43.9 m**, against 1.5-1.9 m for LiDAR and VIO methods ([FusionPortableV2](https://arxiv.org/abs/2404.08563)). That gap is in the same regime as M2DGR street_02 under the frozen prior.
- **MCD** is public under CC BY-NC-SA 4.0, with D455 colour at 30 Hz. Its day routes are 0.6-3.2 km ([MCD paper](https://arxiv.org/abs/2403.11496); [MCD manual](https://mcdviral.github.io/UserManual.html)). Its KTH and TUHH campuses, however, look much like the MegaDepth and Mapillary imagery VGGT already trained on.
- **FoMo** offers boreal forest and snow on 0.3-2.2 km routes. It is anonymously downloadable from S3, but its GT is PPK position only, with tens-of-cm error under canopy ([FoMo](https://arxiv.org/html/2603.08433)).

Before any download, the count can grow inside domains that have already produced wins.

- **RELLIS-3D 00001, 00003 and 00004** are already in the local images.zip (2,320, 2,185 and 2,060 frames). They are 226-268 m trails with at most one sharp turn and no revisits ([local poses.zip](file:///storage/user/treh/data/RELLIS-3D/_raw/poses.zip)). They exercise warm-up and anchors but not the turn phase. Their poses come from LiDAR SLAM with no stated accuracy ([RELLIS-3D](https://arxiv.org/abs/2011.12954)).
- **M2DGR street_09 and street_010** are daytime zigzag routes of 917 m and 965 m with 9 and 7 sharp turns and essentially no revisits. Their GT is already local and clean ([local SEQUENCES.md](file:///storage/user/treh/data/M2DGR/_raw/SEQUENCES.md)). They need a pinhole rectification of the 190° colour fisheye, though, and their 83.2 GB and 86.2 GB bags are not yet downloaded.

## GrapeSLAM is fifty-metre vineyard clips, not a drift benchmark

**What it is.** The WUR PDF is "GrapeSLAM: UAV-based monocular visual dataset for SLAM, SfM and 3D reconstruction with trajectories under challenging illumination conditions" (Wang, Vélez, Kooistra, Wang, Valente; *Data in Brief* 60 (2025) 111495, CC BY 4.0) ([WUR eDepot](https://edepot.wur.nl/691876)).

**How it was recorded.** A DJI Phantom 4 RTK was flown by hand at 0.1-1 m/s and about 1-3 m above ground inside the rows of a single 1.06 ha Loureiro vineyard in Tomiño, Spain. The rows are 3 m apart and the leaves were never stripped, so occlusion is heavy. Flights took place on 18-19 September 2023 under clear sky ([WUR eDepot](https://edepot.wur.nl/691876)).

**Camera.** The aircraft carries a 1" 20 MP camera with an 84° field of view, a 24 mm-equivalent lens, and 4K 30p video. Its RTK is rated at 1 cm + 1 ppm horizontal ([DJI specs](https://www.dji.com/phantom-4-rtk/info)).

**Files.** The release is Zenodo record 14658376: 40.4 GB of 24 .MOV files between 676.5 MB and 5.8 GB, each with an .xlsx flight record ([Zenodo 14658376](https://zenodo.org/records/14658376)). The paper's specification table says 25 videos, which is an internal inconsistency. A 2024 sister set has 6 videos and 35.4 GB, including a 22.4 GB "Side_Loop" ([Zenodo 11644288](https://zenodo.org/records/11644288)).

| Property | GrapeSLAM value |
|---|---|
| Flight modes | 8 front-view (along the inter-row path), 16 side-view (facing the vine wall) |
| Duration, speed | 54 s to 7 min 20 s; 0.43-0.98 m/s average |
| Height above ground | front 1.58-1.99 m; side 2.15-3.20 m |
| Loop closures | only DJI0056 (7:20) and DJI0061 (6:36) |
| Estimated path length (duration × speed) | 18 clips ≈ 47-53 m; four ≈ 119-144 m; two loop flights ≈ 255-273 m; ≈ 1.9 km in all |
| Ground truth | DJI flight-record state at 10 Hz (RTK + IMU), exported via Airdata; video downsampled 30 → 10 fps to match |
| Calibration | none released |

Source for the table: [WUR eDepot](https://edepot.wur.nl/691876). The path lengths are estimates, not published figures.

**Ground-truth quality.** The GT is weaker than the "RTK" label suggests. Synchronisation is by log timestamp, not hardware. The authors themselves flag RTK multipath under the canopy and IMU drift, and call potential errors "inevitable" ([WUR eDepot](https://edepot.wur.nl/691876)). The logged attitude belongs to the aircraft, not to the gimbal-stabilised camera, so only position ATE is trustworthy. Half a frame of timing slip at 10 Hz and 1 m/s already adds about 5 cm, which is comparable to the cm-to-dm ATE expected on a 50 m pass. Any frozen-versus-adapted difference would sit inside the GT noise.

**Precedent.** The same group's *Computers and Electronics in Agriculture* 2024 benchmark ran COLMAP, ORB-SLAM3 and DROID-SLAM on these vineyard flights. It reports that deep-learning SLAM "reduced average position error by 87%" ([SIDALC record](https://sidalc.net/search/Search2Record/dig-wur-nl-wurpubs-637885)). The per-sequence tables, however, sit behind a 403 paywall, and the PhD thesis is embargoed until 2027-07-08 ([WUR eDepot 681804](https://edepot.wur.nl/681804)).

**Fit against ada-slam's criteria.**

- **Domain: favourable.** Close-range vine canopy under hard sun and shadow is about as far from VGGT's training data as anything in this survey. Unlike every other aerial set, it is near-field rather than far-field.
- **Everything else: unfavourable.**
  - There are no corners for the turn phase in 22 of 24 clips.
  - A 50 m clip is spent largely on warm-up before adaptation can matter.
  - The only flights longer than 150 m contain loop closures.
  - The side-view clips stare at a nearly planar trellis wall about 1.5 m away, a geometry that leaves scale and rotation ambiguous.
  - Intrinsics must be self-calibrated, for example with COLMAP on a subset, or taken from nominal DJI values.

**Verdict.** If GrapeSLAM is used at all, use the front-view ~120-145 m flights (DJI0054, 0058, 0059 and 0060) as a labelled "domain shift, short trajectory" check. Do not use it as a scale-drift benchmark.

The other agricultural UAV sets are no better. The searches found no 2023-2026 agricultural UAV dataset with forward-looking video and RTK GT other than GrapeSLAM and its sister set. Sugar Beets 2016 looks straight down at a 24x31 cm patch of soil ([Chebrolu et al.](https://www.ipb.uni-bonn.de/pdfs/chebrolu2017ijrr.pdf)). GREENBOT has no independent GT ([GREENBOT](https://pmc.ncbi.nlm.nih.gov/articles/PMC10976038/)).

## Aerial footage swaps the turn problem for an untested depth regime

**MARS-LVIG** is the only public aerial set that combines long routes, centimetre GT and a fresh multi-system monocular baseline.

- **Platform and camera:** a DJI M300 RTK flies a downward-looking, hardware-triggered, global-shutter 2448x2048 camera at 10 Hz. Flights are at 80-130 m and 3-12 m/s over a Hong Kong airfield and island and an Armenian town and valley.
- **Ground truth:** RTK at 1 cm + 1 ppm ([MARS-LVIG IJRR](https://chennan.site/files/IJRR-LVIG.pdf)). UAVScenes re-derives full 6-DoF poses by SfM for 20 sequences ([UAVScenes](https://arxiv.org/html/2507.22412v1)).
- **Routes:**
  - HKairport 2.04 km, HKisland 1.85 km, AMtown 5.11 km, AMvalley 4.30 km.
  - Each route is flown at three cruise speeds, which gives a built-in difficulty ladder.
  - AMtown01 takes 1,354 s ([MARS-LVIG site](https://mars.hku.hk/dataset.html)), about 13.5k frames, fewer than street_02. The path is 3.4x longer, though, and how many keyframes HI-SLAM2 will create at altitude is unknown.
- **Baselines:** the August 2026 nadir benchmark reports horizontal MAE as a percentage of path length.
  - Mean: DROID-SLAM 2.38 %, DPVO 2.24 %, VGGT-SLAM 2.0 3.08 %, MASt3R-SLAM 4.23 %.
  - Hardest sequences: up to 6.37 % on AMvalley02 and 6.35 % on HKisland03. HKairport01 is nearly solved at 0.24 %, which makes it a ready "does no harm" control.
  - The authors conclude that "aerial-domain adaptation of foundation-model priors may improve local geometry" ([arXiv 2608.18632](https://arxiv.org/html/2608.18632)).
- **Novelty:** no online depth-adaptation paper for VO/SLAM was found on aerial footage at all. A positive result here would be novel rather than one more KITTI number.

The case against putting MARS-LVIG in the top two is mechanistic. On KITTI, the project learned that ATE is decided in the far field. Its lever there is a ceiling on the prior, set relative to each frame's median depth, with the best values at 1.40-1.45x. Nadir footage at 80-130 m over near-planar terrain has almost no depth spread across the frame, so a median-relative ceiling never clips and the KITTI lever goes inert. The prior then contributes little more than one terrain distance per frame. Whether holding that distance consistent over time is enough to pin scale is untested here.

The published failure modes point the same way:
- vertical RMSE exceeds 100 m in 29 of 34 completed runs on the benchmark's Google Earth Studio and ALTO sets;
- near-planar terrain is "degenerate for two-view pose estimation" ([arXiv 2608.18632](https://arxiv.org/html/2608.18632));
- ORB-SLAM3 mono-inertial failed on most of the faster MARS-LVIG flights ([MARS-LVIG IJRR](https://chennan.site/files/IJRR-LVIG.pdf)).

The strongest argument for trying aerial anyway is the size of VGGT's own domain gap. Fine-tuning VGGT on UAV data cuts its pose ATE from 54.29 to 20.57 across four UAV test sets ([UAVFF3D](https://arxiv.org/html/2605.17942)), and that is exactly the gap online adaptation is meant to close. If MARS-LVIG is run, it should go in this order:
1. AMtown01 and HKairport01 at the slow speed first.
2. AMvalley next.
3. HKisland and the Featureless sequences last. Water and runways break feature tracking outright.

**MultiFly** is the zero-cost aerial probe, since it is already on the mirror. It is the best-instrumented aerial set found, but its flight pattern conflicts with the "few revisits" filter.

- **Contents:** 8 flights at 30 m and 50 m over four Ingolstadt-area scenes. The rig is pitched 45° down and records 2048x1536 colour at 10 Hz with 6-DoF RTK-INS at 100 Hz ([MultiFly](https://arxiv.org/html/2610.10359); [local README](/storage/group/dataset_mirrors/01_incoming/multifly/README.md)).
- **Measured locally:**
  - Flights are 1.1-2.4 km long, with 34-120 one-second intervals of more than 30° heading change.
  - Six flights are 100 % RTK-fixed. scene_2_30m and scene_3_30m are only 33 % and 14 % fixed.
  - The automated double-grid pattern puts **41-71 % of samples within 20 m of earlier positions**.
- **Extras:** the mirror also holds DSM and orthophoto tiles, which could be ray-cast into dense metric depth GT for the prior itself.
- **Depth range:** the 45° view spans roughly 32-84 m of slant depth at 30 m altitude. That is a 2.6x spread, enough for the ceiling to matter again, so the project's "run two ceilings, interpolate drift to 1.0" rule applies.
- **Caveats:**
  - The mirror copy came from an internal Fraunhofer SharePoint. The public release will be subsampled to every 2nd or 3rd frame and was still "coming soon" ([local 00_README.txt](/storage/group/dataset_mirrors/01_incoming/multifly/00_README.txt)). Publication rights must be cleared before reporting numbers.
  - Its suburban and industrial scenes are only moderately out of domain.

**MUN-FRL** is the CC BY 4.0 alternative.

- **Cameras:** 20 Hz global-shutter nadir and forward cameras.
- **Ground truth:** PPK position.
- **Flights:** DJI flights of 357-890 m over a quarry and a rocky coastline, and Bell 412 helicopter legs of 1.7-4.9 km at 10-14 m/s.
- **Size:** bags of 27-90 GB.
- **Baselines:** VINS-Fusion RMSE is 8.5-13.3 m on the DJI flights and 56-352 m on the helicopter ([MUN-FRL docs](https://mun-frl-vil-dataset.readthedocs.io/en/latest/); [MUN-FRL paper](https://arxiv.org/html/2310.08435v1)).

The remaining aerial sets fail a hard requirement:

| Dataset | Reason rejected |
|---|---|
| Zurich Urban MAV | urban 5-15 m streets close to VGGT's Mapillary data; photogrammetric GT at 1 fps |
| AerialVL | 1.5 m single-point GNSS GT |
| ALTO | unreleased |
| EuRoC, NTU VIRAL | grayscale |
| UZH-FPV | fisheye racing footage with motion blur |
| ForVis | flights under 60 s |
| TartanAir | DROID-SLAM's own training data |

Sources: [Zurich MAV](https://rpg.ifi.uzh.ch/zurichmavdataset.html), [AerialVL](https://github.com/hmf21/AerialVL), [ALTO](https://github.com/MetaSLAM/ALTO), [ForVis](https://arxiv.org/html/2609.35482), [DROID-SLAM](https://arxiv.org/pdf/2108.10869).

## Driving datasets mostly rerun the KITTI null

The KITTI null had two causes: Virtual KITTI in VGGT's training mix, and a far field that has to be tuned by hand. Swapping cities removes neither. VGGT also trained on Mapillary Planet-Scale Depth: 750k street-level images from all continents taken with about 250 camera models ([VGGT paper](https://arxiv.org/html/2503.11651); [Mapillary blog](https://blog.mapillary.com/update/2020/08/20/planet-scale-depth-dataset.html)). Region is therefore a weak lever. What remains is sensor and weather.

**4Seasons** has the most published monocular drift of any driving set.

- **Drift:** DROID-SLAM's scale-aligned RTE averages 58 m and reaches 173.5 m on Countryside ([RoMeO](https://arxiv.org/html/2412.11530)). VGGT-SLAM reaches 168 m (4.7 %) and VGGT-Long 280 m (7.2 %) ([VGGT-Motion](https://arxiv.org/html/2602.05508v1)).
- **Sensor:** a monochrome 800x400 global-shutter camera at 30 fps. Its GT is RTK + VIO and is guaranteed only where RTK is fixed ([4Seasons](https://arxiv.org/pdf/2009.06364)).
- **Access:** run by TUM CVG, CC BY-NC-SA 4.0 with registration ([TUM page](https://cvg.cit.tum.de/data/datasets/4seasons-dataset)). Use that page: the third-party domain 4seasons-dataset.com now serves spam.
- **Risks:** the monochrome input confounds VGGT, the sequences contain loops, and DROID itself ran out of memory on most routes.

**Boreas** is the cleanest download.

- **Access:** CC BY 4.0, via anonymous `aws s3 sync s3://boreas --no-sign-request`.
- **Sensor and GT:** 5 MP colour at 10 Hz, with Applanix RTX GT at 2-4 cm.
- **Conditions:** Toronto snow and rain ([pyboreas](https://github.com/utiasASRL/pyboreas); [Boreas](https://arxiv.org/pdf/2203.10168)).
- **Gap:** no monocular baseline has been published.

**Oxford RobotCar** is local but compromised as a test.

- **Local copy:** 43 traversals with both images and RTK, each about 9 km with about 34 corners. RTK error is under 15 cm ([RTK GT paper](https://arxiv.org/pdf/2002.10152)).
- **Problems:**
  - Images are 0.25x-downscaled to 320x240 ([local README](/storage/group/dataset_mirrors/01_incoming/Oxford_RobotCar/00_README.txt)).
  - Some rtk.csv files contain corrupted jumps.
  - Each traversal is one self-overlapping loop 6x longer than street_02.
- **Use:** its value is as a link to the CL-SLAM and CoVIO literature.

**KITTI-360** (local, 1.4-15.3 km, DROID-SLAM averaging 193.3 m ([GigaSLAM](https://arxiv.org/html/2503.08071))) belongs in the paper only as the in-domain control that should reproduce the null. So does the local ViViD++ campus loop, whose calibration folder is not readable for user treh.

## Conclusion

The survey turns ada-slam's success pattern into something more specific than "out of domain". The wins need a slow camera, which keeps keyframes dense and memory bounded. They need vegetated or unstructured ground that VGGT has not seen, and routes that turn without returning. Those properties meet in ground-robot datasets from garden, campus and farm settings, and the online-adaptation literature has largely ignored exactly those datasets in favour of driving. That gives ada-slam both its highest-odds trajectories and an uncrowded claim.

The sequencing follows directly:
1. Clear the local RELLIS sequences first.
2. Compute turn and revisit statistics from the small GT files before paying for 50-80 GB bags.
3. Treat one BotanicGarden sequence and FusionPortableV2 ugv_campus00 as go/no-go runs.
4. Fit a rate limit to the turn trigger before any lawn-mower or grid-pattern data.
5. Keep at least 2-3 repeats per arm, since adapting runs do not repeat.

Aerial work is a separate, riskier bet. MARS-LVIG would test whether adaptation can stabilise scale when the prior offers only a terrain plane, a question the KITTI far-field work never touched. It is best framed as its own experiment, not counted on to raise the tally. GrapeSLAM answers a different question, near-field foliage over tens of metres, and is too short to answer the one this project is asking.
