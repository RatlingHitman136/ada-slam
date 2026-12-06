# Campus / park / off-road / forest ground-platform datasets for monocular-RGB SLAM with online depth-prior adaptation (ada-slam)

Scope: ground robots, handheld and legged rigs on campuses, parks, off-road tracks and forest trails. Agricultural, aerial and car-driving sets belong to other researchers. ViViD++ is included only because it is on the local mirror.

How the local numbers were computed: some figures are marked "computed locally". I calculated them from GT/pose files already on disk (no download). They use a crude metric that differs from the project's own corner detector:
- **Sharp turns:** count of ≥60° net heading change inside a 30 m path window (20 m for RELLIS), with events at least about 60 m apart.
- **Revisit fraction:** share of path samples (2 m spacing; 1 m for RELLIS) lying within 10 m (5 m for RELLIS) of path driven at least 150 m earlier.
- **Lengths:** 3-D path lengths after converting M2DGR ECEF to local ENU.

Project camera note: ada-slam's M2DGR pipeline uses the RealSense D435i colour pinhole (640x480, `/camera/color/image_raw/compressed`), not the Pointgrey fisheyes — [local: scripts/preprocess_m2dgr.py](file:///home/stud/treh/ada-slam/scripts/preprocess_m2dgr.py).

## Q1. Which datasets meet the hard requirements?

The hard requirements are: sequential monocular RGB at 10 Hz or more, known intrinsics, and an accurate 6-DoF or 3-D GT trajectory.

### Takeaway
About a dozen sets pass the hard requirements. The ones that also offer long (≥500 m), daytime routes in a domain far from VGGT's training data are:
- **BotanicGarden:** garden/forest, global-shutter colour camera at 40 Hz, cm GT from a TLS map.
- **M2UD:** Chinese ground robot, D455 colour at 10 Hz, RTK GT, 6 campus + 6 park + 2 rural sequences.
- **MCD:** KTH/TUHH handheld and NTU ATV, D455 colour at 30 Hz, GT from a survey-map prior, 0.3-3.2 km per sequence.
- **FusionPortableV2 UGV:** global-shutter colour at 20 Hz, RTK-INS GT, ugv_campus00 is 898 m.
- **GEODE off-road:** UGV grass track, global-shutter 10 Hz, RTK-INS GT.
- **FoMo:** boreal-forest UGV, full-HD stereo + wide-angle mono, PPK GNSS GT.

M2DGR itself has no further long, daytime, colour-camera route besides street_01/02. RELLIS-3D 00001-00004 are short (226-483 m). Several famous sets fail outright:
- NCLT: camera runs at 5 Hz.
- Newer College, Hilti and S3LI: grayscale/IR only.
- GOOSE: semantic labels only.
- ROVER: dense perimeter laps.

### Cited Findings

**M2DGR (SJTU, data 2021; RA-L 2022) — other sequences**
- GAEA ground robot. Sensors:
  - 7 FLIR Pointgrey CM3-U3-13Y3C-CS colour fisheyes (1280x1024, 190°, 15 Hz)
  - RealSense D435i RGB (640x480, 15 Hz)
  - VLP-32C LiDAR
  - Xsens MTi 680G RTK/INS GT with RTK precision of 2 cm; Leica MS60 (hall/door/lift); Vicon (room)
  - [M2DGR GitHub](https://github.com/SJTU-ViSYS/M2DGR)
- The README labels the outdoor sequences as follows ([M2DGR GitHub](https://github.com/SJTU-ViSYS/M2DGR)):

| Sequence | README label | Duration |
|---|---|---|
| gate_01 | dark | 172 s |
| gate_02 | dark, loop back | 327 s |
| gate_03 | day | 283 s |
| Circle_01 / 02 | lighting not labelled | 234 / 244 s |
| street_01 | night, zigzag, long-term | — |
| street_02 | day, long-term | — |
| street_03 | night, back and forth | — |
| street_04 | night, loop back | — |
| street_05 | night, straight | 469 s |
| street_06 | night, one turn | 494 s |
| street_07 | dawn, zigzag, sharp turns | 929 s |
| street_08 | night, loop back, zigzag | 491 s |
| street_09 / 010 | day, zigzag | 907 / 910 s |
| walk_01 | day, back and forth | 291 s |
| door_01 | outdoor-indoor-outdoor | 461 s |

- Scenario totals: Street (10 sequences) 7727.72 m; Circle 618.03 m; Gate 248.40 m; Walk 263.17 m; whole dataset 1220.6 GB — [M2DGR GitHub](https://github.com/SJTU-ViSYS/M2DGR).
- Per-sequence 3-D path lengths computed locally from the published GT ([local SEQUENCES.md](file:///storage/user/treh/data/M2DGR/_raw/SEQUENCES.md); [local GT files](file:///storage/user/treh/data/M2DGR/_raw/)):

| Sequence | Path | Duration | Sharp turns | Revisit | Notes |
|---|---|---|---|---|---|
| street_05 | 421 m | 490 s | 0 | 0.00 | night |
| street_06 | 480 m | 500 s | 1 | 0.00 | night |
| street_07 | 942-1104 m | 937 s | 8 | 0.01 | see GT warning below |
| street_08 | 341 m | 498 s | 3 | 0.17 | night |
| street_09 | 917 m | 914 s | 9 | 0.00 | day |
| street_010 | 965 m | 919 s | 7 | 0.02 | day |
| gate_03 | 248 m | 297 s | 2 | 0.00 | day |
| walk_01 | 263 m | 311 s | 1 | 0.00 | day |
| Circle_01 / 02 | 317 / 301 m | — | 5 each | 0.50 / 0.51 | inside a 14x8 m / 9x8 m box, i.e. driving in circles |
| street_02 (reference) | 1485 m | — | 2 | 0.00 | already used |
| street_01 (reference) | 752 m | — | 4 | 0.00 | already used |

- street_07's RTK GT has 13 re-initialisations, the largest a 115 m step. The local notes say to avoid it.
- door/hall/lift GT is total-station position only, with no attitude — [local SEQUENCES.md](file:///storage/user/treh/data/M2DGR/_raw/SEQUENCES.md).
- street_09/010 have no D435i colour topic, only the fisheyes — project memory (m2dgr-colour-camera-missing).
- Fisheye calibration for all 7 cameras plus the D435i pinhole is in the local calibration file — [local calibration_results.txt](file:///storage/user/treh/data/M2DGR/_raw/calibration_results.txt).

**M2DGR-plus (SJTU; with Ground-Fusion, ICRA 2024)**
- 11 sequences of 57-501 s: Bridge_02 is 501 s straight; Switch is 292 s indoor/outdoor; the rest are 58-160 s.
- D435i RGB at 640x480 / 15 Hz. GT devices listed are Xsens RTK (2 cm) and Vicon, but they are not mapped to sequences.
- [M2DGR-plus GitHub](https://github.com/SJTU-ViSYS/M2DGR-plus)

**M3DGR (SJTU; IROS 2025, arXiv 2507.08364)**
- 32-33 sequences, 11,868.95 m, 14,821 s, 225 GB.
- Outdoor sequences: Outdoor01 411 s, Outdoor04 782 s, Varying-illu03/04/05 1027/667/491 s, Longtime01/02 1799/2118 s, GNSS-denial01/02 609/750 s, Z-Rough-Road01 533 s, Occlusion03/04, Dynamic03/04, Grass01/02, Dark01/02 (night).
- Cameras: D435i RGB 640x480 at 15 Hz (rolling shutter) and Insta360 X4 at 2880x1440 / 15 Hz.
- GT: RTK CUAV C-RTK2HP (0.8 cm horizontal, 1.5 cm vertical), OptiTrack, or ArUco.
- Release is partial: long-term sequences are deferred until journal acceptance, and unreleased ones are on request.
- [M3DGR GitHub](https://github.com/sjtuyinjie/M3DGR)

**RELLIS-3D (TAMU; ICRA 2021) — sequences 00001-00004**
- Clearpath Warthog. Camera: Basler acA1920-50gc at 1920x1200, 10 Hz. VectorNav VN-300 dual-antenna GNSS/INS — [RELLIS-3D paper](https://arxiv.org/abs/2011.12954).
- Route layout: three sequences on trail 1 (bushes, sparse trees; they differ in direction and recording day), one on trail 2 (pasture, then forest), and one on a hill by a lake and a highway. Each is about 5 min — [RELLIS-3D paper](https://arxiv.org/abs/2011.12954).
- Poses: scans were "registered and loop closed … using a SLAM system". No accuracy is stated — [RELLIS-3D paper](https://arxiv.org/abs/2011.12954).
- Computed locally from the released poses.txt ([local poses.zip](file:///storage/user/treh/data/RELLIS-3D/_raw/poses.zip)):

| Sequence | Path | Duration | Sharp turns | Revisit | Start-to-end |
|---|---|---|---|---|---|
| 00000 (already used) | 332 m | 285 s | 0 | 0.00 | 242 m |
| 00001 | 268 m | 232 s | 1 | 0.00 | 251 m |
| 00002 | 483 m | 415 s | 5 | 0.33 | 8 m (a loop) |
| 00003 | 254 m | 218 s | 1 | 0.00 | 239 m |
| 00004 | 226 m | 206 s | 1 | 0.00 | 213 m |

**BotanicGarden (SJTU/Tongji; RA-L 2024, arXiv 2306.14137)**
- Platform: AgileX Scout V1.0 4WD. Cameras: DALSA C1930 colour stereo and M1930 gray stereo, 1920x1200 at 40 Hz, hardware-triggered, global shutter, exposure ≤10 ms. Also VLP16, Livox AVIA and Xsens MTi-680G — [BotanicGarden paper](https://arxiv.org/abs/2306.14137); [GitHub](https://github.com/robot-pesg/BotanicGarden).
- 33 sequences, 17.1 km, covering 48,000 m² of thick woods, riversides, narrow trails, bridges and grassland. Recorded 5/6/8/18 Oct 2022 under cloudy and sunny skies, with "loop closures, sharp turns, and monotonous textures" — [BotanicGarden paper](https://arxiv.org/abs/2306.14137).
- GT is not from SLAM. A Leica RTC360 TLS map (515 + 400 scans, 11 mm overall) is used, and LiDAR is ICP-registered to it. A Leica MS60 cross-check of 32 points gave 0.6 cm (normal vegetation) and 2.3 cm (dense vegetation) — [BotanicGarden paper](https://arxiv.org/abs/2306.14137).
- Public sample sequences ([BotanicGarden paper Table III](https://arxiv.org/abs/2306.14137)):

| Sequence | Duration | Length | Size |
|---|---|---|---|
| 1005-00 | 584 s | 601.6 m | 66.8 GB |
| 1005-01 | 459 s | 479.7 m | 49.0 GB |
| 1005-07 | 542 s | 591.0 m | 59.8 GB |
| 1006-01 | 739 s | 765.8 m | 83.1 GB |
| 1008-03 | 620 s | 750.1 m | 71.0 GB |
| 1018-00 | 131 s | 115.2 m | 13.0 GB |
| 1018-13 | 195 s | 201.2 m | 20.9 GB |

**FusionPortableV2 (HKUST; IJRR 2024, arXiv 2404.08563)**
- Cameras: FLIR BFS-U3-31S4C stereo, global shutter, colour, 1024x768 at 20 Hz — [FusionPortableV2 paper](https://arxiv.org/abs/2404.08563).
- GT by platform ([FusionPortableV2 paper](https://arxiv.org/abs/2404.08563)):
  - Large outdoor UGV and vehicle: 3DM-GQ7 dual-antenna RTK-INS, about 1.4 cm when RTK is fixed, 6-DoF.
  - Handheld, legged and small sequences: Leica MS60 total station, about 1 mm, 3-DoF.
- Ground-platform sequences ([FusionPortableV2 paper](https://arxiv.org/abs/2404.08563)):

| Sequence | Duration | Length | Motion | GT |
|---|---|---|---|---|
| ugv_campus00 | 333 s | 898 m | smooth | INS |
| ugv_campus01 | 183 s | 343 m | jerky, fast motion | INS |
| ugv_parking00 | 178 s | 319 m | — | INS |
| ugv_parking01 | 292 s | 434 m | — | INS |
| ugv_parking02 / 03 | 80 / 79 s | 242 / 218 m | — | INS |
| ugv_transition00 / 01 | 491 / 375 s | 445 / 356 m | — | total station |
| legged_grass00 / 01 | — | 112 / 97 m | Unitree A1, jerky | total station |
| handheld_grass00 | — | 80 m | — | total station |
| handheld_underground00 | — | 403 m | — | total station |

**MCD — Multi-Campus Dataset (NTU/KTH/TUHH; CVPR 2024, arXiv 2403.11496)**
- 18 sequences, 3 day and 3 night per campus ([MCD paper](https://arxiv.org/abs/2403.11496)):

| Campus / platform | Day sequences | Median speed |
|---|---|---|
| NTU, ATV | ntu_day_01 3198 m / 10:02; ntu_day_02 642 m / 3:49; ntu_day_10 1783 m / 5:25 | 11-20 km/h |
| KTH, handheld | kth_day_06 1403 m / 14:51; kth_day_09 1076 m; kth_day_10 920 m | 5-6 km/h |
| TUHH, handheld | tuhh_day_02 749 m; tuhh_day_03 1137 m; tuhh_day_04 297 m | — |

- Cameras: RealSense D455 colour (`/d455b/color/image_raw`, `/d455t/...`) at 640x480 / 30 Hz, plus D435i IR on the ATV — [MCD User Manual](https://mcdviral.github.io/UserManual.html).
- GT is continuous-time (B-spline), from registering lidar-inertial data to survey-grade prior maps. No numeric accuracy is given — [MCD paper](https://arxiv.org/abs/2403.11496).

**M2UD (SIA-CAS; arXiv 2503.12387, 2025)**
- Two robots: a six-wheel rocker-arm robot (outdoor) and a four-wheel robot (indoor). Camera: RealSense D455, global shutter, colour + depth, 720x480 at 10 Hz. Also 10 Hz LiDAR, Xsens MTi-300 and M68UGI-G RTK at 5 Hz — [M2UD paper](https://arxiv.org/html/2503.12387v1).
- GT outdoors is RTK, smoothed with their tool, at ±(8 mm + 1 ppm) horizontal and ±(15 mm + 1 ppm) vertical. Indoors it is GR-LOAM SLAM — [M2UD paper](https://arxiv.org/html/2503.12387v1).
- 58 sequences, 51.0 km, recorded around SIA (Shenyang) and in Xinjiang ([M2UD paper](https://arxiv.org/html/2503.12387v1); [M2UD site](https://yaepiii.github.io/M2UD//overview)):

| Category | Sequences | Length | Duration |
|---|---|---|---|
| campus | 6 | 3152 m | 2728 s |
| park | 6 | 3205 m | 2905 s |
| rural | 2 | 3836 m | 3112 s |
| open | 8 | 5597 m | — |
| urban | 5 | 7770 m | — |
| mixed | 5 | 12162 m | — |
| plaza | 4 | 6567 m | — |
| extreme (sand/snow) | 4 | 1977 m | — |
| smoke | 4 | — | — |
| corridor | 4 | — | — |
| parking | 3 | — | — |
| aggressive | 7 | — | — |

**GEODE (arXiv 2409.04961, 2024; submitted to IJRR)**
- Off-road UGV on an "extensive grass track" that loops back to its start. 21 sequences (α/β/γ × 01-07), 8112 s, 12,829 m, 152 GB.
- Camera: HikRobot MV-CS050-10GC stereo, 1224x1024 at 10 Hz, global shutter, published as "compressed RGB".
- Off-road GT: CHCNAV CG610 RTK-INS, 1 cm, 6-DoF.
- [GEODE paper](https://arxiv.org/html/2409.04961v2)

**FoMo — Forêt Montmorency (Laval/Toronto; arXiv 2603.08433, 2026)**
- Boreal forest, on- and off-pavement, over a full year: 6 trajectories, more than 64 km across 12 deployments, more than 1 m of snow, heavy vegetation growth.
- Sensors: full-HD stereo + wide-lens mono cameras, two lidars, FMCW radar.
- GT: post-processed GNSS from 3 on-board receivers plus a base station (PPK, with per-point covariance).
- [FoMo paper](https://arxiv.org/abs/2603.08433); [AWS registry](https://registry.opendata.aws/fomo-norlab/)

**Other sets that pass but fit less well**
- **Kimera-Multi data (MIT, 2023):** RealSense D455 RGB.
  - Campus-Outdoor: 6 robots, 6044 m, 19 min. Campus-Hybrid: 8 robots, 7785 m.
  - GT: "GPS and total-station assisted LiDAR SLAM"; rosbags by request form.
  - [Kimera-Multi-Data](https://github.com/MIT-SPARK/Kimera-Multi-Data)
- **TartanDrive 2.0 (CMU, 2024):** Yamaha Viking ATV, off-road western Pennsylvania.
  - Camera: MultiSense S21, left RGB at 10 Hz.
  - NovAtel PROPAK-V3-RT2i GNSS/INS gives a 50 Hz pose. It is not called GT and no accuracy is stated.
  - 7 h of data, up to 15 m/s.
  - [TartanDrive 2.0](https://ar5iv.labs.arxiv.org/html/2402.01913)
- **Oxford Spires (IJRR 2025):** handheld.
  - Cameras: 3 Alphasense colour fisheyes, global shutter, 1440x1080 at 20 Hz.
  - GT: Hesai scans registered to a Leica RTC360 TLS map, cm-level.
  - 24 sequences at Oxford colleges, Blenheim Palace and the Observatory Quarter, many with indoor parts.
  - [Oxford Spires](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/)
- **GrandTour (ETH RSL; data July 2025, paper 2026):** ANYmal-D.
  - 49 missions, more than 10 km, across forest, alpine, campus, urban and more. 10 cameras.
  - GT: Leica MS60 plus dual RTK CPT7, post-processed in Inertial Explorer.
  - [GrandTour site](https://grand-tour.leggedrobotics.com/); [paper](https://arxiv.org/abs/2602.18164)

**Fail or poor fit**
- **NCLT:** Segway, 27 sessions on the same UMich campus, 147.4 km. GT is SLAM-graph poses interpolated with odometry — [NCLT](https://robots.engin.umich.edu/nclt). The Ladybug3 is reported at 5 Hz (from a secondary summary in the same search; verify against the NCLT paper).
- **Newer College and its extension:** the extension's cameras are four grayscale fisheyes, 720x540 at 30 Hz. GT is ICP to a Leica BLK360 map — [extension paper](https://arxiv.org/abs/2112.08854); [GT page](https://ori-drs.github.io/newer-college-dataset/ground-truth).
- **Hilti 2021/2022:** Alphasense 5-camera module, described as "Global shutter (Infrared) 720×540" at 40 Hz. Construction sites and parking areas — [Hilti 2021](https://arxiv.org/abs/2109.11316); [Hilti-Oxford 2022](https://arxiv.org/abs/2208.09825).
- **S3LI (Etna):** handheld stereo monochrome camera. 7 sequences, about 4.3 km, D-GNSS GT — [DLR S3LI](https://www.dlr.de/rm/en/s3li_dataset/); [paper](https://ar5iv.labs.arxiv.org/html/2207.06815).
- **Wild-Places / WildScenes:** handheld lidar-focused forest sets (Venman, Karawatha). Images are subsampled for annotation (2016x1512). GT is from Wildcat lidar SLAM — [WildScenes](https://arxiv.org/abs/2312.15364); [Wild-Places](https://arxiv.org/abs/2211.12732).
- **GOOSE / GOOSE-Ex:** semantic-segmentation sets; no SLAM GT is described — [GOOSE](https://arxiv.org/abs/2310.16788); [GOOSE-Ex](https://arxiv.org/abs/2409.18788).
- **SubT-MRS (CVPR 2024):** mostly subterranean and degraded (smoke, dust, darkness). cm-level GT — [SubT-MRS](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhao_SubT-MRS_Dataset_Pushing_SLAM_Towards_All-weather_Environments_CVPR_2024_paper.pdf).
- **ROVER (T-RO 2025):** small UGV at 5 locations of 75-500 m².
  - Every recording is "three rounds around the lawn edge", 115-385 m.
  - GT: Leica TS16, 3-DoF.
  - Cameras: PiCam 640x480 at 30 Hz (rolling shutter), D435i RGB at 30 Hz, T265.
  - [ROVER paper](https://arxiv.org/html/2412.02506v3)

### Inferences
- M2DGR is essentially used up for the "long daytime colour" regime:
  - The only unused daytime long routes are street_09/010, which have no D435i stream.
  - street_07 (dawn, 8 sharp turns) has broken RTK.
  - The remaining colour sequences are ≤480 m, night-time, or circling (Circle_01/02).
- The cheapest new route with no download is street_09/010 through a rectified pinhole crop of the forward colour fisheye. They are daytime, 917/965 m, 9/7 sharp turns, no revisits. This needs a fisheye-rectification branch in preprocess_m2dgr.py, and the effective resolution and FOV will be lower than the native 1280x1024.
- RELLIS-3D 00001/00003/00004 are short, nearly straight 226-268 m trails. Each has at most one sharp turn, so they test the far-domain effect but not turn-driven scale drift. 00002 (483 m, 5 turns) is a closed loop with 33 % revisit.
- Datasets that carry the same RealSense colour camera family as M2DGR (M2UD, MCD, M3DGR, Kimera-Multi) need the least camera-model work in the existing preprocessing.

### Gaps
- Per-sequence turn counts and revisit structure are not published for BotanicGarden, M2UD, MCD, GEODE or FoMo. Only route totals or figures exist. These would need the GT files (small text downloads) to compute.
- No source confirms the frame rates of FoMo's cameras, TartanDrive 2.0's image resolution, the per-sequence lists of M2UD or GrandTour, or which BotanicGarden sequences beyond the 7 samples are public.
- Not researched for lack of budget: Montmorency 2021 forest set, M3ED (Spot forest/urban), CU-Multi, CERBERUS (SubT legged), ORFD, other Spot-based campus sets, TartanDrive 1.0 specifics, TartanAir (local, synthetic, not a ground robot).
- The NCLT 5 Hz camera rate comes from a secondary summary in search results and was not checked against the NCLT paper.

## Q2. Per-sequence details: lengths, turns, revisits, lighting, camera, GT accuracy (incl. ViViD++ local)

### Takeaway
Long, non-looping, daytime routes with turns exist in these places:
- **MCD:** KTH/TUHH day routes of 0.9-1.4 km at walking speed; NTU day routes of 0.6-3.2 km by ATV.
- **M2UD:** campus/park/rural categories averaging about 0.5-1.9 km per sequence.
- **BotanicGarden:** 480-766 m sample sequences, but loops are "designed in all sequences".
- **FusionPortableV2:** only ugv_campus00 (898 m).

ViViD++ campus (local) is a 3.6 km car loop at about 8 m/s with 7-8 sharp turns. It closes on itself (28 % of the path revisited). Lighting: day1/day2 daytime, plus evening and night versions. GT is RTK-GPS position only. Its domain is driving, the case where KITTI showed no gain.

### Cited Findings
- **ViViD++ local mirror:**
  - Contents: driving_full only (campus_day1/day2/evening/night, city_day1/day2/evening/night), as rosbags plus extracted images and LiDAR, downloaded 31.10.2023. About 676 GB total; campus bags are 23-48 GB each — [local 00_README.txt](file:///storage/group/dataset_mirrors/01_incoming/vividpp/00_README.txt).
  - `calibration/driving_files` and `calibration/driving_results` are not readable (permission denied) for user treh — [local mirror](file:///storage/group/dataset_mirrors/01_incoming/vividpp/).
- **ViViD++ campus, computed locally** from gpslist_enu.txt and imglist.txt ([local driving_full](file:///storage/group/dataset_mirrors/01_incoming/vividpp/driving_full/)):

| Sequence | Length | Duration | Mean speed | Sharp turns | Revisit | Start-to-end gap |
|---|---|---|---|---|---|---|
| campus_day1 | 3622 m | 446 s | 8.1 m/s | 7 | 0.28 | 5 m |
| campus_day2 | 3622 m | 463 s | — | 8 | 0.28 | 7 m |
| campus_evening | 3628 m | 438 s | — | 7 | 0.28 | 14 m |
| campus_night | 3617 m | 445 s | — | 8 | 0.28 | 3 m |
| city_day1 (comparison) | 9185 m | 915 s | 10 m/s | 7 | 0.18 | — |

  - Every campus run covers the same 678x580 m footprint.
  - Images are 1280x1024 RGB at 30 Hz as extracted (about 13.1-13.9k per sequence). GPS is 20 Hz ENU. There are about 4.4k LiDAR .npy files.
- **ViViD++ paper:** driving RGB camera is a Flea3 FL3-U3-13E4C-C, 1280x1024 at 60 Hz. GT is dual-antenna RTK-GPS (NovAtel Pwrpak7 E-1), position only, accuracy not stated. Campus route 3.6 km. Durations: day1 445 s, day2 463 s, evening 438 s, night 445 s. LiDAR is an Ouster OS1-64. No SLAM/VO numbers are reported for driving — [ViViD++ paper](https://ar5iv.labs.arxiv.org/html/2204.06183).
- **BotanicGarden:**
  - The robot moves up to about 15 cm per 10 Hz LiDAR frame (≈1.5 m/s). Sample sequences average about 1 m/s (601.6 m in 583.8 s).
  - The paper notes ORB-SLAM3 stereo failed 2 of 7 sequences "due to the indistinct textures and large view change at sharp corners".
  - Loops were designed into every sequence, but visual loop detection succeeded in only 8 of 21 visual tests.
  - [BotanicGarden paper](https://arxiv.org/abs/2306.14137)
- **FusionPortableV2:** motion and challenge tags per sequence are "Smooth/Scale" for ugv_campus00, "Jerky/Fast motion" for ugv_campus01 and "Jerky/Deformable" for legged_grass — [FusionPortableV2 paper](https://arxiv.org/abs/2404.08563).
- **MCD speeds:** ATV max/median 21-37 / 11-20 km/h; handheld max/median about 6.5-8.6 / 5-6.6 km/h. Night versions exist for every campus — [MCD paper](https://arxiv.org/abs/2403.11496).
- **M2UD conditions:** darkness, smoke, snow, sandstorm, and post-rain reflections in campus. Benchmark sequences include open_08 (about 2790 m) and urban_05 (about 2808 m) — [M2UD paper](https://arxiv.org/html/2503.12387v1).
- **GEODE off-road:** the UGV completes a loop back to its start; lighting not described — [GEODE paper](https://arxiv.org/html/2409.04961v2).
- **ROVER:**
  - Park recordings are 164-183 m, Campus Large 274-385 m, Garden Small 113-125 m. Each is 3 laps of a perimeter.
  - Lighting covers day, dusk and night (21:xx-22:xx timestamps).
  - [ROVER paper](https://arxiv.org/html/2412.02506v3)
- **Camera shutter types:**
  - Global shutter: BotanicGarden, FusionPortableV2, GEODE, M2UD (D455), Oxford Spires — [BotanicGarden](https://arxiv.org/abs/2306.14137); [FusionPortableV2](https://arxiv.org/abs/2404.08563); [GEODE](https://arxiv.org/html/2409.04961v2); [M2UD](https://arxiv.org/html/2503.12387v1); [Oxford Spires](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/).
  - Rolling shutter: M3DGR's D435i and Insta360 — [M3DGR](https://github.com/sjtuyinjie/M3DGR).
  - Not stated: M2DGR — [M2DGR](https://github.com/SJTU-ViSYS/M2DGR).

### Inferences
- ViViD++ campus is long and turn-rich, but it is car-mounted on campus roads (a KITTI/Mapillary/VKITTI-like domain) and is a closed loop that will trigger loop closure.
  - By the project's own KITTI result, it is the least likely local set to show adaptation gain.
  - The calibration folder is not readable, so intrinsics must come from the ViViD++ website before use.
  - It is still worth one zero-download run as a negative control: driving domain, but on campus.
- BotanicGarden sequences probably return to the start (the loops are "designed"). Visual loop detection is weak there (8 of 21 detections), so in practice HI-SLAM2's loop closure may fire rarely. That would keep scale drift visible in ATE, but it needs checking.
- MCD handheld routes run at walking speed (about 1.5 m/s) with a 30 Hz camera, so about 0.05 m per frame. Subsampling (for example every 3rd frame) would keep the frame count manageable for 1-1.4 km routes.

### Gaps
- Day/night per sequence is not published for M2UD or GEODE off-road. ROVER's per-recording conditions were scrambled in the extracted text.
- Whether M2DGR street_05..08 and gate_03 carry the D435i colour topic was not checked. Only street_09/010 are known to lack it.
- GT accuracy figures are not stated for MCD (no number), RELLIS-3D (SLAM poses), TartanDrive 2.0 (INS), Kimera-Multi or FoMo.

## Q3. Reported monocular VO/SLAM results that indicate scale drift

### Takeaway
Direct monocular numbers exist for three of these sets:
- **FusionPortableV2:** DROID-SLAM mono reaches 43.9 m ATE on the 898 m ugv_campus00 (about 4.9 % of path) and fails on vehicle_campus00.
- **ROVER:** DROID-SLAM, ORB-SLAM3 and DPVO mono all land at 3.6-7.8 m mATE on short 115-385 m laps.
- **M2UD:** DSO reaches 32-39 m on campus/park sequences.

BotanicGarden and MCD report only stereo or visual-inertial results, and those already show 2-15 m ATE. None of the sources found evaluates HI-SLAM2, MASt3R-SLAM or VGGT-SLAM on these sets.

### Cited Findings
- **FusionPortableV2, DROID-SLAM mono pretrained (ATE)** — [FusionPortableV2 paper](https://arxiv.org/abs/2404.08563):

| Sequence | Length | DROID-SLAM mono | Best other method |
|---|---|---|---|
| ugv_campus00 | 898 m | 43.869 m | R3LIVE 1.486 m; VINS-Fusion 1.866 m |
| ugv_parking00 | 319 m | 2.019 m | — |
| legged_grass00 | 112 m | 7.011 m | — |
| handheld_escalator00 | — | 4.427 m | — |
| handheld_room00 | — | 0.118 m | — |
| legged_room00 | — | 0.135 m | — |
| vehicle_campus00 | — | failed | — |
| vehicle_highway00 | — | failed | — |

- **ROVER, monocular (mATE m / success rate)** — [ROVER paper](https://arxiv.org/html/2412.02506v3):

| Method | PiCam | D435i | T265 |
|---|---|---|---|
| DROID-SLAM | 7.76 / 94.7 % | 5.63 / 94.7 % | 77.28 / 26.3 % |
| ORB-SLAM3 | 7.82 / 79 % | 3.60 / 26 % | 4.05 / 95 % |
| DPVO | 7.79 | 6.47 | 8.22 |

  Most systems struggle in low light and dense vegetation.
- **M2UD** — [M2UD paper](https://arxiv.org/html/2503.12387v1):
  - DSO (visual only), APE in m: aggressive_04 32.64, campus_05 32.28, park_02 38.82, extreme_03 6.58, mixed_02 23.80; failed on open_08 and rural_01.
  - ORB-SLAM3 RGB-D: campus_05 9.32 m; fails on open and plaza.
  - VINS-Mono: fails on campus_05 and park_02.
- **BotanicGarden** (metric-scale VIO/stereo, not mono) — [BotanicGarden paper](https://arxiv.org/abs/2306.14137):
  - VINS-Mono ATE / RPE: 1005-00 8.617 m / 3.40 %; 1005-01 4.029 m; 1005-07 7.819 m; 1006-01 2.318 m (with loop closure); 1008-03 3.620 m (with loop closure); 1018-00 1.767 m; 1018-13 2.967 m.
  - ORB-SLAM3 stereo lost tracking on 1005-00 and 1005-07.
  - RPE is about 5-10x the KITTI leaderboard; most methods show large Z error.
- **MCD** (stereo-inertial): ntu_day_01 (3198 m) VINS 15.510 m, OpenVINS 10.605 m. At night VINS exceeds 4 m ATE when it doesn't diverge — [MCD paper](https://arxiv.org/abs/2403.11496).
- **M3DGR:** evaluates TartanVO and ORB-SLAM2 on the D435i RGB, among about 40 methods. Numbers are only in the paper — [M3DGR GitHub](https://github.com/sjtuyinjie/M3DGR).
- A search for DROID-SLAM on RELLIS-3D or BotanicGarden found no published evaluation — [search result: arXiv 2406.00929 (DROID-SLAM outdoor failure analysis, driving only)](https://arxiv.org/abs/2406.00929).

### Inferences
- FusionPortableV2 ugv_campus00 is a ready-made scale-drift testbed. The pretrained DROID-SLAM mono error (43.9 m on 898 m) is in the same regime as M2DGR street_02 frozen (124.8 m on 1485 m), while LiDAR/VIO get about 1.5 m. That leaves large headroom for a scale-stabilising prior.
- M2UD's DSO errors of 32-39 m on campus/park, against RTK GT, suggest similar headroom on its campus/park categories.
- ROVER's errors are small in absolute terms because the laps are short. Its triple-lap revisits mean loop closure will dominate, as with M2DGR street_03.

### Gaps
- No HI-SLAM2, MASt3R-SLAM, VGGT-SLAM or DPV-SLAM results were found on any of these datasets.
- The M3DGR TartanVO/ORB-SLAM2 numbers and BotanicGarden's leaderboard folder were not read.

## Q4. Download size, access (registration) and license

### Takeaway
Freely downloadable without registration:
- M2DGR, M2DGR-plus, M3DGR (partial), RELLIS-3D, BotanicGarden (7 samples), FusionPortableV2, MCD, FoMo (public S3), Oxford Spires.

Registration or a request form:
- Kimera-Multi (rosbags), GrandTour, extra BotanicGarden sequences, unreleased M3DGR sequences.

Most licenses are non-commercial academic (CC BY-NC-SA). BotanicGarden, FusionPortableV2, M2UD, GEODE, ROVER and TartanDrive 2.0 state no dataset license on the pages read.

### Cited Findings
- **M2DGR:** MIT, "for academic purpose". OneDrive per-sequence links; full set about 1.2 TB. In Oct 2025 the rosbags were being migrated and some were still uploading. GT in TUM format on GitHub — [M2DGR GitHub](https://github.com/SJTU-ViSYS/M2DGR).
- **M2DGR-plus:** GPL-3.0 badge, academic. OneDrive is "unstable" under load. Sequences 1.5-16 GB — [M2DGR-plus](https://github.com/SJTU-ViSYS/M2DGR-plus).
- **M3DGR:** MIT. OneDrive or Alipan; 225 GB total; per-sequence 1.2-36 GB (Longtime02 36.3 GB, Varying-illu03 13.5 GB, Outdoor04 13.4 GB). ROS1 bags, SHA-256 checksums — [M3DGR](https://github.com/sjtuyinjie/M3DGR).
- **RELLIS-3D:** CC BY-NC-SA 3.0. Synced rosbags: 00000 12 GB, 00001 8 GB, 00002 14 GB, 00003 8 GB, 00004 7 GB. Full images 11 GB; scan-poses file 174 MB — [RELLIS-3D GitHub](https://github.com/unmannedlab/RELLIS-3D).
- **BotanicGarden:**
  - Hosts: OneDrive, Baidu (some links passworded) and SJTU SciData. Per-sequence rosbags 13-83 GB.
  - Three more sequences (1005-05, 1006-03, 1008-01) come as image zips of about 30-34 GB plus no-vision bags of about 6 GB.
  - More sequences on request by email or application form.
  - [BotanicGarden GitHub](https://github.com/robot-pesg/BotanicGarden); [SJTU SciData record](https://scidata.sjtu.edu.cn/records/kfjy8-ex881)
- **FusionPortableV2:** Google Drive and Baidu; GT trajectories and maps released 2024-04-14. Calibration folders are per platform, and the handheld calib link may be misdirected. No license on the page — [FusionPortableV2 site](https://fusionportable.github.io/dataset/fusionportable_v2/).
- **MCD:** CC BY-NC-SA 4.0, non-commercial academic. Download page at mcdviral.github.io; per-sequence sizes not read — [MCD site](https://mcdviral.github.io/).
- **FoMo:** public S3 bucket `s3://fomo-dataset`, no AWS credentials needed; devkit on GitHub — [AWS registry](https://registry.opendata.aws/fomo-norlab/); [tutorials](https://github.com/norlab-ulaval/fomo-dataset-tutorials).
- **GEODE:** off-road subset 152 GB. The paper says it "will be publicly available" at github.com/PengYu-Team/GEODE_dataset; project page is thisparticle.github.io/geode — [GEODE paper](https://arxiv.org/html/2409.04961v2).
- **Kimera-Multi:** MIT license. Rosbags via request form; GT trajectories downloadable directly — [Kimera-Multi-Data](https://github.com/MIT-SPARK/Kimera-Multi-Data).
- **GrandTour:** registration form required. Data CC BY-SA 4.0, software MIT — [GrandTour](https://grand-tour.leggedrobotics.com/).
- **Oxford Spires:** Hugging Face and Google Drive; CC BY-NC-SA 4.0 — [Oxford Spires](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/).
- **ROVER:** about 1 TB raw, 39 recordings — [ROVER paper](https://arxiv.org/html/2412.02506v3).
- **ViViD++:** already local, 676 GB, driving_full only — [local README](file:///storage/group/dataset_mirrors/01_incoming/vividpp/00_README.txt). Public download list at urserver.kaist.ac.kr; project site [visibilitydataset.github.io](https://visibilitydataset.github.io/).
- **Publication years:**

| Dataset | Venue / year |
|---|---|
| M2DGR | data 2021 |
| M2DGR-plus | ICRA 2024 |
| M3DGR | IROS 2025 |
| RELLIS-3D | ICRA 2021 (arXiv 2011.12954) |
| BotanicGarden | RA-L 2024 |
| FusionPortableV2 | IJRR 2024 |
| MCD | CVPR 2024 |
| FoMo | arXiv 2026; DOI 10.1177/02783649261491481, a SAGE prefix, venue unconfirmed |
| M2UD | arXiv 2025 |
| GEODE | arXiv 2024; submitted to IJRR |
| Kimera-Multi | 2023 |
| TartanDrive 2.0 | 2024 |
| Oxford Spires | IJRR 2025 |
| ROVER | T-RO 2025 |
| GrandTour | data 2025, paper 2026 |

  Sources: [M2DGR-plus](https://github.com/SJTU-ViSYS/M2DGR-plus); [M3DGR](https://github.com/sjtuyinjie/M3DGR); [BotanicGarden](https://arxiv.org/abs/2306.14137); [FusionPortableV2](https://fusionportable.github.io/dataset/fusionportable_v2/); [MCD](https://mcdviral.github.io/); [FoMo](https://arxiv.org/abs/2603.08433); [M2UD](https://arxiv.org/abs/2503.12387); [GEODE](https://arxiv.org/abs/2409.04961); [Kimera-Multi](https://github.com/MIT-SPARK/Kimera-Multi-Data); [TartanDrive 2.0](https://arxiv.org/abs/2402.01913); [Oxford Spires](https://dynamic.robots.ox.ac.uk/datasets/oxford-spires/); [ROVER](https://arxiv.org/abs/2412.02506); [GrandTour](https://grand-tour.leggedrobotics.com/).

### Inferences
- One BotanicGarden sample sequence (about 50-83 GB) or one MCD day sequence is a moderate first download. Only the colour-camera topic and GT need to be extracted afterwards. A partial-topic rosbag download is not offered by any of these hosts.
- Per-sequence size cost is roughly ≤15 GB for M3DGR outdoor, about 50-80 GB for BotanicGarden, and unknown for MCD, FusionPortableV2 and M2UD.

### Gaps
- No dataset license was found on the pages read for BotanicGarden, FusionPortableV2, M2UD, GEODE, ROVER or TartanDrive 2.0. The paper licences (arXiv CC BY-NC-ND) are not dataset licences.
- Per-sequence download sizes are missing for MCD, FusionPortableV2, M2UD and FoMo. The FusionPortableV2 download page URL tried returned 404.
- GEODE's public release status was not confirmed beyond the paper's "will be publicly available".

## Q5. Which 2-3 are the best fit for ada-slam (judgement)?

### Takeaway
1. **BotanicGarden** has the best domain-gap-plus-GT combination: dense vegetation, riverside and trails, which is where RELLIS gave a gain, plus a global-shutter colour camera at 40 Hz and cm GT from a TLS map. Routes are 480-766 m with sharp corners. Its risk is loops designed into each sequence.
2. **M2UD campus/park/rural** is the closest replica of the M2DGR success case: Chinese campus ground robot, RealSense colour, RTK GT, km-scale routes, and DSO drifting 32-39 m. Its risks are the 10 Hz camera and unclear download/license.
3. **MCD day sequences** (KTH/TUHH handheld 0.9-1.4 km; NTU ATV 0.6-3.2 km) are public, CC-licensed, 30 Hz colour, with survey-map GT and long routes.

FusionPortableV2 ugv_campus00 is the best single-sequence quick test, with a published DROID-mono 43.9 m baseline. The zero-download first step is M2DGR street_09/010 through the colour fisheye.

### Cited Findings
- **BotanicGarden:**
  - Domain is thick woods, riversides, narrow trails, bridges and grasslands. Sequences include "sharp turns" and "monotonous textures".
  - Camera: 1920x1200 at 40 Hz, global shutter, hardware sync.
  - GT checked to 0.6-2.3 cm.
  - Visual methods struggle: RPE 5-10x KITTI, and ORB-SLAM3 stereo failed 2/7.
  - [BotanicGarden paper](https://arxiv.org/abs/2306.14137)
- **M2UD:**
  - Camera: D455 global-shutter colour at 10 Hz. GT: RTK at ±(8 mm + 1 ppm).
  - Campus 6 sequences / 3152 m; park 6 / 3205 m; rural 2 / 3836 m.
  - DSO 32.28 m on campus_05 and 38.82 m on park_02.
  - [M2UD paper](https://arxiv.org/html/2503.12387v1)
- **MCD:** day sequences of 297-3198 m; D455 colour at 640x480 / 30 Hz; survey-map registration GT; CC BY-NC-SA 4.0 — [MCD paper](https://arxiv.org/abs/2403.11496); [MCD manual](https://mcdviral.github.io/UserManual.html); [MCD site](https://mcdviral.github.io/).
- **FusionPortableV2 ugv_campus00:** 898 m, smooth, RTK-INS 6-DoF GT, global-shutter colour at 20 Hz. DROID-SLAM mono 43.869 m against VINS-Fusion 1.866 m — [FusionPortableV2 paper](https://arxiv.org/abs/2404.08563).
- **VGGT's training sets** (from the project brief) include MegaDepth, Mapillary, Virtual KITTI, DL3DV, Co3D and others. None of the shortlisted sets above appears in that list.

### Inferences
- **Domain distance from VGGT training:**
  - BotanicGarden (dense subtropical vegetation, low texture) and FoMo (boreal forest, snow) are the furthest. Their visual content resembles RELLIS's forest, where gains were seen.
  - M2UD's campus and park in Shenyang and Xinjiang resemble M2DGR's SJTU campus, where the biggest gains were seen.
  - MCD's KTH/TUHH European campuses and Oxford Spires' colleges are closer to MegaDepth/Mapillary-style imagery, so expect smaller gains there.
- **Turn and revisit structure:**
  - M2DGR street_09/010: confirmed non-revisiting and turn-rich (computed locally).
  - MCD and M2UD: unknown, so compute from GT before downloading bags.
  - BotanicGarden: loops are certain, but visual loop detection is weak.
  - GEODE off-road and ROVER: loop/lap structure.
- **Image quality and tracker-break risk:**
  - Global-shutter sets (BotanicGarden, M2UD, FusionPortableV2, GEODE) are safer than rolling-shutter M3DGR.
  - Legged (GrandTour, FusionPortableV2 legged) and fast ATV (TartanDrive 2.0 at 15 m/s; MCD NTU at up to 37 km/h) motion raises blur and jerk risk.
- **Recommended order:**
  1. M2DGR street_09/010 through forward-fisheye rectification (zero download, same GT pipeline).
  2. FusionPortableV2 ugv_campus00 (one sequence, published DROID-mono baseline).
  3. BotanicGarden 1006-01 / 1008-03 / 1005-00 (the 600-766 m forest routes).
  4. M2UD campus/park, once the download is verified.
  5. MCD kth_day_06 / tuhh_day_03 / ntu_day_10.
- **Run ViViD++ campus_day1 only as a driving-domain negative control,** expecting no gain, as on KITTI.

### Gaps
- Fit is judged from published metadata. Turn and revisit counts for BotanicGarden, M2UD and MCD should be computed from their GT text files before committing to large bag downloads.
- How well VGGT and Omnidata already perform on these domains (the "far from training" condition) is untested. No published depth-prior evaluations on them were found.
