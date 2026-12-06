# Aerial and low-altitude UAV datasets (non-agricultural) as a monocular-SLAM / online depth-adaptation benchmark for ada-slam

Scope note: researched 2026-11-20. "Local measurement" means numbers I computed myself from the files on the shared mirror (`/storage/group/dataset_mirrors/01_incoming/multifly`). I computed them from `ins/ins.csv` (100 Hz INS) restricted to each flight's image time span, using the `calibration.json` extrinsic. These are not published figures.

## Q1. Which aerial datasets meet the hard requirements (sequential monocular RGB >= ~10 Hz, known intrinsics, accurate 6-DoF or 3-D GT)?

### Takeaway
Few public aerial datasets pass every hard requirement. The ones that do: **MARS-LVIG** (with **UAVScenes** for 6-DoF poses and LiDAR depth), **MUN-FRL**, **Zurich Urban MAV** (GT only at 1 fps), **AerialVL** (only 1.5 m GNSS GT), and the short real-flight sets **M3ED-drone**, **GrAco-aerial**, **ForVis** and **NTU VIRAL**/**EuRoC**/**UZH-FPV** (grayscale or short; poor fit). The locally mirrored **MultiFly** passes all hard requirements: full-rate 10 Hz RGB and 6-DoF RTK-INS. **VPAIR**, the publicly released part of **ALTO**, **UseGeo**, **WildUAV**, **Dronescapes** and **UAVD4L** are photogrammetry, place-recognition or localization sets, and they fail or only partly meet the "sequential video + trajectory" requirement. The synthetic sets (Mid-Air, TartanAir, SynDrone) qualify technically, but DROID-SLAM was trained on TartanAir.

### Cited Findings

**MultiFly (local mirror, Fraunhofer IVI + TUM; paper Oct 2026)**
- Local mirror README: "MultiFly MultiModal Aerial Dataset", source "internal Fraunhofer Sharepoint, public version available soon", downloaded Nov. 2026 — [local 00_README.txt](/storage/group/dataset_mirrors/01_incoming/multifly/00_README.txt)
- 8 flights `scene_{1..4}_{30,50}m`. Each has RGB `cam_4` 2048x1536 at ~10 Hz, not undistorted (PNG). It also has INS at 100 Hz (quaternion body->world, position, velocity, `pos_std`, `gnss_status` 2=RTK), GNSS fixes at 4 Hz, and a UTM-32N world frame. — [local README.md](/storage/group/dataset_mirrors/01_incoming/multifly/README.md)
- Calibration: pinhole fx=1732.37, fy=1736.38, cx=1025.32, cy=756.75, radtan k1=-0.138, k2=0.103, p1=-0.00083, p2=0.00045, k3=-0.0556, plus a 4x4 T_imu_cam — [local calibration.json](/storage/group/dataset_mirrors/01_incoming/multifly/calibration.json)
- Local mirror also holds `dop/` (10 orthophoto GeoTIFF tiles) and `dsm/` (10 `*_20_DOM.tif` tiles; Bavarian "DOM" = digital surface model, likely 20 cm grid; my interpretation of the file names). Total on disk is 502 GB, including about 269 GB of zips. The local copy has only RGB `cam_4` + INS: no LiDAR, thermal or radar. — local `ls`/`du`
- Image counts per flight (local count): 1_30m 8654, 1_50m 7618, 2_30m 6801, 2_50m 5132, 3_30m 7578, 3_50m 5894, 4_30m 6829, 4_50m 4961 (total 53,467) — local measurement
- Public paper: "MultiFly: A Real-World Multimodal Aerial Dataset with Annotation-Efficient Label Transfer and Cross-Modal Semantic Consistency", arXiv 2610.10359v2 (14 Oct 2026). Authors are Gross, Greiner, Spannaus, ..., Cremers, from Fraunhofer IVI (Autonomous Aerial Systems), TU Munich, MCML, Cambridge and TH Ingolstadt — [arXiv](https://arxiv.org/html/2610.10359)
- Sensors per the paper: EmQopter Q6500 UAV with a FLIR Blackfly S GigE BFS-PGE-31S4C-C + Tamron M112FM06 (2048x1536, 10 Hz, 8-bit Bayer, FOV 62°x48°). Also an IRCAM NIK III thermal camera (1280x1024), an Ouster OS1-128 (10 Hz, 90° forward sector), 2x Continental ARS 548 radar, and an OxTS xRED dual-antenna GNSS-RTK-aided INS at 100 Hz (6-DoF). Sync is PTP. **The whole rig is pitched down 45°.** — [arXiv](https://arxiv.org/html/2610.10359)
- Flights: 30 m and 50 m AGL at 3 m/s, flown as an automated **double-grid** pattern (OccuFly strategy) with 40% nominal side overlap. Four suburban scenes in the Ingolstadt area, 56,700 m² in total, in summer (sunny and cloudy). **The public samples are subsampled to every 2nd frame (30 m) and every 3rd frame (50 m)**, giving 17,272 synchronized samples. Semantic labels cover 15 classes. — [arXiv](https://arxiv.org/html/2610.10359)
- Release: the paper points to github.com/markus-42/multifly. The page header shows CC BY-NC-SA 4.0, and it is unclear whether that covers the data. — [arXiv](https://arxiv.org/html/2610.10359). A third-party summary says the README reads "Data and Code coming soon" (I did not verify this myself) — [alphaxiv](https://www.alphaxiv.org/abs/2610.10359)

**MARS-LVIG (HKU MaRS, IJRR 2024)**
- DJI M300 RTK carrying a Livox Avia LiDAR, a Hikvision CA-050 RGB camera and a u-blox ZED-F9P raw GNSS receiver. Position GT comes from the M300 RTK; mapping GT is a DJI L1 scan. The site lists 23 sequences, distributed as rosbags on Google Drive under CC BY-NC-SA 4.0 (academic use) — [MARS-LVIG site](https://mars.hku.hk/dataset.html)
- Camera: Hikvision CA-050-11UC4, **global shutter**, 5 mm lens, hardware-triggered at **10 Hz**, mounted **downward-looking** under the UAV. The paper's comparison table gives 2448x2048 RGB. The IMU runs at 200 Hz. — [IJRR paper PDF](https://chennan.site/files/IJRR-LVIG.pdf)
- RTK GT accuracy is 1 cm + 1 ppm·D horizontal and 1.5 cm + 1 ppm·D vertical. The DJI L1 map is accurate to 10 cm horizontally and 5 cm vertically. — [IJRR paper PDF](https://chennan.site/files/IJRR-LVIG.pdf)
- The GT is position only: UAVScenes describes MARS-LVIG as "offering only 4-DoF poses" — [UAVScenes arXiv](https://arxiv.org/html/2507.22412v1)
- License conflict: the website says CC BY-NC-SA 4.0 — [site](https://mars.hku.hk/dataset.html). A search summary of the HKU repository record says CC BY-NC-ND 4.0, which I did not verify — [HKU repository](https://repository.hku.hk/handle/10722/339450)

**UAVScenes (ICCV 2025), a re-annotation of MARS-LVIG**
- Adds full per-frame **6-DoF poses**, reconstructed with DJI Terra SfM initialized from GNSS; accuracy is reported only qualitatively. Covers 20 sequences (all except Featureless) and about 120k camera frames at 2448x2048, 10 Hz, hardware-synced with the LiDAR. Depth GT is "derived from the corresponding LiDAR frame". Code and data are at github.com/sijieaaa/UAVScenes. — [UAVScenes arXiv](https://arxiv.org/html/2507.22412v1)

**MUN-FRL (Memorial Univ. Newfoundland, IJRR 2024)**
- Platforms: DJI M600 hexacopter and the NRC Bell 412 ASRA helicopter, sharing an interchangeable payload. **Nadir** camera: FLIR BFS-U3-16S2M-BD, global shutter, 20 Hz, mono + RGB topics. **Forward** camera: FLIR BFS-PGE-04S2C-CS, 720x540, 20 Hz, mono + RGB. Also a downward VLP-16 at 10 Hz, an Xsens MTi-30 at 400 Hz, and simpleRTK2B RTK + PPK 3-D position at 5 Hz. Sensors are hardware-synced; data is on Google Drive under CC BY 4.0 (updated Mar 2026). Bell-412 calibration was added in Mar 2026. — [MUN-FRL docs](https://mun-frl-vil-dataset.readthedocs.io/en/latest/)
- Nadir resolution conflict: the docs say 1140x1080 ([docs](https://mun-frl-vil-dataset.readthedocs.io/en/latest/)) and the paper says 1440x1080 ([arXiv](https://arxiv.org/html/2310.08435v1))
- GT: the DJI sequences have PPK position only, with orientation coming from a VINS-Fusion+GNSS solution (an estimate). The Bell 412 sequences add `/fix_frl`, a 6-DoF pose from the helicopter's flight log. — [arXiv](https://arxiv.org/html/2310.08435v1)

**Zurich Urban MAV (UZH RPG, IJRR 2017)**
- GoPro Hero 4, 1920x1080, rolling shutter (30 ms readout). Fotokite MAV at **5-15 m** above ground over a ~2 km path, 81,169 images. GT is a photogrammetric Pix4D reconstruction, **subsampled at 1 fps**, with no numeric accuracy given. 28 GB zip, released "with no restriction" including commercial use. — [Zurich MAV page](https://rpg.ifi.uzh.ch/zurichmavdataset.html)
- 30 Hz video per the comparison table in the NTU VIRAL paper (via search summary) — [NTU VIRAL arXiv](https://arxiv.org/pdf/2202.00379.pdf). The MARS-LVIG comparison table lists it as 1920x1080 RGB, photogrammetric GT, ≤15 m, ≤150,000 m² — [MARS-LVIG PDF](https://chennan.site/files/IJRR-LVIG.pdf)

**AerialVL (RA-L 2024)**
- FLIR BFS-U3-31S4C-C RGB on a gimbal. 11 sequences of 3.7-11 km, about 70 km in total, Qingdao. GT is a NovAtel OEM718D GNSS at about **1.5 m RMS single-point (no RTK)**. Hosted on HuggingFace, Tsinghua Cloud and Baidu; the repo is MIT-licensed with no separate data license. Raw rosbags for the T-RO paper were released 2026-05-06 (Baidu). — [AerialVL GitHub](https://github.com/hmf21/AerialVL)

**ALTO (CMU, 2022)**
- Bell helicopter with a **nadir**, non-gimbaled IDS UI-5250RE-C (1600x1200, global shutter, Bayer, **20 Hz**, 3.5 mm lens). GPS-INS is a NovAtel SPAN OEMV + LITEF LCI-1 at 200 Hz, **1.5 m RMS horizontal** single-point. There is also a laser altimeter. Two runs of **260 km and 150 km** over Ohio/Pennsylvania. — [ALTO arXiv](https://arxiv.org/pdf/2207.12317)
- Public availability: only the ICRA-2022 GPR competition subsets on Dropbox; the full dataset is "Coming soon!" — [ALTO GitHub](https://github.com/MetaSLAM/ALTO)

**VPAIR (2022)**
- Fixed-wing aircraft at 300-400 m AGL over 107 km (Bonn to Eifel). 2,706 query/reference image pairs + 10,000 distractors per the repo (the paper gives 2,788/12,788). 6-DoF reference poses; academic use via a request form. — [VPAIR arXiv](https://arxiv.org/pdf/2205.11567.pdf), [VPAIR GitHub](https://github.com/AerVisLoc/vpair)

**UseGeo (ISPRS Open J. 2024)**
- UAV nadir imagery + LiDAR over urban and peri-urban areas, with GT point clouds and depth maps. Intended for SfM/MVS and monocular depth from nadir images. Hosted at github.com/3DOM-FBK/usegeo. — [UseGeo site](https://usegeo.fbk.eu/data), [DOAJ record](https://doaj.org/article/7ad26c0f8d444c02acee8fd735e10949)
- Average flight height about 80 m — [ISPRS TC12 report](https://WWW.ISPRS.org/society/si/SI-2021/TC12_Application_(Francesco_Nex)_Report.pdf)

**WildUAV (UT Cluj, 2021/22)**
- High-resolution RGB "image sequences from the mapping dataset" with photogrammetric (SfM/MVS) positions and depth. Semantic labels added Jan 2022. GitHub hrflr/wuav. The page does not mention video. — [WildUAV page](https://users.utcluj.ro/~horatiuflorea/sepca/dataset_wilduav.html)

**Dronescapes (2023; v2/v3 2025)**
- Drone videos from Romania and Norway. Depth and normals come from SfM. About 200 GB on HuggingFace. — [Dronescapes site](https://sites.google.com/view/dronescapes-dataset), [HF card](https://huggingface.co/datasets/Meehai/dronescapes)
- SfM depth and normal GT exist for only one of the three test scenes "due to unreliable reconstructions" — [arXiv 2510.10068](https://arxiv.org/pdf/2510.10068)

**UAVD4L (3DV 2024)**
- 6-DoF UAV localization against a textured oblique-photogrammetry model. GT from RTK-GPS + ground control points; GitHub RingoWRW/UAVD4L — [UAVD4L arXiv](https://arxiv.org/abs/2401.05971v1)
- OrthoLoC reports projection errors / misaligned reference data in UAVD4L — [OrthoLoC](https://arxiv.org/pdf/2509.18350)

**M3ED (UPenn, CVPRW 2023)**
- Car, Spot and UAV platforms. Sensors: stereo Prophesee Gen4 event cameras (1280x720), grayscale and RGB cameras, an Ouster OS1-64U, and RTK. CC BY-SA 4.0, hosted on AWS. — [AWS registry](https://registry.opendata.aws/m3ed/), [CVPRW paper](https://openaccess.thecvf.com/content/CVPR2023W/EventVision/html/Chaney_M3ED_Multi-Robot_Multi-Sensor_Multi-Environment_Event_Dataset_CVPRW_2023_paper.html)
- Falcon (drone) sequences:
  - indoor: flight_1-3
  - outdoor day: fast_flight_1-3, penno_cars, penno_parking_1-3, penno_plaza, penno_trees
  - night: high_beams, penno_parking_1-2
  - **forest**: into_forest_1/2/4, road_1-3, road_forest, up_down

  Each provides depth, pose (HDF5 + evo txt) and point clouds. — [M3ED sequences](https://m3ed.io/sequences/)

**GrAco (SYSU, RA-L 2023)**
- 6 ground + 8 aerial sequences on the SYSU Guangzhou campus. Inter-robot encounters are designed in. Centimetre-level RTK GT in a local ENU frame; ROS1/ROS2 bags. — [GrAco site](https://sites.google.com/view/graco-dataset) (via search summary)
- UAV: DJI Matrice 600. Sensor suite (not split per platform on the page): 2x FLIR BFS-U3-16S7C at 20 Hz, VLP-16, NovAtel PwrPak7D-E1 (IMU 125 Hz, GPS 10 Hz) — [GrAco system page](https://sites.google.com/view/graco-dataset/system)

**ForVis (Univ. Maine, arXiv Sep 2026)**
- 5-inch quadrotor. Cameras: RealSense D435i (RGB 848x480 at 30 Hz) and OAK-D Pro W (RGB 640x400 at 20 Hz, stereo 1280x800 at 40 Hz), tilted down 22-33°. 12 flights (meadow, above-canopy, under-canopy), **each about 35-58 s**: 563.8 s, 1,096.8 m and 28.1 GB in total. RTK about 2 cm in the open; **under canopy RTK is unreliable (1.64-2.78 m)**. Google Drive; no dataset license stated. — [ForVis arXiv](https://arxiv.org/html/2609.35482)

**Classic MAV VIO sets**
- **EuRoC MAV** (IJRR 2016):
  - 752x480 **monochrome** stereo at 20 Hz
  - 11 indoor sequences (Machine Hall, Vicon Room)
  - GT from a Leica MS50 (position) and Vicon (6-DoF)

  — [ETH ASL](https://projects.asl.ethz.ch/datasets/euroc-mav/), [TUM-VI paper](https://arxiv.org/pdf/1804.06120)
- **NTU VIRAL** (IJRR 2022):
  - 2x uEye **grayscale** 752x480 at 10 Hz on a DJI M600 Pro
  - GT from a Leica Nova MS60 prism tracker
  - 18 sequences of 181-583 s, 4-9.4 GB each
  - CC BY-NC-SA 4.0

  — [NTU VIRAL site](https://ntu-aris.github.io/ntu_viral_dataset/), [arXiv](https://arxiv.org/pdf/2202.00379.pdf)
- **UZH-FPV** (ICRA 2019):
  - FPV racing quadrotor; images from a Snapdragon Flight board plus an mDAVIS-346 and the pilot's FPV RGB camera
  - indoor and outdoor racetrack and free-form laps
  - 6-DoF GT from a Leica Nova MS60 laser tracker
  - CC BY-NC-SA 3.0

  — [UZH-FPV site](https://fpv.ifi.uzh.ch/)
- **Blackbird** (IJRR 2020):
  - more than 10 h, 176 flights / 18 trajectories, each flight about 3-4 min
  - camera streams are **photorealistic FlightGoggles renders** at 120 Hz
  - mocap GT at 360 Hz, mm-level

  — [Blackbird arXiv](https://arxiv.org/pdf/1810.01987)

**Synthetic**
- **Mid-Air** (CVPRW 2019): 3 RGB cameras, 1024x1024 at 25 Hz, 54 trajectories, 79 min, more than 420k frames. Depth, normals and semantics in several weather and season conditions. midair.ulg.ac.be. — [Mid-Air CVPRW](https://openaccess.thecvf.com/content_CVPRW_2019/html/UAVision/Fonder_Mid-Air_A_Multi-Modal_Dataset_for_Extremely_Low_Altitude_Drone_Flights_CVPRW_2019_paper.html), [25 Hz/1024 per arXiv 2404.17745](https://arxiv.org/pdf/2404.17745)
- **TartanAir** (2020): 30 environments, 1037 sequences of 500-4000 frames — [TartanAir arXiv](https://arxiv.org/pdf/2003.14338)
  - TartanAir V2 provides RGB, depth, poses and flow, but "does not feature realistic noise and blur dynamics" — [arXiv 2603.21785](https://arxiv.org/pdf/2603.21785)
  - The local mirror holds V1 (downloaded 2022-09, 18 environment folders with Easy/Hard) — local `ls` of `/storage/group/dataset_mirrors/01_incoming/tartanair/dataset`
- **SynDrone** (2023): synthetic (CARLA) urban multi-height UAV data, 72k labeled samples — [SynDrone arXiv](https://arxiv.org/pdf/2308.10491) (via search summary)

**Excluded or not aerial**
- **FusionPortableV2** (IJRR 2025): its platforms are handheld, legged, UGV and vehicle, with **no drone** — [arXiv 2404.08563](https://arxiv.org/abs/2404.08563v2)
- **Kagaru** (QUT, flight 2010): RC aircraft with a downward stereo pair, XSens MTi-g INS/GPS GT, 20-100 m altitude, ~20 m/s, "90 second portion", RAR parts of 1.95 GB — [QCR Kagaru](https://qcr.github.io/dataset/kagaru)
- **AgriLiRa4D** (Dec 2025) is an agricultural UAV SLAM set (LiDAR/4D-radar/IMU, FINS-RTK GT) and is out of scope here — [arXiv 2512.01753](https://arxiv.org/abs/2512.01753)
- **CTU-MRS slam_datasets**: a forest sequence of about 1.25 km with LiDAR, IMU, RGB-D and RTK. It is LiDAR-focused. — [GitHub](https://github.com/ctu-mrs/slam_datasets) (via search summary)

### Inferences
Screening against the hard requirements:

| Dataset | Mono RGB video >=10 Hz | GT | Verdict |
|---|---|---|---|
| MultiFly (local) | yes, 10 Hz, 2048x1536, oblique 45° | 6-DoF RTK-INS 100 Hz | passes |
| MARS-LVIG / UAVScenes | yes, 10 Hz, 2448x2048, nadir, global shutter | RTK position (cm); 6-DoF via UAVScenes SfM | passes |
| MUN-FRL | yes, 20 Hz nadir + forward, global shutter | PPK position; 6-DoF only on Bell 412 (flight log) | passes |
| Zurich Urban MAV | yes, 30 Hz GoPro, rolling shutter | photogrammetric, 1 fps, no accuracy figure | passes, weak GT |
| AerialVL | RGB gimbal; frame rate not found | 1.5 m single-point GNSS | marginal (GT noisy, rate unknown) |
| M3ED drone | RGB camera present; specs not found | pose provided; method not found | probably passes; short |
| GrAco aerial | 20 Hz FLIR; colour unclear | cm RTK | probably passes; campus, encounters |
| ForVis | 20-30 Hz RGB | RTK in open only | passes, but flights under 60 s |
| EuRoC / NTU VIRAL / UZH-FPV | grayscale | mocap / laser tracker | fails the RGB requirement |
| Blackbird | rendered | mocap | not real imagery |
| ALTO | 20 Hz nadir RGB | 1.5 m GPS-INS | full data unreleased |
| VPAIR, UseGeo, WildUAV, Dronescapes, UAVD4L | sparse stills / localization queries | SfM / RTK | fail or only partial |
| Mid-Air, TartanAir, SynDrone | synthetic | exact | technically pass; TartanAir is DROID's training set |

- Only the local MultiFly copy is the full-rate 10 Hz stream. The public release is subsampled to about 5 Hz (30 m) and about 3.3 Hz (50 m), so for SLAM the local mirror is strictly better than what will be published.
- MultiFly's local mirror has a DSM (DOM tiles) and orthophotos. Ray-casting the DSM from the 6-DoF INS pose would give a dense metric depth GT for evaluating the VGGT prior, which none of the other candidates except UAVScenes offers. I have not tested this.

### Gaps
- MARS-LVIG per-sequence data size and the exact trajectory shapes (lawnmower vs loop) were not found. The camera FOV is not given; with a 5 mm lens and a 2/3" sensor I estimate about 80° horizontal, which is my calculation, not a published figure.
- M3ED Falcon RGB camera specs (resolution, rate, orientation), its GT method and sequence durations were not retrievable: the CVPRW PDF returned 403, and the m3ed.io pages lacked the specs.
- GrAco aerial camera orientation, altitude, sequence lengths and license were not found.
- AerialVL frame rate, resolution and altitude were not stated on the repo.
- UseGeo and WildUAV frame interval and image counts were not found; both look like photogrammetric stills, which is my inference.
- Not researched for lack of time: Hilti/SubT drone sequences, TreeScope, FoMo, "SnowLeopard", other AirSim-based sets, TartanAir V2 counts, and the UAVD4L sequence list.

## Q2. Camera orientation, altitude, speed — and does monocular DROID-style SLAM work on nadir/oblique aerial video at 30-130 m?

### Takeaway
Monocular SLAM does run on nadir footage at 80-130 m. DROID-SLAM's mean horizontal error on MARS-LVIG is about 2.4% of path length, after a planar similarity alignment. It drifts progressively, though, and vertical/scale error is poor. A 2026 benchmark concludes monocular SLAM alone is "insufficient". ORB-SLAM3 mono-inertial fails on most fast MARS-LVIG flights, and DROID/DPVO give tens of metres of ATE on UAVD4L. The oblique 45° view at 30-50 m (MultiFly) has much more parallax than nadir footage, but I found no published SLAM results on it.

### Cited Findings

**Orientation, altitude and speed per dataset**
- MARS-LVIG: downward-looking, 80-130 m, 3-12 m/s. Each scene is flown at three cruise speeds over the same waypoints, with "coordinated turns", "continuous without pauses at waypoints". — [IJRR PDF](https://chennan.site/files/IJRR-LVIG.pdf), [site](https://mars.hku.hk/dataset.html)
- MUN-FRL:
  - DJI M600 flown at 100-120 m
  - Bell412-1 up to 25 m (low over a runway); Bell412-6 up to 120 m
  - nadir and forward cameras; the lens HFOV is listed as 127.6°

  — [MUN-FRL arXiv](https://arxiv.org/html/2310.08435v1)
- MultiFly: rig pitched 45° down, 30/50 m AGL, 3 m/s — [arXiv](https://arxiv.org/html/2610.10359)
  - Local measurement: the camera optical axis has a median of 41-43° from nadir (p95 about 48°) in all 8 flights. Median speed is 2.8-2.9 m/s; the 99th-percentile speed is 4.5-5.0 m/s, except 10 m/s in scene_1_30m.
- Zurich Urban MAV: 5-15 m altitude — [page](https://rpg.ifi.uzh.ch/zurichmavdataset.html)
- ALTO: helicopter, nadir — [arXiv](https://arxiv.org/pdf/2207.12317)
- VPAIR: 300-400 m — [arXiv](https://arxiv.org/pdf/2205.11567.pdf)
- ForVis: 22-33° down-tilt, maximum speeds 3.6-10.1 m/s — [arXiv](https://arxiv.org/html/2609.35482)

**Published monocular SLAM results on aerial footage**
- "Evaluation of Monocular SLAM Systems on High-Altitude Nadir UAV Footage" (Spagnolo, Dobrevski, Skočaj; arXiv 2608.18632, Aug 2026) evaluates ORB-SLAM3, DROID-SLAM, DPVO, MASt3R-SLAM and VGGT-SLAM 2.0 on four sets:
  - DJI Mini 3, 110-120 m (5 sequences)
  - Google Earth Studio, 150-800 m
  - ALTO
  - 18 MARS-LVIG cruise sequences

  The metric is horizontal MAE as a percentage of XY path length, after a planar Umeyama similarity alignment. — [arXiv 2608.18632](https://arxiv.org/html/2608.18632)
  - On MARS-LVIG, mean ± SD: DPVO 2.24 ± 1.75, **DROID 2.38 ± 2.32**, VGGT-SLAM2 3.08 ± 1.59, ORB-SLAM3 3.09 ± 2.32, MASt3R 4.23 ± 2.23. MASt3R-SLAM failed on HKisland03. — same source
  - On ALTO: DROID 8.03 ± 9.85, ORB-SLAM3 6.61, MASt3R 18.36. The text says "no method yields a usable trajectory" on the long ALTO splits. — same source
  - On DJI 110-120 m: DROID 0.58 ± 0.75, MASt3R 0.53 — same source
  - Vertical RMSE exceeds 100 m in 29 of 34 completed GES/ALTO runs. DROID-SLAM "drifts progressively on large-area sequences without a discrete failure". MASt3R does poorly over homogeneous valleys. — same source
  - DROID-SLAM, MASt3R-SLAM and VGGT-SLAM 2.0 reach about 30 GB VRAM; DPVO uses under 3 GB. — same source
  - Conclusion, quoted: "Current monocular SLAM methods are by themselves therefore insufficient for reliable visual-only aerial navigation." — same source
- MARS-LVIG's own baselines, ORB-SLAM3 in monocular-inertial mode with loop closure (Table 5):
  - HKairport01 3.86 m (0.189%), HKisland01 1.06 m
  - AMtown01 93.53 m (1.83%)
  - AMvalley01 32.14 m, AMvalley02 50.21 m
  - **failed** on HKairport03, HKairport_GNSS02/03, HKisland02/03, HKisland_GNSS03, AMtown02/03 and AMvalley03

  — [IJRR PDF](https://chennan.site/files/IJRR-LVIG.pdf)
- More MARS-LVIG failure modes:
  - all methods (LIO-Livox, FAST-LIO2, ORB-SLAM3, R3LIVE) failed on the Featureless sequences, which include a 20 m low flight over a runway
  - G-VINS "fails at rapid turns"
  - G-VINS fails over the sea, because moving waves give no stationary features

  — [IJRR PDF](https://chennan.site/files/IJRR-LVIG.pdf)
- On UAVD4L (19 sequences, Changsha), OrthoTrack reports DPVO Sim(3) ATE of about 33.7 and DROID-SLAM about 32.5 — [OrthoTrack arXiv 2606.25245](https://arxiv.org/pdf/2606.25245). This comes from a search snippet; the PDF exceeded the fetch limit, so I could not verify the units or the table.
- MUN-FRL baselines are VIO, not monocular SLAM:
  - VINS-Fusion RMSE: Quarry-1 11.27 m, Quarry-2 13.26 m, Lighthouse 8.53 m
  - VINS-Fusion on Bell412-1/3/4/5/6: 102.6 / 56.35 / 352.4 / 63.96 / 259.3 m (drift 1.3-9.6%); it failed on Bell412-2 (rolling initialization)
  - A-LOAM failed on all Bell 412 sequences

  — [MUN-FRL arXiv](https://arxiv.org/html/2310.08435v1)
- ForVis: across seven stereo/VIO methods, 6.3% of 504 runs failed. Above-canopy flights had the highest failure rate (20%), mostly from **scale divergence**. — [ForVis arXiv](https://arxiv.org/html/2609.35482)
- DROID-SLAM was trained on synthetic TartanAir — [DROID-SLAM arXiv](https://arxiv.org/pdf/2108.10869)

### Inferences
- DROID-style monocular tracking does not break on nadir 80-130 m video. It gives a few % of path length horizontally, which on a 2-7 km MARS-LVIG flight means roughly 40-170 m of error. That leaves headroom for a scale-stabilizing depth prior. Scale and vertical error are where the published systems are weakest, and that is exactly the axis ada-slam's adaptation targets.
- **Far-field caveat specific to ada-slam:**
  - At 80-130 m nadir, every pixel lies at about 80-130+ m depth.
  - At MultiFly's 45° pitch and 62°x48° FOV, slant depth across the image is roughly 32-84 m at 30 m AGL and 54-140 m at 50 m AGL (my geometry).
  - The project's KITTI/Omnidata findings point to far-field trouble: ceiling and pedestal effects, and an Omnidata mask that is zero past 30 m. So on aerial data the depth-prior handling (ceiling/pedestal/mask) will be in play over the whole image, not just at the horizon.
- Oblique 45° (MultiFly) gives more depth variation and parallax than nadir (MARS-LVIG), so DROID-style tracking and scale estimation should be better conditioned. Nadir over flat valleys and sea is the documented failure regime.
- The 30 GB VRAM figure for DROID-class systems in the benchmark implies the shared 24 GB RTX 4090 needs heavy downsampling of 2448x2048 or 2048x1536 frames, which HI-SLAM2 does anyway at about 512 px.

### Gaps
- I found no published DROID-SLAM, HI-SLAM2, MASt3R-SLAM or VGGT-SLAM results on MultiFly, MUN-FRL, Zurich Urban MAV, AerialVL or M3ED-drone.
- No standard ATE in metres for DROID on individual MARS-LVIG sequences: the nadir benchmark gives only horizontal %MAE in its Table 1.

## Q3. Which datasets are out-of-distribution for VGGT vs likely in-distribution?

### Takeaway
The strongest OOD candidates are real nadir and oblique low-altitude footage over non-urban terrain: the MARS-LVIG Armenian valley and rural town and the HK island/sea, the MUN-FRL Newfoundland quarry and rocky coast, and the M3ED and ForVis forest flights. MultiFly's suburban/rural Bavarian oblique views are moderately OOD. Urban low-altitude forward video such as Zurich Urban MAV (5-15 m streets) is likely close to VGGT's Mapillary/MegaDepth/BlendedMVS training data.

### Cited Findings
- Environments:
  - MARS-LVIG: aero-model airfield (HK), island (HK), rural town (Armenia), valley (Armenia) — [IJRR PDF](https://chennan.site/files/IJRR-LVIG.pdf)
  - MUN-FRL: quarry (rocks, prairies) and rocky ocean front with waves (Newfoundland, DJI); urban areas, airports and highways around Ottawa (Bell 412) — [MUN-FRL arXiv](https://arxiv.org/html/2310.08435v1)
  - MultiFly: four suburban scenes, Ingolstadt area — [arXiv](https://arxiv.org/html/2610.10359)
    - Local thumbnails I viewed show a wastewater/industrial site next to fields, a conifer/deciduous forest edge with a playground, farm buildings with a solar roof and tanks, and a highway beside a storage yard — local measurement (visual inspection)
  - M3ED drone: forest sequences into_forest_*, road_forest, up_down, plus campus (penno_*) — [M3ED sequences](https://m3ed.io/sequences/)
  - ForVis: meadow, above-canopy and under-canopy forest in Maine — [ForVis arXiv](https://arxiv.org/html/2609.35482)
  - Zurich Urban MAV: urban streets at 5-15 m — [page](https://rpg.ifi.uzh.ch/zurichmavdataset.html)
  - AerialVL: Qingdao, varied heights — [GitHub](https://github.com/hmf21/AerialVL)
  - ALTO: Ohio/Pennsylvania farmland, forest and towns — [arXiv](https://arxiv.org/pdf/2207.12317)
- VGGT's training list is in the task brief (Co3D, BlendedMVS, DL3DV, MegaDepth, Kubric, WildRGB, ScanNet, HyperSim, Mapillary, Habitat, Replica, MVS-Synth, PointOdyssey, Virtual KITTI, Aria). I did not independently verify which of these contain nadir drone imagery.

### Inferences
- Nadir and low-oblique views of rural or natural terrain (valleys, coastline, sea, quarries, forest canopy) are rare among VGGT's sources, which are mostly object-centric, indoor, street-level or landmark photos. These are the best bets for "domain far from training", which was condition (a) for gains on RELLIS and M2DGR.
- BlendedMVS contains drone-photogrammetry scenes of buildings and landscapes. So oblique urban and suburban views (MultiFly's industrial sites, MUN-FRL Ottawa, UAVD4L cities) are probably partially in-distribution, and Zurich Urban MAV street-level views are likely close to Mapillary/MegaDepth. By analogy with the KITTI result, little adaptation gain is expected there.
- Water (HKisland, MUN-FRL Lighthouse) is OOD, but it breaks feature tracking and gives no stable depth signal, so it is a risk rather than an opportunity.

### Gaps
- No published zero-shot VGGT depth accuracy exists on any of these aerial sets. AerialMetric (arXiv 2606.29716) benchmarks UAV monocular metric depth, but I did not read it.
- Which VGGT training sources actually contain nadir aerial imagery was not verified.

## Q4. Trajectory length, turn content, revisits, GT accuracy, size, download and license per candidate

### Takeaway
MARS-LVIG and MUN-FRL offer public km-scale flights with cm-level GNSS GT. AerialVL and ALTO are longer, but their GT is only metre-level and ALTO's full data is unreleased. MultiFly flights are 1.1-2.4 km but packed into areas of about 100-190 m on a side with a double-grid pattern, so they have dozens of 90° turns and dense crossings or revisits.

### Cited Findings

**MultiFly flights (local measurement over the image time span)**

| Flight | Length | Duration | XY extent | RTK-fixed fraction | Revisit fraction |
|---|---|---|---|---|---|
| scene_1_30m | 2389 m | 869 s | 178x186 m | 1.00 | 0.71 |
| scene_1_50m | 1824 m | 765 s | 128x195 m | 1.00 | 0.48 |
| scene_2_30m | 1729 m | 683 s | 126x158 m | **0.33** (median pos σ 0.17/0.19/0.30 m) | 0.55 |
| scene_2_50m | 1269 m | 516 s | 125x160 m | 1.00 | 0.46 |
| scene_3_30m | 1632 m | 777 s | 172x141 m | **0.14** (median pos σ 0.22/0.24/0.35 m) | 0.54 |
| scene_3_50m | 1392 m | 593 s | 171x154 m | 1.00 | 0.51 |
| scene_4_30m | 1675 m | 684 s | 187x99 m | 1.00 | 0.49 |
| scene_4_50m | 1145 m | 498 s | 190x106 m | 1.00 | 0.41 |

- Where RTK is fixed, the median 1σ position std is 1.2-1.5 cm horizontal and 1.7-3.2 cm vertical.
- "Revisit fraction" = the share of 1-s samples within 20 m (XY) of a point visited more than 60 s earlier.
- Plots show a crosshatch double grid of parallel 100-190 m legs joined by about 90° turns, with 34-120 one-second intervals per flight where heading changes by more than 30°. Some flights include altitude transitions of up to 48 m relative to the reference origin.
- Zips are 24-46 GB per flight (269 GB in total); one unzipped flight is about 43 GB.

**MARS-LVIG**
- Path lengths:
  - HKairport 2.040 km, HKisland 1.846 km
  - AMtown 5.109 km, AMvalley 4.304 km
  - Featureless_GNSS01/02/03: 6.690 / 2.456 / 7.148 km

  Area per site is 94,000-577,000 m². — [IJRR PDF](https://chennan.site/files/IJRR-LVIG.pdf)
- Durations, in seconds:
  - HKairport01/02/03: 779 / 455 / 365
  - HKisland01/02/03: 750 / 469 / 379
  - AMtown01/02/03: 1354 / 749 / 619
  - AMvalley01/02/03: 1200 / 700 / 545
  - Evening sequences: 786 s (airport) and 1337 s (island)

  — [site](https://mars.hku.hk/dataset.html)
- Rosbags on Google Drive; CC BY-NC-SA 4.0 — [site](https://mars.hku.hk/dataset.html)
- UAVScenes adds 6-DoF SfM poses and LiDAR depth for 20 sequences — [UAVScenes](https://arxiv.org/html/2507.22412v1)

**MUN-FRL**

| Sequence | Length | Duration | Size |
|---|---|---|---|
| quarry1 | 357 m | 231 s | 27.2 GB |
| quarry2 | 807 m | 675 s | 79.8 GB |
| lighthouse | 890 m | 756 s | 89.9 GB |
| bell412_1 | 1709 m | 432 s | 45.9 GB |
| bell412_2 | not given | 436 s | 45.8 GB |
| bell412_3 | 4336 m | 308 s | 32.2 GB |
| bell412_4 | 3656 m | 316 s | 33.0 GB |
| bell412_5 | 2138 m | 483 s | 34.1 GB |
| bell412_6 | 4938 m | 520 s | 47.6 GB |

- The bell412_6 PPK file is "WIP". Google Drive; CC BY 4.0. Small CCECE-2025 benchmark bags exist: Bell412_dataset1 at 6.0 GB and Lighthouse at 3.55 GB. — [MUN-FRL docs](https://mun-frl-vil-dataset.readthedocs.io/en/latest/)

**Others**
- Zurich Urban MAV: about 2 km, 81,169 frames, 28 GB, no restrictions — [page](https://rpg.ifi.uzh.ch/zurichmavdataset.html)
- AerialVL: 11 sequences of 3.7-11 km (about 70 km), 1.5 m GNSS — [GitHub](https://github.com/hmf21/AerialVL)
- ALTO: 260 km + 150 km, but only competition subsets released — [arXiv](https://arxiv.org/pdf/2207.12317), [GitHub](https://github.com/MetaSLAM/ALTO)
- ForVis: 12 flights totalling 1.1 km and 28.1 GB — [arXiv](https://arxiv.org/html/2609.35482)
- NTU VIRAL: 18 sequences of 3-10 min, 4-9 GB each — [site](https://ntu-aris.github.io/ntu_viral_dataset/)

### Inferences
- MultiFly violates ada-slam condition (c), "no dense revisits": 41-71% of samples come within 20 m of earlier positions. The 45° oblique camera and the crosshatch geometry mean many crossings are seen from a heading rotated by 90°. That may keep DROID's proximity loop closure from firing (HI-SLAM2's loop closure is proximity-plus-flow based), but the overlap is still large.
- MultiFly does satisfy (b), turns: dozens of 90° turns per flight is the scale-through-turns regime where M2DGR gained. Run it with loop closure disabled to isolate the effect of the prior.
- MARS-LVIG AMtown (5.1 km) and AMvalley (4.3 km) best match "long, km-scale, non-urban". Flying each route at three speeds gives a built-in difficulty ladder, with the 4 m/s versions most likely to track.
- MUN-FRL bell412_3/4/6 (3.7-4.9 km in about 5 min, 10-14 m/s) are long and fast. At 20 Hz that is about 0.5-0.7 m between frames, so they may be hard for DROID at 120 m altitude, but they are plausible. bell412_1 at 25 m AGL is closest to "low altitude".

### Gaps
- Per-sequence turn counts and revisit statistics for MARS-LVIG, MUN-FRL and AerialVL were not available without downloading.
- MARS-LVIG sizes per bag are unknown.

## Q5. MultiFly: public status, and how it compares with the public options

### Takeaway
MultiFly now has a public paper: arXiv 2610.10359 (Oct 2026), from Fraunhofer IVI with TUM/Cremers. It is positioned as a semantic segmentation dataset, and its public release will be subsampled and was "coming soon" as of the last report. The internal full-rate copy on the mirror is the only version suited to SLAM. As a SLAM benchmark it is the cheapest and best-instrumented option (10 Hz, 6-DoF RTK-INS, DSM for depth GT), but it is compact and grid-patterned, unlike MARS-LVIG's long open routes.

### Cited Findings
- Paper facts (platform, sensors, 45° rig, 30/50 m, 3 m/s, double grid, four Ingolstadt scenes, 17,272 subsampled samples, segmentation benchmarks, no SLAM experiments): see Q1 — [arXiv](https://arxiv.org/html/2610.10359)
- Reported segmentation baselines: RGB Firefly 44.05% mIoU, thermal 40.24%, LiDAR PTv3 37.09%, radar SpUNet 14.50% — [arXiv](https://arxiv.org/html/2610.10359)
- The mirror README still says "public version available soon" — [local 00_README.txt](/storage/group/dataset_mirrors/01_incoming/multifly/00_README.txt)
- Public per-scene/altitude sample counts are 2,209 / 2,903 / 1,987 / 2,166 / 1,766 / 2,214 / 2,097 / 1,930 — [arXiv](https://arxiv.org/html/2610.10359). The local full-rate image counts are 4,961-8,654 per flight (local count).

### Inferences
- Compared with MARS-LVIG:
  - MultiFly has full 6-DoF RTK-INS GT, where MARS-LVIG has position only, or SfM 6-DoF via UAVScenes.
  - It has an oblique view, which is better for monocular depth and scale.
  - It needs no download.
  - But its routes are short in extent, heavily overlapping, and in only one region.
- Compared with MUN-FRL, MultiFly has better GT density (100 Hz 6-DoF), but no km-scale straight legs and no coastal or natural terrain.
- Practical points:
  - The local data is from an internal Fraunhofer share, so check with Dominik Muhle/Quirin about publication rights before reporting numbers on it.
  - scene_2_30m and scene_3_30m have degraded RTK, at 33% and 14% fixed. Prefer the six flights that have 100% RTK as headline numbers.
  - Undistort with the radtan coefficients before feeding HI-SLAM2.
- The local count is about 2-4x the public sample count, beyond what the 2x/3x subsampling explains. So the public split probably also trims take-off, landing and transit segments (my inference).

### Gaps
- I could not verify the current state of github.com/markus-42/multifly or the dataset license.
- The paper gives no numeric INS accuracy beyond "GNSS-RTK aided"; my cm-level σ comes from the INS's own `pos_std` field.

## Q6. Shortlist and the 2-3 best fits for ada-slam

### Takeaway
Shortlist, in order of fit:
1. **MARS-LVIG (+UAVScenes)**
2. **MultiFly (local)**
3. **MUN-FRL**

Then Zurich Urban MAV (likely in-distribution control), AerialVL (long, but metre-level GT), M3ED-drone forest (OOD but short and specs unverified), ForVis (too short), and TartanAir/Mid-Air (synthetic sanity checks only). Best fits: **MARS-LVIG AMtown/AMvalley/HKairport at the slow speed** as the main public benchmark, **MultiFly 50 m and 30 m RTK-complete flights** as the zero-cost first experiment, and **MUN-FRL Bell 412 + quarry** as a CC-BY OOD third.

### Cited Findings
- MARS-LVIG has 1.8-7.1 km routes, 10 Hz global-shutter RGB, cm-level RTK and published DROID/DPVO/VGGT-SLAM baselines (2.2-3.1% horizontal MAE) — [IJRR PDF](https://chennan.site/files/IJRR-LVIG.pdf), [arXiv 2608.18632](https://arxiv.org/html/2608.18632). UAVScenes adds 6-DoF poses and LiDAR depth GT — [UAVScenes](https://arxiv.org/html/2507.22412v1)
- MUN-FRL has 20 Hz global-shutter nadir + forward RGB, PPK GT, CC BY 4.0, Newfoundland coast/quarry and Ottawa helicopter flights, and VINS-Fusion drifting 1-10% — [docs](https://mun-frl-vil-dataset.readthedocs.io/en/latest/), [arXiv](https://arxiv.org/html/2310.08435v1)
- MultiFly has 10 Hz RGB, a 45° oblique view, a 6-DoF RTK-INS at 100 Hz and 1.1-2.4 km per flight — [arXiv](https://arxiv.org/html/2610.10359); local measurement

### Inferences
1. **MARS-LVIG, with UAVScenes poses and depth.**
   - Why: it is public, long (AMtown 5.1 km, AMvalley 4.3 km), non-urban and probably OOD (Armenian valley and town). It has cm-level GT and an existing DROID baseline to beat, and the same route at three speeds gives a controlled difficulty axis.
   - Risks:
     - nadir, near-planar views at 80-130 m, where everything is far-field
     - featureless and sea segments (skip HKisland and Featureless at first)
     - overlapping survey strips
     - GT is position-only, so use ATE on position, or UAVScenes 6-DoF
   - Start with AMtown01, AMvalley01 and HKairport01, the slow 3-4 m/s versions.
2. **MultiFly (local).**
   - Why: zero download, full-rate, 6-DoF RTK-INS, an oblique view (better scale observability), many 90° turns, and a DSM for depth-prior evaluation.
   - Risks:
     - dense crosshatch revisits in small areas (disable loop closure)
     - suburban scenes are only moderately OOD
     - internal and unreleased, so publication rights are unclear
   - Use the 6 flights with 100% RTK.
3. **MUN-FRL.**
   - Why: CC BY 4.0, OOD rocky coast and quarry, and long fast Bell 412 legs of 3.7-4.9 km. It has both a nadir and a forward camera, which allows a forward-vs-nadir comparison on the same flight.
   - Risks:
     - 27-90 GB bags
     - DJI flights are short (0.36-0.89 km) with position-only GT
     - Bell 412 speeds of 10-14 m/s
     - wave texture in Lighthouse
     - one PPK file is WIP
- Not recommended as primary:
  - Zurich Urban MAV: urban, so likely in-distribution like KITTI; photogrammetric GT at 1 fps; rolling shutter. Use it as an in-distribution control.
  - AerialVL: GT at 1.5 m and unknown frame rate.
  - ALTO: unreleased.
  - VPAIR, UseGeo, WildUAV, Dronescapes, UAVD4L: not SLAM video benchmarks.
  - EuRoC, NTU VIRAL, UZH-FPV: grayscale, short, mocap-scale.
  - Blackbird: rendered.
  - ForVis: flights under 60 s.
  - TartanAir: DROID's training data.

### Gaps
- None of the three has a published HI-SLAM2 or VGGT-prior result. Expected gains are extrapolations from RELLIS and M2DGR, and the far-field depth regime of aerial data is untested in this project.
