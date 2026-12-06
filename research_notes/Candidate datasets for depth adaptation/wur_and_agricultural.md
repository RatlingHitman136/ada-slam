# WUR eDepot 691876 (GrapeSLAM) and comparable agricultural / forestry datasets as monocular-SLAM benchmarks for ada-slam

Scope: whether edepot.wur.nl/691876 and comparable agricultural, orchard, vineyard, greenhouse and forest datasets (low-flying UAV or ground robot) can serve as monocular RGB SLAM benchmarks for ada-slam. ada-slam is HI-SLAM2/DROID-style monocular tracking with a VGGT depth prior adapted online, scored by ATE. It pays off where the domain is far from VGGT's training data, trajectories are long (hundreds of m to km) with many turns and scale drift, there are few loop closures, and the images are good enough to track.

Research date: 2026-11-20. No large files were downloaded. Two small PDFs (the 841 KB GrapeSLAM article and the 3 MB Sugar Beets IJRR paper) were fetched and converted to text locally.

---

## Q1. What exactly is edepot.wur.nl/691876?

### Takeaway
edepot.wur.nl/691876 is the open-access PDF of **"GrapeSLAM: UAV-based monocular visual dataset for SLAM, SfM and 3D reconstruction with trajectories under challenging illumination conditions"** (Wang, Vélez, Kooistra, Wang, Valente; *Data in Brief* 60 (2025) 111495).

- **Platform and site:** a DJI Phantom 4 RTK flown by hand at about 1-3 m AGL inside the rows of one 1.06 ha vineyard in Tomiño, Galicia, Spain.
- **Contents:** 24 videos, side view or front view of the rows, with RTK+IMU flight logs at 10 Hz.
- **Size and access:** 40.4 GB on Zenodo under CC BY 4.0.
- **Sister dataset:** an earlier 6-video set (35.4 GB, Zenodo, June 2024) belongs to the companion benchmark paper in *Computers and Electronics in Agriculture* (2024), which ran SfM (COLMAP), ORB-SLAM3 and DROID-SLAM on these vineyard flights.

### Cited Findings

**Identity and bibliography**
- The PDF is "Data in Brief 60 (2025) 111495", a Data Article titled "GrapeSLAM: UAV-based monocular visual dataset for SLAM, SfM and 3D reconstruction with trajectories under challenging illumination conditions". DOI 10.1016/j.dib.2025.111495. — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **Authors:** Kaiwen Wang (WUR Information Technology Group and CAAS Beijing; corresponding author, kaiwen.wang@wur.nl), Sergio Vélez (Fraunhofer ISE), Lammert Kooistra (WUR GRS), Wensheng Wang (CAAS), João Valente (CSIC CAR Madrid). — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **Dates:** received 17 Jan 2025, accepted 14 Mar 2025, online 18 Mar 2025. — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **Licence:** open access under CC BY 4.0. — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **Funding:** H2020 FlexiGroBots (contract 101017111). — [WUR eDepot PDF](https://edepot.wur.nl/691876)

**Platform and site**
- **Aircraft:** DJI Phantom 4 RTK with an integrated high-resolution monocular RGB camera, RTK-GNSS and IMU. — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **Camera settings stated in the paper:** aperture range f/2.8-f/11, shutter speed 8-1/8000 s. — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **Flight conditions:** speed "not stable, between 0.1 and 1 m/s"; altitude about 1 to 3 m AGL; clear sky; wind below 0.5 m/s. — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **Location:** a 1.06 ha commercial vineyard (Vitis vinifera cv. Loureiro, Bodegas Terras Gauda) in Tomiño, Pontevedra, Spain, at 41°57'18.3"N 8°47'41.9"W. — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **Vineyard layout:** vertical trellis planted in 1990 in NE-SW rows, with rows 3 m apart and plants 2.5 m apart. No leaf removal was done, so there is heavy leaf occlusion. — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **Collection dates:** 18-19 September 2023, during harvest. — [WUR eDepot PDF](https://edepot.wur.nl/691876)

**Flight modes**
- Flights were manual, inside the vineyard rows, in three modes — [WUR eDepot PDF](https://edepot.wur.nl/691876):
  1. camera looking sideways at the vine row;
  2. camera looking forward along the path between two rows;
  3. side view with a loop closure.

**Count and per-video data**
- **Count:** the text says 24 videos; the specification table says "A total of 25 videos". This is an internal inconsistency; Table 1 lists 24. — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **Table 1 (24 videos):**
  - **Perspective:** 8 Front and 16 Side.
  - **Duration:** 54 s to 7 min 20 s.
  - **Average speed:** 0.43-0.98 m/s.
  - **Average height:** front-view flights 1.58-1.99 m; side-view flights 2.15-3.20 m.
  - **Illumination:** labelled per video, e.g. "Half sunlight, half shadow" or "Most shadow, part sunlight".
  - **Loop closure:** only DJI0056 (7 min 20 s) and DJI0061 (6 min 36 s).
  - — [WUR eDepot PDF](https://edepot.wur.nl/691876)

**Ground truth and synchronisation**
- **Source:** trajectories "with RTK and IMU" were recorded during the flights. The UAV state was logged every 100 ms (10 Hz) with pitch, roll, compass, and x/y/z velocity. The files were generated from DJIFlightRecord logs with Airdata (airdata.com). — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **Synchronisation:** "the FPS of videos were reduced from 30 FPS to 10 FPS, which can match the trajectories timestamp". Each trajectory file was aligned to its video by timestamp and "checked for consistency". — [WUR eDepot PDF](https://edepot.wur.nl/691876)

**Limitations stated by the authors**
- RTK can suffer from multipath and limited GNSS availability in the vineyard, and IMU data may drift.
- Data were collected only in ideal weather.
- Manual flights give inconsistent speed, altitude and camera angle.
- The camera is monocular only, with no stereo or depth.
- There is a single vineyard with a single trellis layout.
- — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- The authors say the data can be combined with other datasets from the same vineyard: VineLiDAR, multispectral Botrytis images, the grape-bunch video dataset, and GrapeMOTS. — [WUR eDepot PDF](https://edepot.wur.nl/691876)

**Repository (GrapeSLAM, Zenodo 14658376)**
- **Identifiers:** Zenodo, concept DOI 10.5281/zenodo.14658375, record https://zenodo.org/records/14658376. — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **Record metadata:** "GrapeSLAM: UAV-based monocular visual dataset for SLAM with flight trajectories", version 1.0, published 9 Jan 2025, CC BY 4.0, 40.4 GB in total. The page notes that a newer version exists. — [Zenodo 14658376](https://zenodo.org/records/14658376)
- **Files:** 24 .MOV videos of 676.5 MB to 5.8 GB each. The largest are DJI_0056 (5.8 GB) and DJI_0061 (5.0 GB). Each has a matching .xlsx flight record of 155 kB to 1.2 MB. The flight records hold height, roll, yaw, pitch, speed and distance. — [Zenodo 14658376](https://zenodo.org/records/14658376)
- **What the record lacks:** no camera resolution, fps, or calibration/intrinsics are given. — [Zenodo 14658376](https://zenodo.org/records/14658376)

**Camera hardware (DJI spec sheet)**
- 1" CMOS, 20 MP, FOV 84°, 8.8 mm (24 mm-equivalent) lens, f/2.8-f/11.
- Video 4K 3840×2160 at 30p, H.264.
- Mechanical shutter 8-1/2000 s; electronic shutter 8-1/8000 s.
- Gimbal tilt -90° to +30°.
- RTK accuracy 1 cm + 1 ppm horizontal and 1.5 cm + 1 ppm vertical (RMS).
- — [DJI Phantom 4 RTK specs](https://www.dji.com/phantom-4-rtk/info)

**Sister dataset (Zenodo 11644288)**
- **Metadata:** "UAV-based monocular SLAM video datasets in vineyards with RTK ground truth", version 1.0, published 13 Jun 2024, CC BY 4.0, 35.4 GB. — [Zenodo 11644288](https://zenodo.org/records/11644288)
- **Files:** 6 .mp4 videos with .xlsx tables:

  | Video | Size |
  |---|---|
  | Front_View_Dark | 427.5 MB |
  | Front_View_Light | 1.1 GB |
  | Side_Long | 8.4 GB |
  | Side_Loop | 22.4 GB |
  | Side_Short_Dark | 1.4 GB |
  | Side_Short_Light | 1.6 GB |

  The tables hold latitude, longitude, height, x/y/z speed, compass, pitch and roll, "measured with RTK" and meant as "ground truth for UAV trajectory and pose". — [Zenodo 11644288](https://zenodo.org/records/11644288)
- **Credits:** Kaiwen Wang is the creator. Valente is supervisor; Vélez and Mar Ariza Sentís collected the data. Publisher: WUR. — [WUR research portal dataset page](https://research.wur.nl/en/datasets/uav-based-monocular-slam-video-datasets-in-vineyards-with-rtk-gro/)

**Related benchmark paper and PhD thesis**
- **Benchmark paper:** Wang, K., Kooistra, L., Wang, Y., Vélez, S., Wang, W., Valente, J. (2024). "Benchmarking of monocular camera UAV-based localization and mapping methods in vineyards". *Computers and Electronics in Agriculture* 227, 109661. — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **PhD thesis:** Kaiwen Wang, "From perception to phenotyping: drone-based simultaneous localization and mapping for precision woody crop management", WUR, award date 8 Jul 2026. It benchmarks monocular SfM, ORB-SLAM3 and DROID-SLAM in vineyards across flight patterns, viewing geometries and illumination. It also covers Retinex enhancement for SLAM under agrivoltaic panel shadows in orchards, which "reduced absolute pose error". — [WUR research portal, thesis](https://research.wur.nl/en/publications/from-perception-to-phenotyping-drone-based-simultaneous-localizat/)
- **Thesis full text** (edepot 681804) returns "This object is not available from our repository until: 2027-07-08", i.e. it is embargoed. — [WUR eDepot 681804](https://edepot.wur.nl/681804)

### Inferences
- **Estimated path lengths (duration × average speed from Table 1):**
  - 18 videos are roughly 47-53 m each. Each is probably one pass along one vine row.
  - DJI0054 ≈ 119 m, DJI0058 ≈ 144 m, DJI0059 ≈ 127 m, DJI0060 ≈ 128 m.
  - DJI0056 ≈ 255 m and DJI0061 ≈ 273 m (the two loop flights).
  - Total ≈ 1.9 km over about 53 min of video: ≈ 96k frames at 30 fps, or ≈ 32k at 10 fps.
- **Video format:** the .MOV files are very likely 4K 30p H.264, since that is the only video mode the DJI spec page lists and the paper says it downsampled from 30 fps. Neither the paper nor Zenodo states the resolution explicitly.
- **Shutter:** video on the P4 RTK presumably uses the electronic (rolling) shutter, since the mechanical shutter applies to stills. Slow flight (≤ 1 m/s) limits the distortion.
- **Nominal intrinsics:** assuming the 4K video reads out the full 13.2 mm sensor width, fx ≈ 8.8/13.2 × 3840 ≈ 2560 px and HFOV ≈ 74° for the 16:9 frame. This is an estimate, not a calibration. No checkerboard or calibration files are released.
- **Ground-truth content:** the logged pitch/roll/compass appear to be aircraft attitude, not the attitude of the gimbal-stabilised camera. The "height" field in DJI/Airdata logs is typically height above take-off, not RTK ellipsoidal height. The RTK horizontal track is probably the most trustworthy GT component, so position-only ATE is the safe metric.

### Gaps
- The exact video resolution, frame rate and codec of the delivered .MOV files are not stated in the paper or on Zenodo. Checking needs ffprobe on one file, or reading its header over HTTP range requests.
- It is unclear whether the .xlsx flight records hold the RTK-fixed position or DJI's fused navigation position, whether RTK fix status per row is included, and whether gimbal angles are included. Not verifiable without opening an .xlsx (small, ~0.2-1.2 MB each).
- It is unclear what "newer version" of Zenodo 14658376 exists (the concept DOI 14658375 may point to a v1.1 that fixes the 24-vs-25 count). Not checked.
- The per-method numbers of the 2024 CEA benchmark were not obtained: ScienceDirect and the WUR library returned 403, and the thesis is embargoed until 2027-07-08.

---

## Q2. Does GrapeSLAM satisfy the hard requirements, and what are the risks?

### Takeaway
GrapeSLAM technically meets the hard requirements:
- sequential RGB video at 30 fps;
- an RTK position track at 10 Hz;
- forward- or side-looking camera (not nadir).

Intrinsics, however, must be self-calibrated or taken from nominal specs.

It is a poor match for what makes ada-slam's adaptation pay off. Most flights are ≈ 50 m straight row passes at 0.5-1 m/s, with almost no turns, and only two are longer than about 150 m (≈ 255-273 m, both with loop closure). There is little room for long-range scale drift. It is best used as a short domain-shift sanity check (vineyard foliage at 1-3 m range), not as a headline long-trajectory benchmark.

### Cited Findings

**Positives**
- **Video:** recorded at 30 FPS. The authors themselves downsampled to 10 FPS only to match the 10 Hz log. — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **Viewing direction:** side views of the vine row and front views along the inter-row path. The camera is not nadir. — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **Ground truth:** RTK + IMU flight state every 100 ms. — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **RTK spec:** 1 cm + 1 ppm horizontal and 1.5 cm + 1 ppm vertical RMS, under ideal sky view. — [DJI Phantom 4 RTK specs](https://www.dji.com/phantom-4-rtk/info)
- **Loop closures:** only 2 of 24 flights have them (DJI0056, DJI0061). — [WUR eDepot PDF](https://edepot.wur.nl/691876)

**Negatives and risks**
- **Trajectory length:** durations are 54 s-7 min 20 s at 0.43-0.98 m/s average speed. — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **No intrinsics:** neither the paper nor Zenodo provides calibration or intrinsics. — [WUR eDepot PDF](https://edepot.wur.nl/691876); [Zenodo 14658376](https://zenodo.org/records/14658376)
- **Sync and GT quality:** synchronisation is by log timestamps, not hardware. The authors flag RTK multipath/availability and IMU drift as error sources and say potential errors are "inevitable". — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **Inconsistent capture:** manual flights with varying speed, altitude and camera angle complicate standardised benchmarking. — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **Illumination:** strong sun/shadow contrast is deliberate; every video is labelled with a sunlight/shadow mix. — [WUR eDepot PDF](https://edepot.wur.nl/691876)
- **Precedent:** the same group's benchmark ran DROID-SLAM on vineyard UAV video. The abstract reports that the deep-learning SLAM "reduced average position error by 87%" and "increased point cloud resolution by 571%" over the other methods, while feature-based SLAM was more efficient. — [SIDALC record of the CEA paper, search snippet](https://sidalc.net/search/Search2Record/dig-wur-nl-wurpubs-637885); methods named in [WUR thesis page](https://research.wur.nl/en/publications/from-perception-to-phenotyping-drone-based-simultaneous-localizat/)

### Inferences

**Fit against ada-slam's criteria**
- **(a) Domain:** close-range (1-3 m) vine canopy and grape bunches under hard shadows are far from VGGT's training mix (Co3D, MegaDepth, ScanNet, Virtual KITTI, ...). This favours adaptation.
- **(b) Length and turns:** ≈ 50 m straight passes are the opposite of the km-scale, turn-rich routes where ada-slam gained (M2DGR street_02 124.8 → 44.6 m). Expected ATE for any method is in the cm to dm range, so differences between frozen and adapted priors may vanish in GT noise: RTK cm level, plus a time-sync error of up to ~0.5 frame at 10 Hz × 1 m/s ≈ 5 cm.
- **(c) Loop closures:** fine for 22/24 flights.
- **(d) Image quality:** likely OK. Flights are slow, the camera is gimbal-stabilised, and it is 1" 4K. Hard sun/shadow transitions and dense, self-similar foliage could hurt flow-based tracking, but DROID-SLAM's reported success there is encouraging.

**Specific risks**
- **Side-view geometry:** the side-view flights keep the canopy at about 1.5 m from the camera. This gives large parallax, which is good for depth, but the scene is nearly planar (the trellis wall). That can make scale and rotation ambiguous and favour a planar-scene prior.
- **Front-view geometry:** front-view flights along the inter-row path are the most "road-like" sequences and probably the easiest.
- **Orientation GT:** no camera-frame orientation GT. Aircraft attitude is not gimbal attitude, so only position ATE (Sim3- or scale-aligned) is reliable.
- **Altitude GT:** the height field may be barometric or fused rather than RTK. A 2-D (horizontal) ATE might be safer, or the height field should be checked against RTK altitude if present.
- **Preprocessing:** the 4K H.264 video must be decoded and downscaled (DROID runs at about 512 px width), and a frame-to-log timestamp mapping must be built, because the authors' 10 fps sync procedure is not released as code.
- **Calibration:** must self-calibrate (e.g. COLMAP on a subset) or use nominal DJI values (fx ≈ 2560 px at 3840 width, with distortion unknown).

**Recommended use**
- **Best subset:** the two loop flights (DJI0056, DJI0061, ≈ 255-273 m) and the four ≈ 120-145 m flights (DJI0054, 0058, 0059, 0060).
- **Loop closure:** ada-slam loop closure would need to be off, or the loop flights used knowingly, given criterion (c).
- **Role:** report GrapeSLAM as "domain-shift, short trajectory" evidence, not as a scale-drift test.

### Gaps
- No public per-sequence DROID-SLAM or ORB-SLAM3 ATE numbers for GrapeSLAM in metres. The CEA 2024 tables were inaccessible: ScienceDirect returned 403 and the thesis is embargoed until 2027-07-08.
- Whether RTK held a fixed solution under the vine canopy at 1-3 m AGL is not reported.
- The rolling-shutter readout time of P4 RTK 4K video was not found.

---

## Q3. Comparable agricultural / orchard / vineyard / greenhouse / forest datasets with sequential RGB + GT trajectory

### Takeaway
Ranked for ada-slam's needs (long, turn-rich, low-revisit, forward RGB ≥ 10 Hz, good GT):

| Rank | Dataset | Domain | GT | Scale | Notes |
|---|---|---|---|---|---|
| 1 | **Rosario v2** (2025) | Soybean rows | 6-DoF PPK+IMU, cm level | 6 seqs, 0.7-2.25 km, 7.33 km total | D435i RGB 1280×720 at 15 Hz, Kalibr calibration, PPS hardware sync |
| 2 | **CitrusFarm** (2023) | Citrus orchard | RTK position only, 10 Hz | 7 seqs, 0.36-2.0 km, ~7.4 km total | ZED2i RGB 1280×720 at 10 Hz; lawn-mower and row patterns = many U-turns; modality-split bags |
| 3 | **BotanicGarden** (RA-L 2024) | Woods, riversides, trails | 6-DoF from a TLS survey map, cm level | 33 seqs, 17.1 km total | RGB stereo 1920×1200 at 40 Hz; highest GT quality |
| 4 | **FoMo** (IJRR 2026) | Boreal forest, all seasons | 3-DoF PPK position only; cm level in the open, tens of cm under canopy | 6 routes of 0.3-2.2 km, repeated over 12 deployments, 64 km total | ZED X forward 1920×1200 at 10 Hz |
| 5 | **TEMPO-VINE** (arXiv 2025/26) | Vineyard | RTK+AHRS | 38 km | D435 RGB only 640×480 at 30 Hz; release and licence status unclear |

Less suitable:
- **MAgro** (IJRR 2024) and **BLT** (JFR 2024; registration required) repeat fixed routes with loop closures.
- **ROVER** (T-RO 2025): garden and park, monocular cameras, 945 GB, MIT licence; GT source not verified.
- **FinnForest** (RAS 2020): forest, four RGB cameras, GNSS GT, CC BY 4.0. Specs not verified.

Unsuitable:
- **Sugar Beets 2016:** nadir camera 85 cm above soil with a 24×31 cm footprint.
- **GREENBOT:** no independent GT.
- **TreeScope:** LiDAR, tree labels as GT.
- **Wild-Places:** LiDAR only.

### Cited Findings

#### Rosario Dataset v2 (soybean field robot, Argentina; arXiv Aug 2025)
- **Release:** arXiv:2508.21635 (29 Aug 2025) by Soncini, Cremona, Vidal, García, Castro, Pire (CIFASIS / UDESA). Project page: https://cifasis.github.io/rosariov2/. — [arXiv 2508.21635](https://arxiv.org/html/2508.21635)
- **Platform and sites:** a 4-wheel weed-removing robot driven by RF remote in soybean rows at UNR Agronomy, Zavalla, Argentina. Row spacing is 0.52 m (Field 1) and 0.42 m (Field 2). — [arXiv 2508.21635](https://arxiv.org/html/2508.21635)
- **Cameras:** RealSense D435i.
  - Color: 1280×720, 69°×42°, 15 Hz, rolling shutter.
  - IR stereo: 1280×720, 87°×58°, 15 Hz, global shutter.
  - IMU at 200 Hz, plus 3 Emlid Reach IMUs.
  - — [arXiv 2508.21635](https://arxiv.org/html/2508.21635)
- **Other sensors:** 3 Emlid Reach GNSS at 5 Hz (RTK ±0.04 m), wheel odometry at 10 Hz. No LiDAR. — [arXiv 2508.21635](https://arxiv.org/html/2508.21635)
- **Synchronisation:** PPS/Chrony with RealSense Global Time Domain; mean PPS offset < 0.32 ms. — [arXiv 2508.21635](https://arxiv.org/html/2508.21635)
- **Ground truth:** 6-DoF, from two dual-band PPK solutions fused with the IMU via MINS. PPK σ ≈ 5 mm horizontal and 1 cm vertical; MINS vs PPK ≈ 4-8 cm. Both raw PPK and MINS trajectories are released. — [arXiv 2508.21635](https://arxiv.org/html/2508.21635)
- **Sequences:**

  | Seq | Duration | Length |
  |---|---|---|
  | #1 | 940 s | 777 m |
  | #2 | 1011 s | 904 m |
  | #3 | 943 s | 950 m |
  | #4 | 2506 s | 2254 m |
  | #5 | 796 s | 703 m |
  | #6 | 1862 s | 1744 m |

  Total ≈ 2.23 h and 7.33 km. Recorded 22 and 26 Dec 2023. — [arXiv 2508.21635](https://arxiv.org/html/2508.21635)
- **Formats:** Kalibr camera-IMU calibration; ROS bags plus image/CSV export scripts. Total size and dataset licence are not stated. — [arXiv 2508.21635](https://arxiv.org/html/2508.21635)
- **Rosario v1** (Pire et al., IJRR 2019): same robot, ZED stereo, RTK position-only GT, software sync. v2 claims > 4× v1's duration and > 3× its distance. A 2021 supplementary set uses ZED 1280×720 or 672×376 at 15 Hz with PPK GT. — [arXiv 2508.21635](https://arxiv.org/html/2508.21635)

#### CitrusFarm (UC Riverside; ISVC 2023, arXiv 2309.15332)
- **Release:** Teng, Wang, Song, Karydis. Clearpath Jackal robot at the UCR Agricultural Experimental Station, summer 2023. Seven sequences in three citrus fields; 1.7 h, 7.5 km, 1.3 TB. — [CitrusFarm project page](https://ucr-robotics.github.io/Citrus-Farm-Dataset/); [arXiv 2309.15332](https://arxiv.org/html/2309.15332v1)
- **Cameras (all at 10 Hz):**

  | Camera | Resolution | HFOV | Shutter |
  |---|---|---|---|
  | ZED2i stereo RGB (plus depth) | 1280×720 | 102° | rolling |
  | FLIR Blackfly BFS-U3-16S2M mono | 1440×1080 | 72° | global |
  | Mapir Survey3 R-G-NIR | 1280×720 | 85° | rolling |
  | FLIR ADK thermal | 640×512 | 65° | global |

  The cameras could run at 30/60 Hz but were set to 10 Hz to match the LiDAR. — [arXiv 2309.15332](https://arxiv.org/html/2309.15332v1)
- **Other sensors:** Velodyne VLP-16 at 10 Hz; MicroStrain 3DM-GX5 IMU at 200 Hz. — [arXiv 2309.15332](https://arxiv.org/html/2309.15332v1)
- **Ground truth:** SwiftNav Duro RTK at 10 Hz, "centimeter-level", with a base station at the field centre. No signal loss was observed. The GPS-RTK path is the stated GT; no orientation GT is described. — [arXiv 2309.15332](https://arxiv.org/html/2309.15332v1)
- **Sequences:**

  | Seq | Length | Pattern | Loop/retrace |
  |---|---|---|---|
  | 01 | 1534 m | lawn-mower | No |
  | 02 | 525 m | every-fifth-row | No |
  | 03 | 2035 m | every-other-row | Yes |
  | 04 | 896 m | square-spiral | Yes |
  | 05 | 865 m | lawn-mower | Yes |
  | 06 | 357 m | every-other-row | No |
  | 07 | 1213 m | lawn-mower | Yes |

  Recorded between 3 pm and 7 pm. — [arXiv 2309.15332](https://arxiv.org/html/2309.15332v1)
- **Download:** ROS bags split into 4 GB blocks grouped by modality, so the RGB + GPS subset can be fetched alone. Extraction scripts and calibration are included. — [arXiv 2309.15332](https://arxiv.org/html/2309.15332v1)
- **Licence and hosting:** CC BY-SA 4.0. — [CitrusFarm project page](https://ucr-robotics.github.io/Citrus-Farm-Dataset/). Also hosted on the AWS Open Data registry. — [AWS registry](https://registry.opendata.aws/citrus-farm/)

#### BotanicGarden (SJTU; RA-L 2024, arXiv 2306.14137)
- **Release:** a botanic garden of more than 48,000 m² with woods, riversides, trails, bridges and grassland. 33 sequences, 17.1 km, on an all-terrain wheeled robot. Accepted to RA-L (DOI 10.1109/LRA.2024.3359548). — [arXiv 2306.14137](https://arxiv.org/abs/2306.14137)
- **Cameras:** RGB stereo DALSA C1930 and gray stereo DALSA M1930, both 1920×1200, 71°×56°, 40 Hz. ROS bags carry downsampled 960×600 at 10 Hz; full resolution at 40 Hz is only in the image zips. — [BotanicGarden GitHub](https://github.com/robot-pesg/BotanicGarden)
- **Other sensors:** VLP-16 and Livox AVIA; Xsens MTi-680G and BMI088 IMUs. Hardware-synchronised. — [BotanicGarden GitHub](https://github.com/robot-pesg/BotanicGarden)
- **Ground truth:** 6-DoF (TUM format) from map-based localisation inside a survey-grade map from a stationary Leica RTC360 TLS. Map accuracy 11 mm std, about 1 cm global; "cm-level" localisation. No SLAM is used for GT. Poses are in the VLP-16 frame, so a hand-eye transform is needed. — [BotanicGarden GitHub](https://github.com/robot-pesg/BotanicGarden)
- **Sizes:** 13.0-83.1 GB per benchmark sequence. — [BotanicGarden GitHub](https://github.com/robot-pesg/BotanicGarden)
- **Access:** OneDrive, Baidu Pan or SJTU SciData; extra sequences on request by email. Licence is "academic purposes" only, with no formal licence. — [BotanicGarden GitHub](https://github.com/robot-pesg/BotanicGarden)

#### FoMo, Forêt Montmorency (Norlab Université Laval + U Toronto; IJRR 2026, arXiv 2603.08433)
- **Release:** Boxan, Jeanson, Krawciw, Daum, Qiao, Lilge, Barfoot, Pomerleau. Accepted to IJRR (DOI 10.1177/02783649261491481). Clearpath Warthog UGV (on tracks January-April, on wheels otherwise). — [arXiv 2603.08433](https://arxiv.org/html/2603.08433)
- **Cameras:** ZED X stereo, forward-facing, 1920×1200 at 10 Hz (rectified PNGs); Basler ace2 wide-lens mono, rear-facing, 1920×1200 at 10 Hz. — [arXiv 2603.08433](https://arxiv.org/html/2603.08433)
- **Ground truth:**
  - PPK GNSS from 3 Emlid Reach M2 receivers plus an RS3 base, fused into one position track.
  - 3-DoF position with per-point covariance. Orientation is an identity quaternion, so there is no orientation GT.
  - Covariances are underestimated. Error is cm level in the open and tens of cm under canopy.
  - — [arXiv 2603.08433](https://arxiv.org/html/2603.08433)
- **Routes:** Red 300 m, Blue 550 m, Green 700 m, Magenta 700 m, Yellow 1900 m, Orange 2200 m. Together they cover 6 km, repeated over 12 deployments (Nov 2024 to Nov 2025) for 64 km in total. — [arXiv 2603.08433](https://arxiv.org/html/2603.08433)
- **Size and access:** > 10 TB, selectable by modality. Hosted at fomo.norlab.ulaval.ca and on AWS Open Data. "Permissive licence", not named in the text. — [arXiv 2603.08433](https://arxiv.org/html/2603.08433); [AWS registry](https://registry.opendata.aws/fomo-norlab/)
- **Earlier version:** the 2024 proposal planned 6 trajectories totalling 6 km, with 42 km accumulated. — [FoMo proposal arXiv 2404.13166 (search result)](https://arxiv.org/abs/2404.13166)

#### TEMPO-VINE (Politecnico di Torino; arXiv 2512.04772, v2 Mar 2026)
- **Release:** Martini, Ambrosio, Vilella-Cantos, Navone, Chiaberge. Husky A200 teleoperated at ≤ 1 m/s in trellis vineyard (110×25 m, 10 rows) and pergola vineyard (110×15 m, 4 rows); rows longer than 100 m. — [arXiv 2512.04772v2](https://arxiv.org/html/2512.04772v2)
- **Sensors:**
  - Camera: RealSense D435 RGB-D, 640×480 at 30 Hz, 69°×42°.
  - LiDARs: Livox Mid-360 and VLP-16.
  - MicroStrain 3DM-GX5 AHRS at 100 Hz; Swift Duro RTK at 5 Hz (1-2 cm horizontal, 2-5 cm vertical).
  - — [arXiv 2512.04772v2](https://arxiv.org/html/2512.04772v2)
- **Ground truth:** RTK fused with AHRS at 0.2 s resolution, in TUM format (local ENU) and geo-referenced. Fused accuracy is not quantified. — [arXiv 2512.04772v2](https://arxiv.org/html/2512.04772v2)
- **Scale:** 13 campaigns over 10 months, 38 km in total, with 2-3 runs per vineyard per campaign. Data size is not reported; the dataset licence is not stated. — [arXiv 2512.04772v2](https://arxiv.org/html/2512.04772v2)
- **Project page:** https://sites.google.com/view/tempo-vine-dataset/dataset-overview. v1 (Dec 2025) said data would be released on acceptance and gave 4.4 km over > 12 campaigns, so the figures changed between versions. — [arXiv 2512.04772 (search summary)](https://arxiv.org/html/2512.04772v1)

#### MAgro (Uruguay; IJRR 2024)
- **Release:** Marzoa Tanco, Trinidad Barnech, Andrade, Baliosian, Llofriu, Di Martino, Tejera. IJRR 43(5):591-601, April 2024, DOI 10.1177/02783649231210011. — [UCU research portal](https://investigadores.ucu.edu.uy/en/publications/magro-dataset-a-dataset-for-simultaneous-localization-and-mapping/)
- **Contents:** Clearpath Jackal with stereo cameras pointing forward and to the left, 3D LiDAR, 3 IMUs, wheel encoders, and calibrated RTK GPS as GT. Version 1.0 is 9 ROS bags in apple and pear crops. A fixed trajectory was repeated on different days, and loop closures were included on purpose. — [UCU research portal](https://investigadores.ucu.edu.uy/en/publications/magro-dataset-a-dataset-for-simultaneous-localization-and-mapping/)
- **Scale (third-party table):** 3.06 km over 9 campaigns spanning 5 months. — [TEMPO-VINE comparison table via search](https://arxiv.org/html/2512.04772v2)

#### BLT, Bacchus Long-Term (LCAS Lincoln; JFR 2024)
- **Platform:** Thorvald II robot with front and side RGB-D cameras and a 3D LiDAR (maps built with FAST-LIO). — [LCAS BLT page](https://lcas.lincoln.ac.uk/wp/research/data-sets-software/blt/)
- **Ktima Gerovassiliou, Greece (2022):** 11 dates listed (the page says "10 sessions"), about 25 min and 500 m per session, driven autonomously on a fixed route that passes several waypoints twice. — [LCAS BLT page](https://lcas.lincoln.ac.uk/wp/research/data-sets-software/blt/)
- **Riseholme, UK (2023):** 5 teleoperated sessions; 17 and 25 July have no RGB-D. — [LCAS BLT page](https://lcas.lincoln.ac.uk/wp/research/data-sets-software/blt/)
- **Access:** a registration form (name and email) is required; no licence is stated. — [LCAS BLT page](https://lcas.lincoln.ac.uk/wp/research/data-sets-software/blt/)
- **Third-party details:** sensors include a Trimble BX992 RTK-GPS and two ZED2i. Size 1.39 TB. Poses are provided only for the KG scene. — [search summaries of the Lincoln page and the multi-temporal point-cloud survey](https://hpicgs.github.io/multi-temporal-point-cloud-datasets-survey/details/BLT.html)
- **Zenodo:** v0.2.0 published 10 Nov 2023. — [Zenodo 10103988](https://zenodo.org/records/10103988/latest)

#### ROVER (Esslingen / STIHL / Freiburg; IEEE T-RO 41:4005-4022, 2025)
- **Contents:** 39 recordings at 5 locations (campus_small, campus_large, garden_small, garden_large, park) across all seasons and day, dusk, night and night-light conditions. Monocular, stereo and RGB-D cameras plus inertial. — [arXiv 2412.02506](https://arxiv.org/abs/2412.02506)
- **Cameras:** RealSense D435i, RealSense T265, Raspberry Pi camera, VN100 IMU. Total 945 GB on HuggingFace, MIT licence. — [HuggingFace ROVER](https://huggingface.co/datasets/iis-esslingen/ROVER)
- **Ground truth:** a ground_truth.txt per sequence; method not stated on the fetched pages. — [HuggingFace ROVER](https://huggingface.co/datasets/iis-esslingen/ROVER)

#### FinnForest (Tampere University; Robotics and Autonomous Systems 2020)
- **Release:** Ali, Durmush, Suominen, Yli-Hietanen, Peltonen, Collin, Gotchev. Four RGB cameras, IMU and GNSS on a vehicle, with non-drifting synchronised timestamps. Each place is recorded in summer and in winter. — [TUNI news](https://research.tuni.fi/3dmedia/news/finnforest-dataset-a-forest-landscape-for-visual-slam-published-in-robotics-and-autonomous-systems/)
- **Download and licence:** CC BY 4.0, via Fairdata/Etsin (https://etsin.fairdata.fi/dataset/06926f4b-b36a-4d6e-873c-aa3e7d84ab49). GT and calibration ship in AllGroundTruths_and_Calibration.zip, and folder names suggest 40 Hz raw data. — [research.fi record](https://research.fi/en/results/dataset/06926f4b-b36a-4d6e-873c-aa3e7d84ab49)
- **Length (third-party):** a 2026 comparison table lists FinnForest at 33 km. — [FoMo arXiv 2603.08433 table, via search summary](https://arxiv.org/pdf/2603.08433)

#### Sugar Beets 2016 (Bonn, BoniRob; IJRR 2017)
- **Main camera:** JAI AD-130GE 4-channel RGB+NIR camera at 1296×966, mounted under the chassis about 85 cm above soil and "looking straight downwards". Its ground footprint is 24 cm × 31 cm, inside an opaque shroud with artificial lighting. — [Chebrolu et al. IJRR 2017 PDF](https://www.ipb.uni-bonn.de/pdfs/chebrolu2017ijrr.pdf)
- **Kinect v2:** mounted at the front and tilted towards the ground. — [Chebrolu et al. IJRR 2017 PDF](https://www.ipb.uni-bonn.de/pdfs/chebrolu2017ijrr.pdf)
- **Ground truth:** Leica RTK at 10 Hz, position only, "accuracy of only a few centimeters", unfiltered raw. It "occasionally lost its signal", especially near trees at the field border. — [Chebrolu et al. IJRR 2017 PDF](https://www.ipb.uni-bonn.de/pdfs/chebrolu2017ijrr.pdf)
- **Campaign:** 30 recording days in spring 2016; 4-8 rows of 400 m per day at 300 mm/s; about 5 TB in total. — [Chebrolu et al. IJRR 2017 PDF](https://www.ipb.uni-bonn.de/pdfs/chebrolu2017ijrr.pdf)
- **Licence:** CC BY-SA 4.0. — [IPB Sugar Beets page](https://www.ipb.uni-bonn.de/data/sugarbeets2016/)

#### GREENBOT (Almería greenhouse; Sensors 24(6):1874, 2024)
- **Platform:** a manually pushed platform in a tomato greenhouse. — [PMC GREENBOT](https://pmc.ncbi.nlm.nih.gov/articles/PMC10976038/)
- **Sensors:** Bumblebee BB2-08S2 stereo, 1032×776, 97°×66°, recorded at 10 Hz; VLP-16 and Ouster OS0; NovAtel GNSS/INS used for timestamp synchronisation. — [PMC GREENBOT](https://pmc.ncbi.nlm.nih.gov/articles/PMC10976038/)
- **No independent GT:** path lengths of 457-1440 m come from SLAM reconstructions via evo_traj. — [PMC GREENBOT](https://pmc.ncbi.nlm.nih.gov/articles/PMC10976038/)
- **Sequences:** 9 recorded Oct-Nov 2022. Download: https://arm.ual.es/arm-group/dataset-greenhouse-2024/. Dataset licence not stated. — [PMC GREENBOT](https://pmc.ncbi.nlm.nih.gov/articles/PMC10976038/)

#### TreeScope (UPenn Kumar Robotics; ICRA 2024, arXiv 2310.02162)
- LiDAR-focused tree-mapping dataset (Ouster OS1-64 on a UAV, OS0-128 on a mobile platform). Its GT is more than 1,800 manually annotated stem labels plus field-measured diameters, not camera trajectories. — [TreeScope search results / arXiv 2310.02162](https://arxiv.org/abs/2310.02162)

#### Wild-Places (CSIRO; ICRA 2023)
- 8 LiDAR sequences from a handheld payload over 14 months, with "accurate 6DoF ground truth". No camera images are mentioned. — [arXiv 2211.12732](https://arxiv.org/abs/2211.12732)

### Inferences

**Per-dataset fit for ada-slam**
- **Rosario v2** is the closest analogue to M2DGR street routes in "shape":
  - 0.7-2.25 km per sequence, with long straight rows and many 180° headland turns;
  - excellent 6-DoF GT and a calibrated, hardware-synced RGB stream;
  - domain far from VGGT training (low camera over soybean rows).
  - Risks: highly repetitive, ground-dominated texture. ORB-SLAM3 produced false loops there, so ada-slam loop closure should stay off, which matches criterion (c). The D435i colour FOV is narrow (69°).
- **CitrusFarm:**
  - Sequences 01 (1.5 km, no loop), 02 and 06 are clean long or turn-rich candidates.
  - 03/04/05/07 include retrace/loops.
  - 10 Hz is at the lower bound of the requirement.
  - Only position GT, which is adequate for ATE.
  - The modality-split bags avoid downloading 1.3 TB.
- **BotanicGarden:** the best GT accuracy and highest frame rate of any candidate. Garden and woodland is a plausible VGGT domain gap, though it is closer to parks than to farms. Revisit density per sequence is unverified, and access is "academic use" via OneDrive/Baidu.
- **FoMo:** routes up to 2.2 km in a boreal forest, including snow seasons, with a forward ZED X at 1920×1200 and 10 Hz. This tests criteria (a) and (b) strongly. Caveats: position-only GT, tens-of-cm error under canopy, and > 10 TB total (download only ZED-left + GT).
- **TEMPO-VINE:** large total length (38 km), but rows of about 110 m and 640×480 RGB. Repeated runs over the same small vineyards mean dense revisits within a campaign, and release/licence status is uncertain as of v2 (Mar 2026).
- **MAgro and BLT:** fixed repeated routes with built-in loop closures and revisits, against criterion (c). BLT also requires registration.
- **Not usable for monocular RGB SLAM with GT:** Sugar Beets 2016 (nadir, 24×31 cm footprint, artificial light), GREENBOT (no GT), TreeScope (GT is tree attributes), Wild-Places (no camera).
- **Compared with GrapeSLAM:** GrapeSLAM's ≈ 1.9 km total is about 4× less than Rosario v2 or CitrusFarm, split into ≈ 50 m pieces.

**Suggested shortlist**
- **Primary:** Rosario v2 and CitrusFarm (agricultural rows with many turns, km-scale).
- **Secondary:** FoMo or BotanicGarden (forest or garden).
- **Optional:** GrapeSLAM, only as a short UAV-vineyard domain-shift check.

### Gaps
- **Rosario v2:** total size and dataset licence; whether the data are publicly downloadable now from cifasis.github.io/rosariov2 (page not fetched).
- **CitrusFarm:** camera mounting direction is not stated in the text (presumably forward); per-sequence size of the ZED-only subset.
- **BotanicGarden:** per-sequence lengths (only in an image) and camera shutter type are not given.
- **FoMo:** exact licence name.
- **TEMPO-VINE:** whether the data are actually downloadable now. The project page was not fetched.
- **MAgro:** camera model, resolution and fps, download URL and licence were not found on the fetched page.
- **FinnForest:** camera resolution and fps, GT source and accuracy (third-party tables say "GNSS-derived pose"), and per-sequence lengths were not found. The RAS paper on ScienceDirect was not accessible. The GitHub repo (ihtishamaliktk/finnforest) holds only figures. Do not confuse it with "FinnWoodlands", a segmentation dataset that also uses a GitHub repo named FinnForest.
- **ROVER:** GT method and accuracy, per-sequence lengths, and camera resolution/fps were not found on the fetched pages (they are probably in the T-RO paper).
- **TreeScope:** licence and whether the UAV/handheld data include cameras with a GT trajectory were not verified.
- **Other candidates:** "ACRE" agri-robotics datasets and other WUR / agro-food robotics datasets were not found in the searches run. No 2023-2026 agricultural UAV dataset with forward-looking video plus RTK GT other than GrapeSLAM and its 2024 sister set was found. One search for 2025 orchard UAV + RTK + DROID-SLAM turned up none.

---

## Q4. Known monocular VO/SLAM performance on these datasets

### Takeaway
- **DROID-SLAM** results exist only for the WUR vineyard UAV data. The authors report that deep-learning SLAM (DROID-SLAM) beats ORB-SLAM3 and SfM by about 87% in average position error, but the per-sequence numbers are paywalled or embargoed.
- **Other datasets** report mostly stereo-inertial or RGB-D baselines:
  - Rosario v2: ORB-SLAM3 SI APE 1.0-7.9 m; OpenVINS 2.3-4.5 m.
  - FoMo: ORB-SLAM3 SI drift 0.9-8.8%.
  - TEMPO-VINE: RTAB-Map RGB-D ATE 1.7-8.3 m.
  - BotanicGarden: ORB-SLAM3 mono/VI and VINS-Mono in a leaderboard; numbers not extracted.
  - ROVER: benchmark code includes DROID-SLAM and DPVO; results not shown on the pages fetched.
- **No monocular DROID-SLAM** results were found for Rosario v2, CitrusFarm, BotanicGarden, FoMo or TEMPO-VINE. That makes them open ground for ada-slam, but means no published baseline to compare against.

### Cited Findings
- **GrapeSLAM / WUR vineyard UAV (Wang et al., CEA 2024):**
  - The benchmark compared SfM, feature-based SLAM and deep-learning SLAM. The deep-learning SLAM "reduced average position error by 87%" and "increased point cloud resolution by 571%". Feature-based SLAM "demonstrated superior efficiency, making it a more suitable choice for real-time applications". — [SIDALC record (search snippet)](https://sidalc.net/search/Search2Record/dig-wur-nl-wurpubs-637885)
  - The thesis confirms the methods were monocular SfM, ORB-SLAM3 and DROID-SLAM. It says deep-learning SLAM "can substantially improve positional accuracy" and feature-based SLAM is better for real-time use. — [WUR thesis page](https://research.wur.nl/en/publications/from-perception-to-phenotyping-drone-based-simultaneous-localizat/)
- **Rosario v2:** APE mean in metres, loop closure disabled. ORB-SLAM3 with loop closure on #1 closed 7 incorrect loops. RPE over 1 m is about 0.04 m for most methods. No DROID-SLAM results. — [arXiv 2508.21635](https://arxiv.org/html/2508.21635)

  | Method | #1 | #2 | #3 | #4 | #5 | #6 |
  |---|---|---|---|---|---|---|
  | ORB-SLAM3 stereo-inertial | 5.17 | 4.27\* | 7.06\* | 7.91 | 1.00\* | 1.83\* |
  | OpenVINS stereo-inertial | 2.30 | not run | 4.47 | 3.48 | 2.37 | 4.37 |

  \* truncated trajectory, i.e. tracking was lost.
- **CitrusFarm:** no SLAM/VO baselines in the paper. — [arXiv 2309.15332](https://arxiv.org/html/2309.15332v1)
- **BotanicGarden:** ORB-SLAM3 (visual and VI), VINS-Mono, A-LOAM, Fast-LIO2, LVI-SAM and R3LIVE were tested on 7 sample sequences. Results are in a repo "leaderboard" folder, not in the README text. DROID-SLAM is not mentioned. — [BotanicGarden GitHub](https://github.com/robot-pesg/BotanicGarden)
- **FoMo:** ORB-SLAM3 stereo-inertial on the ZED X, Yellow route (1.9 km), KITTI-style drift. Examples: 1.5 ± 0.7% (Nov28), 2.4 ± 1.0% (Jan29), 2.3 ± 1.0% (Sep24), 0.9 ± 0.3% (Oct14), 7.6 ± 5.4% (Mar10), 8.8 ± 3.8% (Jun26). Partial trajectories on Nov21 and Aug20; the Nov03 night-rain run was too short. Its good results are credited to loop closure. — [arXiv 2603.08433](https://arxiv.org/html/2603.08433)
- **TEMPO-VINE:** ATE in metres, where APE > 4 m counts as failure. RTAB-Map RGB-D underperformed. — [arXiv 2512.04772v2](https://arxiv.org/html/2512.04772v2)

  | Method | Trellis 02-Mar | Trellis 07-Jul | Pergola 02-Mar | Pergola 07-Jul |
  |---|---|---|---|---|
  | RTAB-Map RGB-D | 8.32 | 5.97 | 4.58 | 1.72 |
  | LIO-SAM (VLP-16) | 1.93 | 3.30 | 3.78 | 1.09 |

- **ROVER:**
  - Benchmark Docker images cover DPVO/DPV-SLAM, DROID-SLAM (RGB-D on D435i, stereo on T265), OpenVINS, VINS-Fusion, SVO-Pro and ORB-SLAM3 (mono to RGB-D-inertial). The repo's evaluation section says "tbd". — [ROVER benchmark GitHub](https://github.com/iis-esslingen/rover_benchmark)
  - The paper abstract says stereo-inertial and RGB-D do best in good light and moderate vegetation. Most systems do poorly in low light and high vegetation, and current systems struggle with "changing scale" and trajectory consistency. — [arXiv 2412.02506](https://arxiv.org/abs/2412.02506)
- **GREENBOT:** only qualitative MOLA LiDAR odometry; no quantitative metrics. — [PMC GREENBOT](https://pmc.ncbi.nlm.nih.gov/articles/PMC10976038/)
- **MAgro:** "two existing state-of-the-art vision and point-cloud" SLAM algorithms were tested; names and numbers were not on the fetched page. — [UCU research portal](https://investigadores.ucu.edu.uy/en/publications/magro-dataset-a-dataset-for-simultaneous-localization-and-mapping/)
- **Context (non-agricultural UAV):** a 2026 arXiv evaluation of monocular SLAM on high-altitude nadir UAV footage with RTK reference reports DROID-SLAM best, averaging 2.88% of path length across completed runs, with progressive drift on large-area sequences. — [arXiv 2608.18632 (search summary)](https://arxiv.org/html/2608.18632)

### Inferences
- **Rosario v2:** stereo-inertial ORB-SLAM3 already drifts 1-8 m APE over 0.7-2.25 km and loses track on 4/6 sequences. This suggests scale/drift headroom that a monocular system plus an adapted depth prior could show, and that monocular-only runs will be hard (the color camera is rolling shutter with a narrow FOV). It looks like the best "M2DGR-like" stress test.
- **ROVER:** its finding that systems struggle with "changing scale" in vegetated outdoor scenes is directly aligned with ada-slam's scale-holding mechanism, which makes ROVER's garden/park sequences worth checking once its GT is verified.
- **FoMo:** its ORB-SLAM3 numbers rely on loop closure. An open-loop monocular run on FoMo's 1.9-2.2 km routes would be a clean scale-drift test.

### Gaps
- No published monocular DROID-SLAM (or DPVO, MASt3R-SLAM, HI-SLAM2) ATE numbers were found for Rosario v2, CitrusFarm, BotanicGarden, FoMo, TEMPO-VINE, MAgro, BLT or FinnForest.
- Per-sequence GrapeSLAM numbers from CEA 2024 are inaccessible (ScienceDirect 403; thesis embargoed until 2027-07-08).
- The BotanicGarden leaderboard and the ROVER paper's result tables were not extracted.
