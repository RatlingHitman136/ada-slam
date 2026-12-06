# MARS-LVIG (HKU MaRS, IJRR 2024) + UAVScenes (ICCV 2025): per-sequence facts for monocular RGB SLAM

Scope: researched 2026-11-21 to pick sequences for HI-SLAM2 + online-adapted VGGT runs. **No dataset file was downloaded** (no rosbag, zip, image or GT file). Here is what I read:
- the web pages and papers;
- the GitHub README and `calibration_results.py`;
- six small calibration YAMLs (about 470 B each) and `CAD_extrinsic.yaml` (970 B) from the MARS-LVIG "Calibration Results" / "CAD" Drive folders;
- the four flight-plan KMLs (14-18 KB) from the MARS-LVIG "Planning Waypoints" Drive folder.

File sizes come from the byte counts in each Google Drive file-view page and from the HuggingFace tree API. These are metadata, not downloads. **"Inference"** marks my own conclusions or calculations; everything else carries a source.

Source keys used below:
- [site] https://mars.hku.hk/dataset.html
- [setup] https://mars.hku.hk/dataset_setup.html
- [calib-page] https://mars.hku.hk/dataset_sensor_calibration.html
- [gt-page] https://mars.hku.hk/dataset_ground_truth.html
- [chars] https://mars.hku.hk/dataset_characters.html
- [algos] https://mars.hku.hk/dataset_algorithms.html
- [IJRR] https://chennan.site/files/IJRR-LVIG.pdf (Li et al., IJRR 2024, DOI 10.1177/02783649241227968)
- [bag-folder] https://drive.google.com/drive/folders/1aG21le4QZl9LhSLE1O0vuVDQ8YgAwdas
- [calib-folder] https://drive.google.com/drive/folders/1x9o3Qh4EiyJrGCGV55WtiD6Sh0M9EJbq
- [cad-yaml] https://drive.google.com/file/d/1qBpPSlDahhvG4QAZy4po7TOycPyeGfth/view (in CAD folder https://drive.google.com/drive/folders/1j1qdpQSRga06iMpLDykX2lY04Bq5Nu0k)
- [kml-folder] https://drive.google.com/drive/folders/1aIxcQEAq7HBjaj9sUpN0109J424LSIeV
- [UAVS-gh] https://github.com/sijieaaa/UAVScenes
- [UAVS-calib] https://github.com/sijieaaa/UAVScenes/blob/main/calibration_results.py
- [UAVS-arxiv] https://arxiv.org/html/2507.22412 (Table S8 = per-sequence statistics)
- [UAVS-hf] https://huggingface.co/datasets/sijieaaa/UAVScenes
- [UAVS-gd] https://drive.google.com/drive/folders/1HSJWc5qmIKLdpaS8w8pqrWch4F9MHIeN
- [UAVS-i1] https://drive.google.com/drive/folders/1rqNzUoP0ZuOXt_tyeL2Xkdrlv0l60iTj (interval1, per-sequence zips)
- [UAVS-i5] https://drive.google.com/drive/folders/1gynWvF6JQMeiiNxf1B9famUamWnQk3BL (interval5, per-sequence zips)
- [nadir] https://arxiv.org/html/2608.18632 (Spagnolo, Dobrevski, Skočaj, "Evaluation of Monocular SLAM Systems on High-Altitude Nadir UAV Footage", v2 24 Aug 2026)
- [PA-LVIO] https://arxiv.org/pdf/2603.16228
- [MLGT] https://github.com/thlsealight/MARS-LVIG-GT
- [FAST-LIVO-cfg] https://github.com/hku-mars/FAST-LIVO/blob/main/config/camera_MARS_LVIG.yaml

---

## 1. Per-sequence master table: physical, GT and download

Sequence list and counts:
- The website lists **23 sequences** [site].
- The IJRR paper has 21. The two `_GNSS_Evening` sequences were added "during the revision" [chars], [IJRR].
- I found no other MARS-LVIG sequences.

Altitude, speed and duration come from [site]. Route length is from [IJRR] Table 4, which gives one length per scenario on the 01 row. Table 5's ATE/drift ratios show the same length for all three speeds and for the _GNSS variants: HKairport02 1.14 m / 0.056 % = 2.04 km; HKairport_GNSS01 0.62 / 0.030 % = 2.07 km; HKisland_GNSS01 2.18 / 0.118 % = 1.85 km. That is inference from [IJRR].

Frames (10 Hz camera) are from [UAVS-arxiv] Table S8. Bag GB is the byte size of the bag in the working MARS-LVIG Drive folder [bag-folder]. The UAVScenes i1 / i5 columns give the zip sizes for interval1 (10 Hz) and interval5 (2 Hz) [UAVS-i1], [UAVS-i5]. GB = 10^9 bytes.

| Sequence | Environment | Alt (m) | Speed (m/s) | Dur (s) | Frames (k) | Route (km) | Lighting | GT available | UAVScenes 6-DoF | Bag GB | UAVS i1 / i5 GB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| HKairport01 | aero-model airfield, Yuen Long HK | 80 | 3 | 779 | 7.2 | 2.040 | day | RTK in bag + MLGT 6-DoF | yes | 19.90 | 9.90 / 1.98 |
| HKairport02 | same | 80 | 6 | 455 | 3.9 | 2.040 | day | RTK + MLGT | yes | 11.36 | 5.21 / 1.05 |
| HKairport03 | same | 80 | 9 | 365 | 3.0 | 2.040 | day | RTK + MLGT | yes | 9.08 | 3.98 / 0.80 |
| HKairport_GNSS01 | same, + raw u-blox GNSS | 80 | 3 | 790 | 6.8 | 2.040 | day | RTK + MLGT | yes | 20.18 | 9.14 / 1.83 |
| HKairport_GNSS02 | same | 80 | 6 | 462 | 3.7 | 2.040 | day | RTK + MLGT (dt = -0.6 s!) | yes | 11.64 | 4.95 / 0.99 |
| HKairport_GNSS03 | same | 80 | 9 | 396 | 3.1 | 2.040 | day | RTK + MLGT | yes | 9.76 | 3.98 / 0.80 |
| HKairport_GNSS_Evening | same | 80 | 3 | 786 | 7.1 | n/a (not in paper) | evening, cloudy, "light changing" | RTK (+ raw GNSS) | yes | **bag link dead (404)**; not in folder | 7.50 / 1.50 |
| HKisland01 | islands (Kai Pei Chau, Cape D'Aguilar HK), route over sea | 90 | 3 | 750 | 6.6 | 1.846 | day | RTK in bag | yes | 18.84 | 8.09 / 1.62 |
| HKisland02 | same | 90 | 6 | 469 | 3.9 | 1.846 | day | RTK | yes | 11.79 | 4.88 / 0.98 |
| HKisland03 | same | 90 | 9 | 379 | 3.0 | 1.846 | day | RTK | yes | 9.46 | 3.77 / 0.76 |
| HKisland_GNSS01 | same, + raw GNSS | 90 | 3 | 772 | 6.8 | 1.846 | day | RTK | yes | 20.11 | 8.89 / 1.78 |
| HKisland_GNSS02 | same | 90 | 6 | 465 | 3.8 | 1.846 | day | RTK | yes | 12.09 | 5.04 / 1.01 |
| HKisland_GNSS03 | same | 90 | 9 | 390 | 2.7 | 1.846 | day | RTK | yes | 10.04 | 3.48 / 0.70 |
| HKisland_GNSS_Evening | same | 90 | 3 | 1337 | 11.1 | n/a | evening, sunny, "light changing" | RTK (+ raw GNSS) | yes | **dead (404)** | 9.87 / 1.97 |
| AMtown01 | rural town (Urtsadzor, Ararat, Armenia) | 80 | 4 | 1354 | 12.9 | 5.109 | day | RTK + MLGT | yes | 32.09 | 15.22 / 3.05 |
| AMtown02 | same | 80 | 8 | 749 | 6.9 | 5.109 | day | RTK + MLGT | yes | 17.71 | 8.14 / 1.63 |
| AMtown03 | same | 80 | 12 | 619 | 5.6 | 5.109 | day (about 12:10 local, see 1.2) | RTK + MLGT | yes | 14.52 | 6.49 / 1.30 |
| AMvalley01 | valley (Azizken Forest, Ararat, Armenia), undulating terrain | 130 above take-off | 4 | 1200 | 11.3 | 4.304 | day | RTK + MLGT | yes | 27.71 | 12.27 / 2.46 |
| AMvalley02 | same | 130 | 8 | 700 | 6.3 | 4.304 | day | RTK + MLGT | yes | 16.62 | 7.12 / 1.43 |
| AMvalley03 | same | 130 | 12 | 545 | 4.8 | 4.304 | day | RTK + MLGT | yes | 12.84 | 5.29 / 1.06 |
| Featureless_GNSS01 | airfield: HKairport route at 6 m/s + manual 20 m flight over runway | 80 (+20 manual) | 6 | 1397 | 12.3 (dynamic-object labels only) | 6.690 | not stated | RTK (+ raw GNSS) | **no** ("No Recon.") | **dead (404)** | not released |
| Featureless_GNSS02 | same | 80 (+20) | 6 | 561 | 4.7 | 2.456 | not stated | RTK | no | dead (404) | not released |
| Featureless_GNSS03 | airfield, manual flight only | "-" (paper) / 80 (site) | "-" / "High Speed" | 1295 | 11.8 | 7.148 | not stated | RTK | no | dead (404) | not released |

Notes on the table, each with its source:
- Altitudes, speeds and durations are from [site]. The paper matches: HKairport 3/6/9 m/s at 80 m, HKisland 3/6/9 at 90 m, AMtown 4/8/12 at 80 m, AMvalley 4/8/12 at 130 m "from the take-off point" [IJRR] §4.
- For Featureless_GNSS03, Table 4 of the paper gives "-" for altitude and speed ("only manual flights") [IJRR]. The site gives 80 m and speed "/" ("High Speed") [site].
- Scene facts [IJRR] §4:
  - airfield: 22.4164°N 114.0428°E, a 20 x 200 m concrete runway and an 800 m² helipad, over 154,000 m²;
  - island: 22.2057°N 114.2597°E, two islands of 243 x 147 m and 150 x 109 m, over 94,000 m², "flight route passing over the sea and the varying height of the island", with wind over the sea causing "larger attitude changes";
  - rural town: 39.9218°N 44.8229°E, a village of about 859 x 464 m, over 411,000 m²;
  - valley: 39.9486°N 44.8735°E, about 932 x 470 m, over 577,000 m², "topographic undulations".
- The site flags only AMvalley01-03 and Featureless_GNSS01-03 for sensor degeneration ("Camera, LiDAR"). Footnotes: "The ground-facing flight causes LiDAR and visual degeneration"; for Featureless, "manual flights at a low-altitude (20 m), the FoV of the sensors is filled with flats" [site].
- UAVScenes covers 23 sequences. 20 have full annotations and 6-DoF poses. Featureless_GNSS01-03 have only "instance annotations for dynamic objects" and are marked "No Recon." [UAVS-arxiv] Table S8.
- The Featureless_GNSS sequences are absent from both UAVScenes Drive folders [UAVS-i1], [UAVS-i5]. I did not check what the HF single zip contains.

### 1.1 Download availability (checked 2026-11-21)
- All 23 per-sequence "Rosbag" links on [site] return **HTTP 404** to anonymous requests. I tested every file ID from the raw HTML.
- The site's "download link" folder [bag-folder] works anonymously. It contains **18 bags**: AMtown01-03, AMvalley01-03, HKairport01-03, HKairport_GNSS01-03, HKisland01-03 and HKisland_GNSS01-03. The two Evening bags and the three Featureless bags are **not in it**, so as far as I can find **no public rosbag exists for the Evening and Featureless sequences**.
- Folder dates: the HKairport01-03 and HKisland01-03 bags show modification date 5/4/23. The others show "Jan 24" with no year. Drive omits the year for dates in the current year, so my inference is that they were re-uploaded 2026-01-24. That matches UAVScenes issue #13 (2026-01-25): "i can't open rosbug ... maybe files are deleted" (https://github.com/sijieaaa/UAVScenes/issues/13).
- The 18 bags total **285.7 GB** (my sum of the Drive byte sizes).
- The bags are on Google Drive only. MARS-LVIG offers no OneDrive, Baidu or HF mirror [site].
- UAVScenes hosting [UAVS-gh]:
  - OneDrive and Google Drive carry the full release (interval=1) and the key-frame release (interval=5).
  - Baidu (code 1679) and HuggingFace carry interval=5 only.
  - On HF, interval5 is one **28.68 GB** `interval5_CAM_LIDAR.zip`, plus `interval5_CAM_label.zip` 1.49 GB, `interval5_LIDAR_label.zip` 0.11 GB and `terra_3dmap_pointcloud_mesh.zip` 6.78 GB (HF tree API, https://huggingface.co/api/datasets/sijieaaa/UAVScenes/tree/main).
  - On Google Drive the zips are per sequence. Interval1 totals **143.2 GB** for 20 sequences and interval5 28.7 GB (my sums).
- What a UAVScenes CAM_LIDAR zip holds: "camera images, LiDAR point clouds, 6-DoF poses, and calibrations" [UAVS-gh].
  - Users report JPGs plus `sampleinfos_interpolated.json` (https://github.com/sijieaaa/UAVScenes/issues/18).
  - Users also report an `rtk_positions_raw.csv` whose rows do not match the image count (https://github.com/sijieaaa/UAVScenes/issues/10).
- License: CC BY-NC-SA 4.0, academic use only [site], [UAVS-gh]. The HF card metadata says `cc-by-sa-4.0`, and that inconsistency is raised in https://github.com/sijieaaa/UAVScenes/issues/16 [UAVS-hf].

### 1.2 Lighting / time of day
- Only the two `_GNSS_Evening` sequences are flagged "Light changing" [site].
  - HKairport evening: "cloudy day in the evening" (sample images are from the L1 camera) [chars].
  - HKisland evening: "sunny day in the evening" (Hikvision camera) [chars].
- A UAVScenes AMtown03 JPEG is named `1658131847.149322787.jpg` (https://github.com/sijieaaa/UAVScenes/issues/16). That timestamp is 2022-07-18 08:10:47 UTC, or about 12:10 local time in Armenia (UTC+4) (inference).
- The camera runs on auto-exposure and "the camera message does not provide the exposure time" [IJRR] §6.

---

## 2. Published per-sequence monocular / VI results

### 2.1 Nadir monocular-SLAM benchmark, arXiv 2608.18632 (v2, 24 Aug 2026) [nadir]
- The benchmark uses **12 MARS-LVIG sequences**: AMtown01-03, AMvalley01-03, HKairport01-03 and HKisland01-03. It uses none of the _GNSS, Evening or Featureless sequences. The count is implied by Table 1 and not stated in the text. **Correction:** `aerial_uav.md` says "18 MARS-LVIG cruise sequences", which is wrong.
- Setup and metric:
  - "We use only its RGB image stream, trimmed of takeoff and landing so that all sequences contain cruise flight only."
  - "All methods use monocular RGB only", so ORB-SLAM3 here is monocular, not VI.
  - GT is "the RTK receiver of the carrier UAV". UAVScenes poses are not used.
  - Metric: horizontal MAE as a % of reference XY path length, after a planar Umeyama similarity alignment.
  - The paper defines a vertical metric (scale-only) but reports **no MARS-LVIG vertical numbers**.
- Not reported: input resolution, frame subsampling, how calibration was obtained for MARS-LVIG, runtime, and ATE in metres.
- Hardware: A100 40 GB. DROID-SLAM, MASt3R-SLAM and VGGT-SLAM 2.0 reach "up to approximately 30 GB" of VRAM; DPVO uses less than 3 GB.
- DROID-SLAM runs with its backend/loop closure ("A backend periodically optimizes the full keyframe history and provides loop closure"). DPVO has no loop closure.
- Failures: only MASt3R-SLAM on HKisland03 ("–").
- Quote: "DPVO and DROID-SLAM lead on the airfield sequences, the valleys are the hardest setting, and the winner changes across environments."

Table 1 (horizontal MAE, % of path). The metre value in brackets is my rough conversion, % x the [IJRR] route length. That is an inference: the paper's L_ref is the trimmed cruise path and the metric is MAE, not RMSE.

| Sequence | DROID % (~m) | DPVO % (~m) | MASt3R-SLAM % | ORB-SLAM3 mono % | VGGT-SLAM 2.0 % |
|---|---|---|---|---|---|
| AMtown01 | 0.86 (~44) | 1.33 (~68) | 3.59 | 0.34 | 1.84 |
| AMtown02 | 2.11 (~108) | 2.78 (~142) | 2.06 | 4.95 | 3.42 |
| AMtown03 | 2.82 (~144) | 3.62 (~185) | 0.58 | 5.33 | 4.25 |
| AMvalley01 | 2.25 (~97) | 1.29 (~56) | 5.28 | 0.96 | 5.46 |
| AMvalley02 | **6.37 (~274)** | 4.23 (~182) | 5.87 | 5.25 | 5.31 |
| AMvalley03 | **5.12 (~220)** | 5.77 (~248) | 6.47 | 6.31 | 3.74 |
| HKairport01 | 0.24 (~5) | 0.07 (~1) | 6.22 | 0.65 | 1.04 |
| HKairport02 | 0.26 (~5) | 0.51 (~10) | 0.45 | 3.66 | 1.70 |
| HKairport03 | 0.43 (~9) | 1.46 (~30) | 6.03 | 3.17 | 0.92 |
| HKisland01 | 0.68 (~13) | 0.60 (~11) | 4.92 | 0.08 | 1.74 |
| HKisland02 | 1.09 (~20) | 1.55 (~29) | 5.03 | 1.16 | 3.52 |
| HKisland03 | **6.35 (~117)** | 3.67 (~68) | failed | 5.24 | 4.05 |
| Mean ± SD | 2.38 ± 2.32 | 2.24 ± 1.75 | 4.23 ± 2.23 (11 runs) | 3.09 ± 2.32 | 3.08 ± 1.59 |

### 2.2 IJRR paper Table 5: RMSE ATE in m, drift % = ATE / route length; evo alignment; "-" = failed [IJRR]
ORB-SLAM3 ran in **monocular-inertial mode with loop closure**. LIO-SAM and LiLi-OM were tried and dropped as incompatible.

| Sequence | LIO-Livox | FAST-LIO2 | R3LIVE | ORB-SLAM3 VI (drift %) |
|---|---|---|---|---|
| HKairport01 | 0.65 | 0.66 | 0.68 | 3.86 (0.189) |
| HKairport02 | 123.39 | 1.14 | 0.82 | 9.39 (0.460) |
| HKairport03 | 133.05 | 1.81 | 1.12 | - |
| HKairport_GNSS01 | 0.62 | 0.61 | 0.53 | 3.35 (0.164) |
| HKairport_GNSS02 | 2.97 | 2.99 | 2.98 | - |
| HKairport_GNSS03 | - | 1.00 | 1.41 | - |
| HKisland01 | 0.75 | 0.64 | 0.70 | 1.06 (0.057) |
| HKisland02 | 2.20 | 2.13 | 2.10 | - |
| HKisland03 | - | 2.16 | 3.93 | - |
| HKisland_GNSS01 | 2.18 | 2.01 | 2.02 | 3.33 (0.180) |
| HKisland_GNSS02 | 3.26 | 2.18 | 2.11 | 29.73 (1.610) |
| HKisland_GNSS03 | - | 4.18 | 3.68 | - |
| AMtown01 | 1.92 | 2.28 | 1.44 | 93.53 (1.830) |
| AMtown02 | 21.95 | 3.24 | 2.10 | - |
| AMtown03 | - | 2.93 | - | - |
| AMvalley01 | 12.28 | 4.54 | 3.82 | 32.14 (0.746) |
| AMvalley02 | - | 8.12 | 4.47 | 50.21 (1.160) |
| AMvalley03 | - | 8.21 | - | - |

- Featureless_GNSS01-03: LIO-Livox, FAST-LIO2, ORB-SLAM3 and R3LIVE all fail ("low altitude (20 m) manual flight causing LiDAR and visual degenerations"). G-VINS reaches 1.73, 2.78 and 2.54 m "at the start-up" and then "fails on all Featureless sequences when the UAV starts to make rapid turns" [IJRR] §5.
- G-VINS: HKairport_GNSS01 3.39 m (0.166 %). HKairport_GNSS02/03 fail "soon ... at rapid turns". Every HKisland_GNSS run fails "when UAV is flying over the sea where no stationary salient visual features can be tracked (due to the sea wave moving)" [IJRR] §5.
- No published results exist for the two Evening sequences. I found none in [IJRR], [nadir] or [PA-LVIO].

### 2.3 Other per-sequence numbers (LiDAR-visual-inertial; 6-DoF GT from post-processed RTK/INS) [PA-LVIO] Table II
PA-LVIO uses 9 sequences, 32.6 km in total: AMtown01-03, AMvalley01-03 and HKairport01-03. RMSE ATE in m, × = failed. Columns used here: LE-VINS (VIO), FAST-LIVO2, PA-LVIO-VIO-only ("Ours (VIO)") and PA-LVIO.

| Seq | LE-VINS | FAST-LIVO2 | PA-LVIO VIO-only | PA-LVIO |
|---|---|---|---|---|
| AMtown01 | 13.72 | 2.57 | 19.31 | 3.05 |
| AMtown02 | 11.32 | 2.82 | 11.12 | 2.67 |
| AMtown03 | 31.23 | 3.25 | 26.58 | 1.56 |
| AMvalley01 | 12.92 | 7.78 | 4.63 | 2.05 |
| AMvalley02 | 12.74 | 3.55 | 6.22 | 2.01 |
| AMvalley03 | 18.88 | 1.43 | 7.02 | 2.77 |
| HKairport01 | 5.41 | 0.75 | 2.22 | 0.42 |
| HKairport02 | 4.15 | 0.88 | 2.08 | 0.52 |
| HKairport03 | 8.53 | 1.12 | 2.42 | 0.38 |

PA-LVIO states that MARS-LVIG GT is "only the low-rate real-time kinematic (RTK) results", so its authors derived high-rate 6-DoF GT with post-processing RTK/INS. That GT is published as [MLGT] (see §4).

---

## 3. Camera, bag format, calibration

### 3.1 Camera and topic
- Camera: Hikvision **CA-050-11UC**, global-shutter RGB, 5 mm lens, USB3, "placed under the UAV next to the LiDAR". It is hardware-triggered at **10 Hz** by a 10 Hz pulse from an ATmega that is locked to the RTK receiver's PPS. Timestamps are GPS-UTC [IJRR] §3.1, §3.3.
- Resolution **2448 x 2048 RGB** [IJRR] Table 2. UAVScenes: "The images all have the same size of 2448×2048×3" [UAVS-arxiv].
- Bag topic **`/left_camera/image/compressed`**, `sensor_msgs/CompressedImage`, 10 Hz [IJRR] Table 3, [setup]. Compression was chosen "to balance image quality and file size" [IJRR] §3.4.
  - The codec string is not documented. JPEG is the likely codec (inference); UAVScenes re-releases the frames as `.jpg` (issue #18).
- One ROS1 rosbag per sequence. Other topics [IJRR] Table 3, [setup]:
  - `/livox/lidar` (`livox_ros_driver/CustomMsg`, 10 Hz) and `/livox/imu` (200 Hz, BMI088);
  - DJI OSDK `/dji_osdk_ros/*`: imu 400 Hz, attitude 100 Hz, gps_position 50 Hz, gimbal_angle 50 Hz, and others;
  - u-blox `/ublox_driver/*` (_GNSS sequences only).
  - Parsing just the images does not need the Livox message definitions (inference).
- Sensor: the IMX264 (2/3", 3.45 µm pixels) is used by sibling CA050 models, per search summaries of Hikrobot datasheets (e.g. https://community.netgear.com/ejquo23388/attachments/ejquo23388/business-smart-plus-click-switches/19328/1/MV-CA050-10GMGC_en.pdf). Then 5 mm / 3.45 µm ≈ 1449 px, which matches the calibrated fx ≈ 1444-1454 px (inference).
- **FOV (inference from fx ≈ 1450):** HFOV ≈ 80.3°, VFOV ≈ 70.5°.
- **Footprint and GSD (inference):** at 80 m, about 135 x 113 m and 5.5 cm/px; at 90 m, 152 x 127 m; at 130 m, 219 x 184 m and 9.0 cm/px.

### 3.2 Is the camera nadir?
- By design it looks straight down. The paper calls the data "downward-looking". The LiDAR "is placed vertically with its FoV facing the ground", and the camera sits next to it [IJRR] §1, §3.1.
- The CAD extrinsic is `R_cam_lidar = [[0,-1,0],[0,0,-1],[1,0,0]]`, which makes the camera optical axis equal the LiDAR +x boresight [cad-yaml].
- The calibrated extrinsics are 1.3-1.7° from the CAD rotation, and their optical axis is within 0.34-0.69° of LiDAR +x (my calculation from [calib-folder] / [UAVS-calib]).
- The camera is **not gimbal-stabilised**:
  - "The LiDAR and camera are installed rigidly on a board, which is then attached to the UAV via rubber-damping balls" [IJRR] Fig. 1.
  - The VICON test gave a maximum sensor displacement under 1.5 cm [IJRR] §6.
  - The gimbal carries the DJI L1, not the Hikvision camera [IJRR].
  - So in the world frame the view is tilted by the aircraft's pitch and roll. No per-sequence tilt figures are published.
  - Faster flights pitch forward more (inference). HKisland has "larger attitude changes" from wind over the sea [IJRR].
  - Per-sequence tilt could be measured from `/dji_osdk_ros/attitude` in the bag (inference).
- The KML `gimbalPitch -90` (AMtown) / `0` with `ControlledByRC` (others) applies to the L1 gimbal, not to this camera [kml-folder].

### 3.3 Calibration blocks (OpenCV pinhole + radtan k1, k2, p1, p2, k3; full-resolution pixels)
Values come from MARS-LVIG's own YAMLs [calib-folder] (`AMtown.yaml`, `AMvalley.yaml`, `HKairport.yaml`, `HKisland.yaml`, `HK_GNSS(airport & island).yaml`, `Featureless_GNSS.yaml`, dated 9/11/23 or 11/13/23). They are copied verbatim into [UAVS-calib], whose header note reads: "These are 'camera - LiDAR' calibrations from MARS-LVIG".
- Intrinsics came from a chessboard: a large board for "HKairport, HKisland, and GNSS" and a small board for "AMtown and AMvalley" [calib-page].
- Extrinsics came from a targetless edge-based LiDAR-camera calibration, run before each data collection [IJRR] §3.2.

| Block | fx | fy | cx | cy | k1 | k2 | p1 | p2 | k3 |
|---|---|---|---|---|---|---|---|---|---|
| AMtown | 1453.72 | 1453.28 | 1172.18 | 1041.78 | **-0.1210** | 0.1113 | 0.0016 | 0.00013 | -0.062353 |
| AMvalley | 1453.88 | 1452.85 | 1182.53 | 1045.82 | -0.052 | 0.1168 | 0.0015 | 0.00013 | -0.068564 |
| HKairport | 1451.28 | 1451.29 | 1177.5 | 1043.5 | -0.0572 | 0.1209 | 0.00124 | -0.00018 | -0.06327 |
| HKisland | 1444.43 | 1444.34 | 1177.80 | 1043.60 | -0.0530 | 0.1210 | 0.00127 | 0.00043 | -0.06495 |
| HK_GNSS | 1444.43 | 1444.34 | 1179.50 | 1044.90 | -0.0560 | 0.1180 | 0.00122 | 0.00064 | -0.0627 |
| Featureless_GNSS | 1450.09 | 1450.09 | 1177.5 | 1044.5 | -0.0558 | 0.1247 | 0.00126 | 0.0007 | -0.06762 |

Extrinsics: the YAMLs give `camera_ext_R`, `camera_ext_t` as "Cam^T_LiDAR", i.e. X_cam = R·X_lidar + t, with t at the cm level [calib-folder].

**Do the intrinsics refer to the full 2448x2048 image? Yes:**
1. FAST-LIVO's MARS-LVIG config uses 1224 x 1024 with fx 722.2158, commented `#1444.431662789634`, and cx 588.90 `#1177.80`, i.e. exactly half the full-resolution values (HKisland block) [FAST-LIVO-cfg].
2. fx ≈ 1450 px matches a 5 mm lens on 3.45 µm pixels (inference).
3. cx, cy ≈ (1177, 1043) sit close to the centre of a 2448 x 2048 image, offset about -46 / +19 px from the geometric centre (inference).

**Sequence → calibration mapping.** `scenename_to_calibration` in [UAVS-calib] is compared here with the per-scene files MARS-LVIG ships [calib-folder]:

| Sequences | UAVScenes block | MARS-LVIG's own file | Agreement |
|---|---|---|---|
| AMtown01-03 | AMtown | AMtown.yaml | identical |
| AMvalley01-03 | AMvalley | AMvalley.yaml | identical |
| **HKairport01-03** | **HK_GNSS** | **HKairport.yaml** exists | **differs**: UAVScenes ignores its own `HKairport_calibration` block. The gap is fx 1444.43 vs 1451.28 (0.5 %), cx 1179.5 vs 1177.5, cy 1044.9 vs 1043.5 |
| HKisland01-03 | HKisland | HKisland.yaml | identical |
| HKairport_GNSS01-03 | HK_GNSS | HK_GNSS(airport & island).yaml | identical |
| HKisland_GNSS01-03 | HK_GNSS | same file | identical |
| HKairport_GNSS_Evening | HK_GNSS | no dedicated file | - |
| **HKisland_GNSS_Evening** | **Featureless_GNSS** | no dedicated file | unexplained choice |
| Featureless_GNSS01-03 | Featureless_GNSS | Featureless_GNSS.yaml | identical |

Calibration caveats:
- **The AMtown k1 = -0.1210 is an outlier.** Every other block has k1 between -0.052 and -0.058, and the value sits in MARS-LVIG's own AMtown.yaml. FAST-LIVO's config groups "AMtown AMvalley" under the AMvalley values (k1 -0.052) [FAST-LIVO-cfg]. It may be a typo; check by undistorting and looking at straight lines (inference).
- FAST-LIVO's "HKisland HKairport" block takes fx, cx, cy from HKisland but d0 = -0.0573, which matches HKairport's k1 [FAST-LIVO-cfg]. The sources disagree slightly with each other.
- `HKairport.yaml`'s rotation is not orthonormal: row 2 starts with -0.0560389, rows 2 and 3 have dot product -0.05, and every other file has about -0.005 there. This is probably a dropped "0" (inference). It matters only for projecting LiDAR into the image, not for monocular SLAM.
- **UAVScenes SfM intrinsics differ again.** `sampleinfos_interpolated.json` holds a per-frame `P3x3` with **all distortion coefficients = 0**. For AMtown03, fx = fy = 1469.49, against 1453.72 in the LiDAR calibration (https://github.com/sijieaaa/UAVScenes/issues/16, https://github.com/sijieaaa/UAVScenes/issues/6).
  - Users have asked since Sept 2025 whether the UAVScenes JPGs are already undistorted. The authors have not answered (issues #6, #16, #18, still open on 2026-11-21).

---

## 4. Ground truth: format and accuracy

**In-bag RTK (all 23 sequences)** [gt-page], [IJRR] Table 3:
- Topics, all 5 Hz unless noted:
  - `/dji_osdk_ros/rtk_position` (`sensor_msgs/NavSatFix`, WGS84 lat/lon/alt);
  - `/dji_osdk_ros/rtk_yaw` (`std_msgs/Int16`);
  - `/dji_osdk_ros/rtk_velocity` (`Vector3Stamped`);
  - `/dji_osdk_ros/rtk_connection_status`, `/dji_osdk_ros/rtk_info_position` and `/dji_osdk_ros/rtk_info_yaw` (`UInt8`);
  - time-sync topics at 1 Hz, plus NMEA at 25 Hz.
- Suggested export: `rostopic echo -b file.bag -p /dji_osdk_ros/rtk_position > gt.csv` [gt-page].
- The GT is position-only. UAVScenes: "The MARS-LVIG dataset provides only 4-DoF poses using RTK, which includes a 3-DoF location and a yaw angle" [UAVS-arxiv].
- Lever arm: the RTK antenna phase centre sits at [-0.1471, -0.3049, 0.3448] m in the LiDAR frame, about 0.48 m from the sensors (my norm) [cad-yaml]. The antenna is "located on the UAV's side" [IJRR] Fig. 1.
- Accuracy spec: 1 cm + 1 ppm·D horizontal, 1.5 cm + 1 ppm·D vertical, with the base station within 5 km [IJRR] §3.1.
  - HK sequences used the HK government SatRef base network. AM sequences used a DJI D-RTK 2 mobile station [IJRR] §4.
- **RTK fix rate per sequence: not published anywhere I found.** It can be computed from `rtk_info_position`.
  - Code 50 = fixed (narrow-lane integer) and 16 = single point, per the DJI OSDK RTK struct (https://developer.dji.com/onboard-api-reference/structDJI_1_1OSDK_1_1Telemetry_1_1RTK.html).
  - Code 34 = float, per the DJI forum only (https://forum.dji.com/thread-301016-1-1.html).
  - "If the value is 50, it means that RTK has converged" (https://sdk-forum.dji.net/hc/en-us/articles/43812539106073-How-does-PSDK-know-the-RTK-convergence-status).
- The bag also holds take-off, a hover at 30 m and a hover at the route start: "the UAV hovers at two positions before each flight, one is at the 30 m altitude after take-off, and the other is at the start position of the route" [IJRR] §4. The KML mission ends with `actionOnFinish = GoHome` [kml-folder].

**Third-party 6-DoF GT, [MLGT]** (thlsealight/MARS-LVIG-GT, created 2025-11-09, updated 2026-10-27, no license file; a 20.6 MB `Ground Truth.7z`, not downloaded):
- Covers **12 sequences**: AMtown01-03, AMvalley01-03, HKairport01-03 and HKairport_GNSS01-03. **HKisland is not covered.**
- Method: "generated by a post-processing GNSS/INS integrated navigation software" using the Livox internal IMU and the M300 RTK.
- **"the GNSS and IMU data are not well synchronized"**, so per-sequence offsets dt = t_GNSS - t_IMU were estimated, to about 0.1 s accuracy:
  - AMtown01 0, AMtown02 +0.1, AMtown03 +0.1;
  - AMvalley01 0, AMvalley02 +0.3, AMvalley03 +0.1;
  - HKairport01 -0.2, HKairport02 +0.1, HKairport03 -0.2;
  - HKairport_GNSS01 0, **HKairport_GNSS02 -0.6**, HKairport_GNSS03 -0.1.
- "the ground truth is defined at the center of IMU frame and at the IMU time."
- Inference: the camera is hardware-synced to the LiDAR/IMU [IJRR], so the same offsets apply between camera and RTK. At 6 m/s, 0.6 s is about 3.6 m of along-track error. That is the same order as DROID's HKairport errors of about 5 m, so **correct for dt or use MLGT before reading small differences on HKairport**.

**UAVScenes 6-DoF (20 sequences, all but Featureless)** [UAVS-arxiv], [UAVS-gh]:
- Produced by DJI Terra SfM, which "can accept ... GNSS coordinates as the pose initializations". GNSS is interpolated "to fit the number of image frames used for Terra SfM reconstruction", at 3-10 h per split.
- Stored as `T4x4` (plus `P3x3`, `K1..K3`, `P1`, `P2`, `Width`, `Height`) per frame in `sampleinfos_interpolated.json`. The JSON covers every 10 Hz frame: 5,599 rows for AMtown03, which the interval5 release joins to 1,120 JPGs (issue #16).
- Reconstruction "splits" (Table S8): 1 = AMtown01-03, 2 = AMvalley01-03, 3 = HKairport01-03, 4 = HKairport_GNSS01-03, 5 = HKairport_GNSS_Evening, 6 = HKisland01-03, 7 = HKisland_GNSS01-03, 8 = HKisland_GNSS_Evening. My inference is that each split shares one map frame.
- **Accuracy is not quantified.** The only evidence is that rendered images "closely align with the original image when overlaid".
- The axis and direction convention of `T4x4`, its units and its CRS are **undocumented**, with questions open in issues #16 and #18 (https://github.com/sijieaaa/UAVScenes/issues/16, https://github.com/sijieaaa/UAVScenes/issues/18).

**Mapping GT:**
- DJI L1 point clouds processed with DJI Terra 3.6.7. Spec 10 cm horizontal / 5 cm vertical [IJRR]. Measured mean error 2.9 cm on tape/laser reference segments at HKisland/HKairport [gt-page].
- Reconstruction archives: AMtown.7z, AMvalley.7z, GNSS.7z, HKairport.7z, HKisland.7z (https://drive.google.com/drive/folders/15bpxvCrPQUwtv5NeTof7BLHyb1GmLQVE).
- UAVScenes Terra mesh/point cloud: 6.78 GB [UAVS-hf].
- Depth GT: UAVScenes says depth "is derived from the corresponding LiDAR frame" [UAVS-arxiv]. That gives sparse Livox depth, usable for checking the VGGT prior (inference).

---

## 5. Flight pattern per scenario (my analysis of the planning KMLs [kml-folder]; same waypoints for all speeds [chars], [IJRR] §4)
- **Turns.** Paper: "coordinated turns and maintain heading along the route. The routes are continuous without pauses at waypoints" [IJRR] §4. The KMLs instead carry `pointType LineStop` with `cornerRadius 0.2`. I treat the paper's description of what was flown as authoritative.
- **Heading.** `headingMode Auto` means the yaw follows the route, so the body-fixed image rotates about 180° between opposite strips (inference).
- **HKairport, shared with Featureless.** File "HKairport & Featureless.kml": 11 waypoints, a 1.99 km polyline (paper: 2.040 km) in a 361 x 253 m box.
  - Shape: **lawn-mower**, 4 parallel E-W strips of 314-361 m (headings 84°/263°), 67-83 m apart.
  - 9 turns over 45° (65-141°). Closed loop: it ends 5 m from the start.
- **HKisland.** 15 waypoints, 1.79 km (paper 1.846) in a 289 x 434 m box.
  - Shape: **irregular** strips of 53-243 m following the two islands, with sea in between.
  - 11 turns over 45°. Closed loop.
- **AMtown.** 13 waypoints, 4.90 km (paper 5.109) in an 883 x 608 m box.
  - Shape: **lawn-mower**, 5 parallel strips of 445-854 m (headings 65°/246°), 83-90 m apart, plus 249 m and 575 m approach/return legs.
  - 11 turns over 45°, all 72-107°. Closed loop.
- **AMvalley.** 12 waypoints, 4.20 km (paper 4.304) in an 807 x 439 m box.
  - Shape: **lawn-mower**, 4 E-W strips of 677-802 m (headings 90°/270°), 117-228 m apart.
  - 10 turns over 45°, including one of 152°. Ends 50 m from the start.
- **Revisits (inference).** Strip spacing (67-90 m at 80 m altitude, 117-228 m at 130 m) is smaller than the cross-track footprint (113-135 m at 80 m, 184-219 m at 130 m). So most ground is seen twice, on neighbouring strips flown in opposite directions. Every route also returns to its start. With loop closure off, these overlaps are unused except where the backend's proximity edges pick them up.
- **Cruise time (inference)**, route length / speed:
  - HKairport 680 / 340 / 227 s of 779 / 455 / 365 s total;
  - HKisland 615 / 308 / 205 s of 750 / 469 / 379;
  - AMtown 1277 / 639 / 426 s of 1354 / 749 / 619;
  - AMvalley 1076 / 538 / 359 s of 1200 / 700 / 545.
  - The rest is take-off, hovers, approach and go-home.
- **Per-frame image motion at 10 Hz (inference).** This is speed / altitude × fx / 10, at full resolution, with the value at a 512 px wide input in brackets:
  - 3 m/s at 80 m: 5.4 px (1.1);
  - 9 m/s at 80 m: 16 px (3.4);
  - 4 m/s at 130 m: 4.5 px (0.9);
  - 12 m/s at 80 m: 22 px (4.5);
  - 12 m/s at 130 m: 13 px (2.8).
  - Frames are very redundant, and DROID's motion filter will drop most of them. Subsampling to 5 Hz or 2 Hz (UAVScenes interval5) loses little.

---

## 6. Fit to ada-slam (inferences)
- **Length.** Every sequence has at most 12.9k frames at 10 Hz (AMtown01), under the 18.6k frames proven so far. Cruise-only frame counts are smaller, about 2.0k-12.8k. Note that the benchmark's DROID runs used up to about 30 GB on an A100 [nadir], while the local GPU is a shared 24 GB card.
- **Best targets** (unfamiliar rural terrain, daylight, km-scale, real published DROID drift):
  - **AMvalley01/02/03** (4.3 km; DROID 2.25 / 6.37 / 5.12 %). Caveats: the site flags camera degeneration on the valley, and MASt3R does poorly over "homogeneous valleys" [nadir].
  - **AMtown01/02/03** (5.1 km; DROID 0.86 / 2.11 / 2.82 %).
  - Both scenes have 6-DoF GT from MLGT and from UAVScenes.
- **"No harm" controls:** HKairport01-03 (DROID 0.24-0.43 %). They are near-solved and flat, and the dt offsets matter at this error level.
- **Lower priority or avoid:**
  - HKisland: sea crossings, where G-VINS fails; HKisland03 gives DROID 6.35 % and MASt3R fails. There is also no MLGT, so only RTK or UAVScenes GT.
  - Evening: no bags, only UAVScenes JPGs, and no published baselines.
  - Featureless: no public bag and no 6-DoF GT, 20 m manual flight over a flat runway, and every method fails.
  - The _GNSS variants repeat the HK routes. Only the IJRR VI/LIO baselines cover them, not the monocular benchmark.
- **Download route:**
  - Rosbags from [bag-folder] (AMvalley01 27.7 GB, AMtown01 32.1 GB) give the in-bag RTK plus `rtk_info_position` for fix-rate checks.
  - UAVScenes interval1 zips are about half that size (AMvalley01 12.3 GB, AMtown01 15.2 GB) and include JPGs, LiDAR, RTK CSV and T4x4. Their camera model and pose conventions are still unclear, though.
  - Store under `/storage/user/treh/`, not home.
- **Benchmark protocol to compare against [nadir]:** trim to cruise, use monocular RGB, apply a planar Sim(3) Umeyama fit, and report horizontal MAE as a % of path. Our usual ATE RMSE after Sim(3) is a different number.

## 7. Open questions
- RTK fix rate per sequence (needs `rtk_info_position` from each bag).
- Image codec inside the bag. Probing the bag index over HTTP range requests would answer it without a full download, but I did not do that.
- Whether UAVScenes JPGs are raw or undistorted, and the `T4x4` convention.
- Per-sequence camera tilt (needs `/dji_osdk_ros/attitude`).
- Whether the AMtown k1 = -0.121 is a typo.
- Where the Evening and Featureless bags are hosted now.
