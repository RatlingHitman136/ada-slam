# CitrusFarm (UC Riverside): per-sequence facts for choosing monocular RGB SLAM runs

Scope: per-sequence facts on CitrusFarm, enough to decide which sequences to download for HI-SLAM2 / ada-slam monocular RGB runs (ZED2i left colour at 10 Hz, ATE against RTK GPS, loop closure off).

Research date: 2026-11-21.

**What was read:**
- The project web pages, the GitHub repos (`Citrus-Farm-Dataset`, `Odometry-Benchmark`), the S3 bucket listing (XML), the arXiv paper, and later papers that use the dataset.
- The five small calibration result text files (≤ 3 KB each), printed to the terminal and not saved.

**What was not downloaded:** no rosbag, archive, image, ground-truth (`gt.*`) or calibration-data bag.

**Recorded times:** "Bag-name time" means the timestamp in the rosbag file names. Durations from bag names = gap between the first and the last split, plus the last split's size divided by the data rate. They agree with the paper's Table 4 to within 1 s.

**Short source keys** (full URLs):
- **[Paper]** https://arxiv.org/html/2309.15332v1 (ISVC 2023, Teng, Wang, Song, Karydis)
- **[Seq]** https://ucr-robotics.github.io/Citrus-Farm-Dataset/sequence.html (figures `figures/sequence.png` and `figures/seq/seq01.png`, `seq02.png`, `seq03.png`, `seq0406.png`, `seq0507.png`)
- **[DL]** https://ucr-robotics.github.io/Citrus-Farm-Dataset/download.html
- **[Calib]** https://ucr-robotics.github.io/Citrus-Farm-Dataset/calibration.html
- **[Home]** https://ucr-robotics.github.io/Citrus-Farm-Dataset/
- **[S3]** https://ucr-robotics.s3.us-west-2.amazonaws.com/?list-type=2&prefix=citrus-farm-dataset/ (364 keys, not truncated)
- **[YAML]** https://raw.githubusercontent.com/UCR-Robotics/Citrus-Farm-Dataset/main/dataset_file_list.yaml (file names and MD5)
- **[bag2files]** https://raw.githubusercontent.com/UCR-Robotics/Citrus-Farm-Dataset/main/scripts/bag2files.py
- **[dlscript]** https://raw.githubusercontent.com/UCR-Robotics/Citrus-Farm-Dataset/main/scripts/download_citrusfarm.py
- **[OB]** https://github.com/UCR-Robotics/Odometry-Benchmark (`datasets.yaml`, `evaluation.py`, `tools_ate.py`, `compute_ate_from_files.py`)
- **[C01]** to **[C05]**: `https://ucr-robotics.s3.us-west-2.amazonaws.com/citrus-farm-dataset/Calibration/results/` followed by `01-multi-cam-result.yaml`, `02-imu-cam-result.yaml`, `03-lidar-cam-result.txt`, `04-lidar-gps-result.txt` or `05-baselink-lidar-result.txt`
- **[AWS]** https://registry.opendata.aws/citrus-farm/
- **[V51]** https://huggingface.co/datasets/Voxel51/CitrusFarm-Sample and https://docs.voxel51.com/dataset_zoo/datasets/citrusfarm_sample.html
- **[NB26]** Nazate-Burgos et al., *Computers and Electronics in Agriculture* 247 (2026) 111687. Read as the open PDF at https://opus.lib.uts.edu.au/handle/10453/195187
- **[NB25]** https://arxiv.org/html/2505.10847 (earlier preprint by the same group)
- **[EMViT]** https://arxiv.org/html/2611.14958 (EM-ViT, online monocular depth adaptation)
- **[SARE]** https://doi.org/10.3390/agriculture16212444 (MDPI Agriculture 2026). The MDPI page returned 403, so only the abstract was read, via https://api.semanticscholar.org/graph/v1/paper/DOI:10.3390/agriculture16212444
- **[S2cit]** https://api.semanticscholar.org/graph/v1/paper/arXiv:2309.15332/citations (31 citing papers as of 2026-11-21)

---

## 0. Quick selection table

| Seq | Field / planting | Length (m) | Duration (s) | Frames at 10 Hz | Pattern | Re-traversal | Time of day (paper) | RGB+GT download |
|---|---|---|---|---|---|---|---|---|
| 01_13B_Jackal | One (13B), sparse uniform grid | 1533.96 | 1286 (21:26) | ≈ 12.9 k | lawn-mower through every N-S alley, one way | none (0 %); starts and ends at opposite corners | 3 pm | 189.9 GB (45 zed bags) |
| 02_13B_Jackal | One (13B) | 524.60 | 444 (07:24) | ≈ 4.4 k | every-fifth-row (square-wave over the grid) | none (0 %) | 5 pm | 65.6 GB (16) |
| 03_13B_Jackal | One (13B) | 2035.21 | 1707 (28:27) | ≈ 17.1 k | every-other-row, interleaved | lanes about once; headland pieces driven twice (≈ 10-20 %, eyeballed); ends at its start point (one loop) | 7 pm (dusk: sun 7.5° → 2°) | 252.1 GB (60) |
| 04_13D_Jackal | Two (13D), semi-dense in-row | 896.15 | 769 (12:49) | ≈ 7.7 k | square-spiral (nested rectangles) | heavy: north headland driven ≈ 4-5×, inner lanes 1-2× (≈ 40 % or more, eyeballed); start = end | 4 pm | 113.5 GB (27) |
| 05_13D_Jackal | Two (13D) | 865.33 | 759 (12:39) | ≈ 7.6 k | lawn-mower over 7 alleys, out and back | ≈ 100 %: the return leg retraces the outbound leg in reverse; start = end | 6 pm (bag name says 17:05) | 112.1 GB (27) |
| 06_14B_Jackal | Three (14B), dense in-row hedges | 356.57 | 302 (05:02) | 3,022 (counted by [V51]) | every-other-row, 4 E-W passes | none (0 %) | 4 pm | 44.6 GB (11) |
| 07_14B_Jackal | Three (14B) | 1212.74 | 1013 (16:53) | ≈ 10.1 k | lawn-mower over ≈ 6-7 E-W rows, out and back | ≈ 100 %: return leg retraces the outbound leg; start = end | 6 pm (sun ≈ 17° → 13°) | 149.6 GB (36) |

**Sources:**
- **Length, duration, time of day, pattern, and the paper's "Loop or Retrace" column** (Yes for 03, 04, 05, 07; No for 01, 02, 06): Table 4 of [Paper] and `sequence.png` on [Seq]. The arXiv HTML renders "3 pm" as "33 pm"; this is a LaTeX artefact.
- **Re-traversal descriptions:** my reading of the trajectory overlays `seq01.png` to `seq0507.png` on [Seq]. The percentages are rough estimates.
- **Frame counts:** duration × 10 Hz, except 06, which is counted by [V51].
- **Download sizes:** [S3] listing, decimal GB. They are the sum of `zed_*.bag` plus `ground_truth/<seq>/gt.bag` and `gt.csv`.

**Totals:** 7 sequences, 7.43 km, 6280 s (1.74 h). The whole bucket holds 1.271 TB, of which 927.4 GB are `zed_*.bag`. — [S3]; [Paper] says 7.5 km, 1.7 h, 1.3 TB.

---

## 1. Per-sequence details

**Common to all sequences:**
- **Robot and operation:** Clearpath Jackal, remotely piloted and followed by a human operator. — [Paper] §5
- **RTK base station:** on a tripod at the centre of each field. — [Paper] §5
- **Fields:**
  - Field One: "sparse, uniform" planting (a square grid, so it can be driven both N-S and E-W).
  - Field Two: "semi-dense, in-row".
  - Field Three: "dense, in-row" (continuous hedges).

  — [Paper] Table 4; sample views in `figures/field.png` on [Seq]
- **Mean speed:** about 1.14-1.20 m/s in every sequence (length ÷ duration; [NB26] Table 5 gives ≈ 1.0 m/s for seq 05).
- **Orientation of the overlays:** the satellite figures on [Seq] are assumed to be north-up (Google imagery). This assumption is used for all lane-direction and sun-direction statements below.
- **Sun elevation and azimuth:** computed by me for Riverside (33.97 N, 117.34 W) with a NOAA-style formula, assuming PDT.
- **Bag-name dates are unreliable for 01, 02, 04 and 06:**
  - Their bag names all say **2023-07-18, 14:25-14:58**, and the intervals overlap:
    - 01: 14:26:48 to about 14:48:15
    - 04: 14:25:34 to about 14:38:23
    - 06: 14:29:35 to about 14:34:38
  - One robot cannot record these at the same time. So those bag-name clocks were not wall-clock time; the onboard computer clock was probably reset at boot, with no NTP in the field. This is my inference.
  - For these four sequences, trust the paper's time-of-day column, not the bag names.
- **Bag-name dates for 03, 05 and 07 are plausible:**
  - Their bag names say **2023-07-16** 19:17 (03), 17:05 (05) and 18:31 (07). These do not overlap and agree with the paper for 03 (7 pm) and 07 (6 pm). For 05 the paper says 6 pm.
  - The [V51] card states "Recorded 2023-07-18" for 06, almost certainly taken from the same bag names.
  - Bag names from [S3]; time-of-day from [Paper].
- **Timestamps within a sequence share one clock:** all bags of a sequence were recorded on one computer. The authors' ATE script associates estimates and GT purely by timestamp ([OB] `tools_ate.py`), so camera and GT stamps are usable together. This is my inference.

### 01_13B_Jackal
- **Field and route:**
  - Field One. Lawn-mower through every N-S alley of the grid block.
  - The block is about 250 m wide E-W (scale bar in `seq01.png`).
  - Start at the SW corner (S), end at the NE corner (E).
  - Roughly 30+ N-S passes of about 45 m, each joined by a tight 180° U-turn around the end tree. The count and lengths are eyeballed from the figure.
  - Every alley is driven once, with no retrace or loop. The paper says "No". Adjacent alleys do view the two faces of the same tree row.

  — [Seq] `seq01.png`; [Paper] Table 4
- **Length and duration:** 1533.96 m, 21:26 (1286 s), about 12.9 k frames. — [Paper] Table 4
- **Lighting:**
  - Time of day "3 pm" in the paper; sun elevation about 60°.
  - Bright, high sun: the sample frames show deep tree shadows across the dirt alleys and a blue sky in the upper image.

  — [Paper] Table 4 and Fig. 4
- **S3:**
  - 45 × `zed_2023-07-18-14-26-49_0.bag` … `zed_2023-07-18-14-47-56_44.bag`, each about 4.25 GB, 189.90 GB in total.
  - GT: `gt.bag` 9,948,753 B and `gt.csv` 1,194,199 B.
  - The whole folder is 260.0 GB.

  — [S3]
- **Published results:** none found.
- **Assessment for ada-slam:** the best single candidate. It is 1.5 km with many sharp U-turns, has no revisits, is under 13 k frames, and is in daylight.

### 02_13B_Jackal
- **Field and route:**
  - Field One. "Every-fifth-row": a square wave over the grid.
  - About 8 N-S passes, joined alternately along the N and S cross-alleys by E-W legs, with about 14 right-angle turns.
  - Start at the SE corner, end at the SW corner. No retrace.

  — [Seq] `seq02.png`; [Paper] Table 4
- **Length and duration:** 524.60 m, 07:24 (444 s), about 4.4 k frames. — [Paper]
- **Lighting:** "5 pm", sun about 35° in the west; long lateral shadows across the N-S alleys. — [Paper]; sun computed
- **S3:** 16 zed bags (65.60 GB); `gt.bag` 3,445,209 B and `gt.csv` 411,627 B. — [S3]
- **Published results:** none found.
- **Assessment:** a clean, short, turn-rich sequence. Its 90° turns, as opposed to 180° U-turns, are a useful contrast to 01.

### 03_13B_Jackal
- **Field and route:**
  - Field One. "Every-other-row", interleaved: overlapping loops that go up one alley and come back two alleys over.
  - The figure shows essentially every alley covered about once. The north and south headland segments between loops are driven partly twice.
  - Start and end are the same point at the bottom centre, so it closes one big loop at the very end.
  - The paper marks "Loop or Retrace: Yes".

  — [Seq] `seq03.png`; [Paper] Table 4
- **Length and duration:** 2035.21 m, 28:27 (1707 s), about 17.1 k frames, under the ~18 k limit. — [Paper]
- **Lighting:**
  - "7 pm" in the paper; the bag names say 2023-07-16 19:17:20 to about 19:45:50.
  - The sun falls from about 7.5° to 2° above the WNW horizon (sunset about 19:59 PDT).
  - Expect golden-hour to dusk light, very long shadows, and sun-in-view or flare on westbound headland legs. The image gets darker towards the end.

  — [Paper]; [S3]; sun computed
- **S3:** 60 zed bags (252.05 GB); `gt.bag` 13,199,753 B and `gt.csv` 1,585,247 B. — [S3]
- **Published results:** EM-ViT used seq 03 ("sparse" grove) together with 06 for online monocular depth adaptation (depth metrics only; see §6). — [EMViT]
- **Assessment:**
  - The longest sequence; the lanes are mostly single-pass.
  - Its drawbacks are the low-sun lighting and the return to the start area at the very end. That return is harmless with loop closure off, but the final stretch does revisit the start.

### 04_13D_Jackal
- **Field and route:**
  - Field Two. "Square-spiral": nested rectangles inside one block, starting and ending at the same SW corner point.
  - The north headland strip is driven about 4-5 times; the inner N-S alleys once or twice.
  - Heavy re-traversal: about 40 % or more of the path (eyeballed).

  — [Seq] `seq0406.png`; [Paper] Table 4
- **Length and duration:** 896.15 m, 12:49 (769 s), about 7.7 k frames. — [Paper]
- **Lighting:** "4 pm", sun about 47°. — [Paper]
- **S3:** 27 zed bags (113.53 GB); `gt.bag` 5,952,553 B and `gt.csv` 726,777 B. — [S3]
- **Published results:** none found.
- **Assessment:** poor fit, because of the many revisits.

### 05_13D_Jackal
- **Field and route:**
  - Field Two. Lawn-mower over 7 N-S alleys going east.
  - A small turnaround loop at the SE end, then the same 7 alleys driven back west. Every alley shows a double line in the figure, so the return leg is about a 100 % reverse-direction retrace.
  - Start = end at the NW corner.

  — [Seq] `seq0507.png`; [Paper] Table 4
- **Field size:** "7 rows of citrus trees", test area 60 × 48 m², "Same path runs: 1". — [NB26] §3.5.1 and Table 5
- **Length and duration:** 865.33 m, 12:39 (759 s), about 7.6 k frames. — [Paper]
- **Lighting:** the paper says "6 pm" (sun about 23°); the bag name says 2023-07-16 17:05:13 (sun about 34° → 31°). — [Paper]; [S3]; sun computed
- **S3:** 27 zed bags (112.06 GB); `gt.bag` 5,874,581 B and `gt.csv` 717,162 B. — [S3]
- **Published results:** the only CitrusFarm sequence with published trajectory errors (LiDAR only; see §6). — [NB26]; [NB25]
- **Assessment:** only the outbound half (about 430 m, about 3.8 k frames) is revisit-free.
  - Trimming is possible: the turnaround should sit near mid-sequence, so roughly the first 14 of the 27 zed bags would be needed.
  - The exact turnaround time must be found from the GT. This is an estimate.

### 06_14B_Jackal
- **Field and route:**
  - Field Three, with dense E-W hedge rows. "Every-other-row".
  - Start at the NW end; 4 E-W passes through alternate alleys, joined by 3 wide U-turns at the E and W ends; end at the SW end.
  - No retrace.

  — [Seq] `seq0406.png`; [Paper] Table 4
- **Length and duration:**
  - The paper gives 356.57 m and 05:02 (302 s).
  - [V51] measured 302.535 s, a GT path of 356.6 m, 3,022 ZED colour frames, 3,023 depth frames and 3,024 GNSS fixes, so ≈ 10.0 Hz for both camera and GT.
  - [V51] also reports a ZED valid-depth fraction of 0.4703.

  — [Paper]; [V51]
- **Lighting:**
  - "4 pm", sun about 47°.
  - The sample frame from Field Three shows the robot's own shadow on the track when the sun is behind it.

  — [Paper] Fig. 4
- **S3:** 11 zed bags (44.61 GB); `gt.bag` 2,346,213 B and `gt.csv` 285,205 B. — [S3]
- **Alternative source:** Voxel51 re-packed all of 06 as one MCAP (2.51 GB).
  - Its ZED left and right streams are rectified colour images re-encoded as **H.264** (lossy).
  - Ground truth is a position-only track; licence CC BY-SA 4.0.
  - This is fine for a quick look but lossy for SLAM.

  — [V51]
- **Published results:** used, with 03, as "CitrusFarm scenes" in EM-ViT (depth only). — [EMViT]
- **Assessment:** clean but short (357 m, 3 k frames). The visual domain differs from Fields One and Two: corridor-like hedges in place of single trees.

### 07_14B_Jackal
- **Field and route:**
  - Field Three. Lawn-mower over about 6-7 E-W hedge alleys going south.
  - A turnaround loop at the SE end, then the same alleys driven back north. Every alley shows a double line in the figure, so the return leg is about a 100 % retrace.
  - Start = end at the NW corner.

  — [Seq] `seq0507.png`; [Paper] Table 4
- **Length and duration:** 1212.74 m, 16:53 (1013 s), about 10.1 k frames. — [Paper]
- **Lighting:**
  - "6 pm"; the bag names say 2023-07-16 18:31:19 to about 18:48:15.
  - The sun is about 17° → 13° elevation at azimuth about 285-287° (WNW).
  - With E-W alleys, westbound passes look almost into the low sun (glare, flare, exposure swings).
  - Eastbound passes have the robot's (and probably the following operator's) shadow ahead.

  — [Paper]; [S3]; sun computed
- **S3:** 36 zed bags (149.61 GB); `gt.bag` 7,840,533 B and `gt.csv` 953,302 B. — [S3]
- **Published results:** none found.
- **Assessment:** only the outbound half (about 600 m, about 5 k frames, roughly the first 18 of 36 zed bags; estimate) is revisit-free. The low sun is an added difficulty.

---

## 2. ZED2i left colour camera: topic, format, rectification, intrinsics

- **Topic:**
  - `/zed2i/zed_node/left/image_rect_color`, type **`sensor_msgs/Image`** (raw, not `CompressedImage`), in `zed_*.bag`.
  - The same bags hold:
    - `/zed2i/zed_node/left/camera_info`
    - `/zed2i/zed_node/right/image_rect_color` and `/zed2i/zed_node/right/camera_info`
    - `/zed2i/zed_node/depth/depth_registered` and `/zed2i/zed_node/depth/camera_info`
    - `/zed2i/zed_node/confidence/confidence_map`
    - `/zed2i/zed_node/imu/data` and `/zed2i/zed_node/imu/mag`
    - `/zed2i/zed_node/pose` (`geometry_msgs/PoseStamped`, the ZED SDK's own tracking)

  — [DL] ROSbag Info table; [bag2files] `known_topic_info`
- **Specs:**
  - Stereolabs ZED2i: stereo RGB, **rolling shutter**, **10 Hz**, 1280 × 720, HFOV 102°, 8-bit × 3 channels × 2 cameras.
  - Depth is 32-bit at 1280 × 720, computed online on the onboard Jetson Xavier.
  - The cameras could run at 30/60 Hz but were set to 10 Hz to match the LiDAR.

  — [Calib] Camera Specifications; [Paper] §3
- **Already rectified:**
  - The topic name is `image_rect_color` (rectified by the ZED SDK). [V51] also describes the ZED streams as "rectified color images".
  - Kalibr was run directly on the rectified topics: `rostopic: /zed2i/zed_node/left/image_rect_color` in [C01]. That explains the small residual distortion below.
- **Encoding (inference, not verified):**
  - The zed bags grow at 147.6 MB/s in every sequence (computed from the [S3] sizes and bag-name split times; 4.25 GB per 28.8 s split).
  - That equals 4 × 1280 × 720 × 4 B × 10 Hz = 147.5 MB/s: left and right images as 4-channel **bgra8** (the ZED ROS-wrapper default), plus 32FC1 depth and 32FC1 confidence.
  - So the bags appear to be uncompressed, and the left colour image is about 1/4 of the zed-bag bytes. Drop the alpha channel on extraction.
- **Intrinsics:** Kalibr pinhole with radtan distortion, cam1 = ZED left, resolution [1280, 720]. — [C01] `01-multi-cam-result.yaml` (matches the values given in the task)
  - `intrinsics: [527.5591059906969, 528.5624579927512, 647.1975009993375, 357.2476935284654]` (fx, fy, cx, cy)
  - `distortion_coeffs: [0.004262406434905663, -0.030631455483041737, 5.567440162484537e-05, -0.00079751451332914]` (k1, k2, p1, p2)
  - **Implied FOV** (computed): HFOV 2·atan(640 / 527.56) = 101.0°, VFOV 68.5°.
  - **Right camera (cam2):** `[528.9103358910911, 530.2388864649299, 648.5912694971759, 356.37488150521466]`, radtan `[0.005616854427747498, -0.03723298516570143, 0.00017837381105988243, 2.8200219447953252e-05]`. Stereo baseline (cam2 `T_cn_cnm1` translation) ≈ 0.1198 m. — [C01]
  - **Which to use:** the ZED SDK's own `left/camera_info` in the bag (probably zero distortion and the factory rectified K) was not checked. Compare it with the Kalibr values after download.
- **Extraction script:** [bag2files] saves every `sensor_msgs/Image` as **.jpg** via `cv2.imwrite` (lossy) and names files by bag timestamp. For SLAM, write your own extractor that saves PNG and drops alpha.
- **Time sync:**
  - Cameras are stamped with software ROS time. The `/*/time_reference` hardware-clock topics exist for Blackfly, ADK and Mapir only, and the authors advise ignoring them because the camera crystals drift.
  - The only cam-IMU time shift given is for the Blackfly: `timeshift_cam_imu: 0.0057 s`.

  — [DL] "Notes about time synchronization"; [C02]
- **View content:**
  - The camera is low and forward-looking. In the composed extrinsics (§4) its optical centre is about 0.22 m above `base_link` (robot-bottom centre), and its optical axis points along the robot's forward axis, about 0.5° down.
  - Sample frames: the dirt alley fills the lower ~40-50 % of the image and the sky is visible between the tree rows.
  - In Field Three the robot's own shadow appears.
  - The ZED depth is invalid in the sky and at far range.

  — [Paper] Fig. 4; [C03] and [C01] composition, computed

---

## 3. Ground truth: format, rate, quality

- **Files:**
  - `ground_truth/<seq>/gt.bag` contains topic **`/gps/fix/odometry`** (`nav_msgs/Odometry`), "the post-processed data (via WGS84) that can serve as the ground-truth trajectories".
  - `gt.csv` is the "equivalent CSV file".

  — [DL]
- **Frame:**
  - The raw (lat, lon, alt) "are transformed to a path aligned with the origin as per the WGS84 standard, utilizing a Python script". So it is a local metric Cartesian frame with its origin at the path start.
  - The axis convention (ENU or otherwise) is not documented. It does not matter for aligned ATE.

  — [Paper] §3
- **Position only:**
  - "With one GPS receiver on the robot, we can access only the 3D position (rather than full 6-DoF pose)". The orientation in the GT is not meaningful.
  - The GPS data refer to the **centre of the GPS receiver**.
  - The authors advise converting estimates to the GPS frame and aligning orientation with SVD before ATE.

  — [Calib]; [C04]
- **Rate:**
  - 10 Hz: "centimeter-level positioning accuracy … at a rate of 10 Hz" ([Paper] §3); "GNSS rate ∼10 Hz" ([NB26] Table 5).
  - The file sizes are consistent with an uninterrupted 10 Hz stream in all 7 sequences (computed from [S3]): `gt.csv` is 92.7-94.5 bytes per row and `gt.bag` 773-777 bytes per message at duration × 10 Hz.
  - [V51] counted 3,024 fixes in 302.5 s for 06.
- **gt.csv columns (likely, not verified):**
  - The website does not document them.
  - The authors' `compute_ate_from_files.py` replaces commas with spaces and requires exactly 8 values per line, `timestamp tx ty tz qx qy qz qw`. So `gt.csv` is very likely comma-separated, TUM-like and 8-column; the ≈ 93 bytes per row fit this. A header or comment line is possible.

  — [OB]
- **Raw GNSS:**
  - `/piksi/navsatfix_best_fix` (`sensor_msgs/NavSatFix`, "raw RTK data recorded in the fixed mode") and `/piksi/debug/receiver_state` (number of satellites and similar).
  - Both are in `base_*.bag`, which also carries the Velodyne clouds, so they are heavy: 2.5-13.4 GB per sequence.
  - Only needed to audit the fix status.

  — [DL]; [S3]
- **Quality claims:**
  - SwiftNav Duro RTK.
  - "We ensured that the GPS-RTK system was always operating in the fixed mode … in all experiments, thanks to the high-gain antennas."
  - Base on a tripod at each field centre, range ≈ 150 m with trees in between; "no instances of signal loss were observed".
  - [NB26] quotes "< 0.02 m".
  - **No per-sequence fix statistics are published.** Field Three's dense hedges are the most likely place for multipath, but nothing is reported.

  — [DL]; [Paper] §5; [NB26] §3.5.1
- **Authors' evaluation:**
  - [OB] `evaluation.py` maps estimates to the GT point with `ground_truth_extrinsics: [-0.22, 0, 0.153, 0, 0, 0, 1]` ("T_lidar_gt", for LiDAR-frame estimates).
  - It associates estimates and GT by nearest timestamp (gap ≤ half the GT period).
  - It then does Horn **rigid** alignment (no scale) on positions and reports the **mean** (not RMSE) translational error.
  - For monocular runs, use Sim(3)/Umeyama with scale instead.

  — [OB] `datasets.yaml`, `evaluation.py`, `tools_ate.py`

---

## 4. Extrinsics: GT antenna to ZED-left camera

**Calibration files** (all under `Calibration/results/`, tiny):

| File | Contents | Source |
|---|---|---|
| `04-lidar-gps-result.txt` | Parent `lidar (Velodyne)`, child `GPS-RTK (origin located at the center of the GPS receiver)`: **x, y, z = -0.220, 0.000, 0.153** m, "measured and computed directly from CAD models". Orientation omitted because a single antenna gives no attitude. This is the GPS lever arm. | [C04] |
| `03-lidar-cam-result.txt` | Parent lidar, child FLIR Blackfly: x, y, z = 0.2178, 0.0049, -0.0645; roll, pitch, yaw = -1.5840, -0.0073, -1.5606; q (x, y, z, w) = 0.5076, -0.4989, 0.4960, -0.4974 (ACFR LiDAR-camera toolbox). | [C03] |
| `01-multi-cam-result.yaml` | Kalibr camera chain cam0 = Blackfly → cam1 = ZED left → cam2 = ZED right → cam3 = ADK thermal → cam4 = Mapir. cam1 `T_cn_cnm1` is T_zedleft←blackfly with t = (0.0663, -0.0957, 0.0154). Its inverse is listed in [Paper] Table 3 as `flir_blackfly → zed2i_rgb_left`: (-0.0663, 0.0956, -0.0161), q (0.0020, -0.0081, 0.0031, 1.0000). | [C01]; [Paper] Table 3 |
| `02-imu-cam-result.yaml` | `T_cam_imu` for Blackfly and Microstrain IMU; `timeshift_cam_imu` 0.0057 s. | [C02] |
| `05-baselink-lidar-result.txt` | `base_link` (wheel-odometry frame, bottom centre of the robot) → lidar: (0.0400, 0, 0.3787), identity rotation. | [C05] |

Other extrinsic files and figures: `02-imu-intrinsics.yaml`, `00-extrinsic-param-summary.png`, and the PDF and TXT reports are in the same folder ([S3]). The summary image is also on [Calib].

**Composed chain** (my computation from [C03], [Paper] Table 3, [C04] and [C05]): T_lidar_zedleft = T_lidar_blackfly · T_blackfly_zedleft.
- **ZED-left optical centre in the LiDAR frame:** about **(+0.200, +0.070, -0.160) m**.
- **Rotation:** camera z (optical axis) ≈ LiDAR +x (0.9996, 0.026, -0.009), so the camera looks forward, about 0.5° down. Camera x ≈ LiDAR -y and camera y ≈ LiDAR -z.
- **GPS antenna in ZED-left camera coordinates** (x right, y down, z forward): about **(+0.06, -0.31, -0.42) m**, i.e. 0.31 m above and 0.42 m behind the camera, |t| ≈ 0.53 m.
- **Lever arm in the body frame:** antenna → camera ≈ (+0.42, +0.07, -0.31) m, horizontal part ≈ 0.43 m.
- **In `base_link`:** camera ≈ (0.24, 0.07, 0.22) m; antenna ≈ (-0.18, 0, 0.53) m.
- **Effect on ATE:** for monocular ATE in metres the lever arm matters only at the sub-metre level, mostly in U-turns. To be exact, compare p_cam + R_wc·(0.06, -0.31, -0.42) to the GT.

---

## 5. Licence, hosting, download

- **Licence:** **CC BY-SA 4.0**. Share and adapt with credit, indicate changes, and redistribute derivatives under the same licence. That includes extracted frames or depth if you publish them. — [Home]; [AWS]
- **Requested citation:**
  - Teng et al., ISVC 2023, pp. 571-582.
  - The AWS citation format: "CitrusFarm Dataset was accessed on DATE from https://registry.opendata.aws/citrus-farm."

  — [Home]; [AWS]
- **Hosting:**
  - AWS Open Data: S3 bucket `arn:aws:s3:::ucr-robotics/citrus-farm-dataset`, region `us-west-2`, no account needed.
  - The listing shows storage class `INTELLIGENT_TIERING`.
  - Mirrors: Google Drive https://drive.google.com/drive/folders/12h5CAagVVtz1Od9bK_O6hDMyG8Xh_DLG and Baidu Pan.

  — [AWS]; [DL]; [S3]
- **Methods:**
  - **Plain HTTPS:** `https://ucr-robotics.s3.us-west-2.amazonaws.com/citrus-farm-dataset/<seq>/<file>` (this is what [dlscript] uses, with MD5 checks against [YAML]).
  - **AWS CLI without an account:** `aws s3 sync --no-sign-request s3://ucr-robotics/citrus-farm-dataset/ <dir>`. Filter, for example: `aws s3 sync --no-sign-request s3://ucr-robotics/citrus-farm-dataset/06_14B_Jackal/ ./06_14B_Jackal/ --exclude "*" --include "zed_*"`.
  - **Python script:** [dlscript] with `folder_list` and `modality_list` (`"zed"` = RGB and depth). Note that its comment says `odom` holds "GPS-RTK odom", but the GT is actually in `ground_truth/<seq>/gt.bag` and `gt.csv` per [DL].
  - On this machine (no root) the AWS CLI would have to be installed with pip in user space; curl or wget over HTTPS works without it.

  — [DL]; [dlscript]
- **Bag organisation:**
  - Each sequence folder is split by modality into roughly 4 GB bags: `adk_*`, `base_*`, `blackfly_*`, `mapir_*`, `odom_*`, `zed_*`.
  - Bags play together by timestamp, with no merging needed.
  - **The ZED left image cannot be fetched without the right image, depth and confidence:** all four are in the same `zed_*.bag` files, which split every ≈ 28.8 s.

  — [DL]; [S3]
- **What you need for RGB + GT:**
  - All `zed_*.bag` of the sequence, plus `ground_truth/<seq>/gt.csv` (or `gt.bag`), plus `Calibration/results/01-multi-cam-result.yaml` and `04-lidar-gps-result.txt` / `03-lidar-cam-result.txt` (KB).
  - Sizes (decimal GB, binary GiB in brackets):

    | Seq | zed bags | GB (GiB) | Left-image share (≈ 1/4, raw BGRA) |
    |---|---|---|---|
    | 01 | 45 | 189.9 (176.9) | ≈ 47.5 GB |
    | 02 | 16 | 65.6 (61.1) | ≈ 16.4 GB |
    | 03 | 60 | 252.1 (234.7) | ≈ 63.0 GB |
    | 04 | 27 | 113.5 (105.7) | ≈ 28.4 GB |
    | 05 | 27 | 112.1 (104.4) | ≈ 28.0 GB |
    | 06 | 11 | 44.6 (41.5) | ≈ 11.2 GB |
    | 07 | 36 | 149.6 (139.3) | ≈ 37.4 GB |

    All seven: 927.4 GB. — [S3]
- **Practical plan:** stream one 4.25 GB zed bag at a time, extract the left frames to PNG, and delete the bag. Peak disk is then about 4.3 GB plus the frames; PNG is roughly 1-2 MB per frame, an unmeasured estimate.
- **Untested optimisation:**
  - If the bags use rosbag's default ~768 KB chunk threshold, each ≈ 3.7 MB image ends up in its own uncompressed chunk.
  - HTTP range reads of the bag index (chunk-info records at the end of each bag) would then allow fetching only the left-image chunks, about 1/4 of the bytes.
  - Checking this needs a few-KB range read of a bag header and index, which I did not do because of the no-download instruction.

---

## 6. Published results per sequence

- **01, 02, 04, 07:** none found.
- **05 (865.33 m), LiDAR-only SLAM:** [NB26] Table 6 gives position errors in m; the paper notes "single pass (N_e = 1)".

  | Method | RMS position | Mean position | End-point |
  |---|---|---|---|
  | LeGO-LOAM | 0.160 | 0.140 | 0.201 |
  | A-LOAM | 0.282 | 0.236 | 0.065 |
  | AG-LOAM | 0.360 | 0.317 | 0.372 |
  | DLO | 0.407 | 0.357 | 0.161 |
  | MOLA | 33.252 (diverged; blamed on straight-row segments plus abrupt turns breaking its constant-velocity model) | 26.239 | 66.203 |
  | Proposed 2D-lidar MHD SLAM | 1.725 | 1.344 | 3.199 |

  The earlier preprint [NB25] Table III (same seq, "865.3 m"): A-LOAM mean / RMS position 0.31 / 0.36 m against the proposed method's 1.48 / 1.83 m.
- **03 + 06, monocular depth (not ATE):** [EMViT] Table I, "CitrusFarm Scenes" (03 = sparse grove, 06 = dense grove), online adaptation on a Jetson AGX Orin. Poses came from wheel odometry and supervision from VLP-16 LiDAR.

  | Method | δ1 | AbsRel | RMSE (m) | L1 0-80 m | L1 0-10 m |
  |---|---|---|---|---|---|
  | EM-ViT | 0.660 | 0.20 | 4.25 | 1.66 m | 0.77 m |
  | Online DAV2 ViT-S metric | 0.625 | 0.21 | 4.01 | 1.61 m | 0.86 m |
  | FusionDepth | 0.610 | 0.25 | 4.21 | 1.86 m | 0.96 m |
  | Marsal et al. | 0.646 | 0.48 | 24.93 | 4.70 m | 1.87 m |
  | DAV2-VKITTI2, unadapted | 0.005 | 6.26 | — | — | — |
  | DAV2-Hypersim, unadapted | 0.114 | 0.80 | — | — | — |

  The authors note that the outdoor DAV2 model "remarkably over-estimates grove distances". **This is the closest prior work to ada-slam's online-adapted depth prior on this dataset.**
- **Unspecified sequences, depth:** [SARE] (Shi, Yang, Li; MDPI Agriculture 16(21) 2444, 2026): Depth Anything V2-Small on CitrusFarm, 750 internal test images, 30 m cap.
  - AbsRel 4.782 unadapted.
  - 0.476 after scalar calibration.
  - 0.325 with the DP-RHR head (93,123 parameters).
  - 0.220 ± 0.006 with full metric-head fine-tuning.

  Which sequences were used is not visible (MDPI returned 403; abstract only).
- **No visual, VIO or monocular SLAM ATE on any CitrusFarm sequence was found.** The paper itself has no SLAM baselines, and [OB] ships scripts but no numbers. — [Paper]; [OB]; [S2cit] list
- **Possibly relevant but not read (closed access):**
  - ALIW-IESEKF wheel-LiDAR-IMU SLAM (Expert Systems with Applications 2026, DOI 10.1016/j.eswa.2026.133527).
  - "Learning-Aided Wheel-Encoder Reliability Assessment…" (IEEE Sensors J. 2026, DOI 10.1109/JSEN.2026.3735115). Its abstract mentions "unpaved-orchard" held-out sequences.

  — [S2cit]
- **Not CitrusFarm:** AG-LOAM (arXiv 2412.02899, same UCR group). Its C1-C7 sequences (132-644 m) are its own dataset, not CitrusFarm 01-07. — https://arxiv.org/html/2412.02899v1 Table I

---

## 7. Caveats and open items

- **Re-traversal:** the percentages and pass or turn counts are eyeballed from the website overlays. Exact values need the GT (e.g. the fraction of GT points within 2 m of an earlier point more than 30 s before).
- **Timing:**
  - The bag-name dates and times for 01, 02, 04 and 06 are inconsistent (overlapping), so the actual recording dates of those four are unknown beyond "summer 2023".
  - Sun angles for them use the paper's time of day on an assumed date in mid-July.
- **Not verified, because it needs the bags:**
  - the left-image encoding (bgra8 is inferred from the data rate)
  - bag compression and chunking
  - the `gt.csv` header and columns
  - the per-sequence RTK fix status
  - the ZED SDK `camera_info` values
  - whether the following operator appears in frames during U-turns
- **Exploring further:** the depth topic and the stereo pair are in the same bags, so ZED stereo depth (metric, but sparse: 47 % valid in 06 per [V51]) and the right image come for free with any RGB download. These could serve as extra depth checks for the VGGT prior.
- **Suggested shortlist:**
  - Primary: **01** (1.53 km, ≈ 12.9 k frames, no revisits, many U-turns), **02** (525 m, 90° turns) and **06** (357 m, different hedge domain).
  - Then **03** (2.0 km, mostly single-pass, but dusk light and an end-of-run loop).
  - Use **05** and **07** only trimmed to their outbound halves. Skip **04**.
  - The download for 01 + 02 + 06 + 03 is ≈ 552 GB in zed bags.

---

## Appendix: per-sequence S3 file list for RGB + GT (zed bags, plus odom and base for reference, plus GT)

Byte sizes are from the [S3] listing (2026-11-21). Prefix every name with `https://ucr-robotics.s3.us-west-2.amazonaws.com/citrus-farm-dataset/<seq>/` (and `…/citrus-farm-dataset/` for `ground_truth/…`). MD5 sums are in [YAML]. The `adk`, `blackfly` and `mapir` bags are omitted but counted in "Whole folder".

#### 01_13B_Jackal

Whole folder: 64 bags, 260,030,371,825 B (260.0 GB). Modalities: adk 1x = 4.22 GB, base 3x = 10.25 GB, blackfly 5x = 20.02 GB, mapir 9x = 35.59 GB, odom 1x = 0.05 GB, zed 45x = 189.90 GB.

RGB+GT download = all 45 zed bags (189,902,260,874 B = 189.90 GB) + ground_truth/01_13B_Jackal/gt.bag (9,948,753 B) + ground_truth/01_13B_Jackal/gt.csv (1,194,199 B).

```
zed_2023-07-18-14-26-49_0.bag  4,250,565,267
zed_2023-07-18-14-27-17_1.bag  4,250,537,126
zed_2023-07-18-14-27-46_2.bag  4,250,507,966
zed_2023-07-18-14-28-15_3.bag  4,250,510,699
zed_2023-07-18-14-28-44_4.bag  4,250,499,387
zed_2023-07-18-14-29-13_5.bag  4,250,507,964
zed_2023-07-18-14-29-41_6.bag  4,250,478,611
zed_2023-07-18-14-30-10_7.bag  4,250,495,885
zed_2023-07-18-14-30-39_8.bag  4,250,500,030
zed_2023-07-18-14-31-08_9.bag  4,250,486,558
zed_2023-07-18-14-31-37_10.bag  4,250,501,380
zed_2023-07-18-14-32-05_11.bag  4,250,451,321
zed_2023-07-18-14-32-34_12.bag  4,250,460,290
zed_2023-07-18-14-33-03_13.bag  4,250,462,822
zed_2023-07-18-14-33-32_14.bag  4,250,439,646
zed_2023-07-18-14-34-01_15.bag  4,250,459,057
zed_2023-07-18-14-34-30_16.bag  4,250,449,220
zed_2023-07-18-14-34-58_17.bag  4,254,133,349
zed_2023-07-18-14-35-27_18.bag  4,250,482,036
zed_2023-07-18-14-35-56_19.bag  4,250,456,358
zed_2023-07-18-14-36-25_20.bag  4,250,516,520
zed_2023-07-18-14-36-53_21.bag  4,250,487,772
zed_2023-07-18-14-37-22_22.bag  4,250,493,281
zed_2023-07-18-14-37-51_23.bag  4,250,505,811
zed_2023-07-18-14-38-20_24.bag  4,250,460,207
zed_2023-07-18-14-38-49_25.bag  4,250,465,869
zed_2023-07-18-14-39-17_26.bag  4,250,457,088
zed_2023-07-18-14-39-46_27.bag  4,250,476,474
zed_2023-07-18-14-40-15_28.bag  4,250,462,030
zed_2023-07-18-14-40-44_29.bag  4,250,469,082
zed_2023-07-18-14-41-13_30.bag  4,250,435,797
zed_2023-07-18-14-41-41_31.bag  4,250,449,454
zed_2023-07-18-14-42-10_32.bag  4,250,450,456
zed_2023-07-18-14-42-39_33.bag  4,250,440,556
zed_2023-07-18-14-43-08_34.bag  4,250,457,492
zed_2023-07-18-14-43-37_35.bag  4,250,467,038
zed_2023-07-18-14-44-06_36.bag  4,250,429,323
zed_2023-07-18-14-44-34_37.bag  4,250,426,359
zed_2023-07-18-14-45-03_38.bag  4,250,437,058
zed_2023-07-18-14-45-32_39.bag  4,250,441,255
zed_2023-07-18-14-46-01_40.bag  4,250,444,651
zed_2023-07-18-14-46-29_41.bag  4,250,445,290
zed_2023-07-18-14-46-58_42.bag  4,250,385,926
zed_2023-07-18-14-47-27_43.bag  4,250,446,704
zed_2023-07-18-14-47-56_44.bag  2,877,924,409
odom_2023-07-18-14-26-48.bag     49,623,375
base_2023-07-18-14-26-48_0.bag  4,248,021,209
base_2023-07-18-14-35-37_1.bag  4,247,927,518
base_2023-07-18-14-44-35_2.bag  1,750,786,220
ground_truth/01_13B_Jackal/gt.bag      9,948,753
ground_truth/01_13B_Jackal/gt.csv      1,194,199
```

#### 02_13B_Jackal

Whole folder: 24 bags, 89,829,209,491 B (89.8 GB). Modalities: adk 1x = 1.46 GB, base 1x = 3.53 GB, blackfly 2x = 6.92 GB, mapir 3x = 12.30 GB, odom 1x = 0.02 GB, zed 16x = 65.60 GB.

RGB+GT download = all 16 zed bags (65,601,864,189 B = 65.60 GB) + ground_truth/02_13B_Jackal/gt.bag (3,445,209 B) + ground_truth/02_13B_Jackal/gt.csv (411,627 B).

```
zed_2023-07-18-14-51-21_0.bag  4,250,483,358
zed_2023-07-18-14-51-50_1.bag  4,250,458,617
zed_2023-07-18-14-52-20_2.bag  4,250,446,611
zed_2023-07-18-14-52-48_3.bag  4,250,454,343
zed_2023-07-18-14-53-17_4.bag  4,250,466,350
zed_2023-07-18-14-53-45_5.bag  4,250,451,000
zed_2023-07-18-14-54-14_6.bag  4,254,143,645
zed_2023-07-18-14-54-43_7.bag  4,250,456,650
zed_2023-07-18-14-55-12_8.bag  4,250,471,889
zed_2023-07-18-14-55-41_9.bag  4,250,448,263
zed_2023-07-18-14-56-09_10.bag  4,254,158,105
zed_2023-07-18-14-56-38_11.bag  4,250,470,967
zed_2023-07-18-14-57-07_12.bag  4,250,470,404
zed_2023-07-18-14-57-36_13.bag  4,250,472,265
zed_2023-07-18-14-58-05_14.bag  4,250,494,440
zed_2023-07-18-14-58-33_15.bag  1,837,517,282
odom_2023-07-18-14-51-21.bag     17,150,629
base_2023-07-18-14-51-21_0.bag  3,528,586,240
ground_truth/02_13B_Jackal/gt.bag      3,445,209
ground_truth/02_13B_Jackal/gt.csv        411,627
```

#### 03_13B_Jackal

Whole folder: 86 bags, 344,938,374,592 B (344.9 GB). Modalities: adk 2x = 5.60 GB, base 4x = 13.41 GB, blackfly 7x = 26.57 GB, mapir 12x = 47.23 GB, odom 1x = 0.07 GB, zed 60x = 252.05 GB.

RGB+GT download = all 60 zed bags (252,048,717,200 B = 252.05 GB) + ground_truth/03_13B_Jackal/gt.bag (13,199,753 B) + ground_truth/03_13B_Jackal/gt.csv (1,585,247 B).

```
zed_2023-07-16-19-17-20_0.bag  4,250,537,299
zed_2023-07-16-19-17-49_1.bag  4,250,524,576
zed_2023-07-16-19-18-18_2.bag  4,250,530,797
zed_2023-07-16-19-18-47_3.bag  4,250,530,524
zed_2023-07-16-19-19-16_4.bag  4,250,510,395
zed_2023-07-16-19-19-44_5.bag  4,250,513,228
zed_2023-07-16-19-20-13_6.bag  4,250,527,985
zed_2023-07-16-19-20-42_7.bag  4,250,530,349
zed_2023-07-16-19-21-11_8.bag  4,250,518,524
zed_2023-07-16-19-21-40_9.bag  4,250,520,074
zed_2023-07-16-19-22-08_10.bag  4,250,514,931
zed_2023-07-16-19-22-37_11.bag  4,250,508,567
zed_2023-07-16-19-23-06_12.bag  4,250,487,410
zed_2023-07-16-19-23-35_13.bag  4,250,484,635
zed_2023-07-16-19-24-04_14.bag  4,250,477,416
zed_2023-07-16-19-24-32_15.bag  4,250,485,132
zed_2023-07-16-19-25-01_16.bag  4,250,482,236
zed_2023-07-16-19-25-30_17.bag  4,250,444,466
zed_2023-07-16-19-25-59_18.bag  4,250,479,761
zed_2023-07-16-19-26-28_19.bag  4,250,489,824
zed_2023-07-16-19-26-56_20.bag  4,250,485,464
zed_2023-07-16-19-27-25_21.bag  4,250,506,424
zed_2023-07-16-19-27-54_22.bag  4,250,477,531
zed_2023-07-16-19-28-23_23.bag  4,250,469,340
zed_2023-07-16-19-28-52_24.bag  4,250,507,572
zed_2023-07-16-19-29-20_25.bag  4,250,520,811
zed_2023-07-16-19-29-49_26.bag  4,250,505,333
zed_2023-07-16-19-30-18_27.bag  4,250,499,934
zed_2023-07-16-19-30-47_28.bag  4,250,495,202
zed_2023-07-16-19-31-16_29.bag  4,250,511,947
zed_2023-07-16-19-31-44_30.bag  4,250,489,447
zed_2023-07-16-19-32-13_31.bag  4,250,502,201
zed_2023-07-16-19-32-42_32.bag  4,250,523,346
zed_2023-07-16-19-33-11_33.bag  4,250,490,407
zed_2023-07-16-19-33-40_34.bag  4,250,500,881
zed_2023-07-16-19-34-08_35.bag  4,250,498,125
zed_2023-07-16-19-34-37_36.bag  4,250,505,469
zed_2023-07-16-19-35-06_37.bag  4,250,488,043
zed_2023-07-16-19-35-35_38.bag  4,250,490,767
zed_2023-07-16-19-36-04_39.bag  4,250,509,509
zed_2023-07-16-19-36-32_40.bag  4,250,475,342
zed_2023-07-16-19-37-01_41.bag  4,250,472,134
zed_2023-07-16-19-37-30_42.bag  4,250,500,637
zed_2023-07-16-19-37-59_43.bag  4,250,473,492
zed_2023-07-16-19-38-28_44.bag  4,250,491,729
zed_2023-07-16-19-38-56_45.bag  4,250,513,670
zed_2023-07-16-19-39-25_46.bag  4,250,492,632
zed_2023-07-16-19-39-54_47.bag  4,250,494,139
zed_2023-07-16-19-40-23_48.bag  4,250,496,340
zed_2023-07-16-19-40-52_49.bag  4,250,507,359
zed_2023-07-16-19-41-20_50.bag  4,250,499,461
zed_2023-07-16-19-41-49_51.bag  4,250,489,349
zed_2023-07-16-19-42-18_52.bag  4,250,507,335
zed_2023-07-16-19-42-47_53.bag  4,250,491,053
zed_2023-07-16-19-43-16_54.bag  4,250,495,009
zed_2023-07-16-19-43-44_55.bag  4,250,506,874
zed_2023-07-16-19-44-13_56.bag  4,250,491,469
zed_2023-07-16-19-44-42_57.bag  4,250,455,701
zed_2023-07-16-19-45-11_58.bag  4,250,482,314
zed_2023-07-16-19-45-40_59.bag  1,269,305,279
odom_2023-07-16-19-17-20.bag     65,867,348
base_2023-07-16-19-17-20_0.bag  4,248,066,076
base_2023-07-16-19-26-21_1.bag  4,248,072,492
base_2023-07-16-19-35-22_2.bag  4,248,068,845
base_2023-07-16-19-44-22_3.bag    670,151,061
ground_truth/03_13B_Jackal/gt.bag     13,199,753
ground_truth/03_13B_Jackal/gt.csv      1,585,247
```

#### 04_13D_Jackal

Whole folder: 40 bags, 155,717,243,362 B (155.7 GB). Modalities: adk 1x = 2.52 GB, base 2x = 6.39 GB, blackfly 3x = 11.97 GB, mapir 6x = 21.28 GB, odom 1x = 0.03 GB, zed 27x = 113.53 GB.

RGB+GT download = all 27 zed bags (113,528,629,366 B = 113.53 GB) + ground_truth/04_13D_Jackal/gt.bag (5,952,553 B) + ground_truth/04_13D_Jackal/gt.csv (726,777 B).

```
zed_2023-07-18-14-25-34_0.bag  4,254,209,562
zed_2023-07-18-14-26-03_1.bag  4,250,548,481
zed_2023-07-18-14-26-31_2.bag  4,250,555,649
zed_2023-07-18-14-27-00_3.bag  4,250,553,463
zed_2023-07-18-14-27-29_4.bag  4,250,555,379
zed_2023-07-18-14-27-58_5.bag  4,250,529,281
zed_2023-07-18-14-28-27_6.bag  4,250,539,175
zed_2023-07-18-14-28-55_7.bag  4,250,529,316
zed_2023-07-18-14-29-24_8.bag  4,250,549,420
zed_2023-07-18-14-29-53_9.bag  4,250,554,191
zed_2023-07-18-14-30-22_10.bag  4,250,547,215
zed_2023-07-18-14-30-51_11.bag  4,250,539,036
zed_2023-07-18-14-31-19_12.bag  4,250,551,484
zed_2023-07-18-14-31-48_13.bag  4,250,554,420
zed_2023-07-18-14-32-17_14.bag  4,250,542,832
zed_2023-07-18-14-32-46_15.bag  4,250,552,361
zed_2023-07-18-14-33-15_16.bag  4,250,552,407
zed_2023-07-18-14-33-43_17.bag  4,250,540,177
zed_2023-07-18-14-34-12_18.bag  4,250,544,563
zed_2023-07-18-14-34-41_19.bag  4,250,552,475
zed_2023-07-18-14-35-10_20.bag  4,250,551,357
zed_2023-07-18-14-35-39_21.bag  4,250,526,316
zed_2023-07-18-14-36-07_22.bag  4,250,537,980
zed_2023-07-18-14-36-36_23.bag  4,250,541,473
zed_2023-07-18-14-37-05_24.bag  4,250,532,533
zed_2023-07-18-14-37-34_25.bag  4,250,530,152
zed_2023-07-18-14-38-03_26.bag  3,010,808,668
odom_2023-07-18-14-25-34.bag     29,666,708
base_2023-07-18-14-25-34_0.bag  4,247,590,276
base_2023-07-18-14-34-05_1.bag  2,140,921,265
ground_truth/04_13D_Jackal/gt.bag      5,952,553
ground_truth/04_13D_Jackal/gt.csv        726,777
```

#### 05_13D_Jackal

Whole folder: 39 bags, 153,748,929,762 B (153.7 GB). Modalities: adk 1x = 2.49 GB, base 2x = 6.35 GB, blackfly 3x = 11.82 GB, mapir 5x = 21.00 GB, odom 1x = 0.03 GB, zed 27x = 112.06 GB.

RGB+GT download = all 27 zed bags (112,058,569,478 B = 112.06 GB) + ground_truth/05_13D_Jackal/gt.bag (5,874,581 B) + ground_truth/05_13D_Jackal/gt.csv (717,162 B).

```
zed_2023-07-16-17-05-13_0.bag  4,250,437,221
zed_2023-07-16-17-05-42_1.bag  4,250,426,786
zed_2023-07-16-17-06-11_2.bag  4,250,420,407
zed_2023-07-16-17-06-39_3.bag  4,250,442,622
zed_2023-07-16-17-07-08_4.bag  4,250,379,494
zed_2023-07-16-17-07-37_5.bag  4,250,432,280
zed_2023-07-16-17-08-06_6.bag  4,250,413,908
zed_2023-07-16-17-08-35_7.bag  4,250,427,465
zed_2023-07-16-17-09-03_8.bag  4,250,425,072
zed_2023-07-16-17-09-32_9.bag  4,250,468,850
zed_2023-07-16-17-10-01_10.bag  4,250,460,334
zed_2023-07-16-17-10-30_11.bag  4,250,481,368
zed_2023-07-16-17-10-59_12.bag  4,250,500,248
zed_2023-07-16-17-11-27_13.bag  4,254,206,189
zed_2023-07-16-17-11-56_14.bag  4,250,519,567
zed_2023-07-16-17-12-25_15.bag  4,250,525,147
zed_2023-07-16-17-12-54_16.bag  4,250,517,894
zed_2023-07-16-17-13-23_17.bag  4,250,519,799
zed_2023-07-16-17-13-51_18.bag  4,254,217,326
zed_2023-07-16-17-14-20_19.bag  4,250,544,137
zed_2023-07-16-17-14-49_20.bag  4,250,516,705
zed_2023-07-16-17-15-18_21.bag  4,250,536,544
zed_2023-07-16-17-15-47_22.bag  4,254,215,716
zed_2023-07-16-17-16-15_23.bag  4,250,537,157
zed_2023-07-16-17-16-44_24.bag  4,250,522,269
zed_2023-07-16-17-17-13_25.bag  4,250,521,620
zed_2023-07-16-17-17-42_26.bag  1,534,953,353
odom_2023-07-16-17-05-13.bag     29,288,698
base_2023-07-16-17-05-13_0.bag  4,247,569,339
base_2023-07-16-17-13-40_1.bag  2,106,095,083
ground_truth/05_13D_Jackal/gt.bag      5,874,581
ground_truth/05_13D_Jackal/gt.csv        717,162
```

#### 06_14B_Jackal

Whole folder: 18 bags, 61,175,061,302 B (61.2 GB). Modalities: adk 1x = 0.99 GB, base 1x = 2.49 GB, blackfly 2x = 4.71 GB, mapir 2x = 8.37 GB, odom 1x = 0.01 GB, zed 11x = 44.61 GB.

RGB+GT download = all 11 zed bags (44,612,269,432 B = 44.61 GB) + ground_truth/06_14B_Jackal/gt.bag (2,346,213 B) + ground_truth/06_14B_Jackal/gt.csv (285,205 B).

```
zed_2023-07-18-14-29-35_0.bag  4,250,540,633
zed_2023-07-18-14-30-04_1.bag  4,250,498,537
zed_2023-07-18-14-30-33_2.bag  4,250,541,815
zed_2023-07-18-14-31-02_3.bag  4,250,554,461
zed_2023-07-18-14-31-31_4.bag  4,250,537,315
zed_2023-07-18-14-31-59_5.bag  4,250,535,623
zed_2023-07-18-14-32-28_6.bag  4,250,538,634
zed_2023-07-18-14-32-57_7.bag  4,250,548,582
zed_2023-07-18-14-33-26_8.bag  4,250,548,079
zed_2023-07-18-14-33-55_9.bag  4,250,550,982
zed_2023-07-18-14-34-23_10.bag  2,106,874,771
odom_2023-07-18-14-29-35.bag     11,668,821
base_2023-07-18-14-29-35_0.bag  2,486,606,484
ground_truth/06_14B_Jackal/gt.bag      2,346,213
ground_truth/06_14B_Jackal/gt.csv        285,205
```

#### 07_14B_Jackal

Whole folder: 51 bags, 205,209,983,240 B (205.2 GB). Modalities: adk 1x = 3.33 GB, base 2x = 8.42 GB, blackfly 4x = 15.77 GB, mapir 7x = 28.04 GB, odom 1x = 0.04 GB, zed 36x = 149.61 GB.

RGB+GT download = all 36 zed bags (149,611,689,839 B = 149.61 GB) + ground_truth/07_14B_Jackal/gt.bag (7,840,533 B) + ground_truth/07_14B_Jackal/gt.csv (953,302 B).

```
zed_2023-07-16-18-31-20_0.bag  4,250,443,583
zed_2023-07-16-18-31-49_1.bag  4,254,087,056
zed_2023-07-16-18-32-17_2.bag  4,250,454,410
zed_2023-07-16-18-32-46_3.bag  4,250,426,626
zed_2023-07-16-18-33-15_4.bag  4,250,440,419
zed_2023-07-16-18-33-44_5.bag  4,250,392,197
zed_2023-07-16-18-34-13_6.bag  4,250,389,737
zed_2023-07-16-18-34-41_7.bag  4,250,445,899
zed_2023-07-16-18-35-10_8.bag  4,250,448,606
zed_2023-07-16-18-35-39_9.bag  4,250,442,038
zed_2023-07-16-18-36-08_10.bag  4,250,380,976
zed_2023-07-16-18-36-37_11.bag  4,250,411,374
zed_2023-07-16-18-37-05_12.bag  4,250,454,619
zed_2023-07-16-18-37-34_13.bag  4,250,495,596
zed_2023-07-16-18-38-03_14.bag  4,250,505,008
zed_2023-07-16-18-38-32_15.bag  4,250,498,839
zed_2023-07-16-18-39-01_16.bag  4,250,507,867
zed_2023-07-16-18-39-30_17.bag  4,250,511,060
zed_2023-07-16-18-39-58_18.bag  4,250,492,213
zed_2023-07-16-18-40-27_19.bag  4,250,512,269
zed_2023-07-16-18-40-56_20.bag  4,250,503,229
zed_2023-07-16-18-41-25_21.bag  4,250,496,943
zed_2023-07-16-18-41-53_22.bag  4,250,499,824
zed_2023-07-16-18-42-22_23.bag  4,250,485,872
zed_2023-07-16-18-42-51_24.bag  4,250,505,983
zed_2023-07-16-18-43-20_25.bag  4,250,502,021
zed_2023-07-16-18-43-49_26.bag  4,250,511,946
zed_2023-07-16-18-44-17_27.bag  4,250,510,795
zed_2023-07-16-18-44-46_28.bag  4,250,507,957
zed_2023-07-16-18-45-15_29.bag  4,250,516,517
zed_2023-07-16-18-45-44_30.bag  4,250,522,543
zed_2023-07-16-18-46-13_31.bag  4,250,519,004
zed_2023-07-16-18-46-42_32.bag  4,250,517,559
zed_2023-07-16-18-47-10_33.bag  4,250,511,158
zed_2023-07-16-18-47-39_34.bag  4,250,526,209
zed_2023-07-16-18-48-08_35.bag    841,311,887
odom_2023-07-16-18-31-20.bag     39,109,252
base_2023-07-16-18-31-20_0.bag  4,247,820,862
base_2023-07-16-18-39-54_1.bag  4,171,006,106
ground_truth/07_14B_Jackal/gt.bag      7,840,533
ground_truth/07_14B_Jackal/gt.csv        953,302
```

