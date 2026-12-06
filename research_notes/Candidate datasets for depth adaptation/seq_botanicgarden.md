# BotanicGarden (SJTU, RA-L 2024): per-sequence facts for monocular RGB SLAM (ada-slam / HI-SLAM2 + online VGGT prior)

Scope: what the researcher needs to choose which **publicly downloadable** BotanicGarden sequences to fetch for monocular RGB runs (HI-SLAM2, loop closure off, ATE vs GT). Nothing from the dataset was downloaded. I read only:
- the GitHub README, repo file listing and small text/yaml/cpp files in the repo,
- the repo's README figures (the GT trajectory plots and the 33-sequence statistics table image `pics/all_traj/all_traj.png`),
- the arXiv paper (v1 and v2),
- the SJTU SciData record metadata and file listing (JSON API), plus one HTTP `HEAD` request (no body) to confirm anonymous download works,
- GitHub issues, and one later paper with per-sequence results.

Marking conventions:
- "(computed locally)" means I derived the number from the sources named next to it.
- "(inferred)" means a reasoned guess, not a stated fact.
- Main sources, referenced by short name below:
  - **README:** https://github.com/robot-pesg/BotanicGarden
  - **Paper v2** (RA-L accepted version, arXiv v2, 2 Mar 2024): https://arxiv.org/abs/2306.14137
  - **Paper v1** (25 Jun 2023): https://arxiv.org/abs/2306.14137v1
  - **SciData V2** (latest): https://scidata.sjtu.edu.cn/records/kfjy8-ex881 (file list: https://scidata.sjtu.edu.cn/api/records/kfjy8-ex881/files)
  - **SciData V1:** https://scidata.sjtu.edu.cn/records/7a5e2-w1x35
  - **all_traj.png** (33-sequence statistics table): https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/all_traj.png
  - **GT plots:** https://github.com/robot-pesg/BotanicGarden/tree/main/GT_traj (images at `pics/all_traj/traj_full/<seq>.png`)
  - **calib_chain:** https://github.com/robot-pesg/BotanicGarden/blob/main/calib/extrinsics/calib_chain.yaml
  - **DL-VINS-Factory:** https://arxiv.org/abs/2607.01757 (2026, per-sequence mono-inertial and stereo-inertial ATE)

---

## 0. Takeaway

- **10 sequences are publicly downloadable:**
  - The 7 "sample" sequences: 1005-00, 1005-01, 1005-07, 1006-01, 1008-03, 1018-00, 1018-13. These are on OneDrive, Baidu and SJTU SciData, and have GT on OneDrive and SciData.
  - 3 more: 1005-05, 1006-03, 1008-01 (the semantic-annotation sequences). These are on OneDrive and Baidu only, with GT on OneDrive only.
  - The other 23 of the 33 sequences need an application form or email — [README](https://github.com/robot-pesg/BotanicGarden); [SciData V2](https://scidata.sjtu.edu.cn/records/kfjy8-ex881).
- **All sequences are daytime and slow.** All 10 public sequences were recorded between 10:27 and 15:31 local time (CST) on 5/6/8/18 Oct 2022, at about 0.9-1.3 m/s (computed locally from [all_traj.png](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/all_traj.png)).
- **Lengths:** 480-856 m for the 8 long public sequences; 1018-00 and 1018-13 are short single laps (115 m and 201 m). The longest public sequence is **1008-01 (855.9 m)**. The only sequences over 900 m (1006-02 at 1131 m, 1006-06 at 972 m, 1008-02 at 912 m) are request-only.
- **Frame budget:**
  - Released rosbags carry **960x600 @ 10 Hz** uncompressed images, so every public sequence is **964-6,977 RGB frames**, far below 18k (computed locally).
  - The full-rate 40 Hz raw images (imagezip) would give 20.7k-27.9k frames for the long sequences, which is over 18k. At 20 Hz they would all fit.
- **Every sequence contains a designed loop.** Every public sequence ends at or near its start ("designed loop closures in all sequences"), with 1-5 self-intersections. With loop closure off, this only means the drift is never corrected — [Paper v2](https://arxiv.org/abs/2306.14137); [all_traj.png](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/all_traj.png).
- **The rosbag is NOT split by sensor.** The "VLIO" bag holds all 4 cameras plus LiDARs, IMUs and wheel odometry. Downloading one sequence's left-RGB stream means downloading the whole VLIO bag (5.4-37.4 GiB). GT is a separate tiny file.
- **GT:**
  - cm-level, from LiDAR (VLP16) localisation in a TLS survey map.
  - Poses are of the **VLP16 frame**, so they must be moved to the RGB camera with `T_vlp16_rgb0` (a 0.258 m lever arm).
  - In the SciData V2 package GT comes as rosbags (`gt_<seq>_qnew.bag`, topic `/gt_poses`), which evo converts to TUM.

---

## 1. Per-sequence summary table (public sequences only)

Sources:
- Length, duration, scans, images and intersections come from [all_traj.png](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/all_traj.png). It matches [Paper v2 Table III](https://arxiv.org/abs/2306.14137) for the 7 samples. Paper v1 had slightly different lengths; see §9.
- Start times come from the sequence names in all_traj.png, which are local CST (UTC+8). I checked this against the 1005-00 colour timestamp file: its first stamp is 13:38:55 CST (computed locally from [1005_00_time_color.txt](https://github.com/robot-pesg/BotanicGarden/blob/main/rosbag_tools/src/bag_creator/example/used_stamps/1005_00_time_color.txt)).
- Frame counts are images/16 (images = 4 cameras at 40 Hz), computed locally.
- Bag sizes: SciData API for the 7 samples; README for the 3 extras (see §3 for how to read those).

| Seq | Date, start-end (CST) | Length m | Duration s | Speed m/s | RGB frames @10 Hz (bag) | Self-intersections | Returns to start? | VLIO bag (all cams) | GT public? |
|---|---|---|---|---|---|---|---|---|---|
| 1005-00 | 2022-10-05, 13:38-13:48 | 601.6 | 583.8 | 1.03 | 5,646 | 1 | ends ~10 m from the start stem (lasso) | 32.32 GB (30.10 GiB) | yes (OneDrive + SciData) |
| 1005-01 | 2022-10-05, 13:54-14:01 | 479.7 | 458.9 | 1.05 | 4,326 | 1 | yes, rejoins its start stem (lasso) | 24.97 GB (23.26 GiB) | yes (OneDrive + SciData) |
| 1005-05 | 2022-10-05, 14:53-15:03 | 566.8 | 619.4 | 0.92 | 5,884 | 2 | yes (double loop) | 31.4 (GiB, see §3) | yes (OneDrive only) |
| 1005-07 | 2022-10-05, 15:22-15:31 | 591.0 | 541.5 | 1.09 | 5,184 | 1 | yes (one big lap) | 29.70 GB (27.66 GiB) | yes (OneDrive + SciData) |
| 1006-01 | 2022-10-06, 10:41-10:53 | 765.8 | 738.7 | 1.04 | 6,977 | 3 | yes | 40.15 GB (37.39 GiB) | yes (OneDrive + SciData); one NaN pose |
| 1006-03 | 2022-10-06, 11:15-11:25 | 686.2 | 599.7 | 1.14 | 5,540 | 4 | yes (multi-lobe, central road retraced) | 29.6 (GiB, see §3) | yes (OneDrive only) |
| 1008-01 | 2022-10-08, 12:21-12:32 | **855.9** | 671.7 | 1.27 | 6,462 | 4 | yes | 34.4 (GiB, see §3) | yes (OneDrive only) |
| 1008-03 | 2022-10-08, 13:04-13:14 | 750.1 | 620.3 | 1.21 | 5,980 | **5** | yes | 34.33 GB (31.97 GiB) | yes (OneDrive + SciData) |
| 1018-00 | 2022-10-18, 10:27-10:29 | 115.2 | 131.1 | 0.88 | 964 (camera spans only ~96 s) | 1 | yes (one small lap) | 5.83 GB (5.43 GiB) | yes (OneDrive + SciData) |
| 1018-13 | 2022-10-18, 12:16-12:19 | 201.2 | 195.4 | 1.03 | 1,599 | 1 | yes (one small lap) | 9.45 GB (8.80 GiB) | yes (OneDrive + SciData) |

Notes on the table:
- "Duration" is the paper's figure. It matches the VLP16 scan count at 10 Hz (e.g. 5,789 scans ≈ 579 s), not the camera span. The camera span (images/4/40 Hz) is 3-4 % shorter for the long sequences, but 1018-00 has only 96 s of 131 s and 1018-13 only 160 s of 195 s (computed locally from [all_traj.png](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/all_traj.png)).
- "Self-intersections" is the paper authors' own "Intersections" column ([all_traj.png](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/all_traj.png)). The "returns to start" column is my reading of the [GT plots](https://github.com/robot-pesg/BotanicGarden/tree/main/GT_traj).
- Weather per sequence is **not published**. The paper only says the 33 sequences include "cloudy and sunny days" — [Paper v2 §III-E](https://arxiv.org/abs/2306.14137). The README sample frames (unlabelled) look overcast or diffuse with a blown-out white sky — [README photo_pairs/cam/c_01..05.jpg](https://github.com/robot-pesg/BotanicGarden/tree/main/pics/photo_pairs/cam). Day-level Shanghai weather for those dates could not be retrieved (timeanddate had no data).

---

## 2. Per-sequence details

How I read the plots:
- The garden is about 290 m across (computed locally: about 0.22 m/px in the 1952x1353 GT plots, from the known 115 m and 201 m laps of 1018-00 and 1018-13).
- Black blobs in the map are water: a large pond complex on the left, a pond on the right, and a channel along the lower path.
- A long horizontal road crosses the middle-upper part; a straight diagonal path runs from the centre to the lower right.
- The "white scan" in each plot marks the starting LiDAR scan.

**Environment labels are my reading of the [GT plots](https://github.com/robot-pesg/BotanicGarden/tree/main/GT_traj).** The paper itself only lists dataset-wide scene types: "thick woods, riversides, narrow trails, bridges, grasslands" — [Paper v2](https://arxiv.org/abs/2306.14137).

### 1005-00 — sample sequence
- **Basics:** 2022-10-05 13:38:26 CST. 601.6 m, 583.8 s, 5,789 scans, 90,336 images (22,584 per camera at 40 Hz), 1 intersection — [all_traj.png](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/all_traj.png).
- **Frames:** the colour timestamp list in the repo has 22,584 stamps at exactly 25.0 ms spacing (no gaps), covering 564.6 s from 13:38:55 to 13:48:19 CST. Every 4th stamp gives 5,646 frames at 10 Hz (computed locally from [1005_00_time_color.txt](https://github.com/robot-pesg/BotanicGarden/blob/main/rosbag_tools/src/bag_creator/example/used_stamps/1005_00_time_color.txt)).
- **Route** ([GT plot](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/traj_full/1005-00.png)):
  - Starts at the lower-right entrance and goes up a stem of about 45 m.
  - Takes the long straight diagonal path to the upper-left, then makes a V-shaped detour (down to an apex, back up).
  - Loops around the left pond complex (riverside) and returns along the lower water-channel path to near the start stem.
  - Lasso shape; sharp corners at the V apex and at the stem junctions.
- **Difficulty:**
  - ORB-SLAM3 stereo lost tracking (≥20 % of the duration). The paper attributes the stereo failures to "indistinct textures and large view change at sharp corners".
  - No visual loop closure was detected by any visual method — [Paper v2 Table III](https://arxiv.org/abs/2306.14137).
  - Issue #24 (open, Jun 2026, unanswered) reports that "1005_00 and 1008_03 have color camera at a lower/uneven rate than grayscale?" — [issue #24](https://github.com/robot-pesg/BotanicGarden/issues/24). Bag-size arithmetic gives exactly 4 equal streams of 5,646 frames (see §4), so frame counts look complete, but uneven timing cannot be excluded until `rosbag info` / stamp diffs are checked.

### 1005-01 — sample sequence
- **Basics:** 2022-10-05 13:54:04. 479.7 m, 458.9 s, 1 intersection — [all_traj.png](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/all_traj.png).
- **Route** ([GT plot](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/traj_full/1005-01.png)):
  - Same start and stem as 1005-00, then up the diagonal and right along the horizontal road.
  - Around the right-hand pond (riverside), back along a winding path, and rejoins the start stem.
  - Lasso; it shares the stem and diagonal with 1005-00 (overlap across sequences, not within this one).
- **Difficulty:**
  - No visual loop closure detected — [Paper v2 Table III](https://arxiv.org/abs/2306.14137).
  - In DL-VINS-Factory, Ra+LK mono diverges at a 384-keypoint cap on this sequence, and the covariance head worsens mono by 41 % — [DL-VINS-Factory](https://arxiv.org/abs/2607.01757).

### 1005-05 — public extra sequence (semantics: 233 labelled images)
- **Basics:** 2022-10-05 14:53:09. 566.8 m, 619.4 s, 2 intersections — [all_traj.png](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/all_traj.png).
- **Route** ([GT plot](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/traj_full/1005-05.png)):
  - Entirely in the upper woods half.
  - Starts at the right end of the horizontal road and runs a double loop (two adjacent loops sharing a middle segment) through the upper-left woods.
  - Returns along the top path to the start.
- **Difficulty:** no published SLAM results found. Semantic labels are listed in the [README](https://github.com/robot-pesg/BotanicGarden).

### 1005-07 — sample sequence (semantics: 206 labelled images)
- **Basics:** 2022-10-05 15:22:41 (the latest-afternoon public sequence; ends 15:31). 591.0 m, 541.5 s, 1 intersection — [all_traj.png](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/all_traj.png).
- **Route** ([GT plot](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/traj_full/1005-07.png)):
  - One large closed lap: left along the horizontal road, down around the left pond complex, along the lower water channel, up around the right pond, back to the start.
  - The cleanest "single lap" geometry, with little retracing; mostly riverside.
- **Difficulty:**
  - ORB-SLAM3 stereo lost tracking. VINS-Mono ATE 7.82 m with no loop closure detected — [Paper v2 Table III](https://arxiv.org/abs/2306.14137).
  - In DL-VINS-Factory, LightGlue pipelines diverge here, and OKVIS2 mono-gray gives 15.7 m (21.4 m with false loop closures) — [DL-VINS-Factory](https://arxiv.org/abs/2607.01757).

### 1006-01 — sample sequence (semantics: 270 labelled images)
- **Basics:** 2022-10-06 10:41:10. 765.8 m, 738.7 s, 3 intersections — [all_traj.png](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/all_traj.png).
- **Route** ([GT plot](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/traj_full/1006-01.png)):
  - Starts in the centre.
  - A large loop with an upper lobe through the thick upper woods and a lower lobe down to the riverside path; crosses itself in the centre and returns to the start.
- **Difficulty:**
  - Visual loop closure was detected and corrected by all 3 visual methods.
  - Fast-LIO2 (AVIA) failed badly (ATE 39.7 m) — [Paper v2 Table III](https://arxiv.org/abs/2306.14137).
  - GT bag contains one NaN pose; delete it after export — [issue #20](https://github.com/robot-pesg/BotanicGarden/issues/20).

### 1006-03 — public extra sequence (semantics: 216 labelled images)
- **Basics:** 2022-10-06 11:15:27. 686.2 m, 599.7 s, 4 intersections — [all_traj.png](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/all_traj.png).
- **Route** ([GT plot](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/traj_full/1006-03.png)):
  - Hub-and-spoke from the centre: a lower lobe down to the riverside path and back up the diagonal.
  - Out along the horizontal road to two adjacent loops in the upper-right woods and back along the same road; an upper lobe.
  - The most retraced path of the public set (the central road is driven twice).
- **Difficulty:** no published SLAM results found.

### 1008-01 — public extra sequence (semantics: 256 labelled images)
- **Basics:** 2022-10-08 12:21:40. **855.9 m** (the longest public sequence), 671.7 s, 4 intersections — [all_traj.png](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/all_traj.png).
- **Route** ([GT plot](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/traj_full/1008-01.png)):
  - Starts in the centre; up-left, then around the left pond complex (riverside).
  - An extra loop over the open lower-left area (lawn/woods edge), back through the lower centre and riverside path, then up the diagonal to the start.
- **Seq-to-seq frame:** 1008-01 is the reference frame for all published sequence-to-sequence extrinsics — [seq_extrinsics.yaml](https://github.com/robot-pesg/BotanicGarden/blob/main/calib/extrinsics/seq_extrinsics.yaml).
- **Difficulty:** no published SLAM results found.

### 1008-03 — sample sequence
- **Basics:** 2022-10-08 13:04:31. 750.1 m, 620.3 s, **5 intersections** (the most among public sequences) — [all_traj.png](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/all_traj.png).
- **Route** ([GT plot](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/traj_full/1008-03.png)):
  - Starts at the right end of the horizontal road.
  - An upper-middle woods lobe, the central paths, a lower loop to the riverside path, and around the right pond.
  - Several crossings and an inner loop in the centre; returns to the start.
- **Difficulty:**
  - Visual loop closure detected by all 3 visual methods — [Paper v2 Table III](https://arxiv.org/abs/2306.14137).
  - Same open issue #24 about uneven colour-camera rate as 1005-00 — [issue #24](https://github.com/robot-pesg/BotanicGarden/issues/24).
  - Stereo-inertial RGB is notably bad here in DL-VINS-Factory (7.5-8.7 m for most front-ends) — [DL-VINS-Factory](https://arxiv.org/abs/2607.01757).

### 1018-00 — sample sequence (short)
- **Basics:** 2022-10-18 10:27:48. 115.2 m, 131.1 s, 1 intersection. Images 15,424, i.e. a **camera span of only ~96 s** — [all_traj.png](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/all_traj.png).
- **Route** ([GT plot](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/traj_full/1018-00.png)): one small closed lap of about 30x35 m over the open lawn in the lower-right corner, near the entrance.
- **Data quirks:**
  - The bag (old name `1018_00_img10hz600p.bag`) runs for 147 s, but `/imu/data` covers only about 115 s — [issue #17](https://github.com/robot-pesg/BotanicGarden/issues/17).
  - Xsens starts earlier than the other streams, so LIO "flies off" unless the first seconds are skipped — [issue #4](https://github.com/robot-pesg/BotanicGarden/issues/4).
- **Difficulty:**
  - DL-VINS-Factory calls it a "featureless vegetation corridor" (RaCo finds only about 38 keypoints per frame vs 180-250 for other detectors) — [DL-VINS-Factory](https://arxiv.org/abs/2607.01757).
  - Cheapest smoke test (5.43 GiB).

### 1018-13 — sample sequence (short)
- **Basics:** 2022-10-18 12:16:37. 201.2 m, 195.4 s, 1 intersection, camera span about 160 s — [all_traj.png](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/all_traj.png).
- **Route** ([GT plot](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/traj_full/1018-13.png)): one small closed lap of about 65x50 m in the upper-left woods.
- **Difficulty:** no visual loop closure detected — [Paper v2 Table III](https://arxiv.org/abs/2306.14137).

---

## 3. Downloads, sizes, and what each file contains

### 3.1 Per-sequence links (from [README](https://github.com/robot-pesg/BotanicGarden))

| Seq | VLIO rosbag (cams + LiDARs + IMUs + wheel) | LIO rosbag (no vision) | imagezip (raw 1920x1200 @ 40 Hz) | GT pose |
|---|---|---|---|---|
| 1005-00 | [1drv](https://1drv.ms/u/c/8775740a3f2ddefb/EfveLT8KdHUggIeMAAAAAAABEvpTotVSjnj7bzHdINeAdw?e=4xRYLD), [baidu](https://pan.baidu.com/s/1KL9N_1nauUgA7oqIHzCuCA?pwd=7t4a), [sjtu](https://scidata.sjtu.edu.cn/records/kfjy8-ex881) | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsYYVnQbAy7iQ7gHsQ?e=lyxxpj), sjtu | [1drv](https://1drv.ms/f/c/b567ac8ce7e8d973/EnPZ6OeMrGcggLV2AAAAAAABgX8f4TQVqloM-vdPV4OCnQ?e=X2PjiB), [baidu](https://pan.baidu.com/s/1EdXwa4GZ06jYDZhMYg7igw?pwd=SJTU) | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsg9bHdsbNx2zh67oA?e=Nw6XaW), sjtu |
| 1005-01 | [1drv](https://1drv.ms/u/c/8775740a3f2ddefb/EfveLT8KdHUggIeLAAAAAAABLgP0WEkdZ_zRGdzOcEra5Q?e=anXvcm), baidu (same folder as above), sjtu | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsYZ3n04Eb1f04rZFw?e=140Ucq), sjtu | [1drv](https://1drv.ms/f/c/b567ac8ce7e8d973/EnPZ6OeMrGcggLV0AAAAAAABfwLzOHrw1gBOO9JXz1EMDA?e=o4a2HH), [baidu](https://pan.baidu.com/s/1LvqKkDNVQFzt-iQKlaPDRA?pwd=SJTU) | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsg-fJk5tKHF-Edw0A?e=DdFgiR), sjtu |
| 1005-07 | [1drv](https://1drv.ms/u/c/8775740a3f2ddefb/EfveLT8KdHUggIeKAAAAAAABIG0-k7X35N42c1KFQ63CAA?e=Md93KO), baidu, sjtu | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsYfMljbJgqtNWEiig?e=gfiJYL), sjtu | [1drv](https://1drv.ms/f/c/b567ac8ce7e8d973/EnPZ6OeMrGcggLV7AAAAAAABN5EzRF8KiVjzpcUzgyMjEA?e=GUeU3S), [baidu](https://pan.baidu.com/s/1ZeJlmdK8BVbIbRDGYQMJLQ?pwd=SJTU) | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgshA-DUPky8ZkG_zJg?e=l5nCdN), sjtu |
| 1006-01 | [1drv](https://1drv.ms/u/c/8775740a3f2ddefb/EfveLT8KdHUggIeOAAAAAAABUpt2PfiX8SfS4qYRZZVQkw?e=ZV1afN), baidu, sjtu | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsYEssTShJPbKEiwYw?e=qExGpO), sjtu | [1drv](https://1drv.ms/f/c/04fa86df8df9d402/EgLU-Y3fhvoggAR0AAAAAAABneeoeGka9LredcROX7emZA?e=UTuKuR), [baidu](https://pan.baidu.com/s/1YtWTAi58-uT2UYOYvKN0KA?pwd=SJTU) | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsg58n-nd2U338eGOQ?e=pTCRSg), sjtu |
| 1008-03 | [1drv](https://1drv.ms/u/c/8775740a3f2ddefb/EfveLT8KdHUggIeSAAAAAAABoVXkZ3Kt7P0e3Ona-TgNZg?e=5cTAMw), baidu, sjtu | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsYO-6X53v-81AiooA?e=l3uRYd), sjtu | [1drv](https://1drv.ms/f/c/b567ac8ce7e8d973/EnPZ6OeMrGcggLXlAAAAAAABHgQbjQGVUJT1rQ2KhZORPg?e=h1Wjd5), [baidu](https://pan.baidu.com/s/1WfdRDwPRuVVT5D7nvp_02g?pwd=SJTU) | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsg3KPjKZMVKTutw-A?e=YH0tZh), sjtu |
| 1018-00 | [1drv](https://1drv.ms/u/c/8775740a3f2ddefb/EfveLT8KdHUggIeQAAAAAAABMEgyZ61pbJnZjxPpqHJpTA?e=a8TcNM), baidu, sjtu | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsYIDnN7_HDixOCtaQ?e=N8Zw04) (README has no sjtu link, but SciData has the file) | [1drv](https://1drv.ms/f/c/04fa86df8df9d402/EgLU-Y3fhvoggASeAAAAAAABBcxxp5gSEY7l7dIQ7TepWw?e=phNW69), [baidu](https://pan.baidu.com/s/1ZmJlL_EmUBWG2UATBFo4fg?pwd=SJTU) | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgshCS40IH6Kc2nG22w?e=Gjvwt7), sjtu |
| 1018-13 | [1drv](https://1drv.ms/u/c/8775740a3f2ddefb/EfveLT8KdHUggIeRAAAAAAABMhPIf00oEQFuuJ-jrhG8Rg?e=nTQEMs), baidu, sjtu | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsYnDrDE6svyqfeyPQ?e=ChMEDd), sjtu | [1drv](https://1drv.ms/f/c/04fa86df8df9d402/EgLU-Y3fhvoggASpAAAAAAABCdKi9J5p_AIMQoLeizM8Qw?e=ogpshS), [baidu](https://pan.baidu.com/s/1FwZOhTidllvBMqJ3U-POyg?pwd=SJTU) | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgshOdqqRCfCdpTvKlw?e=6wVNUK), sjtu |
| 1005-05 | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsZGQjHQYLu9U_twAQ?e=AacAQB), [baidu](https://pan.baidu.com/s/1Z-qmjMVUOxzqky5O9Ylc_g?pwd=sjtu) | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsYcf4FkC2G3ci7eFw?e=qEpvZd), [baidu](https://pan.baidu.com/s/1lVj_brGCbaOnICV-zbDm3w?pwd=sjtu) | [1drv](https://1drv.ms/f/c/b567ac8ce7e8d973/EnPZ6OeMrGcggLV4AAAAAAABT2RiZlf4p_pIB7t0w4NDxg?e=OYUhyJ), [baidu](https://pan.baidu.com/s/1baSP-ntoC1I1Olr8QtqGuw?pwd=SJTU) | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsgwphhKViT2sWniRg?e=mcPXj5) only (the "baidu" link in the README is the same OneDrive URL) |
| 1006-03 | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsZFO_TRBT8Evie7lA?e=EY42t8), [baidu](https://pan.baidu.com/s/19pEMvx2Ve9DZUl8FEBRiPQ?pwd=sjtu) | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsYC0Ado28Vv5ASFxg?e=75OFQG), [baidu](https://pan.baidu.com/s/1n9Q_XoOHUkHGhdQmKZetMA?pwd=sjtu) | [1drv](https://1drv.ms/f/c/04fa86df8df9d402/EgLU-Y3fhvoggAR4AAAAAAABJUoNGSRurjW6eiOsiep3TA?e=dgcIjc), [baidu](https://pan.baidu.com/s/1sA1TRnNP1at6kOh2odjOtg?pwd=SJTU) | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsgxS8cTOqj67NXJzg?e=9McHbe) only |
| 1008-01 | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsZHnKvMe5kkkfLARQ?e=1TeTkv), [baidu](https://pan.baidu.com/s/1GNCgCB3_3b63fqTNz7KiIA?pwd=sjtu) | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsYGhAQn1YBL6vznzw?e=dC2lJy), [baidu](https://pan.baidu.com/s/1TQcDChn24rSP-KlV_9aa2A?pwd=sjtu) | [1drv](https://1drv.ms/f/c/b567ac8ce7e8d973/EnPZ6OeMrGcggLXiAAAAAAABPqw9TNtOGDvb4lGNrBNn2w?e=dfE5s4), [baidu](https://pan.baidu.com/s/1vC6wrYuTdSAokpvVbUA38g?pwd=SJTU) | [1drv](https://1drv.ms/u/s!AhA4pMEcWxdkgsg0SmKm5wbYUVAKjA?e=yeaxJo) only |

- All 7 sample VLIO bags share one Baidu folder: `https://pan.baidu.com/s/1KL9N_1nauUgA7oqIHzCuCA?pwd=7t4a` — [README](https://github.com/robot-pesg/BotanicGarden).
- The README notes that the Baidu links were refreshed in April 2025 after a report that they were dead — [issue #19](https://github.com/robot-pesg/BotanicGarden/issues/19).
- The SciData direct file URL pattern is `https://scidata.sjtu.edu.cn/api/records/kfjy8-ex881/files/<name>/content`. An anonymous `HEAD` returned `200`, `Content-Length: 5826482733` and `Content-Disposition: attachment; filename=1018_00_VLIO.bag`, so no login is needed (computed locally, HEAD only).
- OneDrive links resolve to `onedrive.live.com`. Automated requests were redirected to a Microsoft login page; browser guest download was not tested.
  - The 1005-00 imagezip link resolves to the folder `BotanicGarden/1005/00/dalsa_cams` (seen in the redirect URL).
  - Whether that folder holds one zip per camera, which would let the left-RGB stream be fetched alone at full rate, is **unverified**.

### 3.2 Exact file sizes on SJTU SciData (V2, files dated 2024-06-21, md5 listed) — [SciData V2 file API](https://scidata.sjtu.edu.cn/api/records/kfjy8-ex881/files)

| File | Bytes | GB | GiB |
|---|---|---|---|
| 1005_00_VLIO.bag | 32,319,311,357 | 32.32 | 30.10 |
| 1005_01_VLIO.bag | 24,970,757,436 | 24.97 | 23.26 |
| 1005_07_VLIO.bag | 29,704,832,258 | 29.70 | 27.66 |
| 1006_01_VLIO.bag | 40,152,365,227 | 40.15 | 37.39 |
| 1008_03_VLIO.bag | 34,328,239,020 | 34.33 | 31.97 |
| 1018_00_VLIO.bag | 5,826,482,733 | 5.83 | 5.43 |
| 1018_13_VLIO.bag | 9,453,894,870 | 9.45 | 8.80 |
| 1005_00 / 01 / 07 _LIO.bag | 6.30 / 5.03 / 5.81 GB | | |
| 1006_01 / 1008_03 / 1018_00 / 1018_13 _LIO.bag | 7.99 / 6.76 / 1.38 / 2.08 GB | | |
| GT_pose_qnew.zip (7 GT bags) | 2,391,626 | 0.002 | |
| calib_params.zip | 7,240 | | |
| Two application forms (.docx) | ~15-23 kB | | |

Total for the 7 VLIO bags + GT ≈ 176.8 GB (computed locally).

### 3.3 What the README "Size/GB" numbers mean (they are NOT the VLIO bag size)

- **Sample-sequence table ("Size/GB¹": 66.8 / 49.0 / 59.8 / 83.1 / 71.0 / 13.0 / 20.9):**
  - These are the paper's Table III sizes. Footnote 1 says "Imagezip and no-vision rosbag size" — [README](https://github.com/robot-pesg/BotanicGarden); [Paper v2 Table III](https://arxiv.org/abs/2306.14137).
  - Consistency check: README size in GiB minus the SciData LIO bag gives an implied imagezip of 0.66-0.78 MiB per raw image for all 7 (computed locally). So these numbers are imagezip (4 cams, 1920x1200 @ 40 Hz, compressed) plus the LIO bag, as the footnote says.
- **Extras table ("Size/GB": 31.4/6.2, 29.6/5.9, 34.4/6.7):**
  - In the June 2024 README this table had only "VLIO-rosbag" and "LIO-rosbag" rows. The imagezip row was added on 2025-08-23 — [README @045e8bd](https://github.com/robot-pesg/BotanicGarden/blob/045e8bd/README.md); [commit 2d1cdc5](https://github.com/robot-pesg/BotanicGarden/commit/2d1cdc5).
  - My estimates (LIO rate 10.77 MB/s from the 7 samples, plus images = frames x 4.608 MB) give VLIO 31.46 / 29.79 / 34.47 GiB and LIO 6.21 / 6.01 / 6.74 GiB (computed locally).
  - These match the README pairs to within 1 %. So **31.4/29.6/34.4 are the VLIO bag sizes in GiB (about 33.8 / 32.0 / 37.0 GB) and 6.2/5.9/6.7 are the LIO bags in GiB** (inferred).

### 3.4 Can I fetch only the RGB stream plus GT?

- **No, not from the rosbags.**
  - The VLIO bag holds all four cameras plus `/velodyne_points`, `/livox/lidar`, `/imu/data`, `/livox/imu` and wheel odometry. The LIO bag has no images — [README](https://github.com/robot-pesg/BotanicGarden); [SciData V2](https://scidata.sjtu.edu.cn/records/kfjy8-ex881).
  - Rosbag chunks interleave topics, so even an HTTP-range approach would need almost the whole file (inferred; not tried).
- **The left RGB stream is 37.5 % of the image payload** (1.728 MB out of 4.608 MB per 10 Hz frame-set), e.g. 9.76 GB raw for 1005-00 (computed locally).
- **GT is a separate file of a few hundred kB per sequence:**
  - OneDrive per-sequence link, or the 2.4 MB SciData zip for all 7 samples.
  - GT for the 3 extras is on OneDrive only.
- **The imagezip (full rate) may be split per camera.** The folder name is `dalsa_cams`. The raw camera folders are named by serial: `c54d7a` = left RGB, `c54d79` = right RGB, `c4a3a4` = left gray, `c4a3a8` = right gray — [rosbag_tools README](https://github.com/robot-pesg/BotanicGarden/blob/main/rosbag_tools/README.md); [bag_creator_node.cpp](https://github.com/robot-pesg/BotanicGarden/blob/main/rosbag_tools/src/bag_creator/src/bag_creator_node.cpp). Unverified.

---

## 4. Camera topics, resolution, rate and encoding inside the released bags

- **Topics** ([README topic table](https://github.com/robot-pesg/BotanicGarden)):

| Topic | Type | Content |
|---|---|---|
| `/dalsa_rgb/left/image_raw` | sensor_msgs/Image | left RGB |
| `/dalsa_rgb/right/image_raw` | sensor_msgs/Image | right RGB |
| `/dalsa_gray/left/image_raw` | sensor_msgs/Image | left gray |
| `/dalsa_gray/right/image_raw` | sensor_msgs/Image | right gray |
| `/velodyne_points` | PointCloud2 | VLP16 |
| `/livox/lidar` | livox CustomMsg | Livox AVIA |
| `/imu/data` | Imu | Xsens, 400 Hz |
| `/livox/imu` | Imu | BMI088, 200 Hz; acceleration in g, multiply by 9.8 |
| `/gt_poses` | geometry_msgs/PoseStamped | GT |

  The older names `/dalsa/rgb0/image_raw` etc. are commented out in the README.
- **Resolution and rate:**
  - "The rosbags contain downsampled vision data (960x600@10Hz) to ease the downloads. Full res&rate frames (1920x1200@40Hz) are available in raw imagezips." — [README footnote 2](https://github.com/robot-pesg/BotanicGarden).
  - The old OneDrive bag name was `1018_00_img10hz600p.bag` — [issue #17](https://github.com/robot-pesg/BotanicGarden/issues/17).
  - DL-VINS-Factory also states it used the provided 960x600 @ 10 Hz bags — [DL-VINS-Factory Table III](https://arxiv.org/abs/2607.01757).
- **Uncompressed: raw `sensor_msgs/Image`, not CompressedImage.**
  - The released bag-creator code reads the downsampled TIFs, takes every 4th 40 Hz timestamp (`down_sample_ratio: 4`), and writes `bgr8` colour and `mono8` gray `sensor_msgs/Image` with `header.frame_id` = topic name — [bag_creator_node.cpp](https://github.com/robot-pesg/BotanicGarden/blob/main/rosbag_tools/src/bag_creator/src/bag_creator_node.cpp); [settings_for_creator.yaml](https://github.com/robot-pesg/BotanicGarden/blob/main/rosbag_tools/src/bag_creator/config/settings_for_creator.yaml).
  - Size confirmation (computed locally): for 1005-00, VLIO − LIO = 26.023 GB. This equals 5,647 x (2 x 960·600·3 + 2 x 960·600) bytes, against 5,646 frames expected from the repo's timestamp list. The same arithmetic matches images/16 to within ±3 frames for all 7 sample bags.
  - So each bag carries 4 equal-length uncompressed 960x600 streams at 10 Hz.
  - Colour is `bgr8` (OpenCV order), and DALSA C1930 colour is debayered.
- **Image timing:**
  - 40 Hz hardware trigger, in phase with the 1 Hz PPS that also syncs the LiDARs.
  - The image stamp is the trigger stamp plus half the exposure.
  - UTC is set once per collection day — [Paper v2 §II-C](https://arxiv.org/abs/2306.14137).
  - At 10 Hz the bag keeps every 4th 40 Hz frame.
  - The owner suggests pairing images with the nearest GT pose within 50 ms — [issue #12](https://github.com/robot-pesg/BotanicGarden/issues/12).
- **Open question:** issue #24 says colour is "lower/uneven rate than grayscale" in 1005_00 and 1008_03. It is unanswered — [issue #24](https://github.com/robot-pesg/BotanicGarden/issues/24). The size arithmetic above argues against missing colour frames; check stamp spacing after download.

---

## 5. Camera hardware and calibration (left RGB = "rgb0")

### 5.1 Hardware
- **Camera:** DALSA C1930 colour (and M1930 gray) stereo; global shutter; 1920x1200 @ 40 Hz; 2/3" ONSemi PYTHON 2000 sensor with 4.8 µm pixels; GigE with external trigger; quoted FoV 71°x56° — [README](https://github.com/robot-pesg/BotanicGarden); [Paper v2 §II-B](https://arxiv.org/abs/2306.14137).
- **Lens:** Ricoh CC0614A, 6 mm, F1.4, "adjusted to 5-10m clear view". The far field may therefore be slightly soft (inferred) — [Paper v2 §II-B](https://arxiv.org/abs/2306.14137).
- **Filter:** custom 400-650 nm IR-cut filter, because the sensor has a strong IR response.
- **Stereo baseline:** about 255 mm. `T_rgb0_rgb1` x = 0.2537 m — [calib_chain](https://github.com/robot-pesg/BotanicGarden/blob/main/calib/extrinsics/calib_chain.yaml).
- **Camera height:** about 0.99 m above ground. `T_rgb0_gnd` puts the ground origin at y = +0.987 m in the camera frame (y down); `T_xsens_ground` z = −0.995 vs `T_xsens_rgb0` z = −0.009 — [calib_chain](https://github.com/robot-pesg/BotanicGarden/blob/main/calib/extrinsics/calib_chain.yaml).
- **Intrinsics model:** pinhole plus radial k1, k2 (p1 = p2 = 0), MATLAB toolbox, under 0.1 px mean reprojection error — [Paper v2 §II-D](https://arxiv.org/abs/2306.14137).

### 5.2 Intrinsics — repo `calib/camera_intrinsics/` ([folder](https://github.com/robot-pesg/BotanicGarden/tree/main/calib/camera_intrinsics))

| File | W x H | fx | fy | cx | cy | k1 | k2 | p1, p2 |
|---|---|---|---|---|---|---|---|---|
| [dalsa_rgb0.yaml](https://github.com/robot-pesg/BotanicGarden/blob/main/calib/camera_intrinsics/dalsa_rgb0.yaml) | 1920x1200 | 1285.037489588135 | 1282.905320971802 | 921.9275250487939 | 615.7833724677270 | −0.063225205921112 | 0.100254763768352 | 0, 0 |
| [**dalsa_rgb0_down.yaml**](https://github.com/robot-pesg/BotanicGarden/blob/main/calib/camera_intrinsics/dalsa_rgb0_down.yaml) (use for bag images) | **960x600** | 642.9165664800531 | 641.9171825800378 | 460.1840658156501 | 308.5846449100310 | −0.060164620903866 | 0.094005180631043 | 0, 0 |
| [dalsa_rgb1_down.yaml](https://github.com/robot-pesg/BotanicGarden/blob/main/calib/camera_intrinsics/dalsa_rgb1_down.yaml) (right RGB) | 960x600 | 644.4385505412966 | 643.5879520187435 | 455.1775919513420 | 304.1616226347153 | −0.057705696896734 | 0.086955444511364 | 0, 0 |

- `_down` is a separate calibration, not an exact halving of the full-resolution file. Half of full-res gives fx 642.52 and cx 460.96, against 642.92 and 460.18 in `_down` (computed locally). Use `_down` for the 10 Hz bag images.
- Field of view at 960x600 from `_down` is about 73.5° x 50.1° (computed locally).
- **Caution:** the repo's [LVI-SAM config](https://github.com/robot-pesg/BotanicGarden/blob/main/config/LVI-SAM/BGarden_camera.yaml) subscribes to `/dalsa_rgb/left/image_raw` but pastes the **rgb1_down** (right-camera) intrinsics. The [R3LIVE config](https://github.com/robot-pesg/BotanicGarden/blob/main/config/R3LIVE/bgarden_config.yaml) uses rgb0_down. Do not copy LVI-SAM's numbers.

### 5.3 Extrinsics camera ↔ VLP16 (GT frame) — [calib_chain](https://github.com/robot-pesg/BotanicGarden/blob/main/calib/extrinsics/calib_chain.yaml)

- **Convention:** `T_a_b` is frame b expressed in frame a, i.e. `P_a = T_a_b · P_b` (maintainer reply in [issue #16](https://github.com/robot-pesg/BotanicGarden/issues/16)).
- `T_rgb0_vlp16` ("VLP16 in RGB0 coordinates"):
  ```
  [ 0.0238743541600432, -0.999707744440396,  0.00360642510766516,  0.138922870923538,
   -0.00736968896588375,-0.00378431903190059,-0.999965147452649,   -0.177101909101325,
    0.999687515506770,   0.0238486947027063, -0.00745791352160211, -0.126685267545513,
    0, 0, 0, 1 ]
  ```
- Inverse, needed to turn GT (VLP16 poses) into camera poses: `T_W_rgb0 = T_W_vlp16 · T_vlp16_rgb0` (computed locally):
  ```
  T_vlp16_rgb0 = [ 0.023876, -0.007370,  0.999688,  0.122024,
                  -0.999709, -0.003783,  0.023847,  0.141233,
                   0.003607, -0.999966, -0.007458, -0.178542,
                   0, 0, 0, 1 ]   # lever arm |t| = 0.258 m
  ```
- **Chain check:** `inv(T_xsens_rgb0) · T_xsens_vlp16` reproduces `T_rgb0_vlp16` exactly (rotation difference 0°, translation difference about 3e-16 m; computed locally).
- **Other entries in the same file:**
  - `T_xsens_rgb0` (translation [0.1838, 0.1479, −0.0087])
  - `T_xsens_vlp16` (translation [0.0585, 0.0084, 0.1689])
  - `T_rgb0_livox`, `T_rgb0_rgb1`, `T_gray0_rgb0`, `T_rgb0_gnd`
- **How camera-LiDAR extrinsics were calibrated:** with the left RGB as the centre, via checkerboard 3D reconstruction ICP-registered to AVIA (9.1 mm std); VLP16 refined by scan registration to AVIA — [Paper v2 §II-D](https://arxiv.org/abs/2306.14137).
- **Sequence-to-sequence transforms** (`T_1008_01_<seq>`, for the public sequences) were added 2025-09-14 — [seq_extrinsics.yaml](https://github.com/robot-pesg/BotanicGarden/blob/main/calib/extrinsics/seq_extrinsics.yaml).

---

## 6. Ground truth

- **Method:**
  - Leica RTC360 TLS map: 515 + 400 scans, 48,000 m², 11 mm overall accuracy.
  - VLP16 map-based localisation: global initialiser, then VIO pre-registration, then point-to-plane ICP. Human-monitored at slowed playback.
  - Leica MS60 check on 32 stationary points: 0.6 cm (normal vegetation) and 2.3 cm (dense vegetation). Described as "cm-level" even at up to 15 cm per frame motion.
  - [Paper v2 §III-F/G](https://arxiv.org/abs/2306.14137)
- **Frame:**
  - "GT poses are tracking the VLP16 frame, so you must transform your poses to VLP16 side by hand-eye formula AX=XB" — [README Evaluation](https://github.com/robot-pesg/BotanicGarden).
  - The maintainer confirms pure-vision ORB-SLAM3 output (RGB0 frame: x right, y down, z forward) must be transformed; IMU-frame output is roughly aligned in rotation with VLP16 — [issue #15](https://github.com/robot-pesg/BotanicGarden/issues/15).
- **Rate:** likely one pose per VLP16 scan, i.e. about 10 Hz (inferred from the method, the "scans" counts and [issue #20](https://github.com/robot-pesg/BotanicGarden/issues/20)). Not stated explicitly.
- **Format and versions:**
  - **SciData V2** ([kfjy8-ex881](https://scidata.sjtu.edu.cn/records/kfjy8-ex881)):
    - `GT_pose_qnew.zip` holds `gt_<seq>_qnew.bag` for the 7 samples, topic `/gt_poses` (PoseStamped).
    - V2 changelog: "Ground truth poses correction of quaternion from 'wxyz' to 'xyzw' order."
    - The qnew poses are in a **per-sequence local frame** (first pose = identity) — [issue #21](https://github.com/robot-pesg/BotanicGarden/issues/21). The maintainer's answer is the seq-to-seq extrinsics.
  - **SciData V1** ([7a5e2-w1x35](https://scidata.sjtu.edu.cn/records/7a5e2-w1x35)): `GT_pose.zip` (`gt_<seq>.bag`). Per issue #21 these were in the global map frame, but they predate the quaternion fix. Avoid them.
  - **README** says GT is "in TUM format (timestamp, x y z, qx qy qz qw)". In practice it is shipped as a bag; convert with `evo_traj bag <gt.bag> /gt_poses --save_as_tum`. A 2024-06-01 commit was titled "evo tool can recognize gt-pose rosbag" — [README](https://github.com/robot-pesg/BotanicGarden); [issue #20](https://github.com/robot-pesg/BotanicGarden/issues/20); [commit 045e8bd](https://github.com/robot-pesg/BotanicGarden/commit/045e8bd).
  - **OneDrive per-sequence GT links:** file names and format not visible without login (unverified). GT for 1005-05, 1006-03 and 1008-01 was corrected on 2024-06-01 — [commit b048dd2](https://github.com/robot-pesg/BotanicGarden/commit/b048dd2).
- **Known defects:**
  - 1006-01 has one NaN pose (drop it) — [issue #20](https://github.com/robot-pesg/BotanicGarden/issues/20).
  - The 1018-00 bag has streams starting and ending at different times — [issue #17](https://github.com/robot-pesg/BotanicGarden/issues/17).
- **Repo GT folder:** the `GT_traj/` folder contains only PNG plots. Despite the README wording ("All the 33 trajectories can be found in GT_traj"), there are no pose files — [repo tree](https://github.com/robot-pesg/BotanicGarden/tree/main/GT_traj).
- **Which sequences have public GT:** only the 10 public sequences. The other 23 need an application.

---

## 7. Published per-sequence SLAM results

### 7.1 BotanicGarden paper, Table III (single runs; RPE % / ATE m) — [Paper v2](https://arxiv.org/abs/2306.14137)

- X = tracking lost ≥20 % of the duration; N = no loop closure detected; LC = loop detected and corrected.
- ORB3 and VINS-Mono are metric (stereo or inertial), not monocular-only.
- The README config files suggest the gray stereo pair was used for ORB3 and VINS (inferred, from [config/](https://github.com/robot-pesg/BotanicGarden/tree/main/config)). LVI-SAM uses the left RGB.

| Method | 1005-00 | 1005-01 | 1005-07 | 1006-01 | 1008-03 | 1018-00 | 1018-13 |
|---|---|---|---|---|---|---|---|
| ORB3 stereo | X / X | 5.586 / 5.933 N | X / X | 4.143 / 3.453 LC | 4.148 / 5.005 LC | 5.220 / 1.466 N | 5.303 / 2.818 N |
| ORB3 stereo-IMU | 4.386 / 5.511 N | 4.808 / 5.376 N | 4.771 / 5.283 N | 3.733 / 3.150 LC | 3.853 / 4.311 LC | 4.118 / 1.116 LC | 4.238 / 1.257 N |
| VINS-Mono | 3.403 / 8.617 N | 2.383 / 4.029 N | 3.694 / 7.819 N | 3.101 / 2.318 LC | 3.475 / 3.620 LC | 3.859 / 1.767 N | 5.588 / 2.967 N |
| LOAM (VLP16) | 1.993 / 3.744 | 2.589 / 5.624 | 2.293 / 3.253 | 2.188 / 2.553 | 2.046 / 2.994 | 2.530 / 0.523 | 2.441 / 1.330 |
| Fast-LIO2 (AVIA) | 1.827 / 2.305 | 1.870 / 2.470 | 2.349 / 4.438 | 6.573 / 39.733 | 2.404 / 4.019 | 2.770 / 2.154 | 2.562 / 2.390 |
| LVI-SAM | 1.899 / 2.774 | 2.033 / 2.640 | 2.295 / 3.232 | 2.004 / 1.700 | 1.799 / 1.798 | 2.595 / 0.700 | 2.565 / 1.061 |
| R3LIVE | 1.924 / 3.300 | 1.907 / 2.259 | 2.197 / 3.799 | 2.192 / 7.051 | 2.077 / 2.776 | 2.462 / 0.875 | 2.779 / 1.318 |

- RPE segment length is 100 m for sequences over 300 m and 20 m for shorter ones. Average-RPE leaderboard: LVI-SAM 2.170 %, R3LIVE 2.220 %, LOAM 2.297 %, Fast-LIO2 2.908 %, VINS-Mono 3.643 %, ORB3 stereo-IMU 4.272 %, ORB3 stereo 4.880 % — [leaderboard](https://github.com/robot-pesg/BotanicGarden/blob/main/leaderboard/README.md).
- The text says visual loop detection succeeded in "8/21" tests. Table III shows LC in 7 of 21 visual cells (computed locally).
- RPE is "5-10 times larger than KITTI leaderboard", and most methods show large Z error — [Paper v2 §IV](https://arxiv.org/abs/2306.14137).

### 7.2 DL-VINS-Factory (arXiv 2607.01757, 2026)
Uses the 960x600 @ 10 Hz bags; ATE RMSE in m, odometry / loop-closed; x86. The alignment method is not stated — [DL-VINS-Factory Tables XI-XII](https://arxiv.org/abs/2607.01757).

**Mono-inertial, RGB camera:**

| Method | 1005-00 | 1005-01 | 1005-07 | 1006-01 | 1008-03 | 1018-00 | 1018-13 |
|---|---|---|---|---|---|---|---|
| VINS-Fusion | 0.906 | 1.275 | 1.884 | 1.369 / 1.407 | 1.456 | 0.786 | 1.419 |
| GFTT (LK) | 1.110 / 1.102 | 1.004 / 0.974 | 1.444 / 1.374 | 1.511 / 0.943 | 1.595 / 1.570 | 0.673 / 0.636 | 1.065 |
| SuperPoint (LK) | 0.806 / 0.795 | 1.331 / 1.197 | 1.274 / 1.191 | 0.930 / 0.335 | 1.350 / 1.315 | 0.442 / 0.415 | 0.648 / 0.619 |
| RaCo (LK), best | 0.553 / 0.565 | 0.728 / 0.685 | 1.032 / 0.970 | 0.868 / 0.441 | 1.156 / 1.140 | 0.578 / 0.538 | 0.452 / 0.430 |
| OKVIS2 | 2.141 / 2.154 | 3.713 / 3.770 | 4.875 / 4.558 | 4.067 / 5.800 | 3.043 / 4.683 | 1.746 / 1.025 | 5.698 / 4.359 |

**Mono-inertial, gray camera:**

| Method | 1005-00 | 1005-01 | 1005-07 | 1006-01 | 1008-03 | 1018-00 | 1018-13 |
|---|---|---|---|---|---|---|---|
| VINS-Fusion | 1.338 | 1.134 | 2.117 | 1.189 / 1.020 | failed | 0.622 | 1.368 |
| OKVIS2 | 5.650 / 8.314 | 2.523 / 1.700 | 15.744 / 21.378 | 6.901 / 2.019 | 8.151 / 6.288 | 0.710 / 1.159 | 5.561 / 4.713 |

Notes:
- These numbers are about 2-10x lower than the original paper's VINS-Mono numbers on the same sequences (e.g. 1005-00: 8.617 m vs 0.906 m; 1018-00: 1.767 m vs 0.786 m; computed locally). GT version and alignment probably differ, so the two tables are not directly comparable.
- Only 19-25 % of loop-closure runs improved, "mostly non-revisiting forest trails". AnyLoc verified only 1.4 % of keyframe queries.

### 7.3 Not found
- No published **monocular-only** (no IMU) results.
- No DROID-SLAM, DPVO, MASt3R-SLAM, VGGT-SLAM or HI-SLAM2 results on BotanicGarden.
- No results at all for 1005-05, 1006-03 or 1008-01.
- Searches run on 2026-11-21 (web search "BotanicGarden DROID-SLAM / DPVO / MASt3R-SLAM monocular").
- A 2026 LIO paper evaluates request-only sequences 1018-00 to 1018-06 — [arXiv 2604.15864](https://arxiv.org/abs/2604.15864).

---

## 8. Licence and access restrictions

- **No dataset licence is published.**
  - There is no LICENSE file at the repo root, and the GitHub API reports `license: null`. The only LICENSE file is MIT, for the third-party labelme tooling in `semantic_tools/`.
  - README: "This dataset is provided for academic purposes."
  - An open question about the licence and redistribution (Nov 2024) has had no answer — [README](https://github.com/robot-pesg/BotanicGarden); [issue #9](https://github.com/robot-pesg/BotanicGarden/issues/9).
  - The SciData record has no rights field — [SciData V2 API](https://scidata.sjtu.edu.cn/api/records/kfjy8-ex881).
  - The paper PDF is © IEEE, which is not a data licence.
- **Access to the 10 public sequences:**
  - No registration.
  - SciData is anonymous direct HTTP (verified by HEAD).
  - Baidu links carry their share code in the URL (`pwd=7t4a` / `SJTU` / `sjtu`). Baidu generally wants an account and its client for large files (general knowledge, unverified).
  - OneDrive redirected automated requests to a Microsoft login page.
- **Other 23 sequences, the full semantic annotations and the GT map:**
  - Request them with the application forms ([Sequence-and-Semantics](https://github.com/robot-pesg/BotanicGarden/blob/main/application_forms/BGarden-Application-Form-Sequence-And-Semantics.docx), [GT-map](https://github.com/robot-pesg/BotanicGarden/blob/main/application_forms/BGarden-Application-Form-GTMap.docx)) or by email to the first author — [README](https://github.com/robot-pesg/BotanicGarden); [SciData V2](https://scidata.sjtu.edu.cn/records/kfjy8-ex881).
  - The GT-map download request has been open since Jan 2024 — [issue #3](https://github.com/robot-pesg/BotanicGarden/issues/3).

---

## 9. Discrepancies and caveats found

- **Lengths and durations differ between paper versions.**
  - Paper v1 Table III (and a hidden comment in the README) gives distances of 598.46 / 477.92 / 587.52 / 761.41 / 747.26 / 114.12 / 199.93 m, and 194.36 s for 1018-13.
  - Paper v2 and all_traj.png give 601.60 / 479.73 / 591.04 / 765.80 / 750.09 / 115.24 / 201.23 m, and 195.37 s.
  - [Paper v1](https://arxiv.org/abs/2306.14137v1); [Paper v2](https://arxiv.org/abs/2306.14137); [README source](https://raw.githubusercontent.com/robot-pesg/BotanicGarden/main/README.md).
- **The stated duration is not the camera span.** It is longer, most of all for 1018-00 (96 of 131 s) — see §1.
- **The README "Size/GB" is not the bag you download.** See §3.3.
- **LVI-SAM config intrinsics mismatch.** See §5.2.

---

## 10. Fit for ada-slam (HI-SLAM2, loop closure off, daytime, ≤18k frames, few hundred m to 2 km)

**Pros**
- Vegetated, unfamiliar terrain (woods, pond banks, stone trails, lawns), which differs from VGGT's likely training data (inferred).
- Daytime only.
- Global shutter.
- About 1 m/s, so about 10-13 cm per frame at 10 Hz (computed locally).
- cm-level GT.
- Sequences are short enough in frames (≤7k at 10 Hz).

**Cons**
- No public sequence exceeds 856 m.
- Every public route is a designed loop, with 1-5 self-intersections and end-at-start.
- The camera is focused for 5-10 m.
- The sky is often blown out in the sample frames.
- Bags are large and unsplit: about 30-37 GiB per long sequence for one RGB stream.

**Suggested order**
1. **1018-00** (5.4 GiB) or **1018-13** (8.8 GiB) as a pipeline and calibration smoke test (GT frame transform, bgr8 → RGB, `_down` intrinsics).
2. **1006-01** (765.8 m, 40.2 GB, SciData), **1005-07** (591 m, single big lap, hardest for stereo ORB3), **1005-00** (601.6 m, lasso).
3. **1008-01** (855.9 m, longest; OneDrive/Baidu only, GT OneDrive only) and **1008-03** (750 m, most crossings).
4. **1005-01** (480 m), **1005-05** (567 m), **1006-03** (686 m, most retracing): lower priority.

---

## Appendix A — all 33 sequences

- Data from the repo's statistics image [all_traj.png](https://github.com/robot-pesg/BotanicGarden/blob/main/pics/all_traj/all_traj.png). The transcription was checked against the image's SUM row: 33 sequences, 153,710 scans, 17,094.516 m, 15,499.902 s, 2,324,612 images, 83 intersections — all match.
- Sequence IDs are assigned in chronological order within each day. The 7 samples match Paper v2 Table III exactly.
- Columns after "Intersections" are computed locally.

| Seq | Public | Start (CST) | End | Length m | Duration s | m/s | Scans | Images (4 cams) | Frames/cam @40 Hz | Frames/cam @10 Hz | Camera span s | Intersections |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1005-00 | yes | 10-05 13:38 | 13:48 | 601.6 | 583.8 | 1.03 | 5789 | 90336 | 22584 | 5646 | 565 | 1 |
| 1005-01 | yes | 10-05 13:54 | 14:01 | 479.7 | 458.9 | 1.05 | 4551 | 69220 | 17305 | 4326 | 433 | 1 |
| 1005-02 | request | 10-05 14:06 | 14:16 | 649.3 | 626.7 | 1.04 | 6215 | 97244 | 24311 | 6078 | 608 | 4 |
| 1005-03 | request | 10-05 14:20 | 14:32 | 727.3 | 730.8 | 1.00 | 7247 | 114360 | 28590 | 7148 | 715 | 3 |
| 1005-04 | request | 10-05 14:39 | 14:50 | 580.5 | 625.4 | 0.93 | 6202 | 97924 | 24481 | 6120 | 612 | 1 |
| 1005-05 | yes | 10-05 14:53 | 15:03 | 566.8 | 619.4 | 0.92 | 6142 | 94140 | 23535 | 5884 | 588 | 2 |
| 1005-06 | request | 10-05 15:05 | 15:16 | 594.8 | 660.7 | 0.90 | 6552 | 103064 | 25766 | 6442 | 644 | 3 |
| 1005-07 | yes | 10-05 15:22 | 15:31 | 591.0 | 541.5 | 1.09 | 5370 | 82944 | 20736 | 5184 | 518 | 1 |
| 1006-00 | request | 10-06 10:24 | 10:38 | 868.5 | 817.3 | 1.06 | 8104 | 125292 | 31323 | 7831 | 783 | 5 |
| 1006-01 | yes | 10-06 10:41 | 10:53 | 765.8 | 738.7 | 1.04 | 7325 | 111636 | 27909 | 6977 | 698 | 3 |
| 1006-02 | request | 10-06 10:55 | 11:12 | 1131.4 | 1026.8 | 1.10 | 10181 | 157780 | 39445 | 9861 | 986 | 4 |
| 1006-03 | yes | 10-06 11:15 | 11:25 | 686.2 | 599.7 | 1.14 | 5947 | 88640 | 22160 | 5540 | 554 | 4 |
| 1006-04 | request | 10-06 11:27 | 11:37 | 789.7 | 611.8 | 1.29 | 6067 | 96000 | 24000 | 6000 | 600 | 1 |
| 1006-05 | request | 10-06 14:20 | 14:27 | 450.1 | 395.8 | 1.14 | 3925 | 57708 | 14427 | 3607 | 361 | 5 |
| 1006-06 | request | 10-06 14:29 | 14:42 | 972.0 | 783.3 | 1.24 | 7767 | 120448 | 30112 | 7528 | 753 | 9 |
| 1008-00 | request | 10-08 12:07 | 12:18 | 871.8 | 687.0 | 1.27 | 6812 | 105216 | 26304 | 6576 | 658 | 5 |
| 1008-01 | yes | 10-08 12:21 | 12:32 | 855.9 | 671.7 | 1.27 | 6661 | 103388 | 25847 | 6462 | 646 | 4 |
| 1008-02 | request | 10-08 12:35 | 12:47 | 911.9 | 725.9 | 1.26 | 7198 | 112392 | 28098 | 7024 | 702 | 4 |
| 1008-03 | yes | 10-08 13:04 | 13:14 | 750.1 | 620.3 | 1.21 | 6151 | 95688 | 23922 | 5980 | 598 | 5 |
| 1018-00 | yes | 10-18 10:27 | 10:29 | 115.2 | 131.1 | 0.88 | 1301 | 15424 | 3856 | 964 | 96 | 1 |
| 1018-01 | request | 10-18 10:32 | 10:36 | 295.7 | 248.9 | 1.19 | 2469 | 34748 | 8687 | 2172 | 217 | 1 |
| 1018-02 | request | 10-18 10:39 | 10:44 | 282.0 | 267.2 | 1.06 | 2650 | 36632 | 9158 | 2290 | 229 | 3 |
| 1018-03 | request | 10-18 10:48 | 10:51 | 205.3 | 200.1 | 1.03 | 1985 | 27152 | 6788 | 1697 | 170 | 1 |
| 1018-04 | request | 10-18 11:03 | 11:07 | 273.1 | 234.3 | 1.17 | 2324 | 32328 | 8082 | 2020 | 202 | 1 |
| 1018-05 | request | 10-18 11:10 | 11:13 | 211.2 | 190.9 | 1.11 | 1894 | 25488 | 6372 | 1593 | 159 | 1 |
| 1018-06 | request | 10-18 11:16 | 11:19 | 214.1 | 193.2 | 1.11 | 1917 | 25800 | 6450 | 1612 | 161 | 1 |
| 1018-07 | request | 10-18 11:22 | 11:25 | 215.3 | 202.5 | 1.06 | 2009 | 27200 | 6800 | 1700 | 170 | 1 |
| 1018-08 | request | 10-18 11:28 | 11:33 | 292.0 | 261.5 | 1.12 | 2594 | 36028 | 9007 | 2252 | 225 | 1 |
| 1018-09 | request | 10-18 11:40 | 11:42 | 157.5 | 160.2 | 0.98 | 1589 | 21112 | 5278 | 1320 | 132 | 1 |
| 1018-10 | request | 10-18 11:46 | 11:50 | 273.4 | 238.4 | 1.15 | 2365 | 32096 | 8024 | 2006 | 201 | 2 |
| 1018-11 | request | 10-18 11:53 | 11:56 | 209.2 | 188.5 | 1.11 | 1870 | 25620 | 6405 | 1601 | 160 | 1 |
| 1018-12 | request | 10-18 11:58 | 12:02 | 304.6 | 262.0 | 1.16 | 2599 | 35976 | 8994 | 2248 | 225 | 2 |
| 1018-13 | yes | 10-18 12:16 | 12:19 | 201.2 | 195.4 | 1.03 | 1938 | 25588 | 6397 | 1599 | 160 | 1 |

## Appendix B — not verified (would need a download or login)

- Exact topic list, message counts and stamp regularity inside the VLIO bags. A `rosbag info` after download, or an HTTP-range probe of the bag index, would settle issue #24. No probe was done, per the no-download instruction.
- Contents and per-camera split of the OneDrive / Baidu "imagezip" folders, and their image format.
- Format of the OneDrive GT files (bag vs txt) and the GT pose rate.
- Per-sequence weather (sunny vs cloudy).
