# Car-driving datasets for monocular SLAM + online VGGT depth adaptation (KITTI alternatives, out of VGGT's training distribution)

Scope: car-mounted datasets only. Campus robots, off-road, agricultural and aerial platforms are covered elsewhere. Research date: 2026-11-20.
"Local" means it is on the shared TUM CVAI mirror `/storage/group/dataset_mirrors/01_incoming/` and I inspected it directly. The local numbers (route lengths, frame counts, resolutions, turn counts) were computed from the files on disk, and the computing script is in `/tmp/treh_dsres_scripts/turns.py`.

Turn metric used below (my own, rough): "corners60" counts places where the net heading change over a 30 m arc-length window is at least 60 deg, with 60 m between counts. "revisit_frac" is the fraction of trajectory samples that lie within 10 m of a point visited more than 300 m earlier along the path. A high value means dense revisits or loops.

## Q1. Which driving datasets meet the hard requirements, and how visually different are they from KITTI / Virtual KITTI?

### Takeaway
About 10 car datasets meet the hard requirements: monocular RGB or grayscale video at 10 Hz or more, known intrinsics, accurate 6-DoF or position GT, and multi-km routes. The strongest are 4Seasons, Boreas, Oxford RobotCar with the RTK release, Brno Urban, the ViViD++ driving sequences, UrbanNav-HK, ZOD Drives, NSAVP and Ford AV. KITTI-360 also qualifies but is in-domain, so it works only as a control. Visual distance from Virtual KITTI comes mainly from the sensor and the conditions, not the region:
- sensor: monochrome 4Seasons, CCD Bumblebee RobotCar, 120 deg fisheye ZOD, H.265-compressed Brno;
- conditions: snow in Boreas, 4Seasons and RobotCar, and the dense urban canyons of Hong Kong and Seoul.

Region alone is a weak lever, because VGGT's training mix includes the Mapillary Planet-Scale Depth set of street-level images from all continents (see Q2).

### Cited Findings

**KITTI-360 (2020/2022, LOCAL, in-domain control)**
- Karlsruhe. 73.7 km of driving, about 320k images and 100k laser scans. Sensors: one 90 deg perspective stereo pair with a 60 cm baseline, two 180 deg fisheyes, a Velodyne HDL-64E and a SICK pushbroom scanner. Poses come from an IMU/GPS (OXTS) system, with code to convert them to 6-DoF poses. Licence CC BY-NC-SA 3.0, registration required — [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/)
- Local mirror: `data_poses` has 11 sequences. Lengths from `poses.txt`: 0000 8.39 km, 0002 15.30, 0003 1.38, 0004 9.95, 0005 4.67, 0006 7.95, 0007 4.89, 0008 7.13, 0009 10.57, 0010 3.34, 0018 3.07 km. `data_2d_raw` holds only 9 of them (0008 and 0018 are missing), as `data_rect` plus a downscaled `data_192x640` copy — [local mirror](/storage/group/dataset_mirrors/01_incoming/kitti_360/KITTI-360/)
- Local turn statistics: 3.8–5.5 corners60/km on the long sequences, revisit_frac 0.14–0.34. 0007 has no corners (highway-like); 0003 and 0010 are short or have few turns — computed from local `poses.txt`

**Oxford RobotCar plus the RTK ground-truth release (2017 dataset; RTK release 2020; LOCAL, low-res copy)**
- More than 100 traversals of a 10 km route through Oxford, UK, over 1000 km in total. The RTK release covers 72 traversals (about 650 km): 80 were processed, 7 RobotCar-Seasons runs are withheld. GT is post-processed NovAtel SPAN-CPT GNSS/INS with a static base station 8.2 km away, delivered at 10 Hz. Typical error is under 15 cm in latitude/longitude and under 25 cm in altitude; orientation error is under 0.01 deg in pitch/roll and under 0.1 deg in yaw — [Maddern et al. 2020, RTK GT](https://arxiv.org/pdf/2002.10152)
- Mirror README: "Not all sequences are included (primarily the ones with 'good' GPS)". Images are "downscaled x 0.25, they are not undistorted … Hood is not removed" — [local README](/storage/group/dataset_mirrors/01_incoming/Oxford_RobotCar/00_README.txt)
- What is on disk:
  - 71 `rtk/` traversals and 57 `image/` traversals; 43 have both.
  - Images are 320x240 RGB PNG at about 16 Hz (2014-11-11: 28,134 frames over 31 min).
  - Full traversals are 8.6–9.8 km and 31–56 min.
  - Some `rtk.csv` files contain corrupted jumps (2015-02-06 gives "49.9 km in 2.4 min", 2015-08-18 gives "1590 km") and must be filtered.
  - Source: computed from [local mirror](/storage/group/dataset_mirrors/01_incoming/Oxford_RobotCar/)
- Local turn statistics on 6 full traversals: 31–34 corners60 per about 9 km (3.5–3.8/km). revisit_frac is 0.20, and start and end are 4–58 m apart, so each traversal is one big city loop that partly overlaps itself — computed from local `rtk.csv`
- A third copy of RobotCar (`/RobotCar/`) on the mirror holds the RobotCar-Seasons-style correspondence data, not sequences — [local mirror](/storage/group/dataset_mirrors/01_incoming/RobotCar/)

**Oxford Radar RobotCar (2019/2020, LOCAL, full-res)**
- More than 280 km of new data on the same Oxford route — [Maddern et al. 2020](https://arxiv.org/pdf/2002.10152)
- Local mirror: 32 sequences ("radar-oxford-10k"), each with Bumblebee XB3 stereo (left/centre/right), Velodyne HDL-32E left, LMS front, GPS/INS (`gps/ins.csv`) and VO (`vo/vo.csv`) — [local README](/storage/group/dataset_mirrors/01_incoming/oxford-radar-robotcar-dataset/00_README.txt)
- Example sequence 2019-01-10-11-46-21:
  - centre images are full resolution, 1280x960, single-channel raw Bayer (SDK demosaicing needed);
  - 35,527 frames over 37 min, so about 16 Hz;
  - the INS track is 9.07 km;
  - the INS status includes `INS_BAD_GPS_AGREEMENT`, so this INS is not RTK-grade.
  - Source: computed from [local mirror](/storage/group/dataset_mirrors/01_incoming/oxford-radar-robotcar-dataset/)

**4Seasons (2020 dataset; IJCV benchmark 2023; TUM CVG / Artisense; NOT local)**
- More than 350 km of recordings in nine environments, ranging from a multi-level parking garage and urban areas with tunnels to countryside and highway, by day and by night. Reference poses with "up-to centimeter accuracy" come from fusing direct stereo VIO with RTK-GNSS — [4Seasons paper](https://arxiv.org/pdf/2009.06364)
- Sensor:
  - Two monochrome global-shutter Basler acA2040-35gm cameras (stereo baseline 30 cm) with 3.5 mm lenses.
  - Recorded at 30 fps, binned x2 and cropped to 800x400 (about 77 deg x 43 deg FoV).
  - IMU at 2000 Hz; Septentrio mosaic-X5 RTK receiver (up to 6 mm horizontal).
  - A custom auto-exposure keeps stereo exposures equal, and per-frame exposure times are provided.
  - Source: [4Seasons paper](https://arxiv.org/pdf/2009.06364)
- GT caveat: "Only RTK-GNSS [fixed] poses are considered as accurate. For all poses, without corresponding RTK-GNSS measurement we do not guarantee a certain accuracy" (VIO drift is about 0.6 % of distance) — [4Seasons paper](https://arxiv.org/pdf/2009.06364)
- Routes: "complex trajectories, which include partially overlapping routes, and multiple loops within a sequence". The nine scenarios are industrial area, highway, local neighbourhood, ring road, countryside, suburban, inner city, monumental site and multi-level parking garage. Two example sequences are "more than 10 km and 6 km" — [4Seasons paper](https://arxiv.org/pdf/2009.06364)
- The benchmark release has 49 recordings: 30 train with GT, 19 test with GT withheld.
  - Office Loop 6/3, Highway 0/2, Neighborhood 7/2, Business Campus 3/1, Countryside 4/2, City Loop 3/2, Old Town 4/3, Maximilianeum 0/2, Parking Garage 3/2.
  - Conditions: sunny, cloudy, rain (Neighborhood 2020-10-07), snow (several), night (Old Town 2021-05-10).
  - Source: [4Seasons benchmark, IJCV](https://arxiv.org/html/2301.01147v2)

**Boreas (2022/2023, U. Toronto; NOT local)**
- Repeated driving over one year, Nov 2020 to Nov 2021, on the "Glen Shields route" in Toronto, plus some alternate routes. More than 350 km in total. Conditions tagged: sun, cloud, overcast, rain, snow on the ground, falling snow, night, dusk, construction — [Boreas paper](https://arxiv.org/pdf/2203.10168)
- Sensors and GT:
  - FLIR Blackfly S BFS-U3-51S5C colour camera, 2448x2048 (5 MP), 81 deg x 71 deg FoV, 10 Hz.
  - Velodyne Alpha Prime (128 beams, 10 Hz) and Navtech CIR304-H radar (4 Hz).
  - GT: Applanix POS LV 220 post-processed with RTX, "2-4 cm RTX accuracy (RMS)", 200 Hz.
  - Camera exposure events are hardware-timestamped by the Applanix, and `camera_poses.csv` is supplied per sequence.
  - Source: [Boreas paper](https://arxiv.org/pdf/2203.10168)
- Boreas-RT ("Road Trip", arXiv 2602.16870, 2026) is a newer all-route extension. It adds an Aeries II FMCW lidar and a DMU41 IMU and has odometry/localisation leaderboards — [pyboreas README](https://github.com/utiasASRL/pyboreas)

**Brno Urban Dataset (ICRA 2020, plus a Winter Extension in 2021; NOT local)**
- Brno, Czech Republic.
  - The tag tables sum to about 464 km and 13.7 h over 67–80 recordings, about 5.8 km per recording on average.
  - Environments: city, suburb, country, highway. Weather: sunny, cloudy, rain.
  - Times of day: morning to evening. No night tag is listed.
  - RGB cameras are 1920x1200 Imaging Source (70 deg front, 90 deg lateral), stored as H.265 MP4.
  - Velodyne HDL-32e; Trimble BX982 GNSS and Xsens MTi-G-710 IMU. Calibration is described as manual "best guess".
  - Source: [Brno GitHub](https://github.com/Robotics-BUT/Brno-Urban-Dataset)
- The RGB cameras run at 10 fps. The Trimble BX982 is a dual-antenna RTK receiver (heading estimation) at 20 Hz — [Winter Extension paper](https://arxiv.org/pdf/2106.02952). The ICRA paper calls it "differential RTK GNSS receiver with centimetre accuracy" — [Brno ICRA paper](https://arxiv.org/pdf/1909.06897)
- No explicit 6-DoF GT trajectory product is provided: GNSS poses and IMU orientation are given raw — [Brno GitHub](https://github.com/Robotics-BUT/Brno-Urban-Dataset)

**ViViD++ driving (2022, KAIST; LOCAL)**
- Sensors: RGB, thermal, event, depth and inertial, with handheld and driving rigs. GT is "from external positioning system and generated from SLAM". Website content is CC BY-SA 4.0 and code is MIT — [ViViD++ site](https://visibilitydataset.github.io/)
- Local `driving_full`: 8 sequences (campus/city × day1, day2, evening, night), original rosbags plus extracted images and lidar.
  - RGB images are 1280x1024 colour at about 30 Hz.
  - GT is `gpslist_enu.txt` with x, y, z and timestamp only (position only) at about 20 Hz.
  - Lengths: city_day1 9.18 km over 915 s; city_day2 9.29 km over 1219 s; campus_day1/day2 3.62 km.
  - Frame counts: city_day1 27,417; city_day2 36,541.
  - Source: computed from [local mirror](/storage/group/dataset_mirrors/01_incoming/vividpp/driving_full/)
- Local turn statistics: city has 7–8 corners60 per 9.2 km (0.8–0.9/km), so the roads are long and straight. Campus has 7–8 per 3.6 km. revisit_frac is 0.19 (city) and 0.30 (campus), and campus ends 5–7 m from its start — computed from local `gpslist_enu.txt`

**UrbanNav (2021–2022, PolyU; Hong Kong and Tokyo; NOT local)**
- Hong Kong sequences, all recorded with ZED2 stereo at 15 Hz with intrinsics provided:

  | Sequence | Length | Duration | Size |
  |---|---|---|---|
  | Medium-Urban-1 | 3.64 km | 785 s | 33.7 GB |
  | Deep-Urban-1 | 4.51 km | 1536 s | 63.9 GB |
  | Harsh-Urban-1 | 4.86 km | 3367 s | 147 GB |
  | Tunnel-1 | 3.15 km | 398 s | 17 GB |

  - HK GT is NovAtel SPAN-CPT plus Inertial Explorer, "RMSE 5 cm, 1 Hz". For Harsh-Urban-1, "Only part of GT is verified".
  - The Tokyo set (Odaiba, Shinjuku, more than 10 km, POS LV620 GT) has no camera listed.
  - Licence MIT; Dropbox and Baidu downloads.
  - Source: [UrbanNav GitHub](https://github.com/IPNL-POLYU/UrbanNavDataset)

**UrbanLoco (ICRA 2020, PolyU; San Francisco and Hong Kong; NOT local)**
- 13 trajectories, "over 40 km" in total; the paper's own table says 13.8 km, which conflicts. San Francisco has 6 cameras with 360 deg coverage; Hong Kong has only 1 camera, a fisheye sky camera. GT is NovAtel SPAN-CPT with RTK — [UrbanLoco paper](https://arxiv.org/pdf/1912.09513), [PolyU page](https://www.polyu.edu.hk/aae/ipn-lab/us/en/resources/urbanloco-dataset/)

**KAIST Complex Urban (IJRR 2019; Korea; NOT local)**
- Sequences urban00–urban39. Licence CC BY-NC-SA 4.0, non-commercial — [Complex Urban site](https://sites.google.com/view/complex-urban-dataset)
- Stereo pair: two FLIR FL3-U3-20E4C-C at 10 Hz, 1280x560, 8-bit Bayer, unrectified, lossless PNG. Scenes: metropolitan, residential, apartment complex, highway, tunnel, bridge. GT devices are VRS-RTK GPS and a 3-axis FOG. Because of high-rise occlusion, "it was impossible for VRS-GPS to calculate complete and accurate ground truth trajectories" — [SLAM dataset survey](https://arxiv.org/pdf/2102.04036). Another review lists 1600x1200, which conflicts — [driving datasets review](https://arxiv.org/pdf/1910.11968)
- The authors' format page says it is "not desirable to use baseline trajectory as the ground truth for mapping or localization benchmarking" — quoted via [search of Complex Urban format page](https://sites.google.com/view/complex-urban-dataset/format)

**Ford Multi-AV Seasonal (2020; Michigan; NOT local)**
- Collected 2017–18. Routes average 66 km and cover Detroit Airport, freeways, city centres, a university campus and suburbs. Sensors: 6 x 1.3 MP Point Grey cameras plus one 5 MP forward camera, 4 x HDL-32E and an Applanix POS-LV. Licence CC BY-NC-SA 4.0, ROS bags — [Ford AV paper](https://arxiv.org/abs/2003.07969)
- The 1.3 MP stereo and side cameras run at 15 Hz and the 5 MP centre camera at 6 Hz. Each log includes a "SLAM corrected ground truth pose" — [arXiv-vanity rendering of the Ford AV paper](https://www.arxiv-vanity.com/papers/2003.07969/)

**NSAVP (2024; U. Michigan / Ford; NOT local)**
- Ford Fusion with stereo thermal, stereo event, monochrome and RGB (FLIR BFS-PGE) cameras. GT is an Applanix POS LV 420 pose file per sequence. Lighting covers night, afternoon and sunset. Sequence R1_DA0 is an "8km route with many turns in a moderate density urban environment". It is about 172 GB in HDF5, and R1_FA0 is about 217 GB — [NSAVP paper](https://arxiv.org/pdf/2401.13853), [Deep Blue Data](https://deepblue.lib.umich.edu/data/concern/data_sets/736665352)

**Zenseact Open Dataset, ZOD (2023; 14 European countries; NOT local)**
- Collected over 2 years.
  - Frames: 100k images. Sequences: 1,473 clips of 20 s. Drives: 29 drives of "a few minutes" each.
  - Camera: one 120 deg fisheye RGB, 3848x2168, 10.1 Hz, JPG (PNG on request).
  - LiDAR: VLS128 and 2 x VLP16.
  - GT: OxTS at 100 Hz, 0.01 m position, 0.03 deg pitch/roll, 0.1 deg heading.
  - Licence CC BY-SA 4.0.
  - Source: [ZOD site](https://zod.zenseact.com/)

**FusionPortableV2 vehicle sequences (2024; Hong Kong; NOT local)**
- Eight vehicle sequences: campus00/01 (large-scale), street00 (dynamic), tunnel00, downhill00, highway00/01 (structureless) and multilayer00 (parking). Vehicle frame cameras cam00/cam01 are distributed as 7z rosbags — [FusionPortableV2 data page](https://fusionportable.github.io/dataset/fusionportable_v2_data/)
- "Groundtruth poses of all vehicle-related sequences are postprocessed: eliminate poses characterized by high uncertainty" — [FusionPortableV2 page](https://fusionportable.github.io/dataset/fusionportable_v2/)

**A2D2 (2020; Audi; LOCAL, but no usable GT)**
- 392,556 unlabelled sequential frames from three cities in southern Germany, with "several loops"; 6 cameras and 5 LiDARs; "data extracted from the automotive bus". The abstract says CC BY-ND 4.0, but the page badge links CC BY-NC-SA 4.0, which conflicts — [A2D2 paper](https://arxiv.org/abs/2004.06320)
- Local `A2D2_JPG/camera_lidar` holds the 3 sequential drives (20180810_150607, 20190401_121727, 20190401_145936), with front-left/front-right camera images only. No bus or GPS signals are on the mirror — [local mirror](/storage/group/dataset_mirrors/01_incoming/A2D2_JPG/camera_lidar/)

**Short-clip datasets (poor fit, noted for completeness)**
- nuScenes: 1000 scenes of 20 s each; cameras at 12 Hz, 1600x900 — [nuScenes paper](https://arxiv.org/pdf/1903.11027)
- Waymo Open: 1150 scenes of 20 s each — [Waymo paper](https://arxiv.org/pdf/1912.04838)
- Argoverse 2 sensor set: 1000 scenes of about 15 s, ring cameras at 20 Hz. A 2024 table gives 30 s and nine cameras instead, so the figures conflict — [search summary, AV2 papers](https://arxiv.org/pdf/2512.02448v2)
- NVIDIA PhysicalAI-Autonomous-Vehicles (release 25.10):
  - 1,700 h in 306,151 clips of 20 s, from 25 countries and more than 2,500 cities.
  - 7 cameras at 1080p and 30 fps (front wide 120 deg, front tele 30 deg, and others); 360 deg LiDAR on 298k clips.
  - Egomotion is given in a local frame and described as automatic "non-ground-truth machine labels".
  - Gated licence: internal AV development "using NVIDIA technology", no redistribution or derivatives, and it expires 12 months after download. Total size 133 TB.
  - Source: [HF dataset card](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)
- The local mirror folder contains only an incomplete HF cache (`.incomplete` and `clip_index.parquet.lock`), so the data is not actually available locally — [local mirror](/storage/group/dataset_mirrors/01_incoming/PhysicalAI-Autonomous-Vehicles/)
- CADC (Waterloo, winter): 75 sequences and "over 20 km" in total, so the sequences are short. A UW news item says 33 km of labelled driving, which conflicts. 8 Ximea cameras, VLP-32C, NovAtel OEM638 INSPVAX at 20 Hz — [CADC paper](https://arxiv.org/abs/2001.10117v3), [UW news](https://uwaterloo.ca/news/engineering-research/teaching-self-driving-cars-how-handle-worst-winter)

**Datasets that fail a hard requirement**
- DSEC (Zurich, event plus RGB, 20 Hz trigger): "does not provide GT poses". The project page says RTK GPS was recorded, and a 2024 survey says it is not public, so the sources conflict — [DSEC site](https://dsec.ifi.uzh.ch/), [event-stereo survey](https://arxiv.org/pdf/2409.17680)
- M3ED car sequences (Philadelphia):
  - GT pose is LiDAR-inertial odometry (FasterLIO) — [event-stereo survey](https://arxiv.org/pdf/2409.17680).
  - The outdoor driving totals about 110 min. Example test sequences are city_hall_day and city_hall_night, totalling 9 m 43 s, so they are short — [DELTA paper](https://arxiv.org/pdf/2505.02593).
- Ithaca365: 40 traversals of a 15 km loop (campus, downtown, highway, urban, residential, rural), using GPS/INS plus ICP. The GT is not explicitly a SLAM-grade product and the camera rate is undocumented ("coming soon") — [Ithaca365 site](https://ithaca365.mae.cornell.edu/), [paper](https://arxiv.org/abs/2208.01166)

**VGGT region coverage**
- VGGT's training mix includes "Mapillary [71]", whose reference is the Mapillary Planet-Scale Depth dataset — [VGGT paper](https://arxiv.org/html/2503.11651). MPSD has 750,000 street-level images with metric depth, "from all continents, recorded from many cameras and in varying imaging conditions" — [Mapillary blog](https://blog.mapillary.com/update/2020/08/20/planet-scale-depth-dataset.html). It covers 250 camera models — [LID workshop slides](https://lidchallenge.github.io/slides/lidworkshopcvpr-3.pdf)

### Inferences
- Region is not a strong out-of-distribution lever for VGGT: through MPSD it has seen street-level imagery from everywhere, taken with phones and dashcams. The levers that probably remain are:
  - sensor and photometric character: monochrome industrial camera (4Seasons), 2014-era CCD Bumblebee at 320x240 (local RobotCar), 120 deg fisheye (ZOD; needs undistort or crop for HI-SLAM2's pinhole model), heavy H.265 compression (Brno);
  - weather and season: snow, wet roads and low sun in Boreas, 4Seasons and RobotCar;
  - scene type: the dense urban canyons of HK UrbanNav and Seoul KAIST.
  - The other lever is long sequential video, which MPSD, as single images with SfM depth, does not provide in the same form.
- This is an inference: whether VGGT used Mapillary sequences multi-view is not stated in what I read.
- KITTI-360 shares city, car and sensor family with KITTI, and Virtual KITTI clones KITTI scenes. It should behave like KITTI 00, where adaptation gave no gain, so it is the right in-domain control. Its turn density (3.8–5.5 corners60/km) is in fact higher than RobotCar's.
- The ViViD++ city routes have few sharp corners (0.8–0.9/km), so they would test straight-road scale drift rather than the turn failure mode. RobotCar (about 3.7/km) and KITTI-360 are much turnier.
- For ATE, position-only GT is sufficient: Sim(3) alignment uses positions. So ViViD++ (position only) and Brno (GNSS position plus dual-antenna heading) are usable even without full 6-DoF products.

### Gaps
- Boreas Glen Shields route length per sequence and the number of sequences: not found in the paper text I extracted.
- 4Seasons per-sequence lengths are not tabulated in either paper; only "more than 10 km and 6 km" examples are given.
- KAIST Complex Urban per-sequence lengths: not retrieved.
- ViViD++ GT accuracy and whether orientation is provided: not found. The local files have position only.
- Ford AV camera resolution: 1.3 MP is confirmed, but the exact pixels were not found.
- UrbanNav ZED2 resolution: not stated on the page.
- FusionPortableV2 vehicle sequence lengths, camera resolution and GT source: not on the pages fetched.
- Ithaca365 camera fps: not found.
- Not researched because of time: Indian (IDD has no poses as far as I know, unverified), African and South American driving datasets with GT poses. One search found no Indian driving dataset with GNSS/INS GT trajectories. MAN TruckScenes (believed to be 20 s scenes, unverified), Shifts (motion prediction, no images, unverified), Rosario and MulRan are also unverified. MulRan appears in the Boreas comparison table without a camera entry (I believe it has no camera), unverified — [Boreas paper Table 1](https://arxiv.org/pdf/2203.10168).

## Q2. Which datasets appear in the training data of VGGT, Omnidata, DUSt3R/MASt3R, Depth Anything and UniDepth/Metric3D?

### Takeaway
VGGT's only driving data is Virtual KITTI, plus Mapillary MPSD street-level images. None of the candidate real driving datasets is in VGGT's list: KITTI-360, RobotCar, 4Seasons, Boreas, Brno, ViViD++, UrbanNav, ZOD, Ford, NSAVP. The other models differ:
- Waymo is in DUSt3R, MASt3R, UniDepth and Metric3D v2.
- A2D2 and Argoverse2 are in UniDepth, which makes A2D2 a poor out-of-distribution test for UniDepth-style priors.
- Depth Anything V2's student saw 8.2M BDD100K dashcam frames.

### Cited Findings
- VGGT training data: Co3Dv2, BlendMVS, DL3DV, MegaDepth, Kubric, WildRGB, ScanNet, HyperSim, Mapillary, Habitat, Replica, MVS-Synth, PointOdyssey, Virtual KITTI, Aria Synthetic Environments, Aria Digital Twin, and an Objaverse-like synthetic artist-asset set. No real KITTI or Waymo. VGGT is evaluated on no driving dataset — [VGGT paper](https://arxiv.org/html/2503.11651)
- Mapillary as used by VGGT is the Mapillary Planet-Scale Depth dataset: 750k street-level images, all continents, about 250 camera models — [VGGT paper refs](https://arxiv.org/html/2503.11651), [Mapillary blog](https://blog.mapillary.com/update/2020/08/20/planet-scale-depth-dataset.html), [LID slides](https://lidchallenge.github.io/slides/lidworkshopcvpr-3.pdf)
- Depth Anything V2:
  - Teacher is trained on synthetic data only: BlendedMVS 115K, Hypersim 60K, IRS 103K, TartanAir 306K, Virtual KITTI 2 20K.
  - Student is trained on about 62M pseudo-labelled real images: BDD100K 8.2M, Google Landmarks 4.1M, ImageNet-21K 13.1M, LSUN 9.8M, Objects365 1.7M, Open Images V7 7.8M, Places365 6.5M, SA-1B 11.1M.
  - Metric fine-tuning uses Hypersim for indoor and VKITTI 2 for outdoor.
  - Source: [Depth Anything V2](https://arxiv.org/html/2406.09414)
- UniDepth v1:
  - Training data: Argoverse2, Waymo, DrivingStereo, Cityscapes, BDD100K, Mapillary-PSD, A2D2, ScanNet, Taskonomy.
  - Zero-shot test sets: nuScenes, DDAD and KITTI, among others.
  - Source: [UniDepth](https://arxiv.org/html/2403.18913)
- Metric3D v2 uses more than 16M samples from 18 datasets, including DDAD, Argoverse2, Cityscapes, DSEC, Pandaset, Waymo, Lyft, Mapillary PSD, UASOL, Virtual KITTI and Matterport3D. A2D2 is not mentioned. The ConvNeXt subset adds DrivingStereo and DIML — [Metric3D v2 via search](https://arxiv.org/html/2404.15506v3)
- DUSt3R is trained on Habitat, MegaDepth, ARKitScenes, Static Scenes 3D, BlendedMVS, ScanNet++, CO3D-v2 and Waymo (8.5M pairs) — [DUSt3R](https://arxiv.org/pdf/2312.14132). MASt3R uses 14 datasets: the DUSt3R set plus Map-free, WildRgb, VirtualKitti, Unreal4K, TartanAir and an internal set — [MASt3R](https://arxiv.org/pdf/2406.09756)
- Omnidata (baseline prior): per the assignment brief, it is trained on the Omnidata starter dataset (Replica, Hypersim, Taskonomy, BlendedMVS, GSO, CLEVR and others), which is indoor or object-centric with no real driving data — [Omnidata paper](https://arxiv.org/abs/2110.04994). I did not re-verify this.

### Inferences
- For VGGT, every real car dataset in Q1 is "not seen" at the dataset level. Out-of-distribution distance is therefore a matter of degree:
  - KITTI-360 is closest, because Virtual KITTI clones KITTI and KITTI-360 is the same city and car family.
  - A2D2 and Brno (German and Czech roads) are next.
  - Then come RobotCar, 4Seasons (but monochrome), Boreas, ZOD and Ford.
  - Furthest are the Asian megacity canyons: UrbanNav-HK, KAIST and FusionPortable-HK.
- Omnidata has seen no outdoor driving at all, so every candidate is out-of-distribution for the baseline. That matches the project note that Omnidata's affine and disparity behaviour, not domain, dominates its ATE.
- If the write-up compares against other foundation priors, avoid Waymo and Argoverse2 (seen by DUSt3R, MASt3R, UniDepth and Metric3D), A2D2 (UniDepth) and DSEC (Metric3D).

### Gaps
- Whether VGGT used Mapillary images as multi-view sets, and from which regions: not described in the paper.
- Pi3, CUT3R, MapAnything and VGGT-variant training mixes: not checked.
- Whether any candidate (RobotCar, 4Seasons) is in MoGe-2 or Depth Pro training: not checked.

## Q3. Per-sequence route length, turns, loops, conditions and GT accuracy

### Takeaway
Long routes with many turns and accurate GT are best covered by:
- RobotCar: about 9 km, about 34 corners, one large self-overlapping loop, RTK under 15 cm;
- 4Seasons: multi-km, loops within sequences, cm-level where RTK is fixed;
- Boreas: repeated route, 2–4 cm RTX;
- Brno: about 5.8 km average, RTK cm;
- NSAVP: 8 km with many turns, Applanix.

KITTI-360 is long and turny but in-domain. ViViD++ city is long but has few turns. UrbanNav-HK has the most visually extreme domain but the weakest GT in its harsh sequences.

### Cited Findings

| Dataset | Typical sequence length | Turns / loops | Conditions | GT and accuracy |
|---|---|---|---|---|
| KITTI-360 (local) | 1.4–15.3 km; 11 sequences ([local](/storage/group/dataset_mirrors/01_incoming/kitti_360/KITTI-360/data_poses)) | 3.8–5.5 corners60/km; revisit 0.14–0.34 (computed) | Day, summer 2013, Karlsruhe ([KITTI-360](https://www.cvlibs.net/datasets/kitti-360/)) | OXTS plus localisation; accuracy not stated on page |
| Oxford RobotCar RTK (local) | 8.6–9.8 km, 31–56 min (computed from [local rtk](/storage/group/dataset_mirrors/01_incoming/Oxford_RobotCar/rtk)) | About 34 corners60 per traversal (3.7/km); revisit 0.20; closes at start (computed) | Year-round, illumination and weather variety ([RTK paper](https://arxiv.org/pdf/2002.10152)) | SPAN-CPT RTK, under 15 cm horizontal, under 25 cm vertical, 0.1 deg yaw ([RTK paper](https://arxiv.org/pdf/2002.10152)) |
| Oxford Radar RobotCar (local) | About 9 km (one checked: 9.07 km, 37 min) | Same Oxford route | Jan 2019 | INS (not RTK); `INS_BAD_GPS_AGREEMENT` present (computed) |
| 4Seasons | Multi-km; examples over 10 km and over 6 km ([paper](https://arxiv.org/pdf/2009.06364)) | "Multiple loops within a sequence", partially overlapping routes ([paper](https://arxiv.org/pdf/2009.06364)) | Sun, cloud, rain, snow, night; Mar 2020 – May 2021 ([benchmark](https://arxiv.org/html/2301.01147v2)) | VIO plus RTK pose graph, up to cm where RTK is fixed, no guarantee elsewhere ([paper](https://arxiv.org/pdf/2009.06364)) |
| Boreas | Glen Shields repeated route; length not retrieved | Repeated across sequences | Sun, rain, snow, falling snow, night, dusk ([paper](https://arxiv.org/pdf/2203.10168)) | Applanix POS LV 220 plus RTX, 2–4 cm RMS ([paper](https://arxiv.org/pdf/2203.10168)) |
| Brno Urban | About 5.8 km average ([GitHub](https://github.com/Robotics-BUT/Brno-Urban-Dataset)) | Not documented | Sunny, cloudy, rain; morning to evening; winter extension | Trimble BX982 dual-antenna RTK, "centimetre accuracy" ([ICRA](https://arxiv.org/pdf/1909.06897)) |
| ViViD++ (local) | City 9.2–9.3 km; campus 3.6 km (computed) | City 0.8–0.9 corners/km; campus about 2/km and closes at start (computed) | Day, evening, night variants ([local](/storage/group/dataset_mirrors/01_incoming/vividpp/driving_full)) | GPS ENU position only; accuracy unknown |
| UrbanNav-HK | 3.15–4.86 km ([GitHub](https://github.com/IPNL-POLYU/UrbanNavDataset)) | Not documented | Medium, deep and harsh urban canyons, tunnel | SPAN-CPT, "RMSE 5 cm" nominal at 1 Hz; Harsh-Urban "only part of GT verified" |
| NSAVP | R1 route 8 km, "many turns" ([Deep Blue](https://deepblue.lib.umich.edu/data/concern/data_sets/736665352)) | Many turns | Night, afternoon, sunset | Applanix POS LV 420 |
| Ford AV | Average route 66 km ([paper](https://arxiv.org/abs/2003.07969)) | Freeway, downtown, airport, campus | Seasonal 2017–18 | Applanix POS-LV, SLAM-corrected GT pose ([arXiv-vanity](https://www.arxiv-vanity.com/papers/2003.07969/)) |
| ZOD Drives | 29 drives of "a few minutes" ([ZOD](https://zod.zenseact.com/)) | Not documented | 14 countries over 2 years | OxTS, 0.01 m and 0.1 deg heading |

### Inferences
- RobotCar traversals are single large loops (start and end within about 50 m, revisit_frac 0.20). They should not trigger dense loop closures, but HI-SLAM2 may close the final loop. Run with loop closure disabled, or truncate before the closure, for comparability with the M2DGR settings.
- At 10 Hz and urban speeds (about 8–14 m/s), Boreas and Brno inter-frame baselines are 0.8–1.4 m, similar to KITTI at 10 Hz. 4Seasons (30 Hz) and ViViD++ (about 30 Hz) can be subsampled to match.
- The 4Seasons GT outside RTK-fixed stretches (parking garage, tunnels, old town canyons) is not guaranteed. Prefer the Office Loop, Neighborhood, Countryside and City Loop train sequences.

### Gaps
- Turn counts for 4Seasons, Boreas, Brno, UrbanNav, ZOD and Ford: would need their GT files.
- KITTI-360 OXTS-based accuracy: the KITTI-360 page does not state a number.

## Q4. Reported monocular VO/SLAM results on these datasets that show scale drift

### Takeaway
4Seasons has the clearest published monocular evidence of large scale drift. With scale alignment, DROID-SLAM's RTE averages 58 m and reaches 113.5 m on City Loop and 173.5 m on Countryside. ATE without scale alignment is 134–225 m. RobotCar, in a rain study over only the first 500 m, gives a DROID-based ATE of 3–10 m. VGGT-Long (chunked VGGT) has been run on KITTI and Waymo only. I found no monocular DROID, MASt3R-SLAM, VGGT-SLAM or HI-SLAM2 results on Boreas, Brno, UrbanNav or ZOD, so these would be novel.

### Cited Findings
- RoMeO (2024) evaluates zero-shot on KITTI, 4Seasons (one training sequence per scene), Cambridge, EuRoC, ETH3D and TUM.

  4Seasons results, "RTE (m) with scale alignment / ATE (m)":

  | Sequence | DROID-SLAM | DPVO | RoMeO-VO |
  |---|---|---|---|
  | Business campus | 23.55/152.99 | 8.19/161.27 | – |
  | Old town | 8.54/205.85 | 19.68/161.88 | – |
  | Parking garage | 14.38/16.40 | 0.98/14.89 | – |
  | Neighborhood | 14.28/134.05 | 7.68/140.77 | – |
  | Office loop | 59.04/158.63 | 21.54/170.91 | – |
  | City loop | 113.54/116.52 | 1.96/115.41 | – |
  | Countryside | 173.50/224.93 | 9.63/224.38 | – |
  | Average | 58.12/144.20 | 9.95/141.36 | 19.59/42.56 |

  - DSO: Office loop 72.52/166.32, City loop 56.31/69.72.
  - Source: [RoMeO](https://arxiv.org/html/2412.11530)
- "Evaluating VO in rain" (2023) uses monocular "MDS" (DROID-SLAM without global BA), ORB-SLAM3 without loop closure, and DF-VO. ATE RMSE over the first 500 m:

  | Sequence | MDS | ORB-SLAM3 | DF-VO |
  |---|---|---|---|
  | 4Seasons neighborhood (10-07) | 2.25 | 20.68 | 3.06 |
  | 4Seasons city_loop (12-22) | 57.25 | 61.69 | 6.76 |
  | Oxford 12-09 (clear) | 3.13 | 1.12 | 3.75 |
  | Oxford 11-25 (rain) | 5.91 | 1.62 | 2.98 |
  | Oxford 05-29 (rain) | 10.12 | fail | 5.87 |
  | Oxford 10-29 (rain) | 5.09 | fail | 2.73 |
  | Oxford 11-21 (rain + night) | 5.94 | fail | 7.68 |

  - The paper notes that Oxford 05-29 GT is misaligned near the end and 11-21 GT is incomplete. Depth-prior methods (DF-VO, CNN-SVO) keep scale more consistent in rain.
  - Source: [Rain VO paper](https://arxiv.org/html/2309.05249v3)
  - The fetch summary also said "the Oxford route is roughly 99 km". That conflicts with the RTK paper's 10 km and my local measurement of about 9 km, and is probably a summarisation error.
- 4Seasons benchmark (IJCV) evaluates only stereo and stereo-inertial baselines (Basalt, ORB-SLAM3). It notes significant scale errors even for stereo, because the 30 cm baseline makes distant parallax vanish — [4Seasons benchmark](https://arxiv.org/html/2301.01147v2)
- VGGT-Long (2025) evaluates on KITTI, Waymo and Virtual KITTI — [VGGT-Long](https://arxiv.org/abs/2507.16443). A third-party paper quotes VGGT-Long at an average ATE of 29.41 m on KITTI and 3.085 m on Waymo, against 19.99 and 1.849 for its own method — [VGGT-Align](https://arxiv.org/pdf/2608.15260)

### Inferences
- On 4Seasons City Loop and Countryside, DROID-SLAM's ATE stays above 100 m even after scale alignment. That is the regime where ada-slam's turn-scale stabilisation paid off on M2DGR street_02. Large headroom is likely.
- RobotCar's published numbers cover only 500 m. A full 9 km run would be new, and given about 34 corners per traversal it should expose turn-induced scale drift.

### Gaps
- No published monocular DROID, MASt3R-SLAM, VGGT-SLAM or HI-SLAM2 results found for Boreas, Brno, UrbanNav, ZOD, NSAVP or Ford AV. I did not search exhaustively; the full texts of VGGT-Motion (arXiv 2602.05508) and 2606.30436 were not read for their dataset lists.

## Q5. Download size, access and licence

### Takeaway
The easiest new download is Boreas: CC BY 4.0, anonymous AWS S3, per-sequence selection. 4Seasons is CC BY-NC-SA 4.0 with registration and is run by TUM CVG, i.e. in-house. Brno is about 3.6 TB in total but per-recording zips over HTTPS. RobotCar, Radar RobotCar, ViViD++, KITTI-360 and A2D2 are already local.

### Cited Findings
- Boreas:
  - Download: `aws s3 sync s3://boreas $root`, with `--no-sign-request` if you have no AWS account. Sequences are named `boreas-YYYY-MM-DD-HH-MM`, and the website generates per-sequence commands — [pyboreas](https://github.com/utiasASRL/pyboreas)
  - Licence: Boreas and Boreas-RT are CC BY 4.0 — [DATA_LICENSE.md](https://raw.githubusercontent.com/utiasASRL/pyboreas/master/DATA_LICENSE.md)
  - Per-sequence size: not found.
- 4Seasons: CC BY-NC-SA 4.0. Commercial rights are held by Artisense. Download requires registration stating the intended use (GDPR) — [TUM 4Seasons page](https://cvg.cit.tum.de/data/datasets/4seasons-dataset)
  - Caution: the third-party domain www.4seasons-dataset.com now serves casino spam alongside dataset text — [4seasons-dataset.com](https://www.4seasons-dataset.com/). Use the TUM page.
- Oxford RobotCar: the RTK GT is in the local mirror's `rtk/` folder. The local images are 0.25x downscaled, so full resolution would need the official download — [local README](/storage/group/dataset_mirrors/01_incoming/Oxford_RobotCar/00_README.txt). The official source URL in the README is https://robotcar-dataset.robots.ox.ac.uk/downloads/; licence and registration terms were not re-verified.
- Brno: about 3.6 TB in total, via `download.sh` (resumable, per recording) or per-recording zips over HTTPS from CESNET S3. The repository is MIT, but whether that covers the data is not stated — [Brno GitHub](https://github.com/Robotics-BUT/Brno-Urban-Dataset)
- UrbanNav: MIT licence explicitly covering the data files; Dropbox and Baidu downloads; HK sequences 17–147 GB each — [UrbanNav GitHub](https://github.com/IPNL-POLYU/UrbanNavDataset)
- KAIST Complex Urban: CC BY-NC-SA 4.0, non-commercial — [site](https://sites.google.com/view/complex-urban-dataset)
- Ford AV: CC BY-NC-SA 4.0, free from avdata.ford.com as ROS bags — [paper](https://arxiv.org/abs/2003.07969)
- NSAVP: Deep Blue Data, HDF5, about 172–217 GB per sequence — [Deep Blue](https://deepblue.lib.umich.edu/data/concern/data_sets/736665352)
- ZOD: CC BY-SA 4.0, commercial use allowed — [ZOD](https://zod.zenseact.com/)
- KITTI-360: CC BY-NC-SA 3.0, registration — [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/)
- NVIDIA PhysicalAI-AV: gated, restrictive licence expiring after 12 months, 133 TB — [HF card](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)

### Inferences
- Under the "do not add datasets to the mirror without asking Quirin" rule, a Boreas or 4Seasons subset would go to `/storage/user/treh/`.
- A handful of sequences would probably be tens of GB, since Boreas images are 5 MP PNG at 10 Hz. This size is unverified.

### Gaps
- Boreas per-sequence size: not found.
- 4Seasons per-sequence size: not found.
- RobotCar official licence (CC BY-NC-SA 4.0 as I recall, unverified) and full-res per-traversal size: not re-checked.

## Q6. Which 2–3 datasets fit ada-slam best?

### Takeaway
Recommended, in order:
1. **Oxford RobotCar with RTK GT**, as the zero-cost first test, already local.
2. **4Seasons**: the strongest documented monocular scale drift, cm GT and an out-of-distribution monochrome sensor.
3. **Boreas**: a different continent, winter conditions, 2–4 cm GT and the easiest licence and download.

Keep KITTI-360 as the in-domain control. Brno is the best reserve. ViViD++ city is a cheap local extra but has few turns.

### Cited Findings
- RobotCar:
  - 43 traversals already on disk with both images and RTK.
  - About 9 km each, about 34 corners60.
  - GT under 15 cm and 0.1 deg yaw.
  - Weather diversity across the year.
  - Sources: computed from the [local mirror](/storage/group/dataset_mirrors/01_incoming/Oxford_RobotCar/); [RTK paper](https://arxiv.org/pdf/2002.10152)
- 4Seasons:
  - DROID-SLAM scale-aligned RTE averages 58 m (City Loop 113.5 m, Countryside 173.5 m) — [RoMeO](https://arxiv.org/html/2412.11530)
  - Monochrome Basler at 30 fps and 800x400; RTK+VIO GT — [4Seasons paper](https://arxiv.org/pdf/2009.06364)
  - TUM-hosted, CC BY-NC-SA 4.0 with registration — [TUM page](https://cvg.cit.tum.de/data/datasets/4seasons-dataset)
- Boreas:
  - 5 MP RGB at 10 Hz; Applanix RTX 2–4 cm; snow, rain and night; Toronto — [Boreas paper](https://arxiv.org/pdf/2203.10168)
  - CC BY 4.0, anonymous S3 — [pyboreas](https://github.com/utiasASRL/pyboreas), [licence](https://raw.githubusercontent.com/utiasASRL/pyboreas/master/DATA_LICENSE.md)
- VGGT's training list contains none of these datasets — [VGGT](https://arxiv.org/html/2503.11651)

### Inferences
- **RobotCar is first because it is free and tests the hypothesis fastest.**
  - Caveat: the local copy is 320x240, below M2DGR's 640x480. Low resolution may itself push VGGT out of distribution, but it confounds the comparison.
  - The Radar RobotCar copy on the mirror has full-res 1280x960 Bayer images of the same route. Its GT is INS-only, not RTK. A better option would be to download full-res images for a few of the RTK traversals.
  - Run at least 2–3 repeats per arm; the project notes say adapting runs are not repeatable.
- **4Seasons best matches "long, turny, scale drifts badly".** The published DROID-SLAM failure is large, and the sensor is clearly out of distribution: monochrome industrial camera, low 43 deg vertical FoV.
  - Its region (Munich) is close to KITTI and Virtual KITTI road style. So a gain here would point to sensor and photometric distance, not geography, as the driver. That is useful for the paper's argument.
  - Choose train sequences with RTK-fixed GT (Office Loop, Neighborhood, Countryside, City Loop), and disable or ignore loop closures, since the sequences contain loops.
- **Boreas gives a geographically and seasonally distinct, high-quality RGB test with the best GT and licence.** Snow and winter sequences are the most out-of-distribution, but keep to daytime: a night sequence broke the tracker before.
  - Its 10 Hz rate at suburban and arterial speeds matches KITTI's 10 Hz, which keeps the comparison clean.
- **Reserves:**
  - Brno: cm RTK, 10 Hz, 1920x1200, about 5.8 km recordings; but H.265 artefacts and no curated 6-DoF GT.
  - UrbanNav-HK: the most out-of-distribution visually, but GT is suspect in canyons, and 15 Hz ZED2.
  - NSAVP: 8 km, many turns, Applanix; large HDF5 files.
  - ZOD Drives: 14 countries; fisheye needs rectification; drives are only "a few minutes".
- **Avoid as a primary benchmark:**
  - KITTI-360: in-domain; use only as a control.
  - A2D2: no RTK-grade GT on the mirror; in UniDepth training.
  - KAIST Complex Urban: the authors warn against using its GT.
  - DSEC: no public GT.
  - nuScenes, Waymo, Argoverse2, NVIDIA PhysicalAI-AV: 15–20 s clips; Waymo and AV2 are in other foundation models' training sets.
  - CADC: about 20 km over 75 sequences.

### Gaps
- None of the three picks has a published monocular HI-SLAM2 or VGGT-SLAM result. Whether online adaptation helps there is the experiment itself.
- The exact Boreas route length and turn counts still need checking once a sequence is downloaded.
