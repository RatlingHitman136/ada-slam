"""Preprocess a CitrusFarm sequence (ZED2i left colour + RTK ground truth) into this repo's layout.

    python scripts/preprocess_citrusfarm.py --inspect --src data/CitrusFarm/_raw/06_14B_Jackal

    python scripts/preprocess_citrusfarm.py --src data/CitrusFarm/_raw/06_14B_Jackal \
        --calib data/CitrusFarm/_raw/Calibration/results --dst data/CitrusFarm/06_14B --jobs 12

Produces preprocess_rellis3d.py's shape, minus depth:

    colors/%06d.png   ZED2i LEFT colour, 1280x720 at --scale 1, residual distortion removed
    traj_tum.txt      "<index> tx ty tz 0 0 0 1", the RTK antenna position at each frame's stamp
    calib.txt         "fx fy cx cy"
    preprocess_info.txt

CAMERA.  /zed2i/zed_node/left/image_rect_color (sensor_msgs/Image, bgra8, ~10 Hz), spread over the
sequence's split zed_*.bag files (left, right, depth and confidence share every bag, so all of them
are needed).  The ZED SDK has already rectified it; the dataset's own Kalibr run on that rectified
topic (Calibration/results/01-multi-cam-result.yaml, cam1) still finds a small radtan residual and a
focal length 0.5 % above the SDK's camera_info (527.6 vs 525.0).  The Kalibr calibration is the one
the dataset publishes, so it is the one used: its residual is removed here (remap, same K), and its
K goes to calib.txt.  --inspect prints the SDK camera_info for comparison.

GROUND TRUTH.  ground_truth/gt.csv, "timestamp,tx,ty,tz,qx,qy,qz,qw" at 10 Hz in a local metric
frame - the single-antenna SwiftNav RTK position, so the quaternion is all zeros and there is NO
orientation.  Positions are linearly interpolated to each frame's header stamp and written with an
identity quaternion; evo_ape scores translation only, so the rotation column is never read.  The
antenna sits ~0.53 m from the camera centre (0.31 m above, 0.42 m behind, per 03/04-*-result.txt
and cam1's T_cn_cnm1); without an orientation that lever arm cannot be applied and is left in - a
heading-dependent offset of <= 0.42 m horizontally, small next to the metres-scale ATE being
measured.  Frames outside the ground truth's time span are dropped, so colors/ and traj_tum.txt
are 1:1 by index.

DEPTH is not written.  The run driver never reads it (DEPTHS null in the run configs); the ZED
depth_registered topic in the same bags is there if a depth evaluation is ever wanted.
"""
import argparse
import glob
import os
import re

# Before numpy/cv2 are imported, as in preprocess_m2dgr.py: forking a parent whose BLAS/OpenCV
# thread pools are live deadlocks the workers (seen here: idle workers, parent stuck in a futex).
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')

import multiprocessing as mp                                            # noqa: E402

import cv2
import numpy as np
import yaml

IMAGE_TOPIC = '/zed2i/zed_node/left/image_rect_color'
INFO_TOPIC = '/zed2i/zed_node/left/camera_info'
MAX_GT_GAP = 0.25            # s: a frame must have ground truth on both sides within this


def bags_of(src):
    """zed_*.bag in split order (_0, _1, ... _10 - a plain sort puts _10 after _1)."""
    bags = glob.glob(f'{src}/zed_*.bag')
    if not bags:
        raise SystemExit(f'no zed_*.bag in {src}')
    return sorted(bags, key=lambda p: int(re.search(r'_(\d+)\.bag$', p).group(1)))


def open_bag(path):
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore
    return Reader(path), get_typestore(Stores.ROS1_NOETIC)


def stamp(msg):
    s = msg.header.stamp
    return s.sec + s.nanosec * 1e-9


def load_calib(path):
    c = yaml.safe_load(open(f'{path}/01-multi-cam-result.yaml'))['cam1']
    assert c['rostopic'] == IMAGE_TOPIC, c['rostopic']
    fx, fy, cx, cy = c['intrinsics']
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), np.array(c['distortion_coeffs']), tuple(c['resolution'])


def load_gt(path):
    d = np.loadtxt(path, delimiter=',', comments='#')
    t, X = d[:, 0], d[:, 1:4]
    if np.any(np.diff(t) <= 0):
        raise SystemExit(f'{path}: timestamps are not strictly increasing')
    return t, X


def inspect(src):
    for b in bags_of(src)[:1]:
        reader, ts = open_bag(b)
        with reader:
            dur = (reader.end_time - reader.start_time) * 1e-9
            for c in reader.connections:
                print(f'{c.topic:<50}{c.msgtype:<34}{c.msgcount:>7}{c.msgcount / dur:>7.2f} Hz')
            info = [c for c in reader.connections if c.topic == INFO_TOPIC]
            for c, _, raw in reader.messages(connections=info):
                m = ts.deserialize_ros1(raw, c.msgtype)
                print(f'\nSDK camera_info: K {np.round(m.K, 3).tolist()}  D {list(m.D)}  {m.width}x{m.height}')
                break


def stream(src):
    """Yield (t_cam, bgra bytes, w, h) for every left frame, in bag order."""
    for b in bags_of(src):
        reader, ts = open_bag(b)
        with reader:
            conns = [c for c in reader.connections if c.topic == IMAGE_TOPIC]
            if not conns:
                raise SystemExit(f'{b} has no {IMAGE_TOPIC}')
            for c, _, raw in reader.messages(connections=conns):
                m = ts.deserialize_ros1(raw, c.msgtype)
                if m.encoding != 'bgra8':
                    raise SystemExit(f'{b}: unexpected encoding {m.encoding}')
                yield stamp(m), bytes(m.data), m.width, m.height


_CFG = None


def _init(cfg):
    global _CFG
    _CFG = cfg


def process(job):
    cv2.setNumThreads(1)
    n, data, w, h = job
    img = np.frombuffer(data, np.uint8).reshape(h, w, 4)[:, :, :3]
    img = cv2.remap(img, _CFG['map1'], _CFG['map2'], cv2.INTER_LINEAR)
    if _CFG['out_wh'] != (w, h):
        img = cv2.resize(img, _CFG['out_wh'], interpolation=cv2.INTER_AREA)
    cv2.imwrite(f'{_CFG["dst"]}/colors/{n:06d}.png', img)
    return float(img.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', required=True, help='a CitrusFarm sequence directory holding zed_*.bag and ground_truth/gt.csv')
    ap.add_argument('--calib', default=None, help='Calibration/results directory')
    ap.add_argument('--dst', default=None)
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--inspect', action='store_true')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    if args.inspect:
        return inspect(args.src)
    if not (args.calib and args.dst):
        ap.error('--calib and --dst are required unless --inspect')

    K, D, (w0, h0) = load_calib(args.calib)
    t_gt, X_gt = load_gt(f'{args.src}/ground_truth/gt.csv')
    s = args.scale
    out_wh = (int(round(w0 * s)), int(round(h0 * s)))
    Ko = K.copy()
    Ko[:2] *= s
    map1, map2 = cv2.initUndistortRectifyMap(K, D, None, K, (w0, h0), cv2.CV_32FC1)
    d = f'{args.dst}/colors'
    if os.path.isdir(d) and os.listdir(d) and not args.force:
        raise SystemExit(f'{d} is not empty; pass --force to overwrite it')
    os.makedirs(d, exist_ok=True)

    print(f'source   : {args.src}  ({len(bags_of(args.src))} zed bags)')
    print(f'calib    : Kalibr cam1 fx={K[0, 0]:.3f} fy={K[1, 1]:.3f} cx={K[0, 2]:.3f} cy={K[1, 2]:.3f}  '
          f'D={np.round(D, 5).tolist()} -> {out_wh[0]}x{out_wh[1]}')
    print(f'gt       : {len(t_gt)} samples, {t_gt[-1] - t_gt[0]:.1f} s, '
          f'path {np.linalg.norm(np.diff(X_gt, axis=0), axis=1).sum():.1f} m')

    def jobs():
        n = 0
        for t, data, w, h in stream(args.src):
            if (w, h) != (w0, h0):
                raise SystemExit(f'frame at {t}: {w}x{h}, calibration is {w0}x{h0}')
            i = np.searchsorted(t_gt, t)
            if i == 0 or i == len(t_gt) or t_gt[i] - t > MAX_GT_GAP or t - t_gt[i - 1] > MAX_GT_GAP:
                skipped.append(t)
                continue
            kept.append(t)
            yield n, data, w, h
            n += 1

    kept, skipped, means, batch = [], [], [], []
    cfg = dict(map1=map1, map2=map2, out_wh=out_wh, dst=args.dst)
    with mp.get_context('spawn').Pool(args.jobs, initializer=_init, initargs=(cfg,)) as pool:
        # bounded batches: Pool.imap drains its input eagerly, which would hold every raw 3.7 MB
        # frame of the sequence in memory at once
        for job in jobs():
            batch.append(job)
            if len(batch) == 8 * args.jobs:
                means += pool.map(process, batch)
                batch = []
                if len(means) % 512 < 8 * args.jobs:
                    print(f'  {len(means)} frames', flush=True)
        means += pool.map(process, batch)
    t = np.array(kept)
    P = np.stack([np.interp(t, t_gt, X_gt[:, k]) for k in range(3)], 1)
    with open(f'{args.dst}/traj_tum.txt', 'w') as f:
        for n, p in enumerate(P):
            f.write(f'{n} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} 0 0 0 1\n')
    np.savetxt(f'{args.dst}/timestamps.txt', t, fmt='%.6f')
    open(f'{args.dst}/calib.txt', 'w').write(' '.join(f'{v:.6f}' for v in (Ko[0, 0], Ko[1, 1], Ko[0, 2], Ko[1, 2])))
    dt = np.diff(t)
    path = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    info = dict(source=args.src, calib='Kalibr 01-multi-cam-result.yaml cam1', scale=s,
                resolution=f'{out_wh[0]}x{out_wh[1]}', frames=len(t), skipped_outside_gt=len(skipped),
                first_stamp=f'{t[0]:.6f}', last_stamp=f'{t[-1]:.6f}', frame_dt_median=f'{np.median(dt):.4f}',
                frame_dt_max=f'{dt.max():.4f}', gaps_over_0p3s=int((dt > 0.3).sum()), camera_path_m=f'{path:.1f}',
                gt='gt.csv RTK antenna position, linear interp, identity rotation (position-only)',
                depths='none')
    open(f'{args.dst}/preprocess_info.txt', 'w').write(''.join(f'{k} {v}\n' for k, v in info.items()))
    print(f'\nwrote {len(t)} frames to {args.dst} ({len(skipped)} outside the ground truth dropped)')
    print(f'  frame dt : median {np.median(dt):.3f} s, max {dt.max():.3f} s, {(dt > 0.3).sum()} gaps > 0.3 s')
    print(f'  path     : {path:.1f} m over {t[-1] - t[0]:.1f} s; image mean {np.mean(means):.1f} '
          f'(min frame {np.min(means):.1f}, max {np.max(means):.1f})')


if __name__ == '__main__':
    main()
