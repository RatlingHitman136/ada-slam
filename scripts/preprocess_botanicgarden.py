"""Preprocess a BotanicGarden sequence (VLIO rosbag + TLS-map ground truth) into this repo's layout.

    python scripts/preprocess_botanicgarden.py --inspect --bag data/BotanicGarden/_raw/1005_01_VLIO.bag

    python scripts/preprocess_botanicgarden.py --bag data/BotanicGarden/_raw/1005_01_VLIO.bag \
        --gt data/BotanicGarden/_raw/gt/GT_pose_qnew/gt_1005_01_qnew.bag \
        --calib data/BotanicGarden/_raw/calib_params --dst data/BotanicGarden/1005_01 --jobs 12

Produces preprocess_rellis3d.py's shape, minus depth:

    colors/%06d.png   left DALSA colour camera, 960x600, k1/k2 distortion removed (same K)
    traj_tum.txt      "<index> tx ty tz qx qy qz qw", camera-to-world, world = the GT's local frame
    calib.txt         "fx fy cx cy"
    preprocess_info.txt

CAMERA.  /dalsa_color/left/image_raw (sensor_msgs/Image, bgr8): the global-shutter DALSA C1930 colour
camera, hardware-triggered at 40 Hz and stored in the rosbag at 960x600 / 10 Hz (every 4th trigger).
Its calibration for exactly that stream is camera_intrinsics/dalsa_rgb0_down.yaml (a separate
calibration, not the full-resolution one halved).  NOTE: the repo's LVI-SAM config puts the RIGHT
camera's intrinsics on this topic - do not copy it.

GROUND TRUTH.  gt_<seq>_qnew.bag, /gt_poses (PoseStamped, ~10 Hz): the VLP16 LiDAR's pose, ICP-
registered into a Leica RTC360 survey map (0.6-2.3 cm).  The _qnew release fixes the quaternion
order of SciData V1.  The camera pose is T_W_cam = T_W_vlp16 . inv(T_rgb0_vlp16), with T_rgb0_vlp16
from extrinsics/calib_chain.yaml (X_rgb0 = T_rgb0_vlp16 X_vlp16; a 0.26 m lever arm).  Poses are
interpolated to each frame's header stamp (linear position, slerp rotation); frames outside the
ground truth's span are dropped so colors/ and traj_tum.txt are 1:1 by index.  The self-check prints
the angle between the camera's optical axis and the direction of travel - a forward-looking camera
on a wheeled robot must sit near 0 deg, which catches an inverted or transposed extrinsic.

DEPTH is not written: the run driver never reads it (DEPTHS null in the run configs).
"""
import argparse
import os
import re
import struct

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')

import multiprocessing as mp                                            # noqa: E402

import cv2                                                              # noqa: E402
import numpy as np                                                      # noqa: E402
from scipy.spatial.transform import Rotation, Slerp                     # noqa: E402

IMAGE_TOPIC = '/dalsa_color/left/image_raw'
GT_TOPIC = '/gt_poses'
MAX_GT_GAP = 0.25


def open_bag(path):
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore
    return Reader(path), get_typestore(Stores.ROS1_NOETIC)


def stamp(msg):
    s = msg.header.stamp
    return s.sec + s.nanosec * 1e-9


def read_cv_yaml(path):
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    return fs


def load_calib(root):
    fs = read_cv_yaml(f'{root}/camera_intrinsics/dalsa_rgb0_down.yaml')
    dp, pp = fs.getNode('distortion_parameters'), fs.getNode('projection_parameters')
    K = np.array([[pp.getNode('fx').real(), 0, pp.getNode('cx').real()],
                  [0, pp.getNode('fy').real(), pp.getNode('cy').real()], [0, 0, 1.0]])
    D = np.array([dp.getNode(k).real() for k in ('k1', 'k2', 'p1', 'p2')])
    wh = (int(fs.getNode('image_width').real()), int(fs.getNode('image_height').real()))
    # calib_chain.yaml has no %YAML header, so cv2.FileStorage refuses it: read the one block by hand
    txt = open(f'{root}/extrinsics/calib_chain.yaml').read()
    m = re.search(r'^T_rgb0_vlp16:.*?data:\s*\[([^\]]*)\]', txt, flags=re.M | re.S)
    T = np.array([float(v) for v in m.group(1).replace('\n', ' ').split(',')]).reshape(4, 4)
    assert T.shape == (4, 4) and np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-4), T
    return K, D, wh, T


def load_gt(path):
    reader, ts = open_bag(path)
    t, X, q = [], [], []
    with reader:
        conns = [c for c in reader.connections if c.topic == GT_TOPIC]
        for c, _, raw in reader.messages(connections=conns):
            m = ts.deserialize_ros1(raw, c.msgtype)
            p, o = m.pose.position, m.pose.orientation
            t.append(stamp(m)); X.append([p.x, p.y, p.z]); q.append([o.x, o.y, o.z, o.w])
    t, X, q = np.array(t), np.array(X), np.array(q)
    ok = np.isfinite(X).all(1) & np.isfinite(q).all(1) & (np.linalg.norm(q, axis=1) > 0.5)
    return t[ok], X[ok], Rotation.from_quat(q[ok]), int((~ok).sum())


# ---------------------------------------------------------------- linear bag reading
# The VLIO bags' index records fail rosbags' consistency check (`assert size == count * 12` in
# read_index_data) although the file is intact (MD5 equals SciData's). The index is not needed: the
# bag is walked record by record - connection records (op 7) map ids to topics, message records
# (op 2) are decoded in file order, which is time order within this recorder's chunks. Chunks are
# 'none'-compressed in these bags; anything else is refused rather than guessed.

def _fields(h):
    out, i = {}, 0
    while i < len(h):
        n = struct.unpack_from('<I', h, i)[0]
        k, v = h[i + 4:i + 4 + n].split(b'=', 1)
        out[k.decode()] = v
        i += 4 + n
    return out


def _records(buf, pos=0, end=None):
    end = len(buf) if end is None else end
    while pos < end:
        hl = struct.unpack_from('<I', buf, pos)[0]
        f = _fields(buf[pos + 4:pos + 4 + hl])
        dl = struct.unpack_from('<I', buf, pos + 4 + hl)[0]
        d0 = pos + 8 + hl
        yield f, d0, dl
        pos = d0 + dl


def iter_messages(path, topics=None):
    """Yield (topic, msgtype, raw bytes) in file order, without the bag index."""
    conns = {}
    with open(path, 'rb') as fh:
        if fh.readline() != b'#ROSBAG V2.0\n':
            raise SystemExit(f'{path}: not a ROS bag v2.0')
        while True:
            head = fh.read(4)
            if len(head) < 4:
                return
            hl = struct.unpack('<I', head)[0]
            f = _fields(fh.read(hl))
            dl = struct.unpack('<I', fh.read(4))[0]
            op = f['op'][0]
            if op != 5:                                    # bag header, index data, chunk info
                fh.seek(dl, 1)
                continue
            if f['compression'] != b'none':
                raise SystemExit(f'{path}: chunk compression {f["compression"]} not supported')
            chunk = fh.read(dl)
            for g, d0, n in _records(chunk):
                op2 = g['op'][0]
                if op2 == 7:
                    c = struct.unpack('<I', g['conn'])[0]
                    meta = _fields(chunk[d0:d0 + n])
                    conns[c] = (g['topic'].decode(), meta.get('type', b'').decode())
                elif op2 == 2:
                    topic, mtype = conns[struct.unpack('<I', g['conn'])[0]]
                    if topics is None or topic in topics:
                        yield topic, mtype, chunk[d0:d0 + n]


def decode_image(raw):
    """sensor_msgs/Image (ROS1 serialisation) -> (stamp, w, h, encoding, pixel bytes)."""
    sec, nsec = struct.unpack_from('<II', raw, 4)
    o = 12
    n = struct.unpack_from('<I', raw, o)[0]; o += 4 + n          # frame_id
    h, w = struct.unpack_from('<II', raw, o); o += 8
    n = struct.unpack_from('<I', raw, o)[0]; enc = raw[o + 4:o + 4 + n].decode(); o += 4 + n
    o += 1 + 4                                                     # is_bigendian, step
    n = struct.unpack_from('<I', raw, o)[0]
    return sec + nsec * 1e-9, w, h, enc, raw[o + 4:o + 4 + n]


def inspect(path):
    from collections import Counter
    cnt, types = Counter(), {}
    for topic, mtype, _ in iter_messages(path):
        cnt[topic] += 1
        types[topic] = mtype
    for t, n in sorted(cnt.items()):
        print(f'{t:<44}{types[t]:<36}{n:>8}')


def stream(path):
    got = False
    for _, mtype, raw in iter_messages(path, {IMAGE_TOPIC}):
        got = True
        t, w, h, enc, data = decode_image(raw)
        yield t, data, w, h, enc
    if not got:
        raise SystemExit(f'{path} has no {IMAGE_TOPIC}; run --inspect')


_CFG = None


def _init(cfg):
    global _CFG
    _CFG = cfg


def process(job):
    cv2.setNumThreads(1)
    n, data, w, h, enc = job
    img = np.frombuffer(data, np.uint8).reshape(h, w, 3)
    if enc == 'rgb8':
        img = img[:, :, ::-1]
    img = cv2.remap(np.ascontiguousarray(img), _CFG['map1'], _CFG['map2'], cv2.INTER_LINEAR)
    cv2.imwrite(f'{_CFG["dst"]}/colors/{n:06d}.png', img)
    return float(img.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bag', required=True)
    ap.add_argument('--gt', default=None)
    ap.add_argument('--calib', default=None, help='calib_params/ (camera_intrinsics/, extrinsics/)')
    ap.add_argument('--dst', default=None)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--inspect', action='store_true')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    if args.inspect:
        return inspect(args.bag)
    if not (args.gt and args.calib and args.dst):
        ap.error('--gt, --calib and --dst are required unless --inspect')

    K, D, (w0, h0), T_c_l = load_calib(args.calib)
    A = np.linalg.inv(T_c_l)                           # camera pose in the lidar frame
    t_gt, X_gt, R_gt, n_bad = load_gt(args.gt)
    slerp = Slerp(t_gt, R_gt)
    map1, map2 = cv2.initUndistortRectifyMap(K, D, None, K, (w0, h0), cv2.CV_32FC1)
    d = f'{args.dst}/colors'
    if os.path.isdir(d) and os.listdir(d) and not args.force:
        raise SystemExit(f'{d} is not empty; pass --force to overwrite it')
    os.makedirs(d, exist_ok=True)
    print(f'source   : {args.bag}')
    print(f'calib    : dalsa_rgb0_down fx={K[0, 0]:.3f} fy={K[1, 1]:.3f} cx={K[0, 2]:.3f} cy={K[1, 2]:.3f} '
          f'k1={D[0]:+.4f} k2={D[1]:+.4f}  {w0}x{h0}; lever arm {np.linalg.norm(A[:3, 3]):.3f} m')
    print(f'gt       : {len(t_gt)} poses ({n_bad} non-finite dropped), {t_gt[-1] - t_gt[0]:.1f} s, '
          f'path {np.linalg.norm(np.diff(X_gt, axis=0), axis=1).sum():.1f} m')

    kept, skipped, means, batch = [], [], [], []

    def jobs():
        n = 0
        for t, data, w, h, enc in stream(args.bag):
            if (w, h) != (w0, h0) or enc not in ('bgr8', 'rgb8'):
                raise SystemExit(f'frame at {t}: {w}x{h} {enc}; expected {w0}x{h0} bgr8')
            i = np.searchsorted(t_gt, t)
            if i == 0 or i == len(t_gt) or t_gt[i] - t > MAX_GT_GAP or t - t_gt[i - 1] > MAX_GT_GAP:
                skipped.append(t)
                continue
            kept.append(t)
            yield n, data, w, h, enc
            n += 1

    cfg = dict(map1=map1, map2=map2, dst=args.dst)
    with mp.get_context('spawn').Pool(args.jobs, initializer=_init, initargs=(cfg,)) as pool:
        for job in jobs():
            batch.append(job)
            if len(batch) == 8 * args.jobs:
                means += pool.map(process, batch)
                batch = []
                if len(means) % 512 < 8 * args.jobs:
                    print(f'  {len(means)} frames', flush=True)
        means += pool.map(process, batch)

    t = np.array(kept)
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, :3] = slerp(t).as_matrix()
    T[:, :3, 3] = np.stack([np.interp(t, t_gt, X_gt[:, k]) for k in range(3)], 1)
    T = T @ A                                          # T_W_cam = T_W_vlp16 . inv(T_rgb0_vlp16)
    q = Rotation.from_matrix(T[:, :3, :3]).as_quat()
    with open(f'{args.dst}/traj_tum.txt', 'w') as f:
        for n in range(len(t)):
            f.write(f'{n} ' + ' '.join(f'{v:.6f}' for v in (*T[n, :3, 3], *q[n])) + '\n')
    np.savetxt(f'{args.dst}/timestamps.txt', t, fmt='%.6f')
    open(f'{args.dst}/calib.txt', 'w').write(' '.join(f'{v:.6f}' for v in (K[0, 0], K[1, 1], K[0, 2], K[1, 2])))

    # self-check: optical axis vs direction of travel, over frames that moved >= 0.3 m in 1 s
    P = T[:, :3, 3]
    v = P[10:] - P[:-10]
    z = T[:-10, :3, 2]
    mv = np.linalg.norm(v, axis=1) > 0.3
    ang = np.degrees(np.arccos(np.clip((v[mv] * z[mv]).sum(1) / np.linalg.norm(v[mv], axis=1), -1, 1)))
    dt = np.diff(t)
    path = np.linalg.norm(np.diff(P, axis=0), axis=1).sum()
    info = dict(source=args.bag, gt=args.gt, calib='dalsa_rgb0_down.yaml + calib_chain.yaml T_rgb0_vlp16',
                resolution=f'{w0}x{h0}', frames=len(t), skipped_outside_gt=len(skipped),
                first_stamp=f'{t[0]:.6f}', last_stamp=f'{t[-1]:.6f}', frame_dt_median=f'{np.median(dt):.4f}',
                frame_dt_max=f'{dt.max():.4f}', gaps_over_0p3s=int((dt > 0.3).sum()), camera_path_m=f'{path:.1f}',
                axis_vs_travel_deg_median=f'{np.median(ang):.1f}', depths='none')
    open(f'{args.dst}/preprocess_info.txt', 'w').write(''.join(f'{k} {v}\n' for k, v in info.items()))
    print(f'\nwrote {len(t)} frames to {args.dst} ({len(skipped)} outside the ground truth dropped)')
    print(f'  frame dt : median {np.median(dt):.3f} s, max {dt.max():.3f} s, {(dt > 0.3).sum()} gaps > 0.3 s')
    print(f'  path     : {path:.1f} m over {t[-1] - t[0]:.1f} s; image mean {np.mean(means):.1f}')
    print(f'  check    : optical axis vs travel direction, median {np.median(ang):.1f} deg '
          f'(p90 {np.percentile(ang, 90):.1f}) - must be near 0 for this forward camera')


if __name__ == '__main__':
    main()
