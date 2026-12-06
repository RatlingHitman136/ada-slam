"""Preprocess a MARS-LVIG flight, as released by UAVScenes (interval1 package), into this repo's layout.

    python scripts/preprocess_marslvig.py \
        --zip data/MARS-LVIG/_raw/uavscenes/interval1_AMtown01.zip \
        --calib data/MARS-LVIG/_raw/calib/uavscenes_calibration_results.py \
        --dst data/MARS-LVIG/AMtown01 --jobs 12

Produces preprocess_rellis3d.py's shape, minus depth:

    colors/%06d.png   the nadir Hikvision CA-050 colour camera, 2448x2048 undistorted, then x --scale
    traj_tum.txt      "<index> tx ty tz 0 0 0 1", the RTK position at each frame (local UTM-aligned)
    gt_sfm_tum.txt    the UAVScenes DJI-Terra SfM camera-to-world poses, same index (reference only)
    calib.txt         "fx fy cx cy" at the output scale
    preprocess_info.txt

SOURCE.  MARS-LVIG's own rosbags sit on a Google Drive whose owner is quota-locked ("Quota exceeded"
on every file, 2026-11-21), so the flight comes from UAVScenes' interval1 package: every camera frame
as the original JPG (named by its timestamp), the raw RTK fixes (rtk_positions_raw.csv, 5 Hz, lat/lon/
alt + UTM easting/northing) and per-frame SfM poses (sampleinfos_interpolated.json).

CAMERA MODEL - MEASURED, not taken on trust.  The JPGs are the RAW (distorted) images: undistorting
SIFT matches 40 frames apart and fitting an essential matrix gives a median epipolar error of
0.21 px (centre) / 0.68 px (outer ring) with the distortion below, against 0.41 / 1.20 px with no
distortion - so UAVScenes' zero-distortion SfM intrinsics (P3x3) do not describe these images.
The intrinsics are the MARS-LVIG calibration block for the flight (--intr AMtown).  The DISTORTION
is the AMvalley block (--dist AMvalley), because the published AMtown coefficients (k1 = -0.121,
every other block -0.052..-0.058) fail the same test: 1.32 px at the border with a third of the
border matches rejected - worse than no distortion at all.  It is the same camera on the same
Armenian campaign, FAST-LIVO's MARS-LVIG config groups AMtown with the AMvalley values, and the
AMtown K + AMvalley D combination scored best of the four tested (job tmp mars/epi2.py).

TRIM.  A bag holds take-off, a hover at the route start, the survey and the descent.  Only the
survey is kept, as the 2026 nadir-SLAM benchmark did: the first to the last frame at which the RTK
altitude is within --alt_tol m of the cruise altitude AND the horizontal speed (2 s smoothed) exceeds
--min_speed m/s.

GROUND TRUTH.  RTK positions (UTM easting/northing + ellipsoidal altitude, origin moved to the first
kept fix) linearly interpolated to each frame stamp, identity rotation (position-only; evo_ape scores
translation).  The UTM scale factor (~0.9996) is a uniform scale that the Sim(3) alignment absorbs.
The SfM poses are written alongside for reference and checked against RTK (Sim(3) RMS printed).

DEPTH is not written: the run driver never reads it (DEPTHS null in the run configs).
"""
import argparse
import json
import os

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')

import multiprocessing as mp                                            # noqa: E402
import zipfile                                                          # noqa: E402

import cv2                                                              # noqa: E402
import numpy as np                                                      # noqa: E402
from scipy.spatial.transform import Rotation                            # noqa: E402


def load_blocks(path):
    ns = {}
    exec(open(path).read(), ns)          # UAVScenes' calibration_results.py: plain dict literals
    return {k[:-len('_calibration')]: v for k, v in ns.items() if k.endswith('_calibration')}


def umeyama(src, dst):
    ms, md = src.mean(0), dst.mean(0)
    xs, xd = src - ms, dst - md
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / xs.var(0).sum()
    return s, R, md - s * R @ ms


_CFG = None
_ZIP = None


def _init(cfg):
    global _CFG, _ZIP
    _CFG = cfg
    _ZIP = zipfile.ZipFile(cfg['zip'])


def process(job):
    cv2.setNumThreads(1)
    n, member = job
    img = cv2.imdecode(np.frombuffer(_ZIP.read(member), np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape[:2] != _CFG['hw0']:
        raise SystemExit(f'{member}: bad image {None if img is None else img.shape}')
    img = cv2.remap(img, _CFG['map1'], _CFG['map2'], cv2.INTER_LINEAR)
    img = cv2.resize(img, _CFG['out_wh'], interpolation=cv2.INTER_AREA)
    cv2.imwrite(f'{_CFG["dst"]}/colors/{n:06d}.png', img)
    return float(img.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--zip', required=True)
    ap.add_argument('--calib', required=True, help="UAVScenes calibration_results.py")
    ap.add_argument('--intr', default='AMtown', help='calibration block for K')
    ap.add_argument('--dist', default='AMvalley', help='calibration block for the distortion (see the header)')
    ap.add_argument('--dst', required=True)
    ap.add_argument('--scale', type=float, default=0.25)
    ap.add_argument('--alt_tol', type=float, default=5.0)
    ap.add_argument('--min_speed', type=float, default=1.0)
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    z = zipfile.ZipFile(args.zip)
    root = z.namelist()[0].split('/')[0]
    seq = root.split('_', 1)[1]
    blocks = load_blocks(args.calib)
    K = np.array(blocks[args.intr]['camera_intrinsic'], float).reshape(3, 3)
    D = np.array(blocks[args.dist]['camera_dist_coeffs'], float)
    w0, h0 = 2448, 2048
    out_wh = (int(round(w0 * args.scale)), int(round(h0 * args.scale)))
    Ko = K.copy()
    Ko[0] *= out_wh[0] / w0
    Ko[1] *= out_wh[1] / h0

    # ---- frames and SfM poses
    S = json.loads(z.read(f'{root}/sampleinfos_interpolated.json'))
    S = sorted(S, key=lambda s: float(s['OriginalImageName'][:-4]))
    t_img = np.array([float(s['OriginalImageName'][:-4]) for s in S])
    T_sfm = np.array([s['T4x4'] for s in S], float)

    # ---- RTK
    import io
    rtk = np.genfromtxt(io.BytesIO(z.read(f'{root}/rtk_positions_raw.csv')), delimiter=',', skip_header=1,
                        usecols=(1, 4, 5, 6))
    t_r, alt, E, N = rtk.T
    sp = np.hypot(np.gradient(E, t_r), np.gradient(N, t_r))
    k = 10                                             # 2 s at 5 Hz
    sp = np.convolve(sp, np.ones(k) / k, mode='same')
    cruise = np.median(alt[sp > args.min_speed])
    on = (np.abs(alt - cruise) < args.alt_tol) & (sp > args.min_speed)
    t0, t1 = t_r[on][0], t_r[on][-1]
    keep = (t_img >= t0) & (t_img <= t1) & (t_img >= t_r[0]) & (t_img <= t_r[-1])
    t, T_sfm, names = t_img[keep], T_sfm[keep], [s['OriginalImageName'] for s, k_ in zip(S, keep) if k_]
    X = np.stack([np.interp(t, t_r, E), np.interp(t, t_r, N), np.interp(t, t_r, alt)], 1)
    X0 = X[0].copy()
    X -= X0

    d = f'{args.dst}/colors'
    if os.path.isdir(d) and os.listdir(d) and not args.force:
        raise SystemExit(f'{d} is not empty; pass --force to overwrite it')
    os.makedirs(d, exist_ok=True)
    print(f'source   : {args.zip}  ({seq})')
    print(f'calib    : K from {args.intr} fx={K[0, 0]:.2f} fy={K[1, 1]:.2f} cx={K[0, 2]:.2f} cy={K[1, 2]:.2f}; '
          f'D from {args.dist} {np.round(D, 5).tolist()}; {w0}x{h0} -> {out_wh[0]}x{out_wh[1]}')
    print(f'trim     : cruise altitude {cruise - alt[0]:.1f} m above the first fix; survey {t0 - t_img[0]:.1f}-'
          f'{t1 - t_img[0]:.1f} s of the image stream -> {keep.sum()} of {len(t_img)} frames')

    map1, map2 = cv2.initUndistortRectifyMap(K, D, None, K, (w0, h0), cv2.CV_32FC1)
    cfg = dict(zip=args.zip, map1=map1, map2=map2, hw0=(h0, w0), out_wh=out_wh, dst=args.dst)
    jobs = [(n, f'{root}/interval1_CAM/{nm}') for n, nm in enumerate(names)]
    with mp.get_context('spawn').Pool(args.jobs, initializer=_init, initargs=(cfg,)) as pool:
        means = []
        for i in range(0, len(jobs), 512):
            means += pool.map(process, jobs[i:i + 512], chunksize=8)
            print(f'  {len(means)} frames', flush=True)

    with open(f'{args.dst}/traj_tum.txt', 'w') as f:
        for n, p in enumerate(X):
            f.write(f'{n} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} 0 0 0 1\n')
    q = Rotation.from_matrix(T_sfm[:, :3, :3]).as_quat()
    with open(f'{args.dst}/gt_sfm_tum.txt', 'w') as f:
        for n in range(len(t)):
            f.write(f'{n} ' + ' '.join(f'{v:.6f}' for v in (*T_sfm[n, :3, 3], *q[n])) + '\n')
    np.savetxt(f'{args.dst}/timestamps.txt', t, fmt='%.9f')
    open(f'{args.dst}/calib.txt', 'w').write(' '.join(f'{v:.6f}' for v in (Ko[0, 0], Ko[1, 1], Ko[0, 2], Ko[1, 2])))

    # self-checks: SfM vs RTK agreement, camera pointing down
    s, R, tt = umeyama(T_sfm[:, :3, 3], X)
    rms = np.sqrt((((s * (R @ T_sfm[:, :3, 3].T)).T + tt - X) ** 2).sum(1).mean())
    zc = (R @ T_sfm[:, :3, 2].T).T                     # camera optical axis in the RTK frame
    nadir = np.degrees(np.arccos(np.clip(-zc[:, 2], -1, 1)))
    dt = np.diff(t)
    path = np.linalg.norm(np.diff(X, axis=0), axis=1).sum()
    info = dict(source=args.zip, sequence=seq, intrinsics=args.intr, distortion=args.dist, scale=args.scale,
                resolution=f'{out_wh[0]}x{out_wh[1]}', frames=len(t), frames_in_package=len(t_img),
                trim_s=f'{t0 - t_img[0]:.1f}-{t1 - t_img[0]:.1f}', cruise_alt_above_first_fix=f'{cruise - alt[0]:.1f}',
                utm_origin=' '.join(f'{v:.3f}' for v in X0), frame_dt_median=f'{np.median(dt):.4f}',
                frame_dt_max=f'{dt.max():.4f}', camera_path_m=f'{path:.1f}', sfm_vs_rtk_sim3_rms_m=f'{rms:.3f}',
                sfm_vs_rtk_scale=f'{s:.4f}', off_nadir_deg_median=f'{np.median(nadir):.2f}',
                gt='RTK position (rtk_positions_raw.csv UTM), linear interp, identity rotation', depths='none')
    open(f'{args.dst}/preprocess_info.txt', 'w').write(''.join(f'{k} {v}\n' for k, v in info.items()))
    print(f'\nwrote {len(t)} frames to {args.dst}')
    print(f'  frame dt : median {np.median(dt):.3f} s, max {dt.max():.3f} s')
    print(f'  path     : {path:.1f} m over {t[-1] - t[0]:.1f} s; image mean {np.mean(means):.1f}')
    print(f'  check    : SfM vs RTK after Sim(3): RMS {rms:.3f} m, scale {s:.4f}; camera off-nadir median '
          f'{np.median(nadir):.2f} deg (p95 {np.percentile(nadir, 95):.2f})')


if __name__ == '__main__':
    main()
