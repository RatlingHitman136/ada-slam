"""The reprojection gate: skip a unit whose target depth disagrees with the keyframes before it.

The trainer adapts on the settled target hi = counter - 1 - lag, supervised by the tracker's own depth
1/disps_up[hi]. Before it trains, the target is checked against the reproj_refs keyframes just before it
(hi-1, hi-2, ...). Each reference is compared with the TARGET only, never with the other reference:

    every target pixel p with disparity d_hi(p) > 0 is back-projected and moved into reference j
    (G = T_j T_hi^-1, full-resolution intrinsics), landing at q with the disparity d_hat it should have
    there (geom/projective_ops.py:projective_transform, fed disps_up instead of the 1/8 disps).
    j's own disparity at q is read as the [min, max] ENVELOPE over its 3x3 neighbourhood - a bilinear
    sample mixes foreground and background at every depth edge (the overlap bug of the novelty work) -
    and the relative error is

        r(p) = max( (min - d_hat) / min, (d_hat - max) / max, 0 )

    0 when d_hat lies inside j's local envelope. A pixel is BAD at tolerance tau when r(p) > tau.

This is the lookup form of "reproject j's depth onto hi": it tests the same agreement, gives exactly one
value per target pixel (aligned with the training target and mask) and needs no splatting. It is
relative, so the map's drifting scale cancels.

Per reference: overlap (share of target pixels with depth that land inside j, in front of both cameras),
bad_frac at 5 / 10 / 20 % and at reproj_tol, the median r - each over ALL target pixels and over
the TRAINING-MASK pixels only (depth_filter already removes pixels inconsistent at 1/8 res; the masked
numbers show whether that already catches the problem).

Verdict, read on reproj_region's pixels: a reference DISAGREES when bad_frac@reproj_tol > reproj_max_bad, and
ABSTAINS when its overlap is below reproj_min_overlap (or, on 'mask', fewer than MIN_MASK_PX masked pixels
land in it). 'mask' is the default for a measured reason: on 430 post-BA KITTI keyframes, consecutive pairs
show a median 17.5 % bad pixels (p90 29 %) over ALL target pixels - the tracker's dense depth is genuinely
inconsistent outside its confident region, which is why HI-SLAM2 masks it - but only 1.3 % (p90 6.1 %, max
38 %) over the training-mask pixels the adapter actually learns from. The unit is skipped only when EVERY reference votes and every one disagrees - one
bad neighbour must not block a good target, and missing overlap (a sharp turn) is never read as bad depth.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

TAUS = (0.05, 0.10, 0.20)
MIN_MASK_PX = 100    # fewer masked pixels landing in a reference than this = it abstains on 'mask'


def _sample(img, x, y):
    """Bilinear sample of (H, W) `img` at pixel coords x, y (same shape), align_corners=True."""
    H, W = img.shape
    g = torch.stack([2 * x / (W - 1) - 1, 2 * y / (H - 1) - 1], -1).reshape(1, -1, 1, 2)
    return F.grid_sample(img[None, None], g, mode='bilinear', align_corners=True).reshape(x.shape)


def _stats(r, sel, tol):
    n = int(sel.sum())
    if n == 0:
        return {'n': 0}
    rs = r[sel]
    out = {'n': n, 'med_rel': float(rs.median()), 'bad_tol': float((rs > tol).float().mean())}
    for t in TAUS:
        out[f'bad{int(round(t * 100)):02d}'] = float((rs > t).float().mean())
    return out


@torch.no_grad()
def reproject_check(video, hi, j, tol, mask=None):
    """Agreement of target slot `hi`'s depth with reference slot `j`'s; None if j < 0.

    `mask` = the target's training mask at full resolution (bool, H x W), or None. Read-only over
    video.poses, video.disps_up, video.intrinsics.
    """
    from lietorch import SE3
    import geom.projective_ops as pops

    if j < 0:
        return None
    with torch.amp.autocast('cuda', enabled=False):
        idx = torch.as_tensor([hi, j], device='cuda')
        Gs = SE3(video.poses[idx].float()[None])
        disps = video.disps_up[[hi, j]].float().cuda()                    # (2, H, W)
        intr = (video.intrinsics[idx].float() * 8)[None]                  # full-resolution intrinsics
        coords, valid = pops.projective_transform(Gs, disps[None], intr, torch.as_tensor([0], device='cuda'),
                                                  torch.as_tensor([1], device='cuda'), return_depth=True)
        x, y, d_hat = coords[0, 0].unbind(-1)
        H, W = x.shape
        has = disps[0] > 0
        inb = (valid[0, 0, ..., 0] > 0) & has & (x >= 0) & (x <= W - 1) & (y >= 0) & (y <= H - 1)
        dj = disps[1][None, None]
        dmax = F.max_pool2d(dj, 3, 1, 1)[0, 0]
        dmin = -F.max_pool2d(-dj, 3, 1, 1)[0, 0]
        xs, ys = x.clamp(0, W - 1), y.clamp(0, H - 1)
        lo, up = _sample(dmin, xs, ys).clamp(min=1e-6), _sample(dmax, xs, ys).clamp(min=1e-6)
        r = torch.maximum(torch.maximum((lo - d_hat) / lo, (d_hat - up) / up), torch.zeros_like(d_hat))

        row = {'ref_slot': int(j), 'overlap': float(inb.sum()) / max(float(has.sum()), 1.0),
               **_stats(r, inb, tol)}
        if mask is not None:
            m = mask.to(inb.device) & has
            row['overlap_mask'] = float((inb & m).sum()) / max(float(m.sum()), 1.0)
            row.update({f'{k}_mask': v for k, v in _stats(r, inb & m, tol).items()})
    return row


def training_mask(video, cfg, hi):
    """The target's training mask (extract/export.py:confidence_mask, the depth_filter consistency mask
    LiveSampler.kf_target trains under) at full stream resolution, bool (H, W)."""
    from ..extract.export import confidence_mask
    n = video.counter.value
    low = confidence_mask(video.poses[:n], video.disps[:n], video.intrinsics[0] * 8, cfg, ix=[int(hi)])
    H, W = video.disps_up.shape[1:]
    return F.interpolate(low[:, None].float(), size=(H, W), mode='nearest')[0, 0] > 0.5


class ReprojGate:
    """The per-arrival check against the previous reproj_refs keyframes, its verdict and its log."""

    def __init__(self, cfg, frame_fn, mask_fn):
        self.cfg = cfg
        self.frame = frame_fn                 # slot -> absolute frame index (LiveTrainer.frame)
        self.mask = mask_fn                   # slot -> the target's training mask at full res, or None
        self.n_checks = 0
        self.n_skipped = 0
        self.n_abstained = 0
        self.log = []

    def check(self, video, hi, frame, unit):
        """Does the target at slot `hi` agree with its references? Logs every call.

        Returns True to pass. Under reproj_gate 'observe' the verdict is computed and logged but this
        always returns True, so one run can be re-thresholded offline.
        """
        cfg = self.cfg
        try:
            mask = self.mask(video, hi)
        except Exception:                     # the masked statistics are a nicety, never a failure
            mask = None
        refs = []
        for k in range(1, cfg.reproj_refs + 1):
            row = reproject_check(video, hi, hi - k, cfg.reproj_tol, mask)
            if row is None:
                continue
            row['ref_frame'] = self.frame(video, hi - k)
            on_mask = cfg.reproj_region == 'mask' and mask is not None
            bad = row.get('bad_tol_mask') if on_mask else row.get('bad_tol')
            thin = row['overlap'] < cfg.reproj_min_overlap or (row['n_mask'] < MIN_MASK_PX if on_mask else row['n'] == 0)
            row['vote'] = 'abstain' if thin or bad is None else 'disagree' if bad > cfg.reproj_max_bad else 'agree'
            refs.append(row)
        votes = [r['vote'] for r in refs]
        skip = len(votes) == cfg.reproj_refs and all(v == 'disagree' for v in votes)
        verdict = 'skip' if skip else ('abstain' if votes and all(v == 'abstain' for v in votes) else 'pass')
        self.n_checks += 1
        self.n_skipped += skip
        self.n_abstained += verdict == 'abstain'
        self.log.append({'frame': frame, 'unit': unit, 'slot': int(hi), 'refs': refs, 'verdict': verdict,
                         'region': cfg.reproj_region if mask is not None else 'all', 'tol': cfg.reproj_tol, 'max_bad': cfg.reproj_max_bad,
                         'min_overlap': cfg.reproj_min_overlap, 'mode': cfg.reproj_gate})
        if skip:
            key = 'bad_tol_mask' if self.log[-1]['region'] == 'mask' else 'bad_tol'
            print(f'  [adapt] REPROJ {"would skip" if cfg.reproj_gate == "observe" else "SKIP"} frame {frame}: '
                  + ', '.join(f'vs {r["ref_frame"]} bad {r[key]:.2f}' for r in refs))
        return cfg.reproj_gate == 'observe' or not skip

    def stats(self):
        return {'n_reproj_checks': self.n_checks, 'n_reproj_skipped': self.n_skipped,
                'n_reproj_abstained': self.n_abstained}
