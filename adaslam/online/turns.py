"""Turn-onset detector for select_policy 'turn_onsets': train the keyframe SHIFT slots before a turn starts.

Ported from the offline study in /storage/user/treh/corners (lagscheme2.detect_ts), which scored it against GT camera-yaw turns
on M2DGR street_01-04: at lag 45 (look-ahead 40 + shift 5) every mid-route turn got a unit a median 4 m before its start, with one
false trigger, and street_02's slow eastern bend was found.

The signal is the camera YAW: the optical axis projected on the plane normal to the mean camera 'up' (camera -y), so pitch and roll
drop out; it is averaged over 5 keyframes. Two centred scores, counted in KEYFRAMES (no metric scale needed, and keyframes are
denser in turns, so a fixed count shrinks in metres exactly where the turn is):

    coarse(t) = yaw(t + 12) - yaw(t - 12)        a turn opens when |coarse| > 25 deg, closes after 2 keyframes < 12 deg or on a sign flip
    fine(t)   = yaw(t + 5)  - yaw(t - 5)         splits a coarse turn at pauses / sign flips (on 20, off 10 deg)

A (sub-)turn is accepted only if the heading AFTER it differs from the heading BEFORE it - >= 45 deg for the coarse turn, >= 30 deg for
a sub-turn (a weave swings out and back) - measured with what the look-ahead allows: the heading at min(turn end + h, newest - 2).

Online, the candidate is slot sa = hi + SHIFT, where hi = counter - 1 - lag is the unit's target; newest = counter - 1, so the
look-ahead from sa is lag - SHIFT. A unit trains on hi exactly when sa is an accepted turn onset.
"""
from __future__ import annotations

import numpy as np
import torch

SHIFT = 5                 # train this many keyframes before the detected onset
SMOOTH = 5                # keyframes in the yaw moving average
COARSE_H, COARSE_ON, COARSE_OFF, COARSE_NET = 12, 25.0, 12.0, 45.0
FINE_H, FINE_ON, FINE_OFF, FINE_NET = 5, 20.0, 10.0, 30.0
CLEAR = 2                 # calm keyframes that close a segment
MIN_LAG = SHIFT + COARSE_H + SMOOTH // 2 + 2     # the coarse score at sa needs sa + h + 2 <= newest


def yaw_series(poses_w2c):
    """Smoothed camera yaw (deg, unwrapped) for (N, 7) world->camera poses [t, q(xyzw)]."""
    from scipy.spatial.transform import Rotation
    R = Rotation.from_quat(poses_w2c[:, 3:7]).inv().as_matrix()          # camera -> world: columns are the camera axes
    up = -R[:, :, 1].mean(0); up /= np.linalg.norm(up)
    z = R[:, :, 2] - np.outer(R[:, :, 2] @ up, up)
    a = np.cross(up, [1.0, 0.0, 0.0])
    if np.linalg.norm(a) < 0.1:
        a = np.cross(up, [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a); b = np.cross(up, a)
    psi = np.degrees(np.unwrap(np.arctan2(z @ b, z @ a)))
    pad = np.pad(psi, (SMOOTH // 2, SMOOTH // 2), mode='edge')
    return np.convolve(pad, np.ones(SMOOTH) / SMOOTH, mode='valid')


def centred(ps, h):
    i = np.arange(len(ps)); return ps[np.minimum(i + h, len(ps) - 1)] - ps[np.maximum(i - h, 0)]


def segments(score, on, off, clear=CLEAR):
    """Signed hysteresis segments [(start, end, sign)]: open at |score| > on, close after `clear` keyframes < off or a sign flip."""
    segs, cur, calm = [], None, 0
    for i, v in enumerate(score):
        sg = np.sign(v)
        if cur is None:
            if abs(v) > on:
                cur, calm = [i, i, sg], 0
        else:
            if abs(v) > on and sg != cur[2]:
                segs.append(tuple(cur)); cur, calm = [i, i, sg], 0; continue
            calm = calm + 1 if abs(v) < off else 0
            if calm >= clear:
                segs.append(tuple(cur)); cur = None
            else:
                cur[1] = i
    if cur:
        segs.append(tuple(cur))
    return segs


def onset_decision(ps, sa, newest):
    """Is slot `sa` an accepted turn onset, using smoothed yaw `ps` of slots 0..newest only? Returns (bool, info dict)."""
    ps = ps[:newest + 1]; n = len(ps); last = newest - 2              # latest smoothed heading that has its full average
    if sa + COARSE_H + 2 > newest or sa < COARSE_H:
        return False, {}
    coarse = centred(ps, COARSE_H); fine = centred(ps, FINE_H)
    # only the scores whose centred windows are fully inside the known poses are trusted
    valid_c = n - COARSE_H - SMOOTH // 2; valid_f = n - FINE_H - SMOOTH // 2
    for a, b, sg in segments(coarse[:valid_c], COARSE_ON, COARSE_OFF):
        if not a <= sa <= b:
            continue
        subs = [(a + x, a + y) for x, y, _ in segments(fine[a:min(b + 1, valid_f)], FINE_ON, FINE_OFF)] or [(a, b)]
        for s0, s1 in subs:
            if s0 != sa:
                continue
            net_c = abs(ps[min(b + COARSE_H, last)] - ps[max(a - COARSE_H, 0)])
            if net_c < COARSE_NET:
                return False, {'coarse': (a, b), 'net_coarse': net_c}
            net_s = abs(ps[min(s1 + FINE_H, last)] - ps[max(s0 - FINE_H, 0)]) if (s0, s1) != (a, b) else net_c
            if net_s < FINE_NET:
                return False, {'coarse': (a, b), 'net_sub': net_s}
            return True, {'coarse': (int(a), int(b)), 'sub': (int(s0), int(s1)), 'net_coarse': float(net_c),
                          'net_sub': float(net_s), 'sign': int(sg)}
    return False, {}


class TurnOnsetDetector:
    """Per-arrival wrapper: reads video.poses, decides whether the slot SHIFT after the unit's target is a turn onset, logs it."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.log = []                 # one row per decision that found an onset (accepted or not)
        self.trained_onsets = set()   # onset frame timestamps already used, so a re-visited slot is not trained twice

    @torch.no_grad()
    def check(self, video, hi, frame_of):
        newest = int(video.counter.value) - 1; sa = hi + SHIFT
        if sa > newest:
            return False
        poses = video.poses[:newest + 1].float().cpu().numpy()
        ok, info = onset_decision(yaw_series(poses), sa, newest)
        if info:
            ts = frame_of(sa)
            if ok and ts in self.trained_onsets:
                ok, info = False, {**info, 'duplicate': True}
            self.log.append({'target_frame': frame_of(hi), 'onset_frame': ts, 'newest': newest, 'accepted': ok,
                             **{k: (list(v) if isinstance(v, tuple) else v) for k, v in info.items()}})
            if ok:
                self.trained_onsets.add(ts)
        return ok
