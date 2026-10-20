"""The rotation gate: no adaptation through a turn, seen coming thanks to the lag.

The trainer adapts on the settled target hi = counter - 1 - lag. When a keyframe arrives, the extractor
runs BEFORE video.append (motion_filter.py:96,120), so slots 0..counter-1 are all tracked keyframes and
the `lag` keyframes after the target - hi+1 .. counter-1 - are already posed. A turn in them is a turn
the target is about to enter, or is still in.

THE SIGNAL is the NET rotation angle between the target and the newest tracked keyframe:

    R_rel = R_newest . R_hi^T,    theta = 2 acos |q_w(R_rel)|    in degrees, 0..180

the axis-angle magnitude, so it counts rotation about ANY axis (yaw, pitch, roll alike) and is the same
in camera or world coordinates - no gravity direction needed, which monocular SLAM does not have. On the
M2DGR driving routes it equals the heading change (correlation 1.000 against GT). It is NET: a left-right
weave inside the look-ahead cancels, which is what separates a turn from steering wobble there.

THE LATCH is absolute: open -> blocked when theta > rot_on_deg; blocked -> open after rot_clear
consecutive arrivals with theta < rot_off_deg. No reference and no history, so it cannot freeze the way
a reference learned in a calm warm-up did (street_03 smoke run: blocked from frame 566 to the end).
Offline replay on the four observe runs at 30 / 15 deg: street_02 2-7 % of arrivals blocked, street_01
and street_03 56-59 % - they turn far more.

Also logged, never gating: the PATH angle (sum of consecutive-pair angles over the look-ahead), which
catches fast back-and-forth rotation the net angle cancels - kept for handheld / drone data later.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def look_ahead_angles(video, hi, newest):
    """(net, path, pairs) rotation in degrees from slot `hi` to slot `newest`; (None, None, []) if newest <= hi.

    net  = angle of R_newest R_hi^T;  pairs = each consecutive pair's angle;  path = their sum.
    Read-only over video.poses (world -> camera), one batched lietorch call.
    """
    from lietorch import SE3
    if newest <= hi:
        return None, None, []
    with torch.amp.autocast('cuda', enabled=False):
        P = video.poses[hi:newest + 1].float()
        ang = lambda G: torch.rad2deg(2 * torch.acos(G.data[..., 6].abs().clamp(max=1.0)))
        net = ang(SE3(P[-1:]) * SE3(P[:1]).inv())[0]
        pairs = ang(SE3(P[1:]) * SE3(P[:-1]).inv())
    return float(net), float(pairs.sum()), [round(float(x), 3) for x in pairs]


class RotationGate:
    """The latch and its log. `check` is called once per distinct arrival."""

    def __init__(self, cfg, frame_fn):
        self.cfg = cfg
        self.frame = frame_fn                 # slot -> absolute frame index (LiveTrainer.frame)
        self.blocked = False
        self.calm = 0
        self.episodes = 0
        self.n_checks = 0
        self.n_blocked = 0
        self.first_block_frame = None
        self.log = []

    def check(self, video, hi, frame, unit):
        """May the arrival whose settled target is slot `hi` train? Logs every call.

        Under rot_gate 'observe' the latch runs and is logged exactly as under 'on', but this always
        returns True - so a run can be replayed for any threshold without changing what it trains.
        """
        cfg = self.cfg
        newest = video.counter.value - 1
        net, path, pairs = look_ahead_angles(video, hi, newest)
        event = None
        if net is not None:
            if not self.blocked and net > cfg.rot_on_deg:
                self.blocked, self.calm, event = True, 0, 'block'
                self.episodes += 1
                if self.first_block_frame is None:
                    self.first_block_frame = frame
            elif self.blocked:
                self.calm = self.calm + 1 if net < cfg.rot_off_deg else 0
                if self.calm >= cfg.rot_clear:
                    self.blocked, event = False, 'release'
        self.n_checks += 1
        if self.blocked:
            self.n_blocked += 1
        self.log.append({'frame': frame, 'unit': unit, 'net_deg': net, 'path_deg': path, 'pair_deg': pairs,
                         'newest_frame': self.frame(video, newest) if newest > hi else None,
                         'blocked': self.blocked, 'calm': self.calm, 'event': event,
                         'on_deg': cfg.rot_on_deg, 'off_deg': cfg.rot_off_deg, 'mode': cfg.rot_gate})
        if event:
            print(f'  [adapt] ROTATION {event.upper()} at frame {frame}: {net:.1f} deg to frame '
                  f'{self.frame(video, newest)}' + (' (observe only)' if cfg.rot_gate == 'observe' else ''))
        return cfg.rot_gate == 'observe' or not self.blocked

    def stats(self):
        return {'n_rot_checks': self.n_checks, 'n_rot_blocked': self.n_blocked,
                'n_rot_episodes': self.episodes, 'first_rot_block_frame': self.first_block_frame}
