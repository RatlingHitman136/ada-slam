#!/usr/bin/env python3
"""Generate the FINAL paper campaign: clean 5-seed run configs, one SLURM job per sequence + method.

    /usr/stud/treh/envs/adaslam/bin/python scripts/make_final_configs.py           # write + self-check
    /usr/stud/treh/envs/adaslam/bin/python scripts/make_final_configs.py --check   # self-check only

Writes run_configs/final/<seq>/<job>/{live,init}_<seq>_<job>_s<i>.yaml (seeds 0-4) and
run_configs/final/manifest.txt (one line per job folder: `<folder> <sbatch args>`). One SLURM job runs one folder's
five configs in sequence (scripts/train_seeds.sbatch); scripts/collect_final_results.py tabulates the outputs.

Every config writes under OUT_ROOT outputs/final - a tree of its own, apart from the development scenes - with ONE
SCENE PER SEED (<seq>_s<i>): each seed folder gets its own omni/base repeat beside the adapted arms. Only the `refs` job
builds those reference arms; the adaptation jobs run STAGES [online], so no two jobs ever write the same arm.

Jobs per sequence:
  refs       Omnidata + frozen VGGT-base (STAGES end2end). Neither is seeded: the 5 configs are 5 repeats.
  ours       three-phase continuous adaptation, the validated config unchanged but for seed / naming / OUT_ROOT / STAGES
  fulladapt  naive continuous adaptation (every keyframe trains): the online block of FULL_SRC on this sequence's data
Retargeted sequences (RETARGET: another sequence's recipe on new data, e.g. RELLIS-3D 00001/00003/00004) get only
refs + ours (SEQ_JOBS).
RELLIS only, the prefix-adaptation ablation (init_adapt_pipeline.py: extract -> adapt -> end2end):
  prefix20kf / prefix48kf  the RELLIS prefix recipes of 2026-08, values taken from the original adapters' config.json

Self-check (always run): the online block of every `ours` config equals its source's but for seed, every `fulladapt`
block equals FULL_SRC's but for seed, the prefix configs agree with the recorded adapters on every recorded field, and
EVERY config is loaded by its own driver's PARAMETERS block (runpy, run_name != '__main__' so main() never runs):
runconfig's P.done() refuses a missing or unknown key and the dataclasses validate every field. No GPU is touched.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RC = f'{REPO}/run_configs'
FINAL = 'final'
OUT_ROOT = 'outputs/final'
SEEDS = (0, 1, 2, 3, 4)
PY = '/usr/stud/treh/envs/adaslam/bin/python'

# sequence -> validated source config of Ours (relative to run_configs/) and a label
SEQS = {
    'rellis00000':    ('rellis/live_rellis00000_turnonsets_lag45_phases_dom10x5.yaml', 'RELLIS-3D 00000'),
    'rellis00001':    ('rellis/live_rellis00000_turnonsets_lag45_phases_dom10x5.yaml', 'RELLIS-3D 00001'),
    'rellis00003':    ('rellis/live_rellis00000_turnonsets_lag45_phases_dom10x5.yaml', 'RELLIS-3D 00003'),
    'rellis00004':    ('rellis/live_rellis00000_turnonsets_lag45_phases_dom10x5.yaml', 'RELLIS-3D 00004'),
    'botanic1005_01': ('rellis/live_rellis00000_turnonsets_lag45_phases_dom10x5.yaml', 'BotanicGarden 1005-01'),
    'citrus06_14b':   ('rellis/live_rellis00000_turnonsets_lag45_phases_dom10x5.yaml', 'CitrusFarm 06_14B'),
    'marslvig_amtown01': ('rellis/live_rellis00000_turnonsets_lag45_phases_dom10x5.yaml', 'MARS-LVIG AMtown01'),
    'kitti00':        ('kitti/live_kitti00_f0-1000_turnonsets_lag45_phases.yaml', 'KITTI 00, frames 0-999'),
    'kitti00full':    ('kitti/live_kitti00_full_turnonsets_lag45_phases.yaml', 'KITTI 00, full route'),
    'kitti01':        ('kitti/live_kitti00_full_turnonsets_lag45_phases.yaml', 'KITTI 01, full route'),
    'kitti02':        ('kitti/live_kitti00_full_turnonsets_lag45_phases.yaml', 'KITTI 02, full route'),
    'kitti03':        ('kitti/live_kitti00_full_turnonsets_lag45_phases.yaml', 'KITTI 03, full route'),
    'kitti04':        ('kitti/live_kitti00_full_turnonsets_lag45_phases.yaml', 'KITTI 04, full route'),
    'kitti05':        ('kitti/live_kitti00_full_turnonsets_lag45_phases.yaml', 'KITTI 05, full route'),
    'kitti06':        ('kitti/live_kitti00_full_turnonsets_lag45_phases.yaml', 'KITTI 06, full route'),
    'kitti07':        ('kitti/live_kitti00_full_turnonsets_lag45_phases.yaml', 'KITTI 07, full route'),
    'kitti08':        ('kitti/live_kitti00_full_turnonsets_lag45_phases.yaml', 'KITTI 08, full route'),
    'kitti09':        ('kitti/live_kitti00_full_turnonsets_lag45_phases.yaml', 'KITTI 09, full route'),
    'kitti10':        ('kitti/live_kitti00_full_turnonsets_lag45_phases.yaml', 'KITTI 10, full route'),
    'm2dgr_street01': ('m2dgr/street01/live_m2dgr_street01_full_gauge_ctx0_warmvggt_turnonsets_lag45_phases.yaml',
                       'M2DGR street_01, full route'),
    'm2dgr_street02': ('m2dgr/street02/live_m2dgr_street02_full_gauge_ctx0_warmvggt_turnonsets_lag45_phases.yaml',
                       'M2DGR street_02, full route'),
}
# Sequences that run ANOTHER sequence's validated config on their own data: seq -> (data dir in the source, data dir
# here). Only the five data-block paths change - the recipe (tracking config, BUFFER, online block) is the source's,
# untuned, so these are transfer tests on the same terrain and camera. Added 2026-11-20: RELLIS-3D 00001 / 00003 /
# 00004 (preprocess_rellis3d.py defaults, as 00000; each ends with an in-place pivot + standstill, run whole).
RETARGET = {
    'rellis00001': ('data/RELLIS/00000', 'data/RELLIS/00001'),
    'rellis00003': ('data/RELLIS/00000', 'data/RELLIS/00003'),
    'rellis00004': ('data/RELLIS/00000', 'data/RELLIS/00004'),
    # KITTI 01-10 (2026-11-30): the KITTI 00 full-route recipe (kitti_fg2_a05 tracking, PGBA ON, BUFFER 3000) unchanged
    'kitti01': ('data/KITTI/00', 'data/KITTI/01'),
    'kitti02': ('data/KITTI/00', 'data/KITTI/02'),
    'kitti03': ('data/KITTI/00', 'data/KITTI/03'),
    'kitti04': ('data/KITTI/00', 'data/KITTI/04'),
    'kitti05': ('data/KITTI/00', 'data/KITTI/05'),
    'kitti06': ('data/KITTI/00', 'data/KITTI/06'),
    'kitti07': ('data/KITTI/00', 'data/KITTI/07'),
    'kitti08': ('data/KITTI/00', 'data/KITTI/08'),
    'kitti09': ('data/KITTI/00', 'data/KITTI/09'),
    'kitti10': ('data/KITTI/00', 'data/KITTI/10'),
}
# NEW DATASETS (added 2026-11-21) run the same RELLIS 00000 recipe - online block AND tracking config
# (config/rellis_config.yaml: alpha 0.01, PGBA off) - untouched, on data prepared by
# scripts/preprocess_{botanicgarden,citrusfarm,marslvig}.py. Per sequence only the four data paths,
# DEPTHS (null: no depth GT is written, the run driver never reads it) and the keyframe BUFFER (a hard
# cap, sized from the expected keyframe count: DROID's motion filter thresholds flow at 1/8 res) change.
NEWDATA = {
    'botanic1005_01':    dict(src='data/RELLIS/00000', data='data/BotanicGarden/1005_01', buffer=1200),
    'citrus06_14b':      dict(src='data/RELLIS/00000', data='data/CitrusFarm/06_14B', buffer=3100),   # > 3022 frames: the low 102-deg ZED makes ~every 2nd frame a keyframe (1500 overflowed at frame 2655)
    'marslvig_amtown01': dict(src='data/RELLIS/00000', data='data/MARS-LVIG/AMtown01', buffer=2500),
}
NEWDATA_KEYS = ('DATA', 'COLORS', 'GT_TRAJ', 'CALIB')
LIVE_JOBS = ('refs', 'ours', 'fulladapt')
SEQ_JOBS = {s: ('refs', 'ours') for s in RETARGET}   # live jobs per sequence; default LIVE_JOBS
DATA_KEYS = ('DATA', 'COLORS', 'DEPTHS', 'GT_TRAJ', 'CALIB')

# the validated full-adaptation online block (select_policy all, lag 5, recent window, warm-up self, gates off);
# street_01's is identical (checked below)
FULL_SRC = 'm2dgr/street02/live_m2dgr_street02_full_gauge_ctx0_warmvggt.yaml'
FULL_TWIN = 'm2dgr/street01/live_m2dgr_street01_full_gauge_ctx0_warmvggt.yaml'

# sbatch resources per job: (--time, per-run timeout, extra args). The seeds run IN SEQUENCE, so --time ~ 5 x run x 1.5
# (estimates from recorded train_seconds); the per-run timeout kills one hung seed (HI-SLAM2 exceptions have hung jobs
# for hours) and lets the rest run.
RES = {
    ('rellis00000', 'refs'): ('8:00:00', '1.5h', ''),
    ('rellis00000', 'ours'): ('8:00:00', '1.5h', ''),
    ('rellis00000', 'fulladapt'): ('2-00:00:00', '9h', ''),
    ('rellis00000', 'prefix20kf'): ('8:00:00', '1.5h', ''),
    ('rellis00000', 'prefix48kf'): ('8:00:00', '1.5h', ''),
    ('rellis00001', 'refs'): ('8:00:00', '1.5h', ''),
    ('rellis00001', 'ours'): ('8:00:00', '1.5h', ''),
    ('rellis00003', 'refs'): ('8:00:00', '1.5h', ''),
    ('rellis00003', 'ours'): ('8:00:00', '1.5h', ''),
    ('rellis00004', 'refs'): ('8:00:00', '1.5h', ''),
    ('rellis00004', 'ours'): ('8:00:00', '1.5h', ''),
    ('kitti01', 'refs'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti01', 'ours'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti02', 'refs'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti02', 'ours'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti03', 'refs'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti03', 'ours'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti04', 'refs'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti04', 'ours'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti05', 'refs'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti05', 'ours'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti06', 'refs'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti06', 'ours'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti07', 'refs'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti07', 'ours'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti08', 'refs'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti08', 'ours'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti09', 'refs'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti09', 'ours'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti10', 'refs'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti10', 'ours'): ('1-00:00:00', '4h', '--mem=128G'),
    ('botanic1005_01', 'refs'): ('1-00:00:00', '3h', ''),
    ('botanic1005_01', 'ours'): ('1-00:00:00', '3h', ''),
    ('botanic1005_01', 'fulladapt'): ('2-00:00:00', '6h', ''),
    ('citrus06_14b', 'refs'): ('1-00:00:00', '3h', '--mem=128G'),
    ('citrus06_14b', 'ours'): ('1-00:00:00', '3h', '--mem=128G'),
    ('citrus06_14b', 'fulladapt'): ('4-00:00:00', '12h', '--mem=128G'),
    ('marslvig_amtown01', 'refs'): ('1-00:00:00', '4h', '--mem=128G'),
    ('marslvig_amtown01', 'ours'): ('1-00:00:00', '4h', '--mem=128G'),
    ('marslvig_amtown01', 'fulladapt'): ('3-00:00:00', '10h', '--mem=128G'),
    ('kitti00', 'refs'): ('8:00:00', '1.5h', ''),
    ('kitti00', 'ours'): ('8:00:00', '1.5h', ''),
    ('kitti00', 'fulladapt'): ('2-00:00:00', '9h', ''),
    ('kitti00full', 'refs'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti00full', 'ours'): ('1-00:00:00', '4h', '--mem=128G'),
    ('kitti00full', 'fulladapt'): ('3-00:00:00', '14h', '--mem=128G'),
    ('m2dgr_street01', 'refs'): ('1-00:00:00', '4h', ''),
    ('m2dgr_street01', 'ours'): ('1-00:00:00', '4h', ''),
    ('m2dgr_street01', 'fulladapt'): ('4-00:00:00', '19h', ''),
    ('m2dgr_street02', 'refs'): ('1-00:00:00', '4h', ''),
    ('m2dgr_street02', 'ours'): ('1-00:00:00', '4h', ''),
    ('m2dgr_street02', 'fulladapt'): ('3-00:00:00', '14h', ''),
}

JOB_TEXT = {
    'refs': ('Reference arms: Omnidata and frozen VGGT-base (END2END_PRIORS), STAGES end2end only. Neither arm is\n'
             '# seeded - `online.seed` is inert here - so the 5 configs of this job are 5 repeats measuring run-to-run\n'
             '# nondeterminism. ONLINE_NAME is required by the driver but unused (it only holds run_config.yaml).'),
    'ours': ('OURS: three-phase continuous adaptation - a domain unit on the first 10 keyframes, an anchor burst\n'
             '# (select_n units every select_k arrivals), then a unit at every turn onset (lag 45, camera-yaw detector,\n'
             '# online/turns.py); anchor and turn units replay ALL previous units (window_source all_units). The\n'
             '# validated config, unchanged but for seed / SCENE / ONLINE_NAME / OUT_ROOT / STAGES. STAGES online\n'
             '# only: the omni / base arms of this seed scene are the refs job\'s.'),
    'fulladapt': ('NAIVE CONTINUOUS ADAPTATION: every arriving keyframe trains (select_policy all, lag 5, recent\n'
                  f'# window, VGGT-base warm-up, no gates) - the online block of {FULL_SRC},\n'
                  '# on this sequence\'s data / tracking config / BUFFER. STAGES online only (refs job builds omni/base).'),
}


def read(rel):
    return open(f'{RC}/{rel}').read()


def online_block(text):
    """{key: raw value token} of the `online:` section (inline comments dropped)."""
    m = re.search(r'^online:\n((?:(?:  .*|\s*)\n)*)', text, flags=re.M)
    assert m, 'no online: section'
    out = {}
    for line in m.group(1).splitlines():
        mm = re.match(r'^  (\w+): (.*?)(\s+#.*)?$', line)
        if mm:
            out[mm.group(1)] = mm.group(2).strip()
    return out


def sub_top(text, key, val):
    """Replace a top-level `KEY: value  # comment` line wholesale (single-line values only)."""
    t, n = re.subn(rf'^{key}:[^\n]*$', f'{key}: {val}', text, flags=re.M)
    assert n == 1, f'top-level {key}: {n} matches'
    return t


def sub_online(text, key, val):
    """Replace the value token of `  key:` (2-space indent: the online / lora / end2end sections), keeping comments."""
    t, n = re.subn(rf'^(  {key}: )\S+', lambda m: m.group(1) + str(val), text, flags=re.M)
    assert n == 1, f'online {key}: {n} matches'
    return t


def body(text):
    """Drop the source's header history: keep from the data-section marker on."""
    i = text.find('# ---------------------------------------------------------------- data')
    assert i >= 0, 'no data-section marker'
    return text[i:]


def header(seq, job, seed, src, name, driver):
    label = SEQS[seq][1]
    desc = JOB_TEXT.get(job, '')
    retarget = ''
    if seq in RETARGET:
        old, new = RETARGET[seq]
        retarget = (f'# RETARGETED: the source\'s recipe run unchanged on {new} (data paths were {old}) - a transfer\n'
                    f'# test, nothing re-tuned for this sequence.\n')
    if seq in NEWDATA:
        nd = NEWDATA[seq]
        retarget = (f'# NEW DATASET: the source\'s recipe (online block + tracking config) run unchanged on {nd["data"]};\n'
                    f'# only the data paths, DEPTHS (null - no depth GT) and BUFFER ({nd["buffer"]}) differ. Nothing re-tuned.\n')
    return (f'# FINAL CAMPAIGN - {label} - job `{job}` - seed {seed} (of {SEEDS[0]}-{SEEDS[-1]}).\n'
            f'# {desc}\n'
            f'{retarget}'
            f'#\n'
            f'# Generated by scripts/make_final_configs.py from {src}.\n'
            f'# Do not edit by hand: change the generator and regenerate, so all five seeds stay identical.\n'
            f'# Outputs: {OUT_ROOT}/{{adapt,test/end2end}}/<this SCENE>/ - a tree apart from the development runs.\n'
            f'#\n'
            f'#   sbatch scripts/train_seeds.sbatch {FINAL}/{seq}/{job}        # the whole job: seeds 0-4 in sequence\n'
            f'#   python {driver} -c {FINAL}/{seq}/{job}/{name}   # this seed alone\n'
            f'#\n')


def live_configs():
    """{(seq, job, seed): (path, text)} for refs / ours / fulladapt."""
    full = online_block(read(FULL_SRC))
    assert online_block(read(FULL_TWIN)) == full, 'street_01 and street_02 full-adaptation blocks differ'
    out = {}
    for seq, (src, _) in SEQS.items():
        src_text = read(src)
        src_online = online_block(src_text)
        assert set(src_online) == set(full), f'{src}: online keys differ from {FULL_SRC}'
        for job in SEQ_JOBS.get(seq, LIVE_JOBS):
            for seed in SEEDS:
                name = f'live_{seq}_{job}_s{seed}'
                t = body(src_text)
                if seq in RETARGET:
                    old, new = RETARGET[seq]
                    t, n = re.subn(rf'^((?:{"|".join(DATA_KEYS)}): ){re.escape(old)}(?=/|\s|$)',
                                   lambda mm: mm.group(1) + new, t, flags=re.M)
                    want = sum(bool(re.search(rf'^{k}: {re.escape(old)}(?=/|\s|$)', src_text, flags=re.M)) for k in DATA_KEYS)
                    assert n == want and old not in t, f'{name}: retarget {old} -> {new}: {n} of {want} paths'
                    t = sub_top(t, 'STOP', 'null')       # drops a source-specific "# the whole sequence: N frames" note
                    assert os.path.isdir(f'{REPO}/{new}/colors'), f'{name}: {new} not preprocessed'
                if seq in NEWDATA:
                    nd = NEWDATA[seq]
                    t, n = re.subn(rf'^((?:{"|".join(NEWDATA_KEYS)}): ){re.escape(nd["src"])}(?=/|\s|$)',
                                   lambda mm: mm.group(1) + nd['data'], t, flags=re.M)
                    assert n == len(NEWDATA_KEYS), f'{name}: {n} data paths'
                    t = sub_top(t, 'DEPTHS', 'null                          # no depth GT for this dataset; unread by the driver')
                    t = sub_top(t, 'BUFFER', str(nd['buffer']))
                    assert nd['src'] not in t, f'{name}: {nd["src"]} still referenced'
                    for f in ('colors', 'traj_tum.txt', 'calib.txt'):
                        assert os.path.exists(f'{REPO}/{nd["data"]}/{f}'), f'{name}: {nd["data"]}/{f} missing'
                t = sub_top(t, 'SCENE', f'{seq}_s{seed}')
                t = sub_top(t, 'OUT_ROOT', OUT_ROOT)
                t = sub_top(t, 'ONLINE_NAME', f'live_{job}')
                t = sub_top(t, 'END2END_PRIORS', '[omnidata, vggt_base]')
                t = sub_top(t, 'STAGES', '[end2end]' if job == 'refs' else '[online]')
                t = sub_online(t, 'seed', seed)
                if job == 'fulladapt':
                    for k, v in full.items():
                        if k != 'seed' and src_online[k] != v:
                            t = sub_online(t, k, v)
                got = online_block(t)
                want = dict(full if job == 'fulladapt' else src_online, seed=str(seed))
                assert got == want, f'{name}: online block mismatch {set(k for k in want if got.get(k) != want[k])}'
                text = header(seq, job, seed, src, name, 'scripts/online_adapt_pipeline.py') + t
                out[(seq, job, seed)] = (f'{RC}/{FINAL}/{seq}/{job}/{name}.yaml', text)
    return out


# ------------------------------------------------------------------------------------------------- RELLIS prefix
# The two prefix recipes, as run 2026-08-04 (p10) / 2026-08-09 (p6). Every adapt value the original adapter recorded
# in its config.json is checked against these below; the fields it did not record did not exist then, and are set to
# the value that reproduces the code of that time (monocular, no target gauge, every exported kf, tail split).
PREFIX = {
    'prefix20kf': dict(fraction=6, epochs=20, train_frac=1.0, adapter='wonline_r8_e20_w10_p6',
                       extract='dense_kf_p6', old_ate=24.39,
                       desc='20 keyframes (FRACTION 6 = frames 0-169), wonline window 10, 20 passes per window'),
    'prefix48kf': dict(fraction=10, epochs=3, train_frac=0.9, adapter='wonline_r8_e3_w10_p10',
                       extract='dense_kf_p10', old_ate=23.50,
                       desc='48 keyframes (FRACTION 10 = frames 0-283; last 10% held out = 43 train kf), wonline '
                            'window 10, 3 passes per window'),
}
PREFIX_TEMPLATE = """\
# ---------------------------------------------------------------- data (preprocessing is NOT here)
SCENE: {scene}
DATA: data/RELLIS/00000
COLORS: data/RELLIS/00000/colors
DEPTHS: data/RELLIS/00000/depths      # extract accuracy table only - never reaches HI-SLAM2
GT_TRAJ: data/RELLIS/00000/traj_tum.txt
CALIB: data/RELLIS/00000/calib.txt
CONFIG: config/rellis_config.yaml     # alpha 0.01, PGBA off - the same tracking config as every RELLIS arm
DROID_WEIGHTS: pretrained_models/droid.pth
UNDISTORT: false
CROP_BORDER: 0

# ---------------------------------------------------------------- run control
STAGES: [extract, adapt, end2end]     # prefix SLAM -> LoRA on its depth -> full-sequence run with the frozen adapter
SKIP_EXISTING: true
MIN_FREE_VRAM_MB: 20000
FRACTION: {fraction}                  # % of the 2847-frame sequence the prefix covers
START: 0
STOP: null
STREAM_RES: 218240                    # -> a 368x584 stream on RELLIS, as the 2026-08 extracts
DEPTH_PNG_SCALE: 256.0
RENDER_EVAL: false

# ---------------------------------------------------------------- names and lineage
OUT_ROOT: {out_root}
EXTRACT_NAME: {job}
ADAPT_NAME: {adapt_name}
EXTRACT_PRIOR: null                   # Omnidata, as the 2026-08 extracts were tracked
ADAPT_INIT_NAME: null
VGGT_HW: [322, 518]                   # pinned to what the original adapters recorded
END2END_PRIORS: [{adapt_dir}]   # only the adapter: omni/base of this seed scene are the refs job's
PRIOR_PRIORS: [omnidata, vggt_base]   # the prior stage is not run

# ---------------------------------------------------------------- the prefix extract (denser keyframes)
extract:
  kf_motion_thresh: 1.2
  kf_init_thresh: 4.0
  kf_redundant_thresh: 2.0
  kf_covis_thresh: 0.1
  buffer: 1500
  mask_filter_thresh: 0.005
  mask_min_count: 2
  mask_min_disp_ratio: 0.5

# ---------------------------------------------------------------- the adapter structure
lora:
  weights: pretrained_models/vggt
  rank: 8
  alpha: 8                            # the prefix recipes' alpha (Ours uses 16)
  targets: [attn.qkv, attn.proj, mlp.fc1, mlp.fc2]
  patch_embed: false

# ---------------------------------------------------------------- prefix adaptation (2026-08 loss: no target gauge,
# depth scale coupled to VGGT's pose scale, pose loss on)
adapt:
  p_single_view: 1
  max_left: 4
  max_right: 4
  radius: 8
  context_kf: 0
  context_stride: 1
  normalize_target: false
  gauge_clamp: 2.0
  gauge_min_pixels: 256
  gauge_pose: false
  adapt_style: wonline
  epochs: {epochs}                      # passes over each window
  batch_size: 2
  window_size: 10
  lr: 1.0e-4
  weight_decay: 0.0
  grad_clip: 1.0
  lambda_pose: 1.0
  coupled_scale: true
  min_mask_pixels: 16
  seed: {seed}
  log_every: 20
  kf_fraction: 1.0
  val_source: tail
  train_frac: {train_frac}
  eval_on_val: true
  eval_on_train: true
  eval_every_epoch: false
  eval_max_kf: 100
  keep_best: false
  checkpoint_every: 0

# ---------------------------------------------------------------- the full-sequence arm
end2end:
  length: 100000
  buffer: 600                         # as every RELLIS live arm (~230 keyframes kept)
  omni_normal_ckpt: pretrained_models/omnidata_dpt_normal_v2.ckpt
  omni_normal_hw: [512, 512]

prior:
  eval_min_depth: 1.0
  eval_max_depth: 50.0
  eval_samples_per_frame: 20000
  seed: 0
  omni_normal_ckpt: pretrained_models/omnidata_dpt_normal_v2.ckpt
  omni_normal_hw: [512, 512]
"""


def prefix_configs():
    import yaml
    out = {}
    for job, p in PREFIX.items():
        rec = json.load(open(f'{REPO}/outputs/adapt/rellis_00000/{p["adapter"]}/config.json'))
        ext = yaml.safe_load(open(f'{REPO}/outputs/extract/rellis_00000/{p["extract"]}/full/extract_config.yaml'))
        for seed in SEEDS:
            scene = f'rellis00000_s{seed}'
            adapt_name = f'{job}_wonline_e{p["epochs"]}_w10'
            name = f'init_rellis00000_{job}_s{seed}'
            t = PREFIX_TEMPLATE.format(scene=scene, fraction=p['fraction'], out_root=OUT_ROOT, job=job,
                                       adapt_name=adapt_name, adapt_dir=f'{OUT_ROOT}/adapt/{scene}/{adapt_name}',
                                       epochs=p['epochs'], seed=seed, train_frac=p['train_frac'])
            v = yaml.safe_load(t)
            # every field the 2026-08 adapter recorded must agree (seed excepted: that is the variable)
            a, lo = v['adapt'], v['lora']
            want = {'rank': lo['rank'], 'alpha': lo['alpha'], 'targets': list(lo['targets']),
                    'lora_patch_embed': lo['patch_embed'], 'vggt_hw': v['VGGT_HW'], 'weights': lo['weights']}
            want.update({k: a[k] for k in ('adapt_style', 'epochs', 'batch_size', 'window_size', 'lr', 'weight_decay',
                                           'grad_clip', 'lambda_pose', 'coupled_scale', 'p_single_view', 'max_left',
                                           'max_right', 'radius', 'train_frac', 'keep_best', 'checkpoint_every')})
            bad = {k: (w, rec.get(k)) for k, w in want.items() if rec.get(k) != w}
            assert not bad, f'{name}: differs from the recorded {p["adapter"]}: {bad}'
            assert rec['split_at'] == 2847 * p['fraction'] // 100, f'{name}: FRACTION does not give split_at'
            tr = ext['Tracking']
            e = v['extract']
            assert (tr['motion_filter']['thresh'], tr['motion_filter']['init_thresh'], tr['frontend']['keyframe_thresh'],
                    tr['backend']['covis_thresh']) == (e['kf_motion_thresh'], e['kf_init_thresh'],
                                                       e['kf_redundant_thresh'], e['kf_covis_thresh']), name
            head = (f'# FINAL CAMPAIGN - RELLIS-3D 00000 - job `{job}` (PREFIX-ADAPTATION ABLATION) - seed {seed} '
                    f'(of {SEEDS[0]}-{SEEDS[-1]}).\n'
                    f'# {p["desc"]}; LoRA trained once on the prefix, then frozen for the full run. 2026-08 single run:\n'
                    f'# ATE {p["old_ate"]} m ({p["adapter"]}, extract {p["extract"]}). The extract SLAM run is not\n'
                    f'# seeded either, so seed varies the LoRA init / data order on top of run-to-run nondeterminism.\n'
                    f'#\n'
                    f'# Generated by scripts/make_final_configs.py from outputs/adapt/rellis_00000/{p["adapter"]}/config.json\n'
                    f'# and outputs/extract/rellis_00000/{p["extract"]}/full/extract_config.yaml (every recorded field\n'
                    f'# is asserted equal). Do not edit by hand: change the generator and regenerate.\n'
                    f'# Outputs: {OUT_ROOT}/{{extract,adapt,test/end2end}}/{scene}/\n'
                    f'#\n'
                    f'#   sbatch scripts/train_seeds.sbatch {FINAL}/rellis00000/{job}      # the whole job: seeds 0-4\n'
                    f'#   python scripts/init_adapt_pipeline.py -c {FINAL}/rellis00000/{job}/{name}   # this seed alone\n'
                    f'#\n')
            out[('rellis00000', job, seed)] = (f'{RC}/{FINAL}/rellis00000/{job}/{name}.yaml', head + t)
    return out


def driver_check(path):
    """Load `path` through its own driver's PARAMETERS block (no main()). Returns (path, ok, message)."""
    drv = 'online_adapt_pipeline.py' if os.path.basename(path).startswith('live_') else 'init_adapt_pipeline.py'
    code = (f"import sys, runpy; sys.argv = ['{drv}', '-c', {path!r}]; "
            f"g = runpy.run_path('scripts/{drv}', run_name='parse_check'); "
            f"print('OK', g['SCENE_KEY'], g.get('ONLINE_NAME', g.get('ADAPT_NAME')), g['STAGES'], g['OUT_ROOT'])")
    r = subprocess.run([PY, '-c', code], cwd=REPO, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()
    return path, r.returncode == 0 and tail and tail[-1].startswith('OK'), tail[-1] if tail else ''


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--check', action='store_true', help='only re-run the driver check on the existing configs')
    ap.add_argument('-j', type=int, default=8, help='parallel driver checks')
    args = ap.parse_args()

    if not args.check:
        cfgs = {**live_configs(), **prefix_configs()}
        for path, text in cfgs.values():
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, 'w').write(text)
        jobs = sorted({(s, j) for s, j, _ in cfgs})
        assert set(jobs) == set(RES), f'RES does not cover exactly the jobs: {set(jobs) ^ set(RES)}'
        order = {'refs': 0, 'ours': 1, 'prefix20kf': 2, 'prefix48kf': 3, 'fulladapt': 4}
        lines = ['# FINAL CAMPAIGN - one SLURM job per line: <job folder under run_configs/> <sbatch args>.',
                 '# Generated by scripts/make_final_configs.py. Submit one line:',
                 '#   sbatch <args> scripts/train_seeds.sbatch <folder>',
                 '# or all of them:',
                 f'#   SBATCH_SCRIPT=scripts/train_seeds.sbatch MAX_TRIES=2 nohup {REPO}/scripts/submit_when_free.sh '
                 f'{RC}/{FINAL}/manifest.txt 20 > /storage/user/treh/final_submit.log 2>&1 &   # absolute: any cwd',
                 '# RUN_TIMEOUT = per-seed limit (coreutils timeout); --time covers the five seeds in sequence.']
        for s, j in sorted(jobs, key=lambda x: (list(SEQS).index(x[0]), order[x[1]])):
            t, rt, extra = RES[(s, j)]
            lines.append(f'{FINAL}/{s}/{j} --time={t} --export=ALL,RUN_TIMEOUT={rt}' + (f' {extra}' if extra else ''))
        open(f'{RC}/{FINAL}/manifest.txt', 'w').write('\n'.join(lines) + '\n')
        print(f'wrote {len(cfgs)} configs in {len(jobs)} job folders + {RC}/{FINAL}/manifest.txt')

    paths = sorted(os.path.join(d, f) for d, _, fs in os.walk(f'{RC}/{FINAL}') for f in fs if f.endswith('.yaml'))
    print(f'driver check of {len(paths)} configs ({args.j} in parallel) ...')
    with ThreadPoolExecutor(args.j) as ex:
        res = list(ex.map(driver_check, paths))
    bad = [r for r in res if not r[1]]
    for p, ok, msg in res:
        print(f'  {"ok  " if ok else "FAIL"} {os.path.relpath(p, RC)}: {msg}')
    if bad:
        sys.exit(f'{len(bad)} of {len(res)} configs FAILED the driver check')
    print(f'all {len(res)} configs pass their driver')


if __name__ == '__main__':
    main()
