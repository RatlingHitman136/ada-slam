#!/usr/bin/env python3
"""Tabulate the FINAL campaign (scripts/make_final_configs.py) into an Excel workbook + a CSV of every run.

    python3 scripts/collect_final_results.py                 # outputs/final -> outputs/final/final_results.xlsx
    python3 scripts/collect_final_results.py --root DIR --out FILE.xlsx

Runs with the SYSTEM python3 (stdlib + openpyxl; the adaslam venv has no openpyxl). Safe to run at any time: runs not
finished yet are listed as missing / incomplete and every cell built on fewer than 5 runs says so.

Reads outputs/final/test/end2end/<seq>_s<seed>[_f0-1000]/<arm>/results.json (ate_all = evo APE RMSE after a Sim(3) fit
over the whole run) and joins the adapter's outputs/final/adapt/<scene>/<adapter>/config.json (units, optimiser steps,
trained keyframes, train time).

Sheets - every aggregate is an Excel FORMULA over the Runs sheet, so editing a run there updates every table:
  Main                 methods x sequences, "mean ± std" (sample std, n-1) + numeric mean / std / n blocks; best mean
                       per sequence in bold
  Prefix vs continuous RELLIS 00000: Omnidata, frozen VGGT, the two prefix recipes and Ours, ATE + adaptation cost
  Cost                 adapted methods: mean units, optimiser steps, trained keyframes, train time
  Runs                 one row per expected (sequence, method, seed) + anything unexpected found on disk
"""
import argparse
import csv
import json
import math
import os
import re
import statistics

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

SEEDS = (0, 1, 2, 3, 4)
# scene stem -> column label, in table order
# The final table's sequences (2026-11-30: RELLIS 00001, RELLIS 00004 and BotanicGarden 1005-01 added; 2026-12-02:
# KITTI 03 and 04). Scenes of any other sequence under the root (rellis00003, citrus06_14b, marslvig_amtown01, the other
# KITTI 01-10 sequences) are left out of the workbook.
SEQS = {
    'rellis00000': 'RELLIS-3D 00000',
    'rellis00001': 'RELLIS-3D 00001',   # refs + ours only (make_final_configs.py RETARGET)
    'rellis00004': 'RELLIS-3D 00004',   # refs + ours only (make_final_configs.py RETARGET)
    'botanic1005_01': 'BotanicGarden 1005-01',
    'kitti00': 'KITTI 00 (f0-1000)',
    'kitti00full': 'KITTI 00 (full)',
    'kitti03': 'KITTI 03',              # refs + ours only (make_final_configs.py RETARGET of the KITTI 00 full recipe)
    'kitti04': 'KITTI 04',              # refs + ours only
    'm2dgr_street01': 'M2DGR street_01',
    'm2dgr_street02': 'M2DGR street_02',
}
REFS_OURS_ONLY = {'rellis00001', 'rellis00003', 'rellis00004', 'kitti03', 'kitti04'}   # no fulladapt job is generated for these
# 'Ours' read from somewhere other than <root>/test/end2end/<seq>_s<seed>/live_ours_live. BotanicGarden's Ours is the
# anchor-tuned schedule from the BotanicGarden sweep (7 anchors every 10 arrivals; same tracker config, data and
# frozen/Omnidata references as the final campaign), 5 seeds; the final-recipe Ours runs stay in the Runs sheet as
# '(superseded)' rows.
OURS_SOURCE = {
    'botanic1005_01': dict(root='outputs/sweep_botanic', scene='botanic1005_01_anchors10_s{seed}', arm='live_anchors10_live',
                           superseded='(superseded) Ours, final recipe 7 anchors x 4'),
}
MAIN_METHODS = ('Omnidata', 'Frozen VGGT', 'Full continuous adaptation', 'Ours')
PREFIX_METHODS = ('Prefix 20 kf', 'Prefix 48 kf')
ADAPTED = ('Full continuous adaptation', 'Ours') + PREFIX_METHODS


def method_of(arm):
    """Arm folder -> method row (None = not a final-campaign arm)."""
    if arm == 'omni':
        return 'Omnidata'
    if arm == 'base':
        return 'Frozen VGGT'
    if arm == 'live_fulladapt_live':
        return 'Full continuous adaptation'
    if arm == 'live_ours_live':
        return 'Ours'
    if arm.startswith('prefix20kf'):
        return 'Prefix 20 kf'
    if arm.startswith('prefix48kf'):
        return 'Prefix 48 kf'
    return None


def adapter_dir(root, scene, arm):
    if arm.endswith('_live'):
        return f'{root}/adapt/{scene}/{arm[:-len("_live")]}'
    if arm.startswith('prefix'):
        return f'{root}/adapt/{scene}/{arm}'
    return None


def cost(cfg):
    """(units, optimiser steps, trained keyframes, train seconds) from an adapter config.json."""
    units = cfg.get('n_units')
    steps = cfg.get('n_opt_steps')
    if steps is None and cfg.get('steps_per_epoch') is not None and units is not None:
        steps = cfg['steps_per_epoch'] * units          # init driver: steps per training unit (wonline window)
    return units, steps, cfg.get('n_train_kf'), cfg.get('train_seconds')


def scan(root):
    """One dict per run found on disk or expected by the campaign."""
    e2e = f'{root}/test/end2end'
    found = {}
    if os.path.isdir(e2e):
        for scene in sorted(os.listdir(e2e)):
            m = re.fullmatch(r'(?P<seq>.+)_s(?P<seed>\d+)(?:_f\d+-\d+)?', scene)
            if not m or not os.path.isdir(f'{e2e}/{scene}'):
                continue
            seq, seed = m.group('seq'), int(m.group('seed'))
            if seq not in SEQS:
                continue
            for arm in sorted(os.listdir(f'{e2e}/{scene}')):
                path = f'{e2e}/{scene}/{arm}'
                if not os.path.isdir(path):
                    continue
                method = method_of(arm) or f'(unexpected) {arm}'
                if method == 'Ours' and seq in OURS_SOURCE:
                    method = OURS_SOURCE[seq]['superseded']
                row = dict(seq=seq, method=method, seed=seed, ate=None, status='incomplete', units=None,
                           steps=None, train_kf=None, train_s=None, path=os.path.relpath(path))
                res = f'{path}/results.json'
                if os.path.exists(res):
                    row['ate'] = json.load(open(res)).get('ate_all')
                    row['status'] = 'ok' if row['ate'] is not None else 'no ate_all'
                ad = adapter_dir(root, scene, arm)
                if ad and os.path.exists(f'{ad}/config.json'):
                    row['units'], row['steps'], row['train_kf'], row['train_s'] = cost(json.load(open(f'{ad}/config.json')))
                found[(seq, method, seed)] = row
    for seq, src in OURS_SOURCE.items():
        for seed in SEEDS:
            scene = src['scene'].format(seed=seed)
            path = f'{src["root"]}/test/end2end/{scene}/{src["arm"]}'
            if not os.path.isdir(path):
                continue
            row = dict(seq=seq, method='Ours', seed=seed, ate=None, status='incomplete', units=None, steps=None,
                       train_kf=None, train_s=None, path=os.path.relpath(path))
            if os.path.exists(f'{path}/results.json'):
                row['ate'] = json.load(open(f'{path}/results.json')).get('ate_all')
                row['status'] = 'ok' if row['ate'] is not None else 'no ate_all'
            ad = adapter_dir(src['root'], scene, src['arm'])
            if ad and os.path.exists(f'{ad}/config.json'):
                row['units'], row['steps'], row['train_kf'], row['train_s'] = cost(json.load(open(f'{ad}/config.json')))
            found[(seq, 'Ours', seed)] = row
    rows = []
    for seq in SEQS:
        methods = MAIN_METHODS + (PREFIX_METHODS if seq == 'rellis00000' else ())
        if seq in REFS_OURS_ONLY:
            methods = tuple(m for m in methods if m != 'Full continuous adaptation')
        for method in methods:
            for seed in SEEDS:
                rows.append(found.pop((seq, method, seed), None) or dict(
                    seq=seq, method=method, seed=seed, ate=None, status='missing', units=None, steps=None,
                    train_kf=None, train_s=None, path=''))
    rows += sorted(found.values(), key=lambda r: (r['seq'], r['method'], r['seed']))   # unexpected leftovers
    return rows


# ------------------------------------------------------------------------------------------------- workbook
FONT = 'Arial'
F = Font(name=FONT, size=10)
FB = Font(name=FONT, size=10, bold=True)
FT = Font(name=FONT, size=12, bold=True)
FN = Font(name=FONT, size=9, italic=True, color='555555')
HEAD_FILL = PatternFill('solid', fgColor='DDE4EE')
THIN = Side(style='thin', color='999999')
BOX = Border(bottom=THIN)


def style_header(ws, row, ncol):
    for c in range(1, ncol + 1):
        cell = ws.cell(row, c)
        cell.font, cell.fill, cell.border = FB, HEAD_FILL, BOX
        cell.alignment = Alignment(horizontal='center' if c > 1 else 'left', vertical='center', wrap_text=True)


def write_runs(ws, rows):
    cols = ('Sequence', 'Method', 'Seed', 'ATE [m]', 'Status', 'Units', 'Opt. steps', 'Trained kf', 'Train time [s]',
            'Arm folder')
    ws.append(cols)
    style_header(ws, 1, len(cols))
    for r in rows:
        ws.append([SEQS.get(r['seq'], r['seq']), r['method'], r['seed'], r['ate'], r['status'], r['units'],
                   r['steps'], r['train_kf'], r['train_s'], r['path']])
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.font = F
        row[3].number_format = '0.000'
        row[8].number_format = '0'
        if row[4].value != 'ok':
            row[4].font = Font(name=FONT, size=10, color='C00000')
    for i, w in enumerate((20, 26, 6, 10, 11, 8, 10, 10, 13, 90), 1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = 'A2'
    ws.cell(1, 4).comment = Comment('evo_ape RMSE after a Sim(3) fit over the whole run (results.json ate_all). '
                                    'Empty = the run has no result yet.', 'collector')
    return len(rows) + 1                                     # last data row


def rng(col, last):
    return f'Runs!${col}$2:${col}${last}'


def agg_formulas(seq_cell, meth_cell, last):
    """(n, mean, std) formulas for one (sequence, method), over the Runs sheet."""
    S, M, A = rng('A', last), rng('B', last), rng('D', last)
    n = f'COUNTIFS({S},{seq_cell},{M},{meth_cell},{A},"<>")'
    mean = f'IF({n}=0,"",AVERAGEIFS({A},{S},{seq_cell},{M},{meth_cell}))'
    return n, mean


def std_formula(seq_cell, meth_cell, mean_cell, n_cell, last):
    S, M, A = rng('A', last), rng('B', last), rng('D', last)
    return (f'IF({n_cell}<2,"",SQRT(SUMPRODUCT(({S}={seq_cell})*({M}={meth_cell})*({A}<>"")*'
            f'({A}-{mean_cell})^2)/({n_cell}-1)))')


def display_formula(mean_cell, std_cell, n_cell):
    full = len(SEEDS)
    return (f'IF({n_cell}=0,"—",TEXT({mean_cell},"0.00")&IF({n_cell}>1," ± "&TEXT({std_cell},"0.00"),"")'
            f'&IF({n_cell}<{full}," (n="&{n_cell}&")",""))')


def write_main(ws, last):
    seqs = list(SEQS.values())
    ncol = 1 + len(seqs)
    ws['A1'] = f'ATE RMSE [m] - mean ± std over {len(SEEDS)} runs (seeds {SEEDS[0]}-{SEEDS[-1]})'
    ws['A1'].font = FT
    ws['A2'] = ('Sim(3)-aligned evo APE over the whole run. Std is the sample std (n-1). "(n=k)" = fewer than '
                f'{len(SEEDS)} runs finished. Bold = lowest mean per sequence. Omnidata / Frozen VGGT are unseeded: '
                'their 5 runs are repeats (run-to-run nondeterminism).')
    ws['A2'].font = FN
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=ncol)
    ws['A2'].alignment = Alignment(wrap_text=True, vertical='top')
    ws.row_dimensions[2].height = 40
    ws['A3'] = ('BotanicGarden 1005-01 Ours = the anchor-tuned schedule (7 anchors every 10 arrivals, 5 seeds; '
                'final-recipe Ours 7 anchors x 4 = 16.23 ± 0.34, listed as superseded in Runs). RELLIS 00001 runs the '
                'RELLIS 00000 recipe unchanged and has no full-adaptation runs; so does RELLIS 00004. KITTI 03 and 04 run the '
                'KITTI 00 full-route recipe unchanged, without full-adaptation runs.')
    ws['A3'].font = FN
    ws.merge_cells(start_row=3, start_column=1, end_row=3, end_column=ncol)
    ws['A3'].alignment = Alignment(wrap_text=True, vertical='top')
    ws.row_dimensions[3].height = 30

    hdr, k = 4, len(MAIN_METHODS)
    blocks = {'Mean ATE [m]': hdr + k + 3, 'Std ATE [m]': hdr + 2 * k + 5, 'Runs (n)': hdr + 3 * k + 7}
    for title_row, title in [(hdr, 'Method')] + [(r - 1, t) for t, r in blocks.items()]:
        ws.cell(title_row, 1, title)
        for j, s in enumerate(seqs, 2):
            ws.cell(title_row, j, s)
        style_header(ws, title_row, ncol)
    mean_r, std_r, n_r = blocks['Mean ATE [m]'], blocks['Std ATE [m]'], blocks['Runs (n)']
    ws.cell(mean_r - 2, 1, 'Numeric blocks (for plots / LaTeX):').font = FB
    for i, method in enumerate(MAIN_METHODS):
        for r in (hdr + 1 + i, mean_r + i, std_r + i, n_r + i):
            ws.cell(r, 1, method).font = F
        for j in range(2, ncol + 1):
            col = get_column_letter(j)
            seq_cell, meth_cell = f'{col}${hdr}', f'$A{hdr + 1 + i}'
            n_cell, mean_cell, std_cell = f'{col}{n_r + i}', f'{col}{mean_r + i}', f'{col}{std_r + i}'
            n, mean = agg_formulas(seq_cell, meth_cell, last)
            ws[n_cell] = f'={n}'
            ws[mean_cell] = f'={mean.replace(n, n_cell)}'
            ws[std_cell] = f'={std_formula(seq_cell, meth_cell, mean_cell, n_cell, last)}'
            ws.cell(hdr + 1 + i, j, f'={display_formula(mean_cell, std_cell, n_cell)}')
            for r, fmt in ((mean_r + i, '0.00'), (std_r + i, '0.00'), (n_r + i, '0')):
                ws.cell(r, j).number_format, ws.cell(r, j).font = fmt, F
                ws.cell(r, j).alignment = Alignment(horizontal='center')
            disp = ws.cell(hdr + 1 + i, j)
            disp.font, disp.alignment = F, Alignment(horizontal='center')
    # bold the lowest mean per sequence, in the display table and the mean block
    for j in range(2, ncol + 1):
        col = get_column_letter(j)
        block = f'{col}${mean_r}:{col}${mean_r + k - 1}'
        for first, rel in ((hdr + 1, mean_r - hdr - 1), (mean_r, 0)):
            rule = FormulaRule(formula=[f'AND(ISNUMBER({col}{first + rel}),{col}{first + rel}=MIN({block}))'],
                               font=Font(name=FONT, size=10, bold=True))
            ws.conditional_formatting.add(f'{col}{first}:{col}{first + k - 1}', rule)
    ws.column_dimensions['A'].width = 30
    for j in range(2, ncol + 1):
        ws.column_dimensions[get_column_letter(j)].width = 21
    ws.freeze_panes = 'B5'


def write_prefix(ws, last):
    seq = SEQS['rellis00000']
    methods = ('Omnidata', 'Frozen VGGT') + PREFIX_METHODS + ('Ours',)
    cols = ('Method', 'ATE [m] (mean ± std)', 'Mean', 'Std', 'n', 'Trained kf', 'Opt. steps', 'Train time [min]',
            'Adaptation')
    ws['A1'] = f'Prefix vs continuous adaptation - {seq}'
    ws['A1'].font = FT
    ws['A2'] = ('Prefix: one extra SLAM pass over the first 6 % / 10 % of the frames, LoRA trained once on that depth, '
                'then frozen for the full run (2026-08 recipes). Ours: continuous, online. Cost columns are means over '
                'finished runs; the prefix train time excludes its extract SLAM pass.')
    ws['A2'].font = FN
    ws.merge_cells('A2:I2')
    ws['A2'].alignment = Alignment(wrap_text=True, vertical='top')
    ws.row_dimensions[2].height = 40
    ws['K4'] = seq                                              # the sequence key the formulas match on
    ws['K4'].font = FN
    for c, v in enumerate(cols, 1):
        ws.cell(4, c, v)
    style_header(ws, 4, len(cols))
    kind = {'Omnidata': 'none (frozen)', 'Frozen VGGT': 'none (frozen)', 'Prefix 20 kf': 'prefix, offline',
            'Prefix 48 kf': 'prefix, offline', 'Ours': 'continuous, online'}
    S, M = rng('A', last), rng('B', last)
    for i, method in enumerate(methods):
        r = 5 + i
        ws.cell(r, 1, method)
        n, mean = agg_formulas('$K$4', f'$A{r}', last)
        ws[f'E{r}'] = f'={n}'
        ws[f'C{r}'] = f'={mean.replace(n, f"E{r}")}'
        ws[f'D{r}'] = f'={std_formula("$K$4", f"$A{r}", f"C{r}", f"E{r}", last)}'
        ws[f'B{r}'] = f'={display_formula(f"C{r}", f"D{r}", f"E{r}")}'
        if method in ADAPTED:
            for col, src, scale in (('F', 'H', ''), ('G', 'G', ''), ('H', 'I', '/60')):
                rng_v = rng(src, last)
                ws[f'{col}{r}'] = (f'=IF(COUNTIFS({S},$K$4,{M},$A{r},{rng_v},"<>")=0,"",'
                                   f'AVERAGEIFS({rng_v},{S},$K$4,{M},$A{r}){scale})')
        ws.cell(r, 9, kind[method])
        for c in range(1, 10):
            ws.cell(r, c).font = F
            if c > 1:
                ws.cell(r, c).alignment = Alignment(horizontal='center')
        for c, fmt in ((3, '0.00'), (4, '0.00'), (5, '0'), (6, '0'), (7, '0'), (8, '0.0')):
            ws.cell(r, c).number_format = fmt
    rule = FormulaRule(formula=['AND(ISNUMBER(C5),C5=MIN($C$5:$C$9))'], font=Font(name=FONT, size=10, bold=True))
    ws.conditional_formatting.add('B5:C9', rule)
    for i, w in enumerate((22, 22, 9, 9, 6, 11, 11, 15, 20), 1):
        ws.column_dimensions[get_column_letter(i)].width = w


def write_cost(ws, last):
    cols = ('Sequence', 'Method', 'n', 'Units', 'Opt. steps', 'Trained kf', 'Train time [h]')
    ws['A1'] = 'Adaptation cost - means over finished runs'
    ws['A1'].font = FT
    ws['A2'] = ('Units = training units (Ours: domain + anchors + turn onsets; full adaptation: one per keyframe; '
                'prefix: windows). Train time = optimiser wall time in the run (adapter config.json train_seconds).')
    ws['A2'].font = FN
    for c, v in enumerate(cols, 1):
        ws.cell(4, c, v)
    style_header(ws, 4, len(cols))
    S, M, A = rng('A', last), rng('B', last), rng('D', last)
    r = 5
    for seq_key, seq in SEQS.items():
        for method in ADAPTED:
            if method in PREFIX_METHODS and seq_key != 'rellis00000':
                continue
            ws.cell(r, 1, seq)
            ws.cell(r, 2, method)
            ws[f'C{r}'] = f'=COUNTIFS({S},$A{r},{M},$B{r},{A},"<>")'
            for col, src, scale in (('D', 'F', ''), ('E', 'G', ''), ('F', 'H', ''), ('G', 'I', '/3600')):
                v = rng(src, last)
                ws[f'{col}{r}'] = (f'=IF(COUNTIFS({S},$A{r},{M},$B{r},{v},"<>")=0,"",'
                                   f'AVERAGEIFS({v},{S},$A{r},{M},$B{r}){scale})')
            for c, fmt in ((3, '0'), (4, '0'), (5, '0'), (6, '0'), (7, '0.00')):
                ws.cell(r, c).number_format = fmt
            for c in range(1, 8):
                ws.cell(r, c).font = F
            r += 1
    for i, w in enumerate((20, 28, 5, 9, 11, 11, 14), 1):
        ws.column_dimensions[get_column_letter(i)].width = w


def summary(rows):
    """Console table, computed in python (the workbook computes the same with formulas)."""
    print(f'\n{"method":28s}' + ''.join(f'{v:>22s}' for v in SEQS.values()))
    for method in MAIN_METHODS + PREFIX_METHODS:
        line = f'{method:28s}'
        for seq in SEQS:
            v = [r['ate'] for r in rows if r['seq'] == seq and r['method'] == method and r['ate'] is not None]
            cell = '' if not v else (f'{statistics.mean(v):.2f}' + (f' ± {statistics.stdev(v):.2f}' if len(v) > 1
                                                                       else '') + (f' (n={len(v)})' if len(v) < 5 else ''))
            line += f'{cell:>22s}'
        print(line)
    status = {}
    for r in rows:
        status[r['status']] = status.get(r['status'], 0) + 1
    print('\nruns by status:', ', '.join(f'{k} {v}' for k, v in sorted(status.items())))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--root', default='outputs/final', help='the final campaign OUT_ROOT (default outputs/final)')
    ap.add_argument('--out', default=None, help='workbook path (default <root>/final_results.xlsx)')
    args = ap.parse_args()
    out = args.out or f'{args.root}/final_results.xlsx'

    rows = scan(args.root)
    wb = Workbook()
    ws_main = wb.active
    ws_main.title = 'Main'
    ws_prefix = wb.create_sheet('Prefix vs continuous')
    ws_cost = wb.create_sheet('Cost')
    ws_runs = wb.create_sheet('Runs')
    last = write_runs(ws_runs, rows)
    write_main(ws_main, last)
    write_prefix(ws_prefix, last)
    write_cost(ws_cost, last)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    wb.save(out)

    csv_path = os.path.join(os.path.dirname(out), 'final_runs.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(('sequence', 'method', 'seed', 'ate_m', 'status', 'units', 'opt_steps', 'train_kf',
                    'train_seconds', 'arm_folder'))
        for r in rows:
            w.writerow((r['seq'], r['method'], r['seed'],
                        '' if r['ate'] is None or (isinstance(r['ate'], float) and math.isnan(r['ate'])) else r['ate'],
                        r['status'], r['units'], r['steps'], r['train_kf'], r['train_s'], r['path']))
    summary(rows)
    print(f'\nwrote {out}\n      {csv_path}')


if __name__ == '__main__':
    main()
