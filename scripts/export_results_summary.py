"""Copy the small, citable part of the final campaign out of the git-ignored outputs/ into results/.

    python3 scripts/export_results_summary.py

outputs/ is ~65 GB of regenerable data (3DGS maps, adapters, depth dumps) and stays out of git. What a reader needs
to trace every number of the final table is small (~1.5 MB) and is copied here, keeping the outputs/ layout:

  results/final/final_runs.csv, final_results.xlsx, OURS_METHOD.md     the table and its method note
  results/<tree>/test/end2end/<scene>/<arm>/{results.json,ape.txt}      ATE of every run
  results/<tree>/adapt/<scene>/<arm>/{config.json,turn_log.json}       what each adapter trained on

<tree> is `final` for outputs/final, plus any outputs/ subfolder final_runs.csv reads an arm from (BotanicGarden's
Ours comes from outputs/sweep_botanic). Re-run after collect_final_results.py.
"""
import csv
import os
import shutil

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(REPO, 'outputs')
DST = os.path.join(REPO, 'results')
TOP = ('final_runs.csv', 'final_results.xlsx', 'OURS_METHOD.md')
PER_ARM = {'test': ('results.json', 'ape.txt'), 'adapt': ('config.json', 'turn_log.json')}


def copy(src, rel):
    dst = os.path.join(DST, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return 1


def arm_files(tree):
    """Every per-arm summary file under outputs/<tree>/{test/end2end,adapt}/<scene>/<arm>/."""
    n = 0
    for sub, names in PER_ARM.items():
        base = os.path.join(SRC, tree, sub, 'end2end') if sub == 'test' else os.path.join(SRC, tree, sub)
        if not os.path.isdir(base):
            continue
        for scene in sorted(os.listdir(base)):
            for arm in sorted(os.listdir(os.path.join(base, scene))):
                for name in names:
                    f = os.path.join(base, scene, arm, name)
                    if os.path.isfile(f):
                        n += copy(f, os.path.relpath(f, os.path.join(SRC)))
    return n


def outside_trees():
    """outputs/ subfolders other than final/ that final_runs.csv reads arms from."""
    with open(os.path.join(SRC, 'final', 'final_runs.csv'), newline='') as f:
        folders = {row['arm_folder'].strip() for row in csv.DictReader(f) if row.get('arm_folder')}
    return sorted({p.split('/')[1] for p in folders if p.startswith('outputs/') and not p.startswith('outputs/final/')})


def main():
    trees = ['final'] + outside_trees()
    for tree in trees:                # a run removed from outputs/ must not linger here
        shutil.rmtree(os.path.join(DST, tree), ignore_errors=True)
    n = sum(copy(os.path.join(SRC, 'final', name), os.path.join('final', name)) for name in TOP)
    for tree in trees:
        n += arm_files(tree)
    print(f'{n} files -> ' + ', '.join(f'results/{t}/' for t in trees))


if __name__ == '__main__':
    main()
