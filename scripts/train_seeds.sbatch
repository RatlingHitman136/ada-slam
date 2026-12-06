#!/bin/bash
#SBATCH --job-name="ada_final"
#SBATCH --partition=NORMAL
#SBATCH --nodes=1
#SBATCH --cpus-per-task=5
#SBATCH --gres=gpu:1,VRAM:48G
#SBATCH --constraint="GPU_CC:12.0|GPU_CC:9.0|GPU_CC:8.9"
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --mail-type=ALL
#SBATCH --output=/storage/slurm/logs/slurm-%j.out
#SBATCH --error=/storage/slurm/logs/slurm-%j.out

# One SLURM job = one or more run_configs/ FOLDERS: the folders run in the order given, and every *.yaml in a folder
# in sorted order (s0..s4), each in its own python process, the driver chosen by the file name (live_* ->
# online_adapt_pipeline.py, init_* -> init_adapt_pipeline.py). Built for the final campaign
# (scripts/make_final_configs.py), where a folder holds one sequence + method x 5 seeds.
#
#   sbatch [--time=.. --mem=.. --export=ALL,RUN_TIMEOUT=19h] scripts/train_seeds.sbatch final/m2dgr_street01/fulladapt
#   sbatch --time=16:00:00 --export=ALL,RUN_TIMEOUT=1.5h scripts/train_seeds.sbatch \
#       final/rellis00001/refs final/rellis00001/ours final/rellis00003/refs ...   # several folders, ONE job
#   DRY=1 bash scripts/train_seeds.sbatch final/rellis00000/ours      # print the commands, run nothing
#
# RUN_TIMEOUT (coreutils duration, default 0 = none) caps EACH seed: a HI-SLAM2 exception can leave a run hung for
# hours, and the cap kills it (with its process group) so the remaining seeds still run. A failed or timed-out seed
# does not stop the job; the job exits non-zero if any seed did. Resubmitting the job reruns only the seeds whose
# results are missing - every final config has SKIP_EXISTING true. The log ends with one summary line per seed.
set -u
[ $# -gt 0 ] || { echo "usage: sbatch scripts/train_seeds.sbatch <folder under run_configs/> [<folder> ...]"; exit 2; }
REPO=/home/stud/treh/ada-slam
PY=${PY:-/usr/stud/treh/envs/adaslam/bin/python}   # overridable for testing the wrapper only
RUN_TIMEOUT=${RUN_TIMEOUT:-0}
cd "$REPO" || exit 2

shopt -s nullglob
JOBS=()
CFGS=()
for JOB in "$@"; do
    JOB=${JOB%/}
    got=("run_configs/$JOB"/*.yaml)
    [ ${#got[@]} -gt 0 ] || { echo "no *.yaml in run_configs/$JOB"; exit 2; }
    JOBS+=("$JOB")
    CFGS+=("${got[@]}")
done
JOB="${JOBS[*]}"
echo "$(date '+%F %T')  $JOB: ${#CFGS[@]} configs, per-run timeout $RUN_TIMEOUT, $(hostname)${SLURM_JOB_ID:+, slurm job $SLURM_JOB_ID}"

fail=0
summary=()
for f in "${CFGS[@]}"; do
    base=$(basename "$f" .yaml)
    rel=${f#run_configs/}
    rel=${rel%.yaml}
    case $base in
        live_*) drv=scripts/online_adapt_pipeline.py ;;
        init_*) drv=scripts/init_adapt_pipeline.py ;;
        *) echo "skipping $base: neither live_* nor init_*"; continue ;;
    esac
    cmd=(timeout --kill-after=5m "$RUN_TIMEOUT" "$PY" "$drv" -c "$rel")
    if [ -n "${DRY:-}" ]; then echo "DRY: ${cmd[*]}"; continue; fi

    echo "==================== $(date '+%F %T')  START $base"
    t0=$(date +%s)
    "${cmd[@]}"
    rc=$?
    dt=$(( $(date +%s) - t0 ))
    note=""; [ $rc -eq 124 ] && note=" TIMEOUT"
    line=$(printf '%-40s rc=%d%s  %dh%02dm' "$base" "$rc" "$note" $((dt / 3600)) $((dt % 3600 / 60)))
    echo "==================== $(date '+%F %T')  END   $line"
    summary+=("$line")
    [ $rc -ne 0 ] && fail=$((fail + 1))
done

[ -n "${DRY:-}" ] && exit 0
echo "SUMMARY $JOB  ($fail of ${#summary[@]} failed)"
printf '  %s\n' "${summary[@]}"
[ $fail -eq 0 ]
