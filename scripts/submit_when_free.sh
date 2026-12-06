#!/bin/bash
# Submit every line of a list file through an sbatch script, keeping fewer than MAX jobs (pending + running) in the queue.
#
# usage: nohup scripts/submit_when_free.sh <list file> [MAX=20] [POLL_S=120] > submit.log 2>&1 &
#   <list file>: one job per line, `<run config or folder> [sbatch args...]` (blank lines and # comments ignored).
#                The first token is passed to the sbatch script (a config relative to run_configs/, no .yaml - or, with
#                train_seeds.sbatch, a folder); the rest go to sbatch BEFORE the script, e.g. --time=2-00:00:00 --mem=128G.
#   SBATCH_SCRIPT  the sbatch script (default scripts/train.sbatch; the final campaign uses scripts/train_seeds.sbatch)
#   MAX_TRIES      stop resubmitting a line after this many submissions since SINCE (default 0 = never stop)
#
# A line is skipped if a job for it was already submitted since SINCE (default: 7 days ago) and is pending, running or
# completed - read from the last token of sacct's SubmitLine - so re-running the script after a partial submission only
# sends the rest. A failed / cancelled / timed-out job is NOT counted as submitted, so it is sent again (up to MAX_TRIES).
# Exits once every line has been submitted or given up on.
#
#   SBATCH_SCRIPT=scripts/train_seeds.sbatch MAX_TRIES=2 nohup /home/stud/treh/ada-slam/scripts/submit_when_free.sh \
#       /home/stud/treh/ada-slam/run_configs/final/manifest.txt 20 > /storage/user/treh/final_submit.log 2>&1 &
set -u
LIST=${1:?usage: submit_when_free.sh <list file> [MAX] [POLL_S]}
MAX=${2:-20}
POLL=${3:-120}
SINCE=${SINCE:-$(date -d '7 days ago' +%F)}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SBATCH=${SBATCH_SCRIPT:-$REPO/scripts/train.sbatch}
[[ $SBATCH = /* ]] || SBATCH=$REPO/$SBATCH          # a relative SBATCH_SCRIPT is read from the repo root, not $PWD
[ -f "$SBATCH" ] || { echo "sbatch script not found: $SBATCH"; exit 2; }
[ -f "$LIST" ] || { echo "list file not found: $LIST (relative paths are read from $PWD)"; exit 2; }
MAX_TRIES=${MAX_TRIES:-0}

submitted() {   # first-token names with a pending / running / completed job since SINCE
    sacct -u "$USER" -S "$SINCE" -X -n -P --format=State,SubmitLine 2>/dev/null \
        | awk -F'|' '$1 ~ /^(PENDING|RUNNING|COMPLETED|CONFIGURING|REQUEUED)/ {n = split($2, a, " "); print a[n]}'
}
tries() {       # submissions of $1 since SINCE, any state
    sacct -u "$USER" -S "$SINCE" -X -n -P --format=SubmitLine 2>/dev/null \
        | awk -v c="$1" '{n = split($0, a, " "); if (a[n] == c) k++} END {print k + 0}'
}

mapfile -t TODO < <(grep -v '^\s*#' "$LIST" | sed '/^\s*$/d')
echo "$(date '+%F %T')  ${#TODO[@]} lines in $LIST via $SBATCH, max $MAX queued, poll ${POLL}s, max tries $MAX_TRIES"
declare -A GAVE_UP=()
while :; do
    done_now=$(submitted)
    left=()
    for line in "${TODO[@]}"; do
        read -r c _ <<< "$line"
        grep -qxF "$c" <<< "$done_now" && continue
        [ -n "${GAVE_UP[$c]:-}" ] && continue
        if [ "$MAX_TRIES" -gt 0 ] && [ "$(tries "$c")" -ge "$MAX_TRIES" ]; then
            echo "  giving up on $c: $MAX_TRIES submissions since $SINCE, none pending/running/completed"
            GAVE_UP[$c]=1; continue
        fi
        left+=("$line")
    done
    if [ ${#left[@]} -eq 0 ]; then echo "$(date '+%F %T')  all submitted (${#GAVE_UP[@]} given up)"; exit 0; fi
    queued=$(squeue -u "$USER" -h | wc -l)
    free=$((MAX - queued))
    echo "$(date '+%F %T')  $queued queued, ${#left[@]} left to submit"
    for line in "${left[@]}"; do
        [ "$free" -le 0 ] && break
        read -r c args <<< "$line"
        # shellcheck disable=SC2086 - args is a word list on purpose
        if out=$(sbatch $args "$SBATCH" "$c" 2>&1); then echo "  $out  <- $line"; free=$((free - 1))
        else echo "  sbatch failed for $line: $out"; break; fi
    done
    sleep "$POLL"
done
