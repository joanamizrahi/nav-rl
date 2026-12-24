#!/usr/bin/env bash
# Expanse, 2026-12-21: GPU nodes cannot write /home, so jobs launched with LOCALOUT=1 upload their
# logs and run dir to S3 (every 5 min and at exit). Run this on the LOGIN node to read/fetch them.
#
#   bash scripts/expanse/s3pull.sh logs <jobid> [n]   # fetch the job's logs, print the last n lines (default 30)
#   bash scripts/expanse/s3pull.sh table <jobid>      # the latest PPO progress table (steps, reward, ep length)
#   bash scripts/expanse/s3pull.sh run <jobid>        # copy the run dir (checkpoints...) to ~/wn/outputs/<name>/ (no failures/)
#   bash scripts/expanse/s3pull.sh ckpt <jobid> [steps] # ONE checkpoint + env_config + curriculum state (for evals/continuations)
#   bash scripts/expanse/s3pull.sh eval <jobid>       # an eval job's results (metrics.json + videos) to ~/wn/outputs/evals/...
#   bash scripts/expanse/s3pull.sh ls                 # list uploaded runs and job logs
set -euo pipefail
# s3cmd is a pip --user install: PYTHONNOUSERSITE=1 (exported for our own python) hides it ("No module named S3")
unset PYTHONNOUSERSITE
B=${S3_BUCKET:-s3://jmizrahi-wn}
WN=${WN:-$HOME/wn}
what=${1:?usage: s3pull.sh logs|table|run <jobid>  or  s3pull.sh ls}
job=${2:-}
case "$what" in
    ls)
        s3cmd ls "$B/runs/"; s3cmd ls "$B/logs/" ;;
    logs|table)
        [ -n "$job" ] || { echo "need a job id"; exit 1; }
        d="$WN/s3logs/job_$job"; mkdir -p "$d"
        s3cmd --no-progress -q sync "$B/logs/job_$job/" "$d/" || { echo "nothing uploaded yet for job $job (first upload ~1 min after start)"; exit 1; }
        if [ "$what" = table ]; then
            # the last progress table SB3 printed (between two +---- lines)
            grep -E "^\|" "$d/slurm.out" | tail -30
        else
            n=${3:-30}
            echo "=== $d/slurm.out (last $n)"; tail -n "$n" "$d/slurm.out"
            echo "=== $d/slurm.err (last $n, frame bars hidden)"; tr '\r' '\n' < "$d/slurm.err" | grep -av "4/4 \[" | tail -n "$n"
            [ -s "$d/s3sync.log" ] && { echo "=== uploads (errors, then last summary)"; grep -iE "error|fail|denied" "$d/s3sync.log" | grep -v "/failures/" | tail -n 3; grep "^Done" "$d/s3sync.log" | tail -n 1; }
        fi ;;
    run)
        [ -n "$job" ] || { echo "need a job id"; exit 1; }
        name=$(s3cmd ls "$B/runs/" | grep -oE "[^/]+_j${job}/$" | tr -d '/' | head -1)
        [ -n "$name" ] || { echo "no run uploaded for job $job yet"; exit 1; }
        mkdir -p "$WN/outputs/$name"
        # failures/ (collision snapshots, up to ~2 GB per run) stays on S3: home is ~95 of 100 GB.
        # FAILURES=1 brings it too.
        _ex=(--exclude 'failures/*'); [ "${FAILURES:-0}" = 1 ] && _ex=()
        s3cmd --no-progress sync "${_ex[@]}" "$B/runs/$name/" "$WN/outputs/$name/"
        echo "==> $WN/outputs/$name"; ls "$WN/outputs/$name" "$WN/outputs/$name/checkpoints" 2>/dev/null | tail -5 ;;
    ckpt)
        # 2026-12-24: only what an eval or a continuation needs (home is ~95 of 100 GB):
        # env_config.json + curriculum_state.json + ONE checkpoint (the newest, or ppo_<steps>_steps.zip).
        [ -n "$job" ] || { echo "need a job id"; exit 1; }
        name=$(s3cmd ls "$B/runs/" | grep -oE "[^/]+_j${job}/$" | tr -d '/' | head -1)
        [ -n "$name" ] || { echo "no run uploaded for job $job"; exit 1; }
        d="$WN/outputs/$name"; mkdir -p "$d/checkpoints"
        if [ -n "${3:-}" ]; then ck="ppo_${3}_steps.zip"
        else ck=$(s3cmd ls "$B/runs/$name/checkpoints/" | grep -oE "ppo_[0-9]+_steps.zip" | sort -t_ -k2 -n | tail -1); fi
        [ -n "$ck" ] || { echo "no checkpoint uploaded for job $job"; exit 1; }
        for f in env_config.json curriculum_state.json; do
            s3cmd --no-progress -q get --skip-existing "$B/runs/$name/$f" "$d/$f" || echo "missing on S3: $f"
        done
        s3cmd --no-progress -q get --skip-existing "$B/runs/$name/checkpoints/$ck" "$d/checkpoints/$ck" \
            || { echo "missing on S3: checkpoints/$ck"; exit 1; }
        echo "==> $d"; ls -la "$d" "$d/checkpoints" | grep -vE "^total|^d" ;;
    eval)
        # an eval job's dir: logs say where it uploaded (outputs/<rel>/); copy it to ~/wn/outputs/<rel>/
        [ -n "$job" ] || { echo "need a job id"; exit 1; }
        d="$WN/s3logs/job_$job"; mkdir -p "$d"
        s3cmd --no-progress -q sync "$B/logs/job_$job/" "$d/" || { echo "nothing uploaded yet for job $job"; exit 1; }
        rel=$(grep -oE "uploaded to $B/outputs/[^ ]+/" "$d/slurm.out" | head -1 | sed "s#uploaded to $B/outputs/##; s#/\$##")
        [ -n "$rel" ] || { echo "job $job has not reached its eval dir yet (world model still loading?)"; tail -5 "$d/slurm.out"; exit 1; }
        mkdir -p "$WN/outputs/$rel"
        s3cmd --no-progress sync "$B/outputs/$rel/" "$WN/outputs/$rel/"
        echo "==> $WN/outputs/$rel"; ls "$WN/outputs/$rel" | head ;;
    *) echo "unknown: $what"; exit 1 ;;
esac
