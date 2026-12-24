#!/usr/bin/env bash
#SBATCH --job-name=offline-rl
#SBATCH --account=sua290
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --partition=nairr-gpu-shared
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
# Offline policy training from the robot's recorded walks, NO world model (rebuttal, 2026-12-21):
# CQL or BC of the same PPO policy network. scripts/offline/train_offline.py does the work.
#
#   ALGO=cql DATA=~/wn/outputs/offline/walks.npz REFCFG=<ours run>/env_config.json TAG=ours \
#       sbatch -o /dev/null -e /dev/null scripts/slurm/train_offline.sh
#   ALGO=bc  ...same...
#   paper network (1 frame, 1 action): STACK=1 CHUNK=1 (BC only, unless the dataset is rebuilt with chunk 1)
#
# Knobs: ALGO (cql|bc), DATA, REFCFG, TAG, STEPS, CQLALPHA, STACK, CHUNK, SEED, NOWANDB=1, EXTRA="--flag v ...".
# Read it: bash scripts/expanse/s3pull.sh logs|table|run <jobid>
set -euo pipefail

# ---- LOCALOUT block, copied from scripts/slurm/train_ppo_real.sh (2026-12-21): Expanse GPU nodes mount
# /home read-only, so the job writes to the node's disk and uploads logs + run dir to S3; s3pull.sh reads them.
LOCALOUT=${LOCALOUT:-1}
if [ "${LOCALOUT:-0}" = "1" ] && [ -n "${SLURM_JOB_ID:-}" ]; then
    S3_BUCKET=${S3_BUCKET:-s3://jmizrahi-wn}
    LOCAL=/scratch/$USER/job_$SLURM_JOB_ID
    mkdir -p "$LOCAL" 2>/dev/null || LOCAL=/tmp/$USER/job_$SLURM_JOB_ID
    mkdir -p "$LOCAL/home" "$LOCAL/run" "$LOCAL/wandb"
    exec >"$LOCAL/slurm.out" 2>"$LOCAL/slurm.err"
    REALHOME=$HOME
    cp "$REALHOME/.netrc" "$LOCAL/home/" 2>/dev/null || echo "LOCALOUT: no ~/.netrc, wandb will not log" >&2
    cp -r "$REALHOME/.cache" "$LOCAL/home/" 2>/dev/null || true
    # everything that writes under ~ (wandb, triton, matplotlib, torch/hf caches) now writes here
    export HOME="$LOCAL/home" XDG_CACHE_HOME="$LOCAL/home/.cache" XDG_CONFIG_HOME="$LOCAL/home/.config" \
           WANDB_DIR="$LOCAL/wandb" WANDB_CACHE_DIR="$LOCAL/home/.cache/wandb" WANDB_CONFIG_DIR="$LOCAL/home/.config/wandb" \
           TRITON_CACHE_DIR="$LOCAL/home/.triton" MPLCONFIGDIR="$LOCAL/home/.config/matplotlib" PYTHONDONTWRITEBYTECODE=1
    S3CMD=$(command -v s3cmd || true)
    [ -n "$S3CMD" ] || echo "LOCALOUT: s3cmd NOT FOUND on PATH -- nothing will be saved off this node" >&2
    echo "LOCALOUT: node $(hostname), local dir $LOCAL, s3cmd ${S3CMD:-MISSING}, upload every ${S3_EVERY:-300}s to $S3_BUCKET"
    # s3cmd runs with the REAL home (its config + any user-site install live there; it only reads them)
    _s3() { HOME="$REALHOME" env -u PYTHONNOUSERSITE "$S3CMD" -c "$REALHOME/.s3cfg" --no-progress "$@" >>"$LOCAL/s3sync.log" 2>&1; }
    _s3_push() {
        [ -n "$S3CMD" ] || return 0
        _s3 sync "$LOCAL/slurm.out" "$LOCAL/slurm.err" "$LOCAL/s3sync.log" "$S3_BUCKET/logs/job_$SLURM_JOB_ID/" || true
        local _o; _o=$(cat "$LOCAL/out_path" 2>/dev/null || true)
        if [ -n "$_o" ] && [ -d "$_o" ]; then
            _s3 sync "$_o/" "$S3_BUCKET/runs/$(basename "$_o")/" || true
        fi
    }
    ( while sleep "${S3_EVERY:-300}"; do _s3_push; done ) &
    _SYNC_PID=$!
    trap 'kill $_SYNC_PID 2>/dev/null || true; _s3_push' EXIT
    _s3_push
fi
# ---- end LOCALOUT block

WN=${WN:-/home/jmizrahi/wn}
export PATH=/home/jmizrahi/miniforge3/envs/neoverse/bin:$PATH PYTHONNOUSERSITE=1
hash -r
cd "$WN/nav-rl"

ALGO=${ALGO:-cql}
DATA=${DATA:?set DATA=<offline dataset .npz>}
REFCFG=${REFCFG:?set REFCFG=<env_config.json of the PPO run to match (ours or paper)>}
TAG=${TAG:-ours}
[ -f "$DATA" ] || { echo "REFUSED: no dataset at $DATA"; exit 1; }
[ -f "$REFCFG" ] || { echo "REFUSED: no env_config at $REFCFG"; exit 1; }

NAME=offline_${ALGO}_${TAG}${STACK:+_s$STACK}${CHUNK:+_c$CHUNK}${CQLALPHA:+_ca$CQLALPHA}_j${SLURM_JOB_ID:-nojob}
if [ -n "${LOCAL:-}" ]; then
    OUT="$LOCAL/run/$NAME"
    echo "$OUT" > "$LOCAL/out_path"
    echo "==> LOCALOUT: run dir on node disk $OUT -> $S3_BUCKET/runs/$NAME/"
else
    OUT="$WN/outputs/$NAME"
fi
mkdir -p "$OUT"
ARGS=(--algo "$ALGO" --data "$DATA" --ref_env_config "$REFCFG" --out_dir "$OUT" --run_name "$NAME"
      ${STEPS:+--steps "$STEPS"} ${CQLALPHA:+--cql_alpha "$CQLALPHA"} ${STACK:+--stack "$STACK"}
      ${CHUNK:+--chunk "$CHUNK"} ${SEED:+--seed "$SEED"})
[ "${NOWANDB:-0}" = "1" ] || ARGS+=(--wandb --wandb_group "$ALGO")
printf '=== job %s  %s  node %s\n    git %s\n    args %s %s\n' "${SLURM_JOB_ID:-nojob}" "$(date -Is)" \
    "$(hostname)" "$(git rev-parse --short HEAD 2>/dev/null || echo unknown)" "${ARGS[*]}" "${EXTRA:-}" | tee "$OUT/launch.txt"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python scripts/offline/train_offline.py "${ARGS[@]}" ${EXTRA:-}
echo "==> done: $OUT"
