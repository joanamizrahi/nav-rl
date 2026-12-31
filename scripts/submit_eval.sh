#!/usr/bin/env bash
# One place that knows how to launch an eval, so nothing gets dropped by hand.
#
#   bash scripts/submit_eval.sh <trainjobid> [scene ...] [--dry]
#   bash scripts/submit_eval.sh 499460 --ckpt 40000        # a specific checkpoint
#   bash scripts/submit_eval.sh 499460 --all               # all 5 scenes, not just the core 3
#
# Defaults to the 3-scene core set. Reads goal + spawn bound from configs/eval_scenes.env.
set -euo pipefail
cd "$(dirname "$0")/.."
. configs/eval_scenes.env

JOB=${1:?usage: submit_eval.sh <trainjobid> [scenes...] [--ckpt N] [--dry] [--all]}; shift
DRY=0; CKPT_WANT=""; SCENES=""
while [ $# -gt 0 ]; do
    case "$1" in
        --dry)  DRY=1; shift;;
        --all)  SCENES="$(awk 'NF && $1 !~ /^#/ {print $1}' <<< "$EVAL_SCENES")"; shift;;
        --ckpt) CKPT_WANT=$2; shift 2;;
        *)      SCENES="$SCENES $1"; shift;;
    esac
done
[ -z "${SCENES// }" ] && SCENES="$EVAL_CORE"
# 2026-12-26: without EVALTAG the eval dir is named after the TRAINING RUN, cut to 110 chars. ours and ours_nocov
# share those first 110 chars (the coherence knob comes later), so their 410k evals wrote into the SAME folder and the
# later upload overwrote the earlier one. Default to one folder per training job: outputs/evals/auto/j<JOB>/<scene>_...
export EVALTAG=${EVALTAG:-auto/j${JOB}}

OUT=/scratch/m000204-pm07b/joana/outputs
SEM=${LIVECKPT:-/scratch/m000204-pm07b/joana/runs/train_semantic_v35b_p6_ppl5/checkpoint-epoch-3.safetensors}
D=""
# 2026-12-30: Expanse home is full, so checkpoints are pulled to Lustre too (WN=/expanse/lustre/projects/sua290/jmizrahi/wn)
for _o in /scratch/m000204-pm07b/joana/outputs /expanse/lustre/projects/sua290/jmizrahi/wn/outputs /scratch/m000204-pm06b/joana/outputs; do
    _n=$(ls "$_o" 2>/dev/null | grep "_j${JOB}$" | head -1) || true
    [ -n "$_n" ] && { D="$_o/$_n"; break; }
done
[ -n "${D:-}" ] || { echo "REFUSED: no run directory for job $JOB"; exit 1; }
if [ -n "$CKPT_WANT" ]; then
    C=$D/checkpoints/ppo_${CKPT_WANT}_steps.zip
else
    # `|| LATEST=""`: with set -euo pipefail an EMPTY checkpoints dir made this line end the script silently
    # (2026-12-26, after archived checkpoints were deleted from home); now it reaches the REFUSED message below
    LATEST=$(cd "$D/checkpoints" 2>/dev/null && ls ppo_*_steps.zip 2>/dev/null | sort -t_ -k2 -n | tail -1) || LATEST=""
    if [ -z "$LATEST" ]; then
        # a continuation writes nothing until it passes its first checkpoint boundary
        NOW=$(python3 -c "import json;print(int(json.load(open('$D/curriculum_state.json'))['num_timesteps']))" 2>/dev/null || echo "")
        echo "REFUSED: job $JOB has written no checkpoint yet."
        [ -n "$NOW" ] && echo "         it is at ${NOW} steps; checkpoints are every 10000, so the first lands at $(( (NOW/10000 + 1) * 10000 ))."
        exit 1
    fi
    C=$D/checkpoints/$LATEST
fi
[ -f "$C" ] || { echo "REFUSED: no checkpoint $C"; exit 1; }
CUR=$(python3 -c "import json;print(json.load(open('$D/curriculum_state.json'))['goal_dist'])" 2>/dev/null || echo "none")

echo "=== eval job $JOB   $(basename "$C")   curriculum reached ${CUR} m   -> outputs/evals/${EVALTAG}/"
for S in $SCENES; do
    LINE=$(awk -v s="$S" '$1==s {print; exit}' <<< "$EVAL_SCENES")
    [ -n "$LINE" ] || { echo "REFUSED: $S is not in configs/eval_scenes.env"; exit 1; }
    GOAL=$(awk '{print $2}' <<< "$LINE"); SPAWN=$(awk '{print $3}' <<< "$LINE")
    # a row may name a different REAL scene, so "quad2_00_far" is a variant of quad2_00
    REAL=$(awk '{for(i=4;i<=NF;i++) if ($i ~ /^SCENE=/) {sub(/^SCENE=/,"",$i); print $i; exit}}' <<< "$LINE")
    [ -n "$REAL" ] && S_REAL="$REAL" || S_REAL="$S"
    # gnd clips do not live in campus_clips; a row may name its own directory
    CLIPSUB=$(awk '{for(i=4;i<=NF;i++) if ($i ~ /^CLIPS=/) {sub(/^CLIPS=/,"",$i); print $i; exit}}' <<< "$LINE")
    CLIPDIR=/scratch/m000204-pm07b/joana/data/${CLIPSUB:-campus_clips}
    # the distance THIS test spans, measured; sizes the budget so every arm gets the
    # same one on a fixed-goal scene (2026-09-24, chunk5 timed out on its budget)
    TDIST=$(awk '{for(i=4;i<=NF;i++) if ($i ~ /^TESTDIST=/) {sub(/^TESTDIST=/,"",$i); print $i; exit}}' <<< "$LINE")
    unset GOAL_FRAME GOAL_XY GOALFRAMERANGE SPAWN_MAX SPAWNMAX TESTDIST   # never leak between scenes
    [ -n "$TDIST" ] && export TESTDIST="$TDIST"
    # 16 episodes, not 8: a single 8-episode cell is a thin population, and we found
    # that the RECORDED rollout is not the SCORED one -- same seed, deterministic
    # actions, and episode 0 came back GOAL when scored and TIMEOUT when recorded.
    # So the scored episodes are the numbers and the recorded ones are the pictures.
    # VIDEOS is capped below EPISODES because each recording is a SECOND rollout and
    # doubles the cost of the cell. 2026-09-24.
    export LIVE=1 LIVECKPT="$SEM" CKPT="$C" SCENE="$S_REAL" EPISODES="${EPISODES:-16}" \
           VIDEOS="${VIDEOS:-8}" \
           CLIPS_DIR="$CLIPDIR" \
           MAXSTEPSPERM="${MAXSTEPSPERM:-16}" MAXSTEPSBASE="${MAXSTEPSBASE:-40}"
    eval "export $GOAL"
    if [ "$SPAWN" != "-" ]; then
        for kv in ${SPAWN//,/ }; do eval "export $kv"; done
    fi
    printf "    %-13s %-22s %s%s\n" "$S" "$GOAL" "${SPAWN/-/spawn unbounded (goal range, safe)}" \
        "$([ -n "$REAL" ] && echo "   [scene $REAL]")$([ -n "$CLIPSUB" ] && echo "   [clips $CLIPSUB]")$([ -n "$TDIST" ] && echo "   [${TDIST} m budget]")"
    [ "$DRY" = "1" ] && continue
    # 2026-12-24 Expanse (repo under /home/*/wn): the job writes to the node disk + S3 (LOCALOUT in
    # eval_policy.sh), so Slurm's own .out/.err go to /dev/null and the job id is printed for s3pull.sh.
    _sb=()
    case "$PWD" in /home/*/wn/*) export LOCALOUT=${LOCALOUT:-1};; esac
    [ "${LOCALOUT:-0}" = "1" ] && _sb=(-o /dev/null -e /dev/null)
    # DEBUGLOG=1 (2026-12-26): keep Slurm's own stdout/stderr in ~/wn/ -- a job that dies before eval_policy.sh's
    # LOCALOUT block uploads its log (the published policy's far-corner eval failed twice in 7 s) leaves nothing else
    [ "${DEBUGLOG:-0}" = "1" ] && _sb=(-o "$HOME/wn/slurm-eval-%j.out" -e "$HOME/wn/slurm-eval-%j.err")
    if _jid=$(sbatch --parsable --export=ALL ${_sb[@]+"${_sb[@]}"} scripts/slurm/eval_policy.sh 2>&1); then
        echo "        submitted: job $_jid${CHUNKEXEC:+  (replans every $CHUNKEXEC moves)}"
    else
        echo "        NOT submitted: $_jid"
    fi
done
if [ "$DRY" = "1" ]; then echo "    (dry run: nothing submitted)"; fi
exit 0   # 2026-11-24: the old last line `[ ... ] && echo` made every real submission exit 1, which
         # stopped any caller chaining with && or running under set -e after the first call
