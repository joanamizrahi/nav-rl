#!/usr/bin/env bash
#SBATCH --job-name=offline-ds
#SBATCH --account=marlowe-m000204-pm07b
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=3:00:00
#SBATCH --output=/scratch/m000204-pm07b/joana/slurm-offline-ds-%j.out
#SBATCH --error=/scratch/m000204-pm07b/joana/slurm-offline-ds-%j.err
# 2026-12-28: rebuild the CQL/BC dataset for the FINAL recipe (K=4, stride 4, 3 frames, 11 scenes) on a compute
# node. CPU work only (the GPU is just how the account gets a node): the login node refuses the memory, and GPU nodes
# mount /home read-only, so the .npz is written to node disk, checked, and uploaded to S3. Pull it to home afterwards:
#     env -u PYTHONNOUSERSITE s3cmd get s3://jmizrahi-wn/offline/<OUTNAME> ~/wn/outputs/offline/<OUTNAME>
# Usage (login node, repo root, after setup_expanse.sh paths):
#     sbatch scripts/slurm/make_offline_dataset.sh
# Knobs: ARM (default k4_sep_kl05 = the network of ours), COMPARE (final_maplabels: same reward source, checked),
#        SCENESF (scenes_campus11), OUTNAME (cql_dataset_k4_s11.npz), WORKERS (12), EXTRA="--max_starts 5 ..." (smoke)
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}" && [ -f scripts/offline/make_offline_dataset.py ] || { echo "not the repo root: $PWD"; exit 1; }
PY=/users/jmizrahi/.conda/envs/neoverse/bin/python
B=${S3_BUCKET:-s3://jmizrahi-wn}
ARM=${ARM:-k4_sep_kl05}; COMPARE=${COMPARE:-final_maplabels}; SCENESF=${SCENESF:-scenes_campus11}
OUTNAME=${OUTNAME:-cql_dataset_k4_s11.npz}; WORKERS=${WORKERS:-12}
LOCAL=/scratch/$USER/job_${SLURM_JOB_ID:-ds}; mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"/* 2>/dev/null' EXIT       # the folder itself belongs to Slurm (it removes it)
exec > >(tee "$LOCAL/offline-ds.log") 2>&1        # a copy of the log goes to S3 with the dataset
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONNOUSERSITE=1
echo "node $(hostname), git $(git rev-parse --short HEAD), arm $ARM, compare $COMPARE, scenes $SCENESF -> $LOCAL/$OUTNAME"
$PY scripts/offline/make_offline_dataset.py --arm "$ARM" --compare_arm "$COMPARE" --scenes_file "$SCENESF" \
    --workers "$WORKERS" --out "$LOCAL/$OUTNAME" ${EXTRA:-} || { echo "BUILD FAILED"; exit 1; }
$PY scripts/offline/check_offline_dataset.py "$LOCAL/$OUTNAME" || echo "CHECK REPORTED PROBLEMS (see above)"
ls -la "$LOCAL"
env -u PYTHONNOUSERSITE s3cmd --no-progress put "$LOCAL/$OUTNAME" "$B/offline/$OUTNAME" && echo "uploaded -> $B/offline/$OUTNAME"
for f in "$LOCAL"/*.json "$LOCAL"/*.png "$LOCAL"/*.log; do
    [ -f "$f" ] && env -u PYTHONNOUSERSITE s3cmd --no-progress -q put "$f" "$B/offline/$(basename "$f")"
done
echo "==> done"
