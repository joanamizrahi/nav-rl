#!/usr/bin/env bash
#SBATCH --job-name=pilot-diag
#SBATCH --account=marlowe-m000204-pm07b
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0:40:00
#SBATCH --output=/scratch/m000204-pm07b/joana/slurm-pilot-diag-%j.out
#SBATCH --error=/scratch/m000204-pm07b/joana/slurm-pilot-diag-%j.err
# 2026-12-28: scripts/expanse/pilot_diag.py on a compute node. The login node refuses even a 213 MB array and home is
# ~95 of 100 GB (one SEPVF checkpoint = 1 GB), so the checkpoints go to the node's local disk straight from S3 and are
# gone when the job ends. Usage (login node, repo root; setup_expanse.sh paths has rewritten the header):
#     JOBS="56754885 56754886" STEPS="10000 30000" sbatch scripts/slurm/pilot_diag.sh
# Output: the --output file above (~/wn/slurm-pilot-diag-<job>.out on Expanse).
set -uo pipefail
# Slurm runs a COPY of this script from its own spool folder, so dirname "$0" is not the repo: use the submit dir
cd "${SLURM_SUBMIT_DIR:?submit from the repo root}" && [ -f scripts/expanse/pilot_diag.py ] || { echo "not the repo root: $PWD"; exit 1; }
PY=/users/jmizrahi/.conda/envs/neoverse/bin/python
B=${S3_BUCKET:-s3://jmizrahi-wn}
LOCAL=/scratch/$USER/job_${SLURM_JOB_ID:-diag}; mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"/* 2>/dev/null' EXIT       # the folder itself belongs to Slurm (it removes it)
CK=()
for J in ${JOBS:?set JOBS}; do
    name=$(env -u PYTHONNOUSERSITE s3cmd ls "$B/runs/" | grep -oE "[^/]+_j${J}/$" | tr -d '/' | head -1)
    [ -n "$name" ] || { echo "no run on S3 for job $J"; continue; }
    for S in ${STEPS:-10000 30000}; do
        f="$LOCAL/j${J}_ppo_${S}_steps.zip"
        env -u PYTHONNOUSERSITE s3cmd --no-progress -q get "$B/runs/$name/checkpoints/ppo_${S}_steps.zip" "$f" \
            && CK+=("$f") || echo "missing on S3: $name/checkpoints/ppo_${S}_steps.zip"
    done
done
echo "node $(hostname), ${#CK[@]} checkpoints in $LOCAL"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONNOUSERSITE=1
$PY scripts/expanse/pilot_diag.py "${CK[@]}" --clips /scratch/m000204-pm07b/joana/data/campus_clips 2>&1 | grep -v Warning
