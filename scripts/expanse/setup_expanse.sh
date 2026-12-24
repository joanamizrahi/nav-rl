#!/usr/bin/env bash
# One-time Expanse (SDSC, NAIRR H100) setup, 2026-12-19. layout/paths/check on the LOGIN node (in tmux); run `env` on a
# COMPUTE node -- compiling gsplat on the login node ran out of memory (LLVM ERROR: out of memory, 8 jobs):
#   srun --account=sua290 --partition=nairr-gpu-shared --gpus=h100:1 --cpus-per-task=16 --mem=96G --time=01:30:00 --pty bash
#
#   bash ~/wn/nav-rl/scripts/expanse/setup_expanse.sh layout   # 1. folders: ~/stage -> ~/wn, Marlowe layout
#   bash ~/wn/nav-rl/scripts/expanse/setup_expanse.sh paths    # 2. rewrite Marlowe paths in the Expanse clone
#   bash ~/wn/nav-rl/scripts/expanse/setup_expanse.sh env      # 3. miniforge + neoverse env (Marlowe versions)
#   bash ~/wn/nav-rl/scripts/expanse/setup_expanse.sh check    # 4. files + imports
#
# Layout: ~/wn on Expanse == /scratch/m000204-pm07b/joana on Marlowe, so the code needs one prefix change.
# Expanse home has no enforced quota (quota -s: none, 2026-12-19); a backup of the weights is in s3://jmizrahi-wn.
# The env is rebuilt from scripts/cloud_bootstrap.sh (Marlowe-pinned versions, RunPod-tested), not the
# SDSC container: our stack needs torch 2.10 + cu128 + a gsplat compiled against it.
set -euo pipefail
WN=$HOME/wn
STEP=${1:?usage: setup_expanse.sh layout|paths|env|check}

case "$STEP" in
layout)
    mkdir -p "$WN/NeoVerse/models" "$WN/NeoVerse/outputs" "$WN/outputs" "$WN/data" "$WN/runs"
    S=$HOME/stage
    mv_in() { [ -e "$1" ] && [ ! -e "$2" ] && { mv "$1" "$2"; echo "moved $1 -> $2"; } || echo "skip  $1 (missing, or $2 exists)"; }
    mv_in "$S/NeoVerse_models"                 "$WN/NeoVerse/models/NeoVerse"
    mv_in "$S/outputs/scene_clouds"            "$WN/outputs/scene_clouds"
    mv_in "$S/outputs/poses"                   "$WN/outputs/poses"
    mv_in "$S/data/campus_clips"               "$WN/data/campus_clips"
    mv_in "$S/runs/train_semantic_v35b_p6_ppl5" "$WN/runs/train_semantic_v35b_p6_ppl5"
    mv_in "$S/NeoVerse/outputs/sam3_labels_v14" "$WN/NeoVerse/outputs/sam3_labels_v14"
    # NeoVerse code: merge into $WN/NeoVerse (which already holds models/ and outputs/)
    if [ -d "$S/NeoVerse_code" ]; then
        rsync -a "$S/NeoVerse_code/" "$WN/NeoVerse/" && rm -rf "$S/NeoVerse_code" && echo "merged NeoVerse code -> $WN/NeoVerse"
    fi
    if [ -d "$S/b1_220k_checkpoints" ]; then
        mkdir -p "$WN/outputs/b1_j621316" && mv_in "$S/b1_220k_checkpoints" "$WN/outputs/b1_j621316/checkpoints"
    fi
    echo "--- left in ~/stage (should be empty folders only):"; find "$S" -type f | head
    du -sh "$WN"/* "$WN"/NeoVerse/* 2>/dev/null
    ;;

paths)
    cd "$WN/nav-rl"
    # (this script is excluded: rewriting it would rewrite its own patterns)
    # 1) the data root. Only files git tracks; the clone stays a normal clone, `git diff` shows every change.
    git grep -lz "/scratch/m000204-pm07b/joana" -- . ':!scripts/expanse/setup_expanse.sh' | xargs -0 -r sed -i "s#/scratch/m000204-pm07b/joana#$WN#g"
    # 2) the Marlowe conda env path -> ours
    git grep -lz "/users/jmizrahi/.conda/envs/neoverse" -- . ':!scripts/expanse/setup_expanse.sh' | xargs -0 -r sed -i "s#/users/jmizrahi/.conda/envs/neoverse#$HOME/miniforge3/envs/neoverse#g"
    # 3) Marlowe modules do not exist here (Lmod would fail the script under set -e)
    sed -i 's|module load conda/24.3.0-0|: # (Expanse) no conda module|; s|module load cuda12.9/toolkit/12.9.1|: # (Expanse) nvcc comes from the env|' scripts/slurm/*.sh   # 2026-12-24: ALL job scripts (eval 56706302 died on this)
    # 4) Slurm: account, partition, no Marlowe node list, H100 request
    # every job script (training AND evaluation): account, partition, no Marlowe node list, typed GPU request
    sed -i 's|^#SBATCH --account=.*|#SBATCH --account=sua290|; s|^#SBATCH --partition=.*|#SBATCH --partition=nairr-gpu-shared|; /^#SBATCH --exclude=/d; s|^#SBATCH --gres=gpu:\([0-9]*\)|#SBATCH --gpus=h100:\1|' scripts/slurm/*.sh
    # 1-GPU jobs (evaluations, checks) on the shared partition; training takes 4 GPUs = a whole node
    sed -i 's|^#SBATCH --partition=nairr-gpu-shared|#SBATCH --partition=nairr-gpu|' scripts/slurm/train_ppo_real.sh
    sed -i 's|--gres=gpu:\$GPUS|--gpus=h100:$GPUS|' scripts/submit_arm.sh
    # Expanse's bank_limit plugin refuses jobs without a task count ("Please set the ntasks or ntasks-per-node")
    sed -i 's|^#SBATCH --account=sua290|#SBATCH --account=sua290\n#SBATCH --nodes=1\n#SBATCH --ntasks-per-node=1|' scripts/slurm/*.sh
    echo "--- what changed (files):"; git diff --stat | tail -3
    echo "--- any Marlowe path left in tracked files? (should print nothing)"
    git grep -n "m000204\|/users/jmizrahi" -- '*.py' '*.sh' '*.env' '*.yaml' | grep -v "cloud_bootstrap\|setup_expanse" | head || true
    ;;

env)
    # conda activation scripts (cuda-nvcc) read unset variables; strict -u mode would stop on them (2026-12-19)
    set +u; export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}" NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
    if [ ! -x "$HOME/miniforge3/bin/conda" ]; then
        curl -fsSL -o "$HOME/mf.sh" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
        bash "$HOME/mf.sh" -b -p "$HOME/miniforge3" && rm -f "$HOME/mf.sh"
    fi
    eval "$("$HOME/miniforge3/bin/conda" shell.bash hook)"
    conda env list | grep -q "^neoverse " || conda create -y -n neoverse python=3.10
    conda activate neoverse
    export PIP_NO_CACHE_DIR=1 PYTHONNOUSERSITE=1
    # nvcc 12.8 inside the env: gsplat and torch-scatter compile against torch's CUDA (12.8)
    conda install -y -c conda-forge cuda-version=12.8 cuda-nvcc cuda-cudart-dev cuda-libraries-dev cuda-cccl \
        "gxx_linux-64=13" "gcc_linux-64=13"
    # the login node's system gcc is 8 (Rocky 8): too old for torch 2.10 extensions (gsplat failed, 2026-12-19).
    # Re-activate so the compiler's activation script sets CXX and NVCC_PREPEND_FLAGS=-ccbin=<gcc 13>.
    conda deactivate; conda activate neoverse
    pip install --upgrade pip
    pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
    # same pins as scripts/cloud_bootstrap.sh (derived from Marlowe's neoverse env)
    pip install \
      "numpy==1.26.4" "pillow==12.2.0" "accelerate==1.14.0" "addict==2.4.0" \
      "decord==0.6.0" "e3nn==0.6.0" "einops==0.8.2" "evo==1.36.5" "ftfy==6.1.1" \
      "imageio==2.37.3" "imageio-ffmpeg==0.6.0" \
      "jaxtyping==0.3.7" "matplotlib==3.10.9" "modelscope==1.38.1" "moviepy==1.0.3" \
      "omegaconf==2.3.1" "pandas==2.3.3" "peft==0.19.1" "regex==2026.6.28" \
      "requests==2.34.2" "rosbags==0.11.4" "safetensors==0.8.0" "scipy==1.15.3" \
      "sentencepiece==0.2.1" "timm==1.0.27" "tqdm==4.68.4" "transformers==4.57.6" \
      "trimesh==4.12.2" "typing_extensions==4.15.0" "wandb==0.28.0" \
      "opencv-python==4.11.0.86" "deepspeed==0.16.7" pyyaml \
      "stable_baselines3==2.9.0" "gymnasium==1.3.0" setuptools wheel ninja
    export CUDA_HOME=$CONDA_PREFIX TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS=${MAX_JOBS:-4} FORCE_CUDA=1
    python -c "import torch_scatter" 2>/dev/null || pip install --no-build-isolation torch-scatter
    python -c "import gsplat" 2>/dev/null || \
      pip install --no-build-isolation "git+https://github.com/nerfstudio-project/gsplat.git@8b6319f8335df7de18d4514feb90b60e3941a073"
    conda clean -a -y
    echo "==> env done. Activate: eval \"\$(\$HOME/miniforge3/bin/conda shell.bash hook)\" && conda activate neoverse"
    ;;

check)
    set +u
    eval "$("$HOME/miniforge3/bin/conda" shell.bash hook)"; conda activate neoverse
    python - <<'PY'
import torch, importlib
print("torch", torch.__version__, "cuda build", torch.version.cuda, "| GPU visible:", torch.cuda.is_available(), "(False is normal on the login node)")
for m in ["torchvision", "gsplat", "torch_scatter", "deepspeed", "stable_baselines3", "gymnasium", "transformers", "decord", "e3nn", "wandb"]:
    try:
        mod = importlib.import_module(m); print("ok     ", m, getattr(mod, "__version__", ""))
    except Exception as e:
        print("FAILED ", m, "->", repr(e)[:150])
PY
    for f in NeoVerse/models/NeoVerse/reconstructor.ckpt NeoVerse/models/NeoVerse/Wan2.1_VAE.pth \
             NeoVerse/models/NeoVerse/models_t5_umt5-xxl-enc-bf16.pth NeoVerse/models/NeoVerse/google \
             NeoVerse/outputs/sam3_labels_v14 outputs/scene_clouds/clouds \
             runs/train_semantic_v35b_p6_ppl5/checkpoint-epoch-3.safetensors data/campus_clips nav-rl/configs/arms/ours_stack3_chunk8.env; do
        [ -e "$WN/$f" ] && echo "ok      $f" || echo "MISSING $f"
    done
    n=$(ls "$WN"/NeoVerse/models/NeoVerse/diffusion_pytorch_model-0000?-of-00006.safetensors 2>/dev/null | wc -l)
    echo "DiT shards: $n of 6"
    # versions vs Marlowe's neoverse env (copy neoverse_pip.txt from Marlowe to ~/wn first)
    if [ -f "$WN/neoverse_pip.txt" ]; then
        echo "--- packages whose version differs from Marlowe (name marlowe expanse):"
        python - "$WN/neoverse_pip.txt" <<'PY'
import sys, re, importlib.metadata as md
here = {d.metadata["Name"].lower().replace("_", "-"): d.version for d in md.distributions()}
n = 0
for line in open(sys.argv[1]):
    m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)", line.strip())
    if not m: continue
    k, v = m.group(1).lower().replace("_", "-"), m.group(2)
    h = here.get(k, "MISSING")
    if h != v and not k.startswith("nvidia-"):
        print(f"  {k:28s} {v:22s} {h}"); n += 1
print(f"  ({n} differences)")
PY
    fi
    du -sh "$HOME"
    ;;
*) echo "unknown step $STEP"; exit 1;;
esac
