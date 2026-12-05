#!/bin/bash
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=03:00:00
#SBATCH --job-name=rl_setup
#SBATCH --output=rl_setup_%j.log
# One-time setup of Yuqing's RL code (ywu20/sft_rl_difficulty_sodl_project) under this account:
# unpack the GitHub ZIP from $SCRATCH, point the scripts at /scratch/$USER, build .venv, fetch inputs.
#   sbatch rl/setup_rl.sbatch      (from the sodl-eval folder; needs $SCRATCH/sft_rl_difficulty_sodl_project-main.zip)
set -euo pipefail
P=$SCRATCH/sft_rl_difficulty_sodl_project
if [ ! -d "$P" ]; then
  cd "$SCRATCH"
  python3 -m zipfile -e sft_rl_difficulty_sodl_project-main.zip .
  mv sft_rl_difficulty_sodl_project-main "$P"
fi
cd "$P"
grep -rl '/scratch/yw6974' scripts | xargs -r sed -i "s#/scratch/yw6974#/scratch/$USER#g"
echo "paths now: $(grep -h '^cd /scratch' scripts/rl.sbatch)"
IMG=/share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif
singularity exec --bind /scratch $IMG bash -c "
  set -e
  # the image has no ensurepip: make the venv without pip, then bootstrap pip with get-pip.py
  [ -x .venv/bin/pip ] || { rm -rf .venv; python3 -m venv --without-pip .venv; }
  source .venv/bin/activate
  [ -x .venv/bin/pip ] || { python3 -c \"import urllib.request; urllib.request.urlretrieve('https://bootstrap.pypa.io/get-pip.py', '/tmp/get-pip.py')\"; python3 /tmp/get-pip.py -q; }
  export PIP_CACHE_DIR=/scratch/$USER/pip_cache
  pip install -q --upgrade pip
  pip install -q -r requirements.txt 'trl>=1.17,<1.18'
  pip check || true
  pip list 2>/dev/null | grep -iE '^(vllm|trl|torch|transformers|bitsandbytes|math-verify) '
"
bash scripts/rl_fetch.sh medium
bash scripts/rl_fetch.sh hard
echo SETUP_DONE
