#!/bin/bash
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --job-name=rl_push
#SBATCH --output=rl_push_%j.log
# Upload the four 8k RL runs to Hugging Face under this account (TW3196/sodl-rl-<run>), like
# scripts/rl_push.sh but to our own namespace: checkpoints (float32, no optimizer/scheduler/rng state),
# rollouts/, val/, progress.txt, log_history.json, run_settings.json, train.parquet. Resumable: rerun.
#   sbatch rl/push_8k.sbatch [public|private]
set -uo pipefail
VIS=${1:-private}
cd "$SCRATCH/sft_rl_difficulty_sodl_project"
TOKEN=$(cat ~/.cache/huggingface/token)
for r in sft_medium_1-2 sft_medium_5-7 sft_hard_1-2 sft_hard_5-7; do
  d=output/rl/${r}_8k_v35
  flag=$([ "$VIS" = private ] && echo --private || echo "")
  echo "=== $d -> TW3196/sodl-rl-${r}_8k ($VIS)"
  singularity exec /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif bash -c "
    source .venv/bin/activate
    export HF_HOME=/scratch/$USER/hf_cache HF_TOKEN=$TOKEN
    hf upload TW3196/sodl-rl-${r}_8k $d . --repo-type model $flag --exclude 'checkpoint-*/*' \
      --commit-message 'RL run ${r} (8k): training log, rollouts, validation'
  " || echo "upload of $r failed; rerun to resume"
done
echo RESULTS_DONE
# second pass: the checkpoints (large)
for r in sft_medium_1-2 sft_medium_5-7 sft_hard_1-2 sft_hard_5-7; do
  d=output/rl/${r}_8k_v35
  singularity exec /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif bash -c "
    source .venv/bin/activate
    export HF_HOME=/scratch/$USER/hf_cache HF_TOKEN=$TOKEN
    hf upload TW3196/sodl-rl-${r}_8k $d . --repo-type model \\
      --exclude '*/optimizer.pt' --exclude '*/scheduler.pt' --exclude '*/rng_state*.pth' \\
      --commit-message 'RL run ${r} (8k): checkpoints'
  " || echo "checkpoint upload of $r failed; rerun to resume"
done
echo PUSH_DONE
