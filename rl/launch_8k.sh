#!/bin/bash
# Queue the four 8k-token RL runs (Yuqing's commands), first 3 training jobs each (~step 50+).
# Run from anywhere after rl/setup_rl.sbatch printed SETUP_DONE. Add jobs later by rerunning rl_chain.sh.
#   bash rl/launch_8k.sh [N_JOBS]
set -euo pipefail
N=${1:-3}
cd "$SCRATCH/sft_rl_difficulty_sodl_project"
for sft in medium hard; do
  for mix in 1-2 5-7; do
    bash scripts/rl_chain.sh "$N" --sft $sft --mix $mix --max-tokens 8192 --run-dir output/rl/sft_${sft}_${mix}_8k
  done
done
squeue --me -o "%.10i %.16j %.8T %.30r"
