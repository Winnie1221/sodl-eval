#!/bin/bash
# The 8k runs ran out of GPU memory at --micro-batch 2. Yuqing's README fix: rerun with --micro-batch 1
# in a new --run-dir (micro-batch only changes memory; 256 answers per update stay the same).
# Cancels the queued 8k training/validation chains (keeps the step-0 validations) and queues new ones.
#   bash rl/relaunch_mb1.sh [N_JOBS]
set -euo pipefail
N=${1:-3}
cd "$SCRATCH/sft_rl_difficulty_sodl_project"
for r in medium_1-2 medium_5-7 hard_1-2 hard_5-7; do scancel --me --name="rl_$r" || true; scancel --me --name="val_$r" || true; done
sleep 5
for sft in medium hard; do
  for mix in 1-2 5-7; do
    bash scripts/rl_chain.sh "$N" --sft $sft --mix $mix --max-tokens 8192 --micro-batch 1 --run-dir output/rl/sft_${sft}_${mix}_8k_mb1
  done
done
squeue --me -o "%.10i %.16j %.8T %.30r"
