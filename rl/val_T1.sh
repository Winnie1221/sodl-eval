#!/bin/bash
# Extra validation of the 8k runs at temperature 1.0 / top-p 1.0 (the training sampling), to compare
# with the standard T=0.6 / top-p 0.95 validation. No code change: each run gets a shadow folder
# output/rl/<run>_T1/ with links to its finished regular checkpoints, and scripts/rl_validate.py runs
# there with --temperature 1.0 --top-p 1.0, so the original val/ results are never touched.
#   bash rl/val_T1.sh            (rerun later to add newer checkpoints)
set -euo pipefail
cd "$SCRATCH/sft_rl_difficulty_sodl_project"
for s in medium hard; do
  for m in 1-2 5-7; do
    src=output/rl/sft_${s}_${m}_8k_v35
    dst=${src}_T1
    mkdir -p "$dst"
    for c in "$src"/checkpoint-*; do
      [ -f "$c/trainer_state.json" ] || continue
      [ -e "$dst/$(basename "$c")" ] || ln -s "$(realpath "$c")" "$dst/$(basename "$c")"
    done
    F="--sft $s --mix $m --max-tokens 8192 --micro-batch 1 --vllm-memory 0.35 --run-dir $dst"
    j=$(sbatch --parsable --job-name=valT1_${s}_${m} --time=06:00:00 scripts/rl_validate.sbatch $F --temperature 1.0 --top-p 1.0)
    echo "$s $m: $(ls "$dst" | grep -c checkpoint) checkpoints linked, job $j"
  done
done
