#!/bin/bash
# Validation for the 8k runs after they stop near step 50:
#  1) the newest checkpoint at the standard setting (T=0.6, top-p 0.95) if the chain skipped it
#     (stop-before-time-limit saves like checkpoint-104 are off the every-20-steps grid);
#  2) every checkpoint (step 0, 20, 40 and the newest) at T=1.0 / top-p 1.0, the training sampling,
#     in a shadow folder output/rl/<run>_T1/ with links to the checkpoints, so original val/ is untouched.
# No change to Yuqing's code. Rerun any time; finished steps are skipped.
#   bash rl/val_T1.sh
set -euo pipefail
cd "$SCRATCH/sft_rl_difficulty_sodl_project"
for s in medium hard; do
  for m in 1-2 5-7; do
    src=output/rl/sft_${s}_${m}_8k_v35
    dst=${src}_T1
    F="--sft $s --mix $m --max-tokens 8192 --micro-batch 1 --vllm-memory 0.35"
    last=$(ls -d "$src"/checkpoint-* 2>/dev/null | sed 's/.*checkpoint-//' | sort -n | while read g; do [ -f "$src/checkpoint-$g/trainer_state.json" ] && echo $g; done | tail -1)
    [ -n "$last" ] || { echo "$s $m: no checkpoint yet"; continue; }
    step=$((last / 2)); ck=$(realpath "$src/checkpoint-$last")
    # 1) newest checkpoint at T=0.6 if missing, then refresh val.json
    if [ ! -f "$src/val/step_$(printf %05d $step).parquet" ]; then
      a=$(sbatch --parsable --job-name=val_${s}_${m} scripts/rl_validate.sbatch $F --run-dir $src --one "$ck" $step)
      sbatch --parsable --job-name=val_${s}_${m} --dependency=afterany:$a scripts/rl_validate.sbatch $F --run-dir $src >/dev/null
      echo "$s $m: T=0.6 step $step job $a"
    fi
    # 2) T=1.0: regular checkpoints via the normal path, the newest via --one
    mkdir -p "$dst"
    for c in "$src"/checkpoint-*; do
      [ -f "$c/trainer_state.json" ] || continue
      [ -e "$dst/$(basename "$c")" ] || ln -s "$(realpath "$c")" "$dst/$(basename "$c")"
    done
    T1="--temperature 1.0 --top-p 1.0"
    b=$(sbatch --parsable --job-name=valT1_${s}_${m} --time=06:00:00 scripts/rl_validate.sbatch $F --run-dir $dst $T1)
    c=$(sbatch --parsable --job-name=valT1_${s}_${m} --dependency=afterany:$b scripts/rl_validate.sbatch $F --run-dir $dst $T1 --one "$ck" $step)
    sbatch --parsable --job-name=valT1_${s}_${m} --dependency=afterany:$c scripts/rl_validate.sbatch $F --run-dir $dst $T1 >/dev/null
    echo "$s $m: newest step $step; T=1.0 jobs $b $c"
  done
done
