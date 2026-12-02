#!/bin/bash
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --job-name=sodl-final
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --array=0-27%4
#
# Final evaluation: pass@256 on the fresh test set (yuqing-wu/sodl-test-set, 200 problems per bin).
# 7 models x 4 bins = 28 array tasks; at most 4 run at once (change %4 to use more GPUs).
# Each task: 200 problems x 256 samples on one A100. Finished tasks are skipped on resubmit.
#   mkdir -p logs && sbatch run_final.sbatch            # all 28 tasks
#   sbatch --array=0-3 run_final.sbatch                 # only the base model
# Then: python merge_bins.py && python aggregate.py results_final/{base,sft_medium,...}_n256
set -euo pipefail

N=${N:-256}
NAMES=(base sft_medium sft_hard rl_sftmed_1-2 rl_sftmed_5-7 rl_sfthard_1-2 rl_sfthard_5-7)
REPOS=(base yuqing-wu/sodl-sft-medium yuqing-wu/sodl-sft-hard
       yuqing-wu/sodl-rl-sft-medium-1-2 yuqing-wu/sodl-rl-sft-medium-5-7
       yuqing-wu/sodl-rl-sft-hard-1-2 yuqing-wu/sodl-rl-sft-hard-5-7)
# SFT: checkpoint-120 (chosen in the midterm report). RL: checkpoint-300 (last step).
SUBS=("" checkpoint-120 checkpoint-120 checkpoint-300 checkpoint-300 checkpoint-300 checkpoint-300)
BINS=(easy medium hard never)

M=$(( SLURM_ARRAY_TASK_ID / 4 )); B=${BINS[$(( SLURM_ARRAY_TASK_ID % 4 ))]}
OUT=results_final/${NAMES[$M]}_n${N}/$B
if [ -f "$OUT/per_problem.parquet" ]; then echo "already done: $OUT"; exit 0; fi

OVERLAY="$SCRATCH/containers/overlay-25GB-500K.ext3"
IMAGE=/share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif
export HF_HOME="$SCRATCH/hf_cache"

ARGS="--model ${REPOS[$M]} --n $N --bins $B --test_set final --out $OUT"
[ -n "${SUBS[$M]}" ] && ARGS="$ARGS --subfolder ${SUBS[$M]}"
echo "task $SLURM_ARRAY_TASK_ID: ${NAMES[$M]} / $B"; hostname; nvidia-smi --query-gpu=name --format=csv,noheader
singularity exec --nv --overlay "$OVERLAY":ro "$IMAGE" /ext3/.venv/bin/python eval_passk.py $ARGS
echo SODL_EVAL_OK
