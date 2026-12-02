#!/bin/bash
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --job-name=sodl-agg
#SBATCH --output=results_final/report/run.log
# Merge the final runs and build pass@k tables/curves (CPU only).
#   mkdir -p results_final/report && sbatch --dependency=afterany:<eval job ids> run_aggregate.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
PY="singularity exec --overlay $SCRATCH/containers/overlay-25GB-500K.ext3:ro /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif /ext3/.venv/bin/python"
$PY merge_final.py
L=""
for n in base sft_medium sft_hard rl_sftmed_1-2 rl_sftmed_5-7 rl_sfthard_1-2 rl_sfthard_5-7; do
  [ -f results_final/merged/full/$n/per_problem.parquet ] && L="$L $n"
done
mkdir -p results_final/report/k64
# pass@k (k<=64) from all samples; first run (base) is the reference for transitions
(cd results_final/report && $PY ../../aggregate.py $(for n in $L; do echo ../merged/full/$n; done))
# transitions on the first 64 samples of every run, so "solved" means the same thing for n=256 and n=64 runs
(cd results_final/report/k64 && $PY ../../../aggregate.py $(for n in $L; do echo ../../merged/k64/$n; done) | sed -n '/transitions/,$p')
echo ALLDONE
