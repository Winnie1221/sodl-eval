#!/bin/bash
#SBATCH --account=csci_ga_3033-134-2026fa
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --job-name=sodl-hfup
#SBATCH --output=hf_upload.log
# Upload results_final to a Hugging Face dataset (needs a saved HF login in ~/.cache/huggingface).
#   sbatch --dependency=afterany:<aggregate job id> run_upload.sbatch [repo_id]
cd "$SLURM_SUBMIT_DIR"
REPO=${1:-TW3196/sodl-eval-rollouts}
singularity exec --overlay $SCRATCH/containers/overlay-25GB-500K.ext3:ro \
  /share/apps/images/cuda12.6.3-cudnn9.5.1-ubuntu22.04.5.sif /ext3/.venv/bin/python - "$REPO" <<'PY'
import sys
from huggingface_hub import HfApi
api, rid = HfApi(), sys.argv[1]
r = api.upload_folder(folder_path="results_final", repo_id=rid, repo_type="dataset",
                      allow_patterns=["**/*.parquet", "**/*.json", "**/*.csv", "**/*.png", "**/*.log"],
                      commit_message="Update final eval rollouts and report")
print("UPLOADED", r)
PY
