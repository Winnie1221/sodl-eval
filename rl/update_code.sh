#!/bin/bash
# Refresh Yuqing's code on HPC from a new GitHub ZIP ($SCRATCH/sft_rl_difficulty_sodl_project-main.zip)
# without touching .venv/, output/ or logs: unzip to a temp folder, copy the code folders over.
#   bash rl/update_code.sh
set -euo pipefail
P=$SCRATCH/sft_rl_difficulty_sodl_project
T=$(mktemp -d "$SCRATCH/rlcode.XXXX")
python3 -m zipfile -e "$SCRATCH/sft_rl_difficulty_sodl_project-main.zip" "$T"
S="$T/sft_rl_difficulty_sodl_project-main"
for d in scripts src tests notebooks; do rm -rf "$P/$d"; cp -r "$S/$d" "$P/$d"; done
cp "$S/requirements.txt" "$S/README.md" "$P/"
rm -rf "$T"
grep -q -- '--reward' "$P/scripts/rl.py" && echo "code updated: random reward + eval_t1 present: $(ls $P/scripts/eval_t1.sh)"
