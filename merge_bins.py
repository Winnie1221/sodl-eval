"""Combine the per-bin outputs of run_final.sbatch into one folder per model.
  python merge_bins.py [results_final]
results_final/<model>_n256/<bin>/per_problem.parquet -> results_final/<model>_n256/per_problem.parquet
"""
import glob, os, sys
import pandas as pd

root = sys.argv[1] if len(sys.argv) > 1 else "results_final"
for d in sorted(glob.glob(os.path.join(root, "*_n*"))):
    parts = sorted(glob.glob(os.path.join(d, "*", "per_problem.parquet")))
    if not parts:
        continue
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df.to_parquet(os.path.join(d, "per_problem.parquet"))
    bins = [os.path.basename(os.path.dirname(p)) for p in parts]
    print(f"{os.path.basename(d)}: {len(df)} problems from bins {bins}")
