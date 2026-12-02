"""Merge the final per-bin runs (mixed n=256 / n=64) into one folder per model.

  python merge_final.py [results_final]

For every model and bin it takes the n=256 run if finished, otherwise the n=64 run, and writes
  results_final/merged/full/<model>/per_problem.parquet   all samples (n=256 or 64) -> pass@k for k<=64
  results_final/merged/k64/<model>/per_problem.parquet    first 64 samples only     -> fair "solved" transitions
Also prints which bins are missing.
"""
import glob, os, sys
import pandas as pd

ROOT = sys.argv[1] if len(sys.argv) > 1 else "results_final"
MODELS = ["base", "sft_medium", "sft_hard", "rl_sftmed_1-2", "rl_sftmed_5-7", "rl_sfthard_1-2", "rl_sfthard_5-7"]
BINS = ["easy", "medium", "hard", "never"]


def per_problem(resp):
    return resp.groupby(["id", "bin"]).agg(c=("correct", "sum"), n=("correct", "size"),
                                           mean_tokens=("n_tokens", "mean"),
                                           frac_truncated=("truncated", "mean")).reset_index()


missing = []
for m in MODELS:
    full, k64 = [], []
    for b in BINS:
        src = next((os.path.join(ROOT, f"{m}_n{n}", b) for n in (256, 64)
                    if os.path.exists(os.path.join(ROOT, f"{m}_n{n}", b, "per_problem.parquet"))), None)
        if src is None:
            missing.append(f"{m}/{b}")
            continue
        resp = pd.read_parquet(os.path.join(src, "responses.parquet"),
                               columns=["id", "bin", "sample", "n_tokens", "truncated", "correct"])
        full.append(per_problem(resp))
        k64.append(per_problem(resp[resp["sample"] < 64]))
        print(f"{m:16s} {b:7s} <- {src}  (n={resp['sample'].max() + 1})")
    for name, parts in (("full", full), ("k64", k64)):
        if parts:
            out = os.path.join(ROOT, "merged", name, m)
            os.makedirs(out, exist_ok=True)
            pd.concat(parts, ignore_index=True).to_parquet(os.path.join(out, "per_problem.parquet"))
print("missing:", missing or "none")
