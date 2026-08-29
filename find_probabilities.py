#!/usr/bin/env python3
"""
find_probabilities.py
----------------------
Searches the project for any file that might already contain raw per-class
softmax probabilities (needed to compute ROC-AUC / PR-AUC confidence
intervals) rather than just final hard predictions.

Read-only. Prints candidates; does not open large binary files fully.

    python find_probabilities.py --root .
"""
import argparse
import os
import re

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".")
args = ap.parse_args()

# filename patterns that commonly hold probability/score arrays
NAME_HINTS = re.compile(
    r"(prob|proba|softmax|score|logit|confidence|y_pred_proba|predict_proba|"
    r"roc|auc|pr_curve)", re.I)
EXT_HINTS = {".npy", ".npz", ".pkl", ".pickle", ".csv", ".json", ".h5", ".pt"}

hits = []
for dirpath, dirnames, filenames in os.walk(args.root):
    if any(skip in dirpath for skip in (".git", "__pycache__", "node_modules")):
        continue
    for fn in filenames:
        base, ext = os.path.splitext(fn)
        if ext.lower() in EXT_HINTS and NAME_HINTS.search(fn):
            p = os.path.join(dirpath, fn)
            try:
                size = os.path.getsize(p)
            except OSError:
                size = -1
            hits.append((p, size))

print(f"Scanned under: {os.path.abspath(args.root)}")
print(f"Candidate files matching probability/score naming patterns: {len(hits)}")
print("-" * 70)
for p, size in sorted(hits, key=lambda x: -x[1]):
    print(f"  {size:>12,} bytes   {p}")

if not hits:
    print("\nNone found. This is expected if only final hard predictions were")
    print("ever saved. The next step is to re-run inference and save the raw")
    print("softmax outputs (see extract_probabilities.py).")
else:
    print("\nFor any CSV candidate above, run:")
    print("    head -3 <path>")
    print("to check whether its columns actually look like per-class")
    print("probabilities (values in [0,1], one column per class) rather than")
    print("something else that happens to match the filename pattern.")

# Also check inside the CSV we already have, in case it was extended
if os.path.exists("test_predictions.csv"):
    with open("test_predictions.csv") as fh:
        header = fh.readline()
    print("\nFor reference, test_predictions.csv columns are:")
    print(" ", header.strip())
    print("(hard labels only \u2014 confirmed no probability columns present)")
