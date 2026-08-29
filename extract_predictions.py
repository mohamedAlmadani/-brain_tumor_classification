#!/usr/bin/env python3
"""
extract_predictions.py
----------------------
Runs both trained models over the test split on CPU and writes one row per
slice group, so that every paired comparison in the paper can be computed
from a single auditable file.

    python extract_predictions.py \
        --data        data/processed/patient_sequences_clean \
        --cnn-ckpt    checkpoints_cnn/<best>.pth \
        --crnn-ckpt   checkpoints_crnn/crnn_cew_snapshot_epoch48.pth \
        --cnn-src     train_cnn_baseline.py \
        --crnn-src    train_crnn_gru_per_patient.py

Model classes are imported from your own training scripts, so the definitions
used here are exactly the ones that produced the checkpoints. Nothing is
trained and nothing is written except the two output files.

Outputs
-------
test_predictions.csv   one row per test group:
                       group_id, true_label,
                       cnn_majority, cnn_meanprob, cnn_meanprob_tta,
                       crnn, crnn_tta
mcnemar_report.txt     accuracies, 2x2 contingency tables and exact p-values
                       for every pair of aggregation strategies

Why all six prediction columns
------------------------------
* cnn_majority vs cnn_meanprob settles which aggregation the manuscript's
  82.93% (34/41) actually came from.
* the _tta columns apply the same 12-pass augmentation to BOTH models, which
  is the controlled comparison Reviewers 1 and 2 asked for.
"""

import argparse
import csv
import importlib.util
import itertools
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ----------------------------------------------------------------- utilities
def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_model_class(mod, must_have):
    """Pick the nn.Module subclass whose submodule names contain must_have."""
    best = None
    for attr in dir(mod):
        obj = getattr(mod, attr)
        if isinstance(obj, type) and issubclass(obj, nn.Module) and obj is not nn.Module:
            src = (obj.__init__.__doc__ or "") + " ".join(
                getattr(obj, "__annotations__", {}))
            best = best or obj
            if all(k in attr.lower() or k in src.lower() for k in must_have):
                return obj
    return best


def unwrap(ckpt):
    for k in ("model_state_dict", "state_dict", "model"):
        if isinstance(ckpt, dict) and k in ckpt and isinstance(ckpt[k], dict):
            return ckpt[k]
    return ckpt


def strip_prefix(sd):
    if all(k.startswith("module.") for k in sd):
        return {k[len("module."):]: v for k, v in sd.items()}
    return sd


def load_gray(path, size):
    img = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
    return ((x - 0.5) / 0.5).unsqueeze(0)          # (1, S, S), range [-1, 1]


def tta_views(x, n=12):
    """x: (..., H, W). Identity + hflip + rotations of +-5/10/15 degrees."""
    out = [x]
    out.append(torch.flip(x, dims=[-1]))
    for ang in (5, -5, 10, -10, 15, -15):
        rad = np.deg2rad(ang)
        c, s = float(np.cos(rad)), float(np.sin(rad))
        theta = torch.tensor([[c, -s, 0.0], [s, c, 0.0]], dtype=x.dtype)
        flat = x.reshape(-1, 1, x.shape[-2], x.shape[-1])
        grid = F.affine_grid(theta.unsqueeze(0).expand(flat.size(0), -1, -1),
                             flat.shape, align_corners=False)
        rot = F.grid_sample(flat, grid, align_corners=False,
                            padding_mode="zeros")
        out.append(rot.reshape(x.shape))
        out.append(torch.flip(rot.reshape(x.shape), dims=[-1]))
    return out[:n]


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cnn-ckpt", required=True)
    ap.add_argument("--crnn-ckpt", required=True)
    ap.add_argument("--cnn-src", required=True)
    ap.add_argument("--crnn-src", required=True)
    ap.add_argument("--cnn-size", type=int, default=128)
    ap.add_argument("--crnn-size", type=int, default=224)
    ap.add_argument("--tta", type=int, default=12)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()

    torch.manual_seed(42)
    torch.set_grad_enabled(False)
    os.makedirs(a.out, exist_ok=True)

    # ---- build models from the user's own definitions
    cnn_mod = load_module(a.cnn_src, "cnn_src")
    crnn_mod = load_module(a.crnn_src, "crnn_src")
    CNN = find_model_class(cnn_mod, ["cnn"])
    CRNN = find_model_class(crnn_mod, ["crnn"])
    print(f"CNN  class : {CNN.__name__}  (from {a.cnn_src})")
    print(f"CRNN class : {CRNN.__name__}  (from {a.crnn_src})")

    cnn, crnn = CNN(), CRNN()
    for model, ck, label, expect in ((cnn, a.cnn_ckpt, "CNN", 4219108),
                                     (crnn, a.crnn_ckpt, "CRNN", 4527012)):
        sd = strip_prefix(unwrap(torch.load(ck, map_location="cpu")))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        n = sum(p.numel() for p in model.parameters())
        print(f"{label}: {n:,} params (expected {expect:,}"
              f" -> {'MATCH' if n == expect else 'MISMATCH'})")
        if missing:
            print(f"  WARNING missing keys   : {list(missing)[:6]}")
        if unexpected:
            print(f"  WARNING unexpected keys: {list(unexpected)[:6]}")
        model.eval()

    # ---- enumerate the test split
    test_root = None
    for cand in ("test", "Testing", "testing"):
        if os.path.isdir(os.path.join(a.data, cand)):
            test_root = os.path.join(a.data, cand)
    if test_root is None:
        sys.exit("ERROR: no test directory under " + a.data)

    groups = []
    for cls in sorted(os.listdir(test_root)):
        cp = os.path.join(test_root, cls)
        if not os.path.isdir(cp):
            continue
        for g in sorted(os.listdir(cp)):
            gp = os.path.join(cp, g)
            if not os.path.isdir(gp):
                continue
            files = sorted(f for f in os.listdir(gp)
                           if os.path.splitext(f)[1].lower() in IMG_EXT)
            groups.append((g, cls, gp, files))
    print(f"test groups: {len(groups)}")

    rows = []
    for gid, cls, gp, files in groups:
        # ---------- CNN: per-slice probabilities ----------
        slices = torch.stack([load_gray(os.path.join(gp, f), a.cnn_size)
                              for f in files])                     # (T,1,S,S)
        p_cnn = F.softmax(cnn(slices), dim=1)                      # (T,4)
        majority = np.bincount(p_cnn.argmax(1).numpy(),
                               minlength=4).argmax()
        meanprob = int(p_cnn.mean(0).argmax())

        acc = torch.zeros(4)
        for v in tta_views(slices, a.tta):
            acc += F.softmax(cnn(v), dim=1).mean(0)
        meanprob_tta = int(acc.argmax())

        # ---------- CRNN: whole sequence ----------
        seq = torch.stack([load_gray(os.path.join(gp, f), a.crnn_size)
                           for f in files]).unsqueeze(0)           # (1,T,1,S,S)
        out = crnn(seq)
        out = out[0] if isinstance(out, (tuple, list)) else out
        crnn_pred = int(F.softmax(out, dim=1)[0].argmax())

        acc = torch.zeros(4)
        for v in tta_views(seq, a.tta):
            o = crnn(v)
            o = o[0] if isinstance(o, (tuple, list)) else o
            acc += F.softmax(o, dim=1)[0]
        crnn_tta = int(acc.argmax())

        rows.append(dict(group_id=gid, true_label=cls,
                         cnn_majority=CLASSES[majority],
                         cnn_meanprob=CLASSES[meanprob],
                         cnn_meanprob_tta=CLASSES[meanprob_tta],
                         crnn=CLASSES[crnn_pred],
                         crnn_tta=CLASSES[crnn_tta]))
        print(".", end="", flush=True)
    print()

    cols = ["group_id", "true_label", "cnn_majority", "cnn_meanprob",
            "cnn_meanprob_tta", "crnn", "crnn_tta"]
    csv_path = os.path.join(a.out, "test_predictions.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    # ---- accuracies and paired tests
    from scipy import stats
    from statsmodels.stats.proportion import proportion_confint

    N = len(rows)
    correct = {c: np.array([r[c] == r["true_label"] for r in rows])
               for c in cols[2:]}

    L = ["PAIRED COMPARISON REPORT", "=" * 70,
         f"test groups: N = {N}", ""]
    L += ["ACCURACY", "-" * 70]
    for c in cols[2:]:
        k = int(correct[c].sum())
        lo, hi = proportion_confint(k, N, 0.05, "wilson")
        L.append(f"  {c:<20} {k:>3}/{N} = {100*k/N:6.2f}%"
                 f"   95% CI [{100*lo:5.1f}, {100*hi:5.1f}]")
    L += ["", "EXACT McNEMAR, ALL PAIRS", "-" * 70]
    for x, y in itertools.combinations(cols[2:], 2):
        A, B = correct[x], correct[y]
        both = int((A & B).sum()); a_only = int((A & ~B).sum())
        b_only = int((~A & B).sum()); neither = int((~A & ~B).sum())
        n = a_only + b_only
        p = stats.binomtest(min(a_only, b_only), n, 0.5).pvalue if n else 1.0
        L += [f"  {x}  vs  {y}",
              f"      both correct {both:>3}   {x} only {a_only:>3}",
              f"      {y} only {b_only:>3}   both wrong {neither:>3}",
              f"      exact two-sided p = {p:.4f}"
              f"{'   SIGNIFICANT' if p < 0.05 else ''}", ""]

    L += ["PER-CLASS CORRECT COUNTS", "-" * 70]
    for cls in CLASSES:
        idx = [i for i, r in enumerate(rows) if r["true_label"] == cls]
        line = f"  {cls:<12} n={len(idx):<3}"
        for c in cols[2:]:
            line += f"  {c.split('_')[0][:4]}:{int(correct[c][idx].sum())}/{len(idx)}"
        L.append(line)

    txt = "\n".join(L)
    rep = os.path.join(a.out, "mcnemar_report.txt")
    open(rep, "w", encoding="utf-8").write(txt + "\n")
    print(txt)
    print("\nwritten:", csv_path, "\nwritten:", rep)


if __name__ == "__main__":
    main()
