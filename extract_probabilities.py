#!/usr/bin/env python3
"""
extract_probabilities.py
-------------------------
Re-runs the proposed CRNN-GRU (single inference pass, no TTA) against the
test partition and saves the raw per-class softmax probability for every
test group, not just the final hard prediction. This is what ROC-AUC,
PR-AUC and their confidence intervals require.

Read-only with respect to the dataset, source code and checkpoints. Writes
only to --out. Does not retrain, does not modify existing files.

    python extract_probabilities.py \
        --data      data/processed/patient_sequences_clean \
        --crnn-ckpt checkpoints_crnn/crnn_cew_snapshot_epoch48.pth \
        --crnn-src  train_crnn_gru_per_patient.py \
        --out       predictions_audit

Output: predictions_audit/test_probabilities.csv, columns:
    group_id, true_label, p_glioma, p_meningioma, p_notumor, p_pituitary
one row per test group, probabilities summing to 1.
"""
import argparse
import csv
import importlib.util
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def find_model_class(mod, must_have):
    best = None
    for attr in dir(mod):
        obj = getattr(mod, attr)
        if isinstance(obj, type) and hasattr(obj, "forward"):
            best = best or obj
            if all(k in attr.lower() for k in must_have):
                return obj
    return best


def unwrap(ckpt):
    for k in ("model_state_dict", "state_dict", "model"):
        if isinstance(ckpt, dict) and k in ckpt and isinstance(ckpt[k], dict):
            return ckpt[k]
    return ckpt


def load_gray(path, size):
    img = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
    return ((x - 0.5) / 0.5).unsqueeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--crnn-ckpt", required=True)
    ap.add_argument("--crnn-src", required=True)
    ap.add_argument("--crnn-size", type=int, default=224)
    ap.add_argument("--out", default=".")
    a = ap.parse_args()

    a.data = os.path.abspath(a.data)
    torch.manual_seed(42)
    torch.set_grad_enabled(False)
    os.makedirs(a.out, exist_ok=True)

    mod = load_module(a.crnn_src, "crnn_src")
    CRNN = find_model_class(mod, ["crnn"])
    print(f"CRNN class: {CRNN.__name__} (from {a.crnn_src})")
    model = CRNN()
    sd = unwrap(torch.load(a.crnn_ckpt, map_location="cpu"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    n = sum(p.numel() for p in model.parameters())
    print(f"CRNN: {n:,} params (expected 4,527,012 -> "
          f"{'MATCH' if n == 4527012 else 'MISMATCH'})")
    if missing:
        print("  WARNING missing keys:", list(missing)[:6])
    if unexpected:
        print("  WARNING unexpected keys:", list(unexpected)[:6])
    model.eval()

    test_root = None
    for cand in ("test", "Testing", "testing"):
        if os.path.isdir(os.path.join(a.data, cand)):
            test_root = os.path.join(a.data, cand)
    if test_root is None:
        sys.exit("no test dir found under " + a.data)

    rows = []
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
            seq = torch.stack([load_gray(os.path.join(gp, f), a.crnn_size)
                               for f in files]).unsqueeze(0)
            out = model(seq)
            out = out[0] if isinstance(out, (tuple, list)) else out
            probs = F.softmax(out, dim=1)[0].numpy()
            row = dict(group_id=g, true_label=cls)
            for c, p in zip(CLASSES, probs):
                row[f"p_{c}"] = float(p)
            rows.append(row)
            print(".", end="", flush=True)
    print()

    cols = ["group_id", "true_label"] + [f"p_{c}" for c in CLASSES]
    out_path = os.path.join(a.out, "test_probabilities.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    print(f"\ngroups written: {len(rows)}")
    print("written:", out_path)
    # sanity: argmax accuracy should reproduce 37/41 (single-pass CRNN-GRU)
    correct = sum(1 for r in rows
                  if CLASSES[np.argmax([r[f"p_{c}"] for c in CLASSES])] == r["true_label"])
    print(f"sanity check - argmax accuracy: {correct}/{len(rows)} "
          f"(expected 37/41 to match Table 7)")


if __name__ == "__main__":
    main()
