#!/usr/bin/env python3
"""
reconcile_baseline.py
----------------------
Two independent checks, read-only, no retraining.

CHECK 1 — slice-level CNN accuracy.
The manuscript reports 80.00% (328/410) at the slice level (Table 5). If this
number reproduces from the checkpoint but the group-level majority-vote number
does not, the discrepancy is isolated to the aggregation step. If neither
reproduces, the discrepancy is upstream (checkpoint or preprocessing).

CHECK 2 — search the repository for any checkpoint or script that could have
produced a "mean-pooling, no-attention" CRNN variant, distinct from
CRNN_GRU_Attn. This settles whether Table 6's non-attention ablation row can
be attributed to a real, separate model.

    python reconcile_baseline.py \
        --data     data/processed/patient_sequences_clean \
        --cnn-ckpt cnn_baseline_model_checkpoint.pth \
        --cnn-src  train_cnn_baseline.py \
        --search-root .
"""

import argparse
import importlib.util
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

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


def check1(args):
    print("CHECK 1 - slice-level CNN accuracy")
    print("-" * 70)
    torch.set_grad_enabled(False)
    mod = load_module(args.cnn_src, "cnn_src")
    CNN = find_model_class(mod, ["cnn"])
    model = CNN()
    sd = unwrap(torch.load(args.cnn_ckpt, map_location="cpu"))
    model.load_state_dict(sd, strict=False)
    model.eval()

    test_root = None
    for cand in ("test", "Testing", "testing"):
        if os.path.isdir(os.path.join(args.data, cand)):
            test_root = os.path.join(args.data, cand)
    if test_root is None:
        sys.exit("no test dir found under " + args.data)

    total = correct = 0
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
            for f in files:
                x = load_gray(os.path.join(gp, f), args.cnn_size).unsqueeze(0)
                pred = int(model(x).argmax(1))
                classes = sorted(os.listdir(test_root))
                total += 1
                correct += int(classes[pred] == cls)

    print(f"  slices evaluated : {total}")
    print(f"  correct          : {correct}")
    print(f"  accuracy         : {100*correct/total:.2f}%")
    print(f"  manuscript claim : 80.00% (328/410)")
    print(f"  match            : {'YES' if (correct, total) == (328, 410) else 'NO'}")
    print()


def check2(args):
    print("CHECK 2 - search for any non-attention / mean-pooling checkpoint")
    print("-" * 70)
    hits = []
    for dirpath, dirnames, filenames in os.walk(args.search_root):
        if any(skip in dirpath for skip in (".git", "__pycache__", "node_modules")):
            continue
        for fn in filenames:
            low = fn.lower()
            if low.endswith((".pth", ".pt", ".ckpt")):
                hits.append(os.path.join(dirpath, fn))
            elif low.endswith(".py") and any(
                    k in low for k in ("meanpool", "mean_pool", "no_attn",
                                      "noattn", "ablation", "bigru")):
                hits.append(os.path.join(dirpath, fn))

    print(f"  candidate files found: {len(hits)}")
    for h in hits:
        print(f"    {h}")
    print()
    print("  Also searching *.py source for a model class without an")
    print("  attention module, distinct from CRNN_GRU_Attn:")
    for dirpath, dirnames, filenames in os.walk(args.search_root):
        if any(skip in dirpath for skip in (".git", "__pycache__")):
            continue
        for fn in filenames:
            if fn.endswith(".py"):
                p = os.path.join(dirpath, fn)
                try:
                    txt = open(p, encoding="utf-8", errors="ignore").read()
                except OSError:
                    continue
                if "class" in txt and "GRU" in txt and "Attn" not in txt \
                        and "attention" not in txt.lower():
                    for line in txt.splitlines():
                        if line.strip().startswith("class") and "GRU" in line:
                            print(f"    {p}: {line.strip()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cnn-ckpt", required=True)
    ap.add_argument("--cnn-src", required=True)
    ap.add_argument("--cnn-size", type=int, default=128)
    ap.add_argument("--search-root", default=".")
    args = ap.parse_args()
    check1(args)
    check2(args)


if __name__ == "__main__":
    main()
