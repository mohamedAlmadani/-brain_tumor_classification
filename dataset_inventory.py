#!/usr/bin/env python3
"""
dataset_inventory.py
--------------------
Enumerates the patient-sequence dataset used in the CRNN-GRU study and produces
the auditable appendix requested by the reviewers.

Run it on the machine that holds the data. No GPU, no model, no training.

    python dataset_inventory.py --root data/processed/patient_sequences_clean

Outputs (written next to this script unless --out is given):

    dataset_inventory.csv          one row per group  -> supplementary file
    dataset_inventory_summary.txt  the numbers to paste into Table 2
    dataset_duplicates.csv         only if duplicate images are found

What it checks
--------------
1. How many groups and slices exist, per split and per class.
2. Whether every group really contains ten slices, or whether the counts vary.
3. Whether any group identifier appears in more than one split.
4. Whether any *image file* is byte-identical across two splits (MD5).
   This is the hard leakage check: it does not depend on folder names.
5. Whether the directory layout is split/class/group/*.png (real subfolders)
   or split/class/*.png (flat).  This settles how the groups were built.

Nothing is modified. The script only reads.
"""

import argparse
import csv
import hashlib
import os
import sys
from collections import defaultdict, Counter

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
SPLIT_ALIASES = {
    "train": "train", "training": "train",
    "val": "val", "valid": "val", "validation": "val",
    "test": "test", "testing": "test",
}


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def is_image(name):
    return os.path.splitext(name)[1].lower() in IMG_EXT


def detect_layout(root):
    """Return 'nested' if split/class/group/*.img, 'flat' if split/class/*.img."""
    for split_dir in sorted(os.listdir(root)):
        sp = os.path.join(root, split_dir)
        if not os.path.isdir(sp):
            continue
        for cls in sorted(os.listdir(sp)):
            cp = os.path.join(sp, cls)
            if not os.path.isdir(cp):
                continue
            entries = os.listdir(cp)
            has_dirs = any(os.path.isdir(os.path.join(cp, e)) for e in entries)
            has_imgs = any(is_image(e) for e in entries)
            if has_dirs:
                return "nested"
            if has_imgs:
                return "flat"
    return "unknown"


def collect(root, do_hash=True):
    rows = []           # dicts: split, cls, group, n_slices, path
    hashes = defaultdict(list)   # md5 -> [(split, cls, group, filename)]
    layout = detect_layout(root)

    for split_dir in sorted(os.listdir(root)):
        sp = os.path.join(root, split_dir)
        if not os.path.isdir(sp):
            continue
        split = SPLIT_ALIASES.get(split_dir.lower(), split_dir.lower())

        for cls in sorted(os.listdir(sp)):
            cp = os.path.join(sp, cls)
            if not os.path.isdir(cp):
                continue

            if layout == "nested":
                groups = sorted(e for e in os.listdir(cp)
                                if os.path.isdir(os.path.join(cp, e)))
                for g in groups:
                    gp = os.path.join(cp, g)
                    files = sorted(f for f in os.listdir(gp) if is_image(f))
                    rows.append(dict(split=split, cls=cls, group=g,
                                     n_slices=len(files), path=gp))
                    if do_hash:
                        for f in files:
                            hashes[md5(os.path.join(gp, f))].append(
                                (split, cls, g, f))
            else:
                files = sorted(f for f in os.listdir(cp) if is_image(f))
                rows.append(dict(split=split, cls=cls, group="(flat)",
                                 n_slices=len(files), path=cp))
                if do_hash:
                    for f in files:
                        hashes[md5(os.path.join(cp, f))].append(
                            (split, cls, "(flat)", f))

    return layout, rows, hashes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True,
                    help="e.g. data/processed/patient_sequences_clean")
    ap.add_argument("--out", default=".", help="output directory")
    ap.add_argument("--no-hash", action="store_true",
                    help="skip the MD5 duplicate check (much faster)")
    args = ap.parse_args()

    if not os.path.isdir(args.root):
        sys.exit("ERROR: root directory not found: " + args.root)
    os.makedirs(args.out, exist_ok=True)

    layout, rows, hashes = collect(args.root, do_hash=not args.no_hash)
    if not rows:
        sys.exit("ERROR: no images found under " + args.root)

    # ---------- inventory csv ----------
    inv_path = os.path.join(args.out, "dataset_inventory.csv")
    order = {"train": 0, "val": 1, "test": 2}
    rows_sorted = sorted(rows, key=lambda r: (order.get(r["split"], 9),
                                              r["cls"], r["group"]))
    with open(inv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["group_id", "class", "split", "n_slices"])
        for i, r in enumerate(rows_sorted, 1):
            w.writerow([f"G{i:04d}", r["cls"], r["split"], r["n_slices"]])

    # ---------- summary ----------
    splits = sorted({r["split"] for r in rows}, key=lambda s: order.get(s, 9))
    classes = sorted({r["cls"] for r in rows})
    g_count = defaultdict(int)
    s_count = defaultdict(int)
    for r in rows:
        g_count[(r["split"], r["cls"])] += 1
        s_count[(r["split"], r["cls"])] += r["n_slices"]

    lines = []
    add = lines.append
    add("DATASET INVENTORY")
    add("=" * 78)
    add(f"root   : {os.path.abspath(args.root)}")
    add(f"layout : {layout}")
    if layout == "nested":
        add("         split/class/group/*.img  -> groups are real subdirectories")
    elif layout == "flat":
        add("         split/class/*.img        -> NO group subdirectories exist.")
        add("         Groups cannot have come from the folder structure.")
    add("")

    add("TABLE 2  (groups / slices)")
    add("-" * 78)
    hdr = f"{'class':<14}" + "".join(f"{s:>18}" for s in splits) + f"{'total':>18}"
    add(hdr)
    for c in classes:
        cells = ""
        tg = ts = 0
        for s in splits:
            g, n = g_count[(s, c)], s_count[(s, c)]
            tg += g; ts += n
            cells += f"{str(g) + ' / ' + str(n):>18}"
        add(f"{c:<14}" + cells + f"{str(tg) + ' / ' + str(ts):>18}")
    cells = ""
    TG = TS = 0
    for s in splits:
        g = sum(g_count[(s, c)] for c in classes)
        n = sum(s_count[(s, c)] for c in classes)
        TG += g; TS += n
        cells += f"{str(g) + ' / ' + str(n):>18}"
    add(f"{'TOTAL':<14}" + cells + f"{str(TG) + ' / ' + str(TS):>18}")
    add("")
    for s in splits:
        g = sum(g_count[(s, c)] for c in classes)
        add(f"  {s:<6} {g:>5} groups  ({100.0 * g / TG:5.1f}% of groups)")
    add("")

    # ---------- slice-count uniformity ----------
    sizes = Counter(r["n_slices"] for r in rows)
    add("SLICES PER GROUP")
    add("-" * 78)
    for k in sorted(sizes):
        add(f"  {k:>4} slices : {sizes[k]:>5} groups")
    if len(sizes) == 1:
        add("  -> every group has the same number of slices.")
    else:
        add("  -> group sizes VARY. Report the range, not a single figure.")
    add("")

    # ---------- disjointness ----------
    add("PARTITION DISJOINTNESS (group identifiers)")
    add("-" * 78)
    where = defaultdict(set)
    for r in rows:
        where[(r["cls"], r["group"])].add(r["split"])
    clashes = {k: v for k, v in where.items() if len(v) > 1}
    if clashes:
        add(f"  FAIL: {len(clashes)} group id(s) appear in more than one split:")
        for k, v in list(clashes.items())[:20]:
            add(f"    {k[0]}/{k[1]} -> {sorted(v)}")
    else:
        add("  PASS: every group identifier occurs in exactly one split.")
    add("")

    # ---------- byte-identical duplicates ----------
    add("CROSS-SPLIT DUPLICATE IMAGES (MD5)")
    add("-" * 78)
    if args.no_hash:
        add("  skipped (--no-hash)")
    else:
        dups = []
        for h, occ in hashes.items():
            if len({o[0] for o in occ}) > 1:
                dups.append((h, occ))
        if dups:
            add(f"  FAIL: {len(dups)} image(s) are byte-identical across splits.")
            add("  This is direct evidence of leakage. See dataset_duplicates.csv.")
            dp = os.path.join(args.out, "dataset_duplicates.csv")
            with open(dp, "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["md5", "split", "class", "group", "filename"])
                for h, occ in dups:
                    for o in occ:
                        w.writerow([h] + list(o))
        else:
            add("  PASS: no image file is byte-identical across two splits.")
        same = sum(1 for h, occ in hashes.items() if len(occ) > 1)
        add(f"  (duplicate images anywhere in the dataset, incl. within a split: {same})")
    add("")

    add("PASTE THE 'TABLE 2' BLOCK ABOVE INTO THE MANUSCRIPT.")
    add("ATTACH dataset_inventory.csv AS SUPPLEMENTARY MATERIAL.")

    txt = "\n".join(lines)
    sp = os.path.join(args.out, "dataset_inventory_summary.txt")
    with open(sp, "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")
    print(txt)
    print()
    print("written:", inv_path)
    print("written:", sp)


if __name__ == "__main__":
    main()
