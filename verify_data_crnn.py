import os, sys, math, json
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image

import numpy as np
import matplotlib.pyplot as plt

DATA_ROOT = Path("data/processed/patient_sequences_clean")
OUT_DIR   = Path("plots_verify"); OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_EXT = (".png", ".jpg", ".jpeg")

def list_patients(split_dir: Path):
    pts = set()
    for cls in sorted([d for d in split_dir.iterdir() if d.is_dir()]):
        for p in sorted([d for d in cls.iterdir() if d.is_dir()]):
            pts.add(p.name)
    return pts

def leakage_check():
    train_ids = list_patients(DATA_ROOT/"train")
    val_ids   = list_patients(DATA_ROOT/"val")
    test_ids  = list_patients(DATA_ROOT/"test")
    print("\n[LEAKAGE CHECK — patient level]")
    print(f"#Patients TRAIN: {len(train_ids)}")
    print(f"#Patients VAL:   {len(val_ids)}")
    print(f"#Patients TEST:  {len(test_ids)}")
    print(f"|Train ∩ Val|  = {len(train_ids & val_ids)}")
    print(f"|Train ∩ Test| = {len(train_ids & test_ids)}")
    print(f"|Val ∩ Test|   = {len(val_ids & test_ids)}")
    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        # اطبع أمثلة لو فيه تقاطع
        if train_ids & val_ids:  print("  → Examples Train/Val:", list(sorted(train_ids & val_ids))[:5])
        if train_ids & test_ids: print("  → Examples Train/Test:", list(sorted(train_ids & test_ids))[:5])
        if val_ids & test_ids:   print("  → Examples Val/Test:", list(sorted(val_ids & test_ids))[:5])
        raise SystemExit("⚠️ Data leakage detected — fix your splits.")
    print("✅ No patient-level leakage between splits.")

def count_images_per_class(split_dir: Path):
    per_class_counts = {}
    for cls in sorted([d for d in split_dir.iterdir() if d.is_dir()]):
        total = 0
        for p in sorted([d for d in cls.iterdir() if d.is_dir()]):
            total += len([f for f in p.iterdir() if f.suffix.lower() in IMG_EXT])
        per_class_counts[cls.name] = total
    return per_class_counts

def plot_counts_bar_pie(counts: dict, title: str, save_prefix: str):
    classes = list(counts.keys()); vals = [counts[c] for c in classes]
    plt.figure(figsize=(12,5))
    # Bar
    plt.subplot(1,2,1)
    plt.bar(classes, vals)
    for i,v in enumerate(vals):
        plt.text(i, v + (max(vals)*0.01 if max(vals)>0 else 0.1), str(int(v)), ha='center')
    plt.title(f'{title} - Bar'); plt.ylabel('Images'); plt.xticks(rotation=20)
    # Pie
    plt.subplot(1,2,2)
    if sum(vals)>0:
        plt.pie(vals, labels=classes, autopct='%1.1f%%', startangle=90)
    else:
        plt.text(0.5,0.5,'No Data', ha='center', va='center')
    plt.title(f'{title} - Pie')
    plt.tight_layout(); out = OUT_DIR/f"{save_prefix}.png"; plt.savefig(out, dpi=300); plt.close()
    print(f"Saved: {out}")

def plot_counts_grouped(train_counts, val_counts, test_counts, save_name="counts_grouped.png"):
    all_classes = sorted(set(train_counts)|set(val_counts)|set(test_counts))
    tr = [train_counts.get(c,0) for c in all_classes]
    va = [val_counts.get(c,0) for c in all_classes]
    te = [test_counts.get(c,0) for c in all_classes]
    x = np.arange(len(all_classes)); w=0.28
    plt.figure(figsize=(13,6))
    b1 = plt.bar(x-w, tr, w, label='Train')
    b2 = plt.bar(x,    va, w, label='Val')
    b3 = plt.bar(x+w,  te, w, label='Test')
    plt.xticks(x, all_classes, rotation=20); plt.ylabel('Images'); plt.title('Images per Class (Train/Val/Test)'); plt.legend()
    for b in list(b1)+list(b2)+list(b3):
        h=b.get_height(); plt.text(b.get_x()+b.get_width()/2, h+(max(tr+va+te)*0.01 if max(tr+va+te)>0 else 0.1), str(int(h)), ha='center', fontsize=9)
    out = OUT_DIR/save_name; plt.tight_layout(); plt.savefig(out, dpi=300); plt.close()
    print(f"Saved: {out}")

def per_patient_slice_stats(split_dir: Path):
    """يُرجع dict:
       stats_overall: {min, p50, p90, p95, max}
       stats_per_class: {class: {min, p50, p90, p95, max, n_patients}}
    """
    lengths = []
    by_class = defaultdict(list)
    for cls in sorted([d for d in split_dir.iterdir() if d.is_dir()]):
        for p in sorted([d for d in cls.iterdir() if d.is_dir()]):
            n = len([f for f in p.iterdir() if f.suffix.lower() in IMG_EXT])
            lengths.append(n); by_class[cls.name].append(n)
    def summarize(arr):
        if not arr: return dict(min=0, p50=0, p90=0, p95=0, max=0)
        a = np.array(arr); 
        return dict(min=int(a.min()), p50=int(np.percentile(a,50)),
                    p90=int(np.percentile(a,90)), p95=int(np.percentile(a,95)),
                    max=int(a.max()))
    stats_overall = summarize(lengths)
    stats_per_class = {}
    for c, arr in by_class.items():
        s = summarize(arr); s["n_patients"] = len(arr); stats_per_class[c] = s
    return stats_overall, stats_per_class

def print_patient_counts(split_dir: Path, split_name: str):
    per_class_patients = {cls.name: len([p for p in cls.iterdir() if p.is_dir()])
                          for cls in sorted([d for d in split_dir.iterdir() if d.is_dir()])}
    print(f"\n{split_name} — patients per class:", per_class_patients)

def quick_image_sanity_check(split_dir: Path, max_check=20):
    """يحاول فتح عدد محدود من الصور للتأكد من عدم وجود ملفات تالفة."""
    checked = 0; bad = []
    for cls in sorted([d for d in split_dir.iterdir() if d.is_dir()]):
        for p in sorted([d for d in cls.iterdir() if d.is_dir()]):
            for f in p.iterdir():
                if f.suffix.lower() in IMG_EXT:
                    try:
                        Image.open(f).convert("L")
                    except Exception:
                        bad.append(str(f))
                    checked += 1
                    if checked >= max_check: break
            if checked >= max_check: break
        if checked >= max_check: break
    if bad:
        print("⚠️ Corrupted images (first few):", bad[:5])
    else:
        print("✅ Quick image sanity check passed.")

def main():
    # 1) تسريب المرضى
    leakage_check()

    # 2) إحصاء الصور ورسمها
    tr_counts = count_images_per_class(DATA_ROOT/"train")
    va_counts = count_images_per_class(DATA_ROOT/"val")
    te_counts = count_images_per_class(DATA_ROOT/"test")
    print("\nTRAIN image counts:", tr_counts)
    print("VAL   image counts:", va_counts)
    print("TEST  image counts:", te_counts)

    plot_counts_bar_pie(tr_counts, "TRAIN", "train_counts")
    plot_counts_bar_pie(va_counts, "VAL",   "val_counts")
    plot_counts_bar_pie(te_counts, "TEST",  "test_counts")
    plot_counts_grouped(tr_counts, va_counts, te_counts)

    # 3) عدد المرضى لكل فئة
    print_patient_counts(DATA_ROOT/"train", "TRAIN")
    print_patient_counts(DATA_ROOT/"val",   "VAL")
    print_patient_counts(DATA_ROOT/"test",  "TEST")

    # 4) توزيع طول التسلسل لكل split + اقتراح SEQUENCE_LENGTH
    for split in ["train", "val", "test"]:
        overall, per_cls = per_patient_slice_stats(DATA_ROOT/split)
        print(f"\n[{split.upper()}] sequence length stats (overall): {overall}")
        print(f"[{split.upper()}] per-class stats:")
        for c, s in per_cls.items():
            print(f"  - {c}: {s}")
        suggest = max(8, min(64, overall["p95"]))  # اقتراح محافظ: بين 8 و 64 وبحد p95
        print(f"→ Suggested SEQUENCE_LENGTH for {split}: {suggest}")

    # 5) فحص سريع لصلاحية الصور
    print("\n[Sanity check] Opening a few images...")
    quick_image_sanity_check(DATA_ROOT/"train", max_check=30)

    print(f"\nAll plots saved to: {OUT_DIR}")

if __name__ == "__main__":
    if not DATA_ROOT.exists():
        sys.exit(f"Not found: {DATA_ROOT} — run your clean split first.")
    main()
