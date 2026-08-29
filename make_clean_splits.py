import os, random, shutil
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

random.seed(42)

# أدخل هنا جذر بياناتك الحالي الذي يحتوي train و test
ROOT = Path("data/processed/patient_sequences")   # يوجد تحته train/ و test/
SRC_TRAIN = ROOT / "train"
SRC_TEST  = ROOT / "test"

# الوجهة الجديدة النظيفة (سنبني داخلها train/val/test من الصفر)
DEST = Path("data/processed/patient_sequences_clean")

VAL_RATIO  = 0.15
TEST_RATIO = 0.20   # عدّلها حسب رغبتك

def list_classes(base: Path):
    return sorted([d.name for d in base.iterdir() if d.is_dir()])

def union_patients_per_class(src_train: Path, src_test: Path):
    """ يبني قاموس {class: {patient_names}} اتحادًا من train و test """
    classes = sorted(set(list_classes(src_train)) | set(list_classes(src_test)))
    out = {}
    for cls in classes:
        pts = set()
        for split_dir in [src_train/cls, src_test/cls]:
            if split_dir.exists():
                pts |= {p.name for p in split_dir.iterdir() if p.is_dir()}
        out[cls] = sorted(pts)
    return out

def copy_patient_from_existing(cls: str, patient: str, dst_split_dir: Path):
    """
    ينسخ مجلد المريض من train إذا وُجد، وإلا من test.
    (نستخدم أي نسخة موجودة لأنه نفس المريض)
    """
    cand = SRC_TRAIN/cls/patient
    if not cand.exists():
        cand = SRC_TEST/cls/patient
    assert cand.exists(), f"Patient not found in either split: {cls}/{patient}"

    dst = dst_split_dir/cls/patient
    if dst.exists(): shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(cand, dst)

def main():
    assert SRC_TRAIN.exists() or SRC_TEST.exists(), "Neither train/ nor test/ found under ROOT"

    # نظف الوجهة
    if DEST.exists():
        print(f"[INFO] Removing existing DEST: {DEST}")
        shutil.rmtree(DEST)

    by_class = union_patients_per_class(SRC_TRAIN, SRC_TEST)

    for cls, patients in by_class.items():
        if len(patients) == 0:
            print(f"[WARN] No patients for class: {cls}")
            continue

        # تقسيم بالمريض: Test مقابل TrainVal أولًا
        groups = patients
        idxs   = list(range(len(groups)))
        gss1 = GroupShuffleSplit(n_splits=1, test_size=TEST_RATIO, random_state=42)
        trval_idx, test_idx = next(gss1.split(idxs, groups=groups))
        trval_pat = [patients[i] for i in trval_idx]
        test_pat  = [patients[i] for i in test_idx]

        # تقسيم Train/Val داخل TrainVal
        if len(trval_pat) > 1:
            gss2 = GroupShuffleSplit(n_splits=1, test_size=VAL_RATIO, random_state=42)
            idxs2 = list(range(len(trval_pat)))
            tr_idx, val_idx = next(gss2.split(idxs2, groups=trval_pat))
            train_pat = [trval_pat[i] for i in tr_idx]
            val_pat   = [trval_pat[i] for i in val_idx]
        else:
            # حالات نادرة لعدد قليل جدًا: كله Train ولا Val
            train_pat, val_pat = trval_pat, []

        # نسخ المجلدات
        for split, plist in [("train", train_pat), ("val", val_pat), ("test", test_pat)]:
            split_dir = DEST/split
            for p in plist:
                copy_patient_from_existing(cls, p, split_dir)

        print(f"[{cls}] train={len(train_pat)} | val={len(val_pat)} | test={len(test_pat)}")

    print("✅ Clean splits created at:", DEST)

if __name__ == "__main__":
    main()
