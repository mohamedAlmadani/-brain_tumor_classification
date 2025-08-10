# 📁 preprocessing/split_data_no_leakage.py
import os
import shutil
import random
from sklearn.model_selection import train_test_split

random.seed(42)

SRC_DIR = "data/original_sequences"
DST_TRAIN = "data/processed/train_sequences"
DST_TEST = "data/processed/test_sequences"

TEST_RATIO = 0.2

# Step 1: Collect all patients grouped by class
patient_dict = {}
for tumor_class in os.listdir(SRC_DIR):
    class_path = os.path.join(SRC_DIR, tumor_class)
    if not os.path.isdir(class_path):
        continue
    patients = os.listdir(class_path)
    patient_dict[tumor_class] = patients

# Step 2: Create new split dirs
for d in [DST_TRAIN, DST_TEST]:
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d)

# Step 3: Split and copy
for tumor_class, patients in patient_dict.items():
    train_ids, test_ids = train_test_split(patients, test_size=TEST_RATIO, random_state=42)

    for split, ids, dst in [("train", train_ids, DST_TRAIN), ("test", test_ids, DST_TEST)]:
        class_dst = os.path.join(dst, tumor_class)
        os.makedirs(class_dst, exist_ok=True)

        for pid in ids:
            src_path = os.path.join(SRC_DIR, tumor_class, pid)
            dst_path = os.path.join(class_dst, pid)
            shutil.copytree(src_path, dst_path)

print("✅ Data successfully split without leakage.")
