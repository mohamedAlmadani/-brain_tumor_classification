# safe_split.py
import os
import random
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split

# إعداد المسارات
INPUT_DIR = Path("data/raw/brain-tumor-mri-dataset/all_images")  # ✅ تمت إضافة هذا السطر
OUTPUT_DIR = Path("data/processed/cleaned_split")

CLASS_NAMES = ['glioma', 'meningioma', 'pituitary', 'notumor']
SPLITS = ['train', 'val', 'test']
RANDOM_SEED = 42
VAL_RATIO = 0.15
TEST_RATIO = 0.15

def create_dirs():
    for split in SPLITS:
        for class_name in CLASS_NAMES:
            out_dir = OUTPUT_DIR / split / class_name
            out_dir.mkdir(parents=True, exist_ok=True)

def clean_filename(filename):
    return filename.replace("Tr-", "").replace("Te-", "").replace("val-", "").replace("train-", "").replace("test-", "")

def split_and_copy():
    for class_name in CLASS_NAMES:
        class_path = INPUT_DIR / class_name
        if not class_path.exists():
            print(f"❌ Directory not found: {class_path}")
            continue

        all_images = [f for f in class_path.iterdir() if f.is_file()]
        random.shuffle(all_images)

        train_val, test = train_test_split(all_images, test_size=TEST_RATIO, random_state=RANDOM_SEED)
        train, val = train_test_split(train_val, test_size=VAL_RATIO / (1 - TEST_RATIO), random_state=RANDOM_SEED)

        for split_name, split_files in zip(SPLITS, [train, val, test]):
            for f in split_files:
                new_name = clean_filename(f.name)
                dst = OUTPUT_DIR / split_name / class_name / new_name
                shutil.copy2(f, dst)

        print(f"[✅] Done splitting class: {class_name} (Total: {len(all_images)})")

if __name__ == "__main__":
    print("🚀 Starting safe dataset split...")
    create_dirs()
    split_and_copy()
    print("✅ All done!")
