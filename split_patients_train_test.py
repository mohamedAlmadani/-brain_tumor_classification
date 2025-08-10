import os
import shutil
import random

SOURCE_DIR = "data/processed/all_sequences"
TRAIN_DIR = "data/processed/train_sequences"
TEST_DIR = "data/processed/test_sequences"
categories = ['glioma', 'meningioma', 'pituitary', 'notumor']

# نسبة الاختبار (مثلاً 20%)
TEST_RATIO = 0.2
random.seed(42)

for cat in categories:
    all_patients = os.listdir(os.path.join(SOURCE_DIR, cat))
    random.shuffle(all_patients)
    n_test = int(len(all_patients) * TEST_RATIO)
    test_patients = all_patients[:n_test]
    train_patients = all_patients[n_test:]

    # احذف أي مجلد سابق
    for dir_ in [TRAIN_DIR, TEST_DIR]:
        os.makedirs(os.path.join(dir_, cat), exist_ok=True)

    # انسخ مرضى train
    for p in train_patients:
        src = os.path.join(SOURCE_DIR, cat, p)
        dst = os.path.join(TRAIN_DIR, cat, p)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

    # انسخ مرضى test
    for p in test_patients:
        src = os.path.join(SOURCE_DIR, cat, p)
        dst = os.path.join(TEST_DIR, cat, p)
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(src, dst)

print("✅ تم تقسيم المرضى إلى train/test بنجاح بدون أي تسرب بيانات.")
