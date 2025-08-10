import os
import shutil

SOURCE_PARENT = "data/processed"  # المكان الذي فيه كل الفئات الأصلية
TARGET_PARENT = "data/processed/all_sequences"

categories = ['glioma', 'meningioma', 'pituitary', 'notumor']
os.makedirs(TARGET_PARENT, exist_ok=True)

for cat in categories:
    src_dir = os.path.join(SOURCE_PARENT, cat)
    tgt_dir = os.path.join(TARGET_PARENT, cat)
    os.makedirs(tgt_dir, exist_ok=True)
    if not os.path.exists(src_dir):
        continue
    for patient in os.listdir(src_dir):
        src_p = os.path.join(src_dir, patient)
        tgt_p = os.path.join(tgt_dir, patient)
        if os.path.isdir(src_p) and not os.path.exists(tgt_p):
            shutil.copytree(src_p, tgt_p)
print("✅ تم جمع كل المرضى في مجلد موحد.")
