import os
import shutil
from pathlib import Path
from glob import glob

# إعداد
SOURCE_ROOT = Path("data/processed/cleaned_split")
DEST_ROOT = Path("data/processed/patient_sequences")
T = 10  # عدد الصور لكل مريض وهمي

splits = ['train', 'val', 'test']
classes = ['glioma', 'meningioma', 'pituitary', 'notumor']

for split in splits:
    for cls in classes:
        # جمع الصور الأصلية
        img_paths = sorted(glob(str(SOURCE_ROOT / split / cls / "*.jpg")))
        
        # كم عدد المرضى يمكن إنشاؤهم؟
        num_patients = len(img_paths) // T
        print(f"🧠 {split} | {cls}: {len(img_paths)} images → {num_patients} synthetic patients")

        for i in range(num_patients):
            patient_id = f"{cls}_patient_{i+1:03d}"
            patient_dir = DEST_ROOT / split / cls / patient_id
            patient_dir.mkdir(parents=True, exist_ok=True)

            # نسخ T صور لكل مريض
            start = i * T
            end = start + T
            for img_path in img_paths[start:end]:
                shutil.copy2(img_path, patient_dir / Path(img_path).name)

print("✅ Synthetic patient grouping complete.")
