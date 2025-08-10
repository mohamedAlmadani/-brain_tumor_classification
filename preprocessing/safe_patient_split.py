import os
import shutil
import pickle
from pathlib import Path

# تحميل patient_data.pkl
with open('patient_data.pkl', 'rb') as f:
    patient_data = pickle.load(f)

# تحميل تقسيم المرضى
with open('data/processed/cleaned_split/patient_split.pkl', 'rb') as f:
    split = pickle.load(f)

DEST_ROOT = Path('data/processed/cleaned_split')

# تنظيف مجلدات train/val/test
for split_name in ['train', 'val', 'test']:
    split_path = DEST_ROOT / split_name
    if split_path.exists():
        shutil.rmtree(split_path)
    for class_name in ['glioma', 'meningioma', 'notumor', 'pituitary']:
        (split_path / class_name).mkdir(parents=True, exist_ok=True)

# نسخ الصور لكل مريض حسب تقسيمه
for split_name in ['train', 'val', 'test']:
    patient_ids = split[split_name]
    for pid in patient_ids:
        image_entries = patient_data.get(pid, [])
        for image_info in image_entries:
            label = image_info['class']
            img_path = Path(image_info['file_path'])
            dst_path = DEST_ROOT / split_name / label / img_path.name
            shutil.copy2(img_path, dst_path)

print("✅ Images copied safely per patient split.")
