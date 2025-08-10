import pickle
import random
import os
from pathlib import Path

# إعداد المسار
PATIENT_DATA_PATH = 'patient_data.pkl'
SPLIT_OUTPUT_PATH = 'data/processed/cleaned_split/patient_split.pkl'
os.makedirs(os.path.dirname(SPLIT_OUTPUT_PATH), exist_ok=True)

# تحميل بيانات المرضى
with open(PATIENT_DATA_PATH, 'rb') as f:
    patient_data = pickle.load(f)

# احصل على جميع معرفات المرضى (وليس الصور)
all_patients = list(patient_data.keys())
total_patients = len(all_patients)

# ثبّت العشوائية للتكرار
random.seed(42)
random.shuffle(all_patients)

# نسب التقسيم
train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

# حساب حدود التقسيم
train_end = int(train_ratio * total_patients)
val_end = train_end + int(val_ratio * total_patients)

# تقسيم المرضى
train_ids = all_patients[:train_end]
val_ids = all_patients[train_end:val_end]
test_ids = all_patients[val_end:]

# حفظ التقسيم
split_dict = {
    'train': train_ids,
    'val': val_ids,
    'test': test_ids
}

with open(SPLIT_OUTPUT_PATH, 'wb') as f:
    pickle.dump(split_dict, f)

# عرض النتائج
print(f"✅ Patient-based split created and saved to: {SPLIT_OUTPUT_PATH}")
print("📊 Split sizes:")
print(f"   Train: {len(train_ids)} patients")
print(f"   Val:   {len(val_ids)} patients")
print(f"   Test:  {len(test_ids)} patients")
