#!/usr/bin/env python3
"""
Basic Data Preparation for Brain Tumor Classification
Creates patient_data.pkl from the Kaggle dataset (masoudnickparvar)
"""

import os
import pickle
from pathlib import Path
from collections import defaultdict
import re

def extract_patient_id_from_filename(filename, class_name):
    base_name = filename.lower().replace('.jpg', '').replace('.jpeg', '').replace('.png', '')
    numbers = re.findall(r'\d+', base_name)
    if numbers:
        return f"{class_name}_patient_{numbers[-1]}"
    return f"{class_name}_patient_{base_name}"

def create_patient_data():
    print("🔄 Creating patient_data.pkl from Kaggle dataset...")

    # 👇 تعديل المسار ليتوافق مع مجلد الصور الذي لديك
    base_dir = Path("data/raw/brain-tumor-mri-dataset/all_images")
    if not base_dir.exists():
        print("❌ Dataset not found at expected path!")
        return False

    class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
    patient_data = {}
    total_images = 0

    for class_name in class_names:
        class_path = base_dir / class_name
        if not class_path.exists():
            print(f"⚠️ Skipping missing class folder: {class_path}")
            continue

        image_files = list(class_path.glob("*.jpg")) + list(class_path.glob("*.jpeg")) + list(class_path.glob("*.png"))
        print(f"📁 {class_name}: {len(image_files)} images")
        total_images += len(image_files)

        for image_path in image_files:
            patient_id = extract_patient_id_from_filename(image_path.name, class_name)
            info = {
                'file_path': str(image_path.resolve()),
                'filename': image_path.name,
                'class': class_name,
                'patient_id': patient_id
            }
            patient_data.setdefault(patient_id, []).append(info)

    if not patient_data:
        print("❌ No patient data created.")
        return False

    with open("patient_data.pkl", "wb") as f:
        pickle.dump(patient_data, f)

    print("\n✅ patient_data.pkl created!")
    print(f"🧠 Total patients: {len(patient_data)} | Total images: {total_images}")

    # توزيع الصور حسب الفئة
    class_counts = defaultdict(int)
    for slices in patient_data.values():
        class_counts[slices[0]['class']] += 1

    print("\n📊 Class distribution (by patients):")
    for cls in class_names:
        count = class_counts[cls]
        percent = (count / len(patient_data)) * 100 if patient_data else 0
        print(f"   {cls}: {count} patients ({percent:.1f}%)")

    return True

if __name__ == "__main__":
    print("🧠 Basic Data Preparation for Brain Tumor Classification")
    print("🎯 Creating patient_data.pkl from Kaggle dataset")
    print("="*60)

    if create_patient_data():
        print("\n🎉 SUCCESS! Move to training 🏃‍♂️")
    else:
        print("\n❌ FAILED! Please check dataset path")
