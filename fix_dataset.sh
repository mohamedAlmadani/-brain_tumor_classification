#!/bin/bash

echo "🚀 بدء إصلاح وتنظيم بيانات التدريب..."

# 1. إنشاء المسار المطلوب
mkdir -p data/raw/brain-tumor-mri-dataset/all_images

# 2. نقل المجلدات إلى المسار الجديد مع إعادة التسمية
mv data/raw/Training/glioma_tumor data/raw/brain-tumor-mri-dataset/all_images/glioma
mv data/raw/Training/meningioma_tumor data/raw/brain-tumor-mri-dataset/all_images/meningioma
mv data/raw/Training/no_tumor data/raw/brain-tumor-mri-dataset/all_images/notumor
mv data/raw/Training/pituitary_tumor data/raw/brain-tumor-mri-dataset/all_images/pituitary

# 3. التأكد من وجود المجلدات
echo "📁 محتويات مجلد all_images:"
ls data/raw/brain-tumor-mri-dataset/all_images

# 4. تشغيل سكربت إنشاء patient_data.pkl
echo "🔄 تشغيل patient_data.py..."
python preprocessing/create_patient_data.py
