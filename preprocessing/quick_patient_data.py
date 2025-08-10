#!/usr/bin/env python3
"""
Quick Patient Data Creator
Creates patient_data.pkl from the extracted Kaggle dataset
"""

import os
import pickle
import json
from pathlib import Path
from collections import defaultdict
import re

def extract_patient_id_from_filename(filename, class_name):
    """Extract patient ID from filename"""
    # Remove extension
    base_name = filename.lower().replace('.jpg', '')
    
    # For Kaggle dataset with format like "Tr-pi_0001"
    numbers = re.findall(r'\d+', base_name)
    if numbers:
        # Use the last number as patient ID
        patient_num = numbers[-1]
        return f"{class_name}_patient_{patient_num}"
    else:
        # Fallback: use filename
        return f"{class_name}_patient_{base_name}"

def create_patient_data():
    """Create patient_data.pkl from Training directory"""
    print("🔄 Creating patient_data.pkl from Training directory...")
    
    # Check if Training directory exists
    training_path = Path("data/raw/brain-tumor-mri-dataset/all_images")
    if not training_path.exists():
        print("❌ Training directory not found!")
        print("Please ensure you extracted the dataset in the current directory")
        return False
    
    patient_data = {}
    class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
    
    total_images = 0
    
    for class_name in class_names:
        class_path = training_path / class_name
        
        if not class_path.exists():
            print(f"⚠️ Class directory not found: {class_path}")
            continue
        
        print(f"📂 Processing {class_name}...")
        
        # Get all image files
        image_files = list(class_path.glob('*.jpg')) + list(class_path.glob('*.jpeg')) + list(class_path.glob('*.png'))
        
        print(f"   Found {len(image_files)} images")
        total_images += len(image_files)
        
        for image_path in image_files:
            # Extract patient ID from filename
            patient_id = extract_patient_id_from_filename(image_path.name, class_name)
            
            # Create slice info
            slice_info = {
                'file_path': str(image_path.absolute()),
                'filename': image_path.name,
                'class': class_name,
                'patient_id': patient_id
            }
            
            # Add to patient data
            if patient_id not in patient_data:
                patient_data[patient_id] = []
            
            patient_data[patient_id].append(slice_info)
    
    if not patient_data:
        print("❌ No patient data created!")
        return False
    
    # Save patient data
    with open('patient_data.pkl', 'wb') as f:
        pickle.dump(patient_data, f)
    
    # Print summary
    total_patients = len(patient_data)
    slice_counts = [len(slices) for slices in patient_data.values()]
    
    print(f"\n✅ Successfully created patient_data.pkl!")
    print(f"📊 Dataset Summary:")
    print(f"   Total patients: {total_patients}")
    print(f"   Total images: {total_images}")
    print(f"   Min images per patient: {min(slice_counts)}")
    print(f"   Max images per patient: {max(slice_counts)}")
    
    # Class distribution
    class_counts = defaultdict(int)
    for patient_id, slices in patient_data.items():
        class_name = slices[0]['class']  # All slices from same patient have same class
        class_counts[class_name] += 1
    
    print(f"\n📋 Class distribution (by patients):")
    for class_name in class_names:
        count = class_counts[class_name]
        percentage = (count / total_patients) * 100 if total_patients > 0 else 0
        print(f"   {class_name}: {count} patients ({percentage:.1f}%)")
    
    return True

if __name__ == "__main__":
    print("🧠 Quick Patient Data Creator")
    print("🎯 Creating patient_data.pkl from Training directory")
    print("="*60)
    
    success = create_patient_data()
    
    if success:
        print("\n🎉 SUCCESS!")
        print("✅ patient_data.pkl created successfully!")
        print("\n🚀 Next steps:")
        print("   1. python comprehensive_leakage_detector.py  (optional)")
        print("   2. python complete_crnn_gru.py             (start training)")
    else:
        print("\n❌ FAILED!")
        print("Please check that the Training directory exists and contains the class folders")