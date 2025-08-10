#!/usr/bin/env python3
"""
Basic Data Preparation - Create patient_data.pkl from Kaggle dataset
This script converts the Kaggle Brain Tumor dataset into the required format
"""

import os
import pickle
import json
import logging
from pathlib import Path
from collections import defaultdict
import numpy as np
import re
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def find_kaggle_dataset():
    """Find Kaggle dataset in common locations"""
    possible_paths = [
        "brain-tumor-mri-dataset",
        "data/brain-tumor-mri-dataset",
        "../brain-tumor-mri-dataset",
        "dataset",
        "data",
        "Training",
        "Testing",
        "."
    ]
    
    for base_path in possible_paths:
        path = Path(base_path)
        if path.exists():
            # Check if it contains brain tumor classes
            has_classes = all(
                (path / class_name).exists() or 
                (path / "Training" / class_name).exists() or
                (path / "Testing" / class_name).exists()
                for class_name in ['glioma', 'meningioma', 'notumor', 'pituitary']
            )
            
            if has_classes:
                logger.info(f"📁 Found dataset at: {path.absolute()}")
                return path
    
    return None

def extract_patient_id(filename):
    """Extract patient ID from filename"""
    # Remove extension
    base_name = filename.lower().replace('.jpg', '').replace('.jpeg', '').replace('.png', '')
    
    # Extract numbers
    numbers = re.findall(r'\d+', base_name)
    if numbers:
        # Use the first number as patient ID
        return f"patient_{numbers[0]}"
    else:
        # Use full filename if no numbers
        return f"patient_{base_name}"

def create_patient_data():
    """Create patient_data.pkl from Kaggle dataset"""
    print("🔄 Creating patient_data.pkl from Kaggle dataset...")
    
    # Find dataset
    dataset_path = find_kaggle_dataset()
    if not dataset_path:
        print("❌ Kaggle dataset not found!")
        print("\n💡 Please ensure you have the dataset in one of these locations:")
        print("  - brain-tumor-mri-dataset/")
        print("  - data/brain-tumor-mri-dataset/")
        print("  - Current directory with Training/ and Testing/ folders")
        print("\n📥 Download from: https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset")
        return False
    
    patient_data = {}
    class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
    
    # Check different possible structures
    directories_to_check = []
    
    # Structure 1: Training/ and Testing/ folders
    if (dataset_path / "Training").exists():
        directories_to_check.append(("Training", dataset_path / "Training"))
    if (dataset_path / "Testing").exists():
        directories_to_check.append(("Testing", dataset_path / "Testing"))
    
    # Structure 2: Direct class folders
    if not directories_to_check:
        for class_name in class_names:
            if (dataset_path / class_name).exists():
                directories_to_check.append((class_name, dataset_path / class_name))
                break
        if directories_to_check:
            directories_to_check = [(class_name, dataset_path / class_name) for class_name in class_names if (dataset_path / class_name).exists()]
    
    if not directories_to_check:
        print(f"❌ No valid dataset structure found in {dataset_path}")
        return False
    
    total_images = 0
    total_patients = 0
    
    # Process each directory
    for dir_name, dir_path in directories_to_check:
        logger.info(f"📂 Processing {dir_name}...")
        
        if dir_name in class_names:
            # Direct class directory
            class_dirs = [(dir_name, dir_path)]
        else:
            # Training/Testing directory with class subdirectories
            class_dirs = [(class_name, dir_path / class_name) for class_name in class_names if (dir_path / class_name).exists()]
        
        for class_name, class_path in class_dirs:
            if not class_path.exists():
                continue
                
            logger.info(f"  📁 Processing {class_name} class...")
            
            # Get all image files
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
                image_files.extend(class_path.glob(ext))
            
            logger.info(f"    Found {len(image_files)} images")
            
            for image_path in image_files:
                total_images += 1
                
                # Extract patient ID
                patient_id = extract_patient_id(image_path.name)
                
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
    
    # Count unique patients
    total_patients = len(patient_data)
    
    if total_patients == 0:
        print("❌ No patients found in dataset!")
        return False
    
    # Save patient data
    with open('patient_data.pkl', 'wb') as f:
        pickle.dump(patient_data, f)
    
    # Create summary
    class_counts = defaultdict(int)
    slice_counts = []
    
    for patient_id, slices in patient_data.items():
        slice_counts.append(len(slices))
        
        # Count class by majority
        patient_classes = [s['class'] for s in slices]
        majority_class = max(set(patient_classes), key=patient_classes.count)
        class_counts[majority_class] += 1
    
    # Print summary
    print(f"\n✅ Successfully created patient_data.pkl!")
    print(f"📊 Dataset Summary:")
    print(f"  Total patients: {total_patients}")
    print(f"  Total images: {total_images}")
    print(f"  Average images per patient: {np.mean(slice_counts):.1f}")
    print(f"  Min images per patient: {min(slice_counts)}")
    print(f"  Max images per patient: {max(slice_counts)}")
    
    print(f"\n📋 Class distribution (by patients):")
    for class_name in class_names:
        count = class_counts[class_name]
        percentage = (count / total_patients) * 100 if total_patients > 0 else 0
        print(f"  {class_name}: {count} patients ({percentage:.1f}%)")
    
    # Save summary as JSON
    summary = {
        'total_patients': total_patients,
        'total_images': total_images,
        'class_distribution': dict(class_counts),
        'slice_statistics': {
            'min': int(min(slice_counts)),
            'max': int(max(slice_counts)),
            'mean': float(np.mean(slice_counts)),
            'std': float(np.std(slice_counts))
        },
        'creation_date': datetime.now().isoformat()
    }
    
    with open('dataset_info.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n📁 Files created:")
    print(f"  ✅ patient_data.pkl")
    print(f"  ✅ dataset_info.json")
    
    return True

def main():
    """Main function"""
    print("🧠 Basic Data Preparation for Brain Tumor Classification")
    print("🎯 Creating patient_data.pkl from Kaggle dataset")
    print("="*60)
    
    try:
        success = create_patient_data()
        
        if success:
            print("\n🎉 SUCCESS!")
            print("✅ patient_data.pkl created successfully")
            print("\n🚀 Next steps:")
            print("  1. python comprehensive_leakage_detector.py  (optional)")
            print("  2. python data_leakage_fixer.py            (if leakage found)")
            print("  3. python complete_crnn_gru.py             (start training)")
        else:
            print("\n❌ FAILED!")
            print("Please check the error messages above")
            
        return success
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)