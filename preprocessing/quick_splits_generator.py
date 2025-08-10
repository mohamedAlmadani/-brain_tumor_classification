#!/usr/bin/env python3
"""
Quick Patient Splits Generator
Creates patient_splits.json directly from patient_data.pkl
"""

import pickle
import json
import numpy as np
from collections import defaultdict, Counter
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_patient_splits():
    """Create patient splits directly from patient data"""
    
    print("🔄 Creating patient splits...")
    
    # Load patient data
    try:
        with open('patient_data.pkl', 'rb') as f:
            patient_data = pickle.load(f)
        print(f"✅ Loaded {len(patient_data)} patients")
    except FileNotFoundError:
        print("❌ patient_data.pkl not found. Run kaggle_data_prep.py first")
        return False
    
    # Extract patient classes
    patient_classes = {}
    class_patient_counts = defaultdict(list)
    
    for patient_id, slices in patient_data.items():
        # Get majority class for this patient
        classes = [slice_info['class'] for slice_info in slices]
        majority_class = max(set(classes), key=classes.count)
        
        patient_classes[patient_id] = majority_class
        class_patient_counts[majority_class].append(patient_id)
    
    print("📊 Class distribution:")
    for class_name, patients in class_patient_counts.items():
        print(f"  {class_name}: {len(patients)} patients")
    
    # Create stratified splits
    train_patients = []
    val_patients = []
    test_patients = []
    
    np.random.seed(42)  # For reproducibility
    
    for class_name, patients in class_patient_counts.items():
        n_patients = len(patients)
        
        # Shuffle patients
        shuffled_patients = np.random.permutation(patients).tolist()
        
        # Calculate split sizes (65% train, 20% val, 15% test)
        n_test = max(1, int(n_patients * 0.15))
        n_val = max(1, int(n_patients * 0.20))
        n_train = n_patients - n_test - n_val
        
        # Split
        class_train = shuffled_patients[:n_train]
        class_val = shuffled_patients[n_train:n_train + n_val]
        class_test = shuffled_patients[n_train + n_val:]
        
        train_patients.extend(class_train)
        val_patients.extend(class_val)
        test_patients.extend(class_test)
        
        print(f"  {class_name}: {len(class_train)} train, {len(class_val)} val, {len(class_test)} test")
    
    # Create splits data structure
    splits_data = {
        'splits': {
            'train': train_patients,
            'val': val_patients,
            'test': test_patients
        },
        'patient_classes': patient_classes,
        'creation_date': datetime.now().isoformat(),
        'total_patients': len(patient_data),
        'split_ratios': {
            'train': len(train_patients) / len(patient_data),
            'val': len(val_patients) / len(patient_data),
            'test': len(test_patients) / len(patient_data)
        },
        'class_distribution': {
            class_name: len(patients) for class_name, patients in class_patient_counts.items()
        }
    }
    
    # Save splits
    with open('patient_splits.json', 'w') as f:
        json.dump(splits_data, f, indent=2)
    
    print(f"✅ Patient splits created:")
    print(f"  Train: {len(train_patients)} patients ({len(train_patients)/len(patient_data)*100:.1f}%)")
    print(f"  Val: {len(val_patients)} patients ({len(val_patients)/len(patient_data)*100:.1f}%)")
    print(f"  Test: {len(test_patients)} patients ({len(test_patients)/len(patient_data)*100:.1f}%)")
    print(f"💾 Saved to patient_splits.json")
    
    return True

if __name__ == "__main__":
    success = create_patient_splits()
    if success:
        print("\n🎉 Patient splits created successfully!")
        print("🚀 You can now run smart_data_engineering.py")
    else:
        print("\n❌ Failed to create patient splits")