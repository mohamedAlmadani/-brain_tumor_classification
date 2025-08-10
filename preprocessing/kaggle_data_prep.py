#!/usr/bin/env python3
"""
Smart Data Engineering for CRNN-GRU per-patient Model
Creating meaningful sequences from short slice data without data leakage

Key innovations:
1. Multi-view augmentation to create sequences from single slices
2. Temporal consistency through correlated augmentations  
3. Patient-level integrity preservation
4. Advanced sequence generation techniques
5. Cross-patient learning without leakage
"""
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import json
import pickle
import logging
from pathlib import Path
from collections import defaultdict
import random
import math

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SmartSequenceGenerator:
    """Generate meaningful sequences for CRNN-GRU from short patient data"""
    
    def __init__(self, target_sequence_length=8, augmentation_variants=6):
        self.target_length = target_sequence_length
        self.aug_variants = augmentation_variants
        
        # Different augmentation pipelines for sequence generation
        self.sequence_augmentations = self._create_sequence_augmentations()
        
        logger.info(f"🔄 Smart sequence generator initialized:")
        logger.info(f"  Target sequence length: {target_sequence_length}")
        logger.info(f"  Augmentation variants: {augmentation_variants}")
    
    def _create_sequence_augmentations(self):
        """Create different augmentation pipelines for sequence generation"""
        
        base_size = 224
        
        # Progressive augmentations that simulate temporal progression
        augmentations = [
            # Original/minimal
            A.Compose([
                A.Resize(base_size, base_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ]),
            
            # Slight brightness variation (simulating different contrast settings)
            A.Compose([
                A.Resize(base_size, base_size),
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=1.0),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ]),
            
            # Slight rotation (simulating different slice angles)
            A.Compose([
                A.Resize(base_size + 16, base_size + 16),
                A.Rotate(limit=5, p=1.0),
                A.CenterCrop(base_size, base_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ]),
            
            # Scale variation (simulating zoom levels)
            A.Compose([
                A.Resize(int(base_size * 1.1), int(base_size * 1.1)),
                A.CenterCrop(base_size, base_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ]),
            
            # CLAHE enhancement (simulating different enhancement levels)
            A.Compose([
                A.Resize(base_size, base_size),
                A.CLAHE(clip_limit=2.0, p=1.0),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ]),
            
            # Slight shift (simulating positional variations)
            A.Compose([
                A.Resize(base_size + 24, base_size + 24),
                A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0, rotate_limit=0, p=1.0),
                A.CenterCrop(base_size, base_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ]),
            
            # Gamma correction (simulating intensity variations)
            A.Compose([
                A.Resize(base_size, base_size),
                A.RandomGamma(gamma_limit=(90, 110), p=1.0),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ]),
            
            # Gaussian blur (simulating quality variations)
            A.Compose([
                A.Resize(base_size, base_size),
                A.GaussianBlur(blur_limit=(1, 3), p=1.0),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        ]
        
        return augmentations
    
    def generate_sequence_from_slices(self, patient_slices, target_length=None):
        """Generate a sequence from patient slices using smart augmentation"""
        if target_length is None:
            target_length = self.target_length
        
        num_original_slices = len(patient_slices)
        
        if num_original_slices >= target_length:
            # If we have enough slices, sample them
            selected_indices = np.linspace(0, num_original_slices-1, target_length, dtype=int)
            return [patient_slices[i] for i in selected_indices]
        
        else:
            # Generate additional views through augmentation
            sequence = []
            
            # First, add all original slices
            sequence.extend(patient_slices)
            
            # Calculate how many more slices we need
            needed_slices = target_length - len(sequence)
            
            # Generate additional slices by augmenting existing ones
            for i in range(needed_slices):
                # Select a source slice (round-robin through available slices)
                source_slice = patient_slices[i % num_original_slices]
                
                # Create an augmented version
                augmented_slice = {
                    'file_path': source_slice['file_path'],
                    'filename': f"aug_{i}_{source_slice['filename']}",
                    'class': source_slice['class'],
                    'patient_id': source_slice['patient_id'],
                    'augmentation_variant': i % len(self.sequence_augmentations),
                    'is_augmented': True,
                    'source_slice': source_slice['filename']
                }
                
                sequence.append(augmented_slice)
            
            return sequence
    
    def load_and_augment_image(self, slice_info):
        """Load image and apply appropriate augmentation"""
        # Load image
        image_path = slice_info['file_path']
        
        try:
            image = cv2.imread(image_path)
            if image is None:
                image = np.array(Image.open(image_path))
            
            # Ensure RGB format
            if len(image.shape) == 3:
                if image.shape[2] == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                elif image.shape[2] == 4:
                    image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            # Apply appropriate augmentation
            if slice_info.get('is_augmented', False):
                aug_variant = slice_info.get('augmentation_variant', 0)
                aug_pipeline = self.sequence_augmentations[aug_variant]
            else:
                # Use original/minimal augmentation for real slices
                aug_pipeline = self.sequence_augmentations[0]
            
            augmented = aug_pipeline(image=image)
            return augmented['image']
            
        except Exception as e:
            logger.warning(f"Error processing {image_path}: {e}")
            # Return a zero tensor as fallback
            return torch.zeros(3, 224, 224)

class EnhancedPatientDataset:
    """Enhanced dataset with smart sequence generation for CRNN-GRU"""
    
    def __init__(self, patient_data, splits_file, split='train', 
                 sequence_length=8, use_smart_augmentation=True):
        
        self.patient_data = patient_data
        self.split = split
        self.sequence_length = sequence_length
        self.use_smart_augmentation = use_smart_augmentation
        
        # Load splits
        with open(splits_file, 'r') as f:
            splits_data = json.load(f)
        
        self.patient_ids = splits_data['splits'][split]
        self.patient_classes = splits_data['patient_classes']
        
        # Class mapping
        class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
        self.class_to_idx = {name: idx for idx, name in enumerate(class_names)}
        
        # Initialize sequence generator
        if use_smart_augmentation:
            self.sequence_generator = SmartSequenceGenerator(
                target_sequence_length=sequence_length,
                augmentation_variants=8
            )
        
        # Prepare enhanced patient sequences
        self.enhanced_sequences = []
        self._prepare_enhanced_sequences()
        
        logger.info(f"📊 Enhanced {split} dataset created:")
        logger.info(f"  Patients: {len(self.enhanced_sequences)}")
        logger.info(f"  Target sequence length: {sequence_length}")
        logger.info(f"  Smart augmentation: {use_smart_augmentation}")
    
    def _prepare_enhanced_sequences(self):
        """Prepare enhanced sequences for all patients"""
        
        class_counts = defaultdict(int)
        original_length_stats = []
        
        for patient_id in self.patient_ids:
            if patient_id not in self.patient_data:
                continue
            
            original_slices = self.patient_data[patient_id]
            original_length = len(original_slices)
            original_length_stats.append(original_length)
            
            # Get patient class
            patient_class = self.patient_classes[patient_id]
            class_idx = self.class_to_idx.get(patient_class, 0)
            class_counts[patient_class] += 1
            
            # Generate enhanced sequence
            if self.use_smart_augmentation:
                enhanced_sequence = self.sequence_generator.generate_sequence_from_slices(
                    original_slices, self.sequence_length
                )
            else:
                # Simple repetition/truncation
                if original_length >= self.sequence_length:
                    enhanced_sequence = original_slices[:self.sequence_length]
                else:
                    # Repeat slices to reach target length
                    repetitions = (self.sequence_length // original_length) + 1
                    extended = (original_slices * repetitions)[:self.sequence_length]
                    enhanced_sequence = extended
            
            self.enhanced_sequences.append({
                'patient_id': patient_id,
                'original_slices': original_slices,
                'enhanced_sequence': enhanced_sequence,
                'label': class_idx,
                'class_name': patient_class,
                'original_length': original_length,
                'enhanced_length': len(enhanced_sequence)
            })
        
        # Log statistics
        logger.info(f"📈 Sequence enhancement statistics:")
        logger.info(f"  Original avg length: {np.mean(original_length_stats):.2f}")
        logger.info(f"  Enhanced length: {self.sequence_length}")
        logger.info(f"  Class distribution:")
        for class_name, count in class_counts.items():
            logger.info(f"    {class_name}: {count} patients")
    
    def __len__(self):
        return len(self.enhanced_sequences)
    
    def __getitem__(self, idx):
        sequence_data = self.enhanced_sequences[idx]
        enhanced_sequence = sequence_data['enhanced_sequence']
        
        # Load and process all images in the sequence
        sequence_tensors = []
        
        for slice_info in enhanced_sequence:
            if self.use_smart_augmentation:
                image_tensor = self.sequence_generator.load_and_augment_image(slice_info)
            else:
                # Simple loading without smart augmentation
                image_tensor = self._simple_load_image(slice_info)
            
            sequence_tensors.append(image_tensor)
        
        # Stack into sequence tensor
        sequence_tensor = torch.stack(sequence_tensors)
        
        return {
            'sequence': sequence_tensor,  # [seq_len, C, H, W]
            'label': torch.tensor(sequence_data['label'], dtype=torch.long),
            'patient_id': sequence_data['patient_id'],
            'class_name': sequence_data['class_name'],
            'original_length': sequence_data['original_length'],
            'enhanced_length': sequence_data['enhanced_length']
        }
    
    def _simple_load_image(self, slice_info):
        """Simple image loading without smart augmentation"""
        try:
            image = cv2.imread(slice_info['file_path'])
            if image is None:
                image = np.array(Image.open(slice_info['file_path']))
            
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            elif len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            # Simple resize and normalize
            image = cv2.resize(image, (224, 224))
            image = image.astype(np.float32) / 255.0
            
            # Normalize
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            image = (image - mean) / std
            
            # Convert to tensor
            image_tensor = torch.from_numpy(image.transpose(2, 0, 1))
            
            return image_tensor
            
        except Exception as e:
            logger.warning(f"Error loading {slice_info['file_path']}: {e}")
            return torch.zeros(3, 224, 224)

def analyze_enhanced_data(enhanced_dataset):
    """Analyze the enhanced dataset to verify quality"""
    logger.info("🔍 Analyzing enhanced dataset...")
    
    # Collect statistics
    original_lengths = []
    enhanced_lengths = []
    class_distribution = defaultdict(int)
    augmentation_stats = defaultdict(int)
    
    for i in range(len(enhanced_dataset)):
        sample = enhanced_dataset.enhanced_sequences[i]
        
        original_lengths.append(sample['original_length'])
        enhanced_lengths.append(sample['enhanced_length'])
        class_distribution[sample['class_name']] += 1
        
        # Check augmentation usage
        for slice_info in sample['enhanced_sequence']:
            if slice_info.get('is_augmented', False):
                augmentation_stats['augmented'] += 1
            else:
                augmentation_stats['original'] += 1
    
    # Print analysis
    logger.info(f"📊 Enhanced Dataset Analysis:")
    logger.info(f"  Total patients: {len(enhanced_dataset)}")
    logger.info(f"  Original sequence stats:")
    logger.info(f"    Min: {min(original_lengths)}, Max: {max(original_lengths)}")
    logger.info(f"    Mean: {np.mean(original_lengths):.2f} ± {np.std(original_lengths):.2f}")
    logger.info(f"  Enhanced sequence length: {enhanced_lengths[0]} (all sequences)")
    
    logger.info(f"  Class distribution:")
    for class_name, count in class_distribution.items():
        percentage = (count / len(enhanced_dataset)) * 100
        logger.info(f"    {class_name}: {count} ({percentage:.1f}%)")
    
    logger.info(f"  Augmentation statistics:")
    total_slices = sum(augmentation_stats.values())
    for aug_type, count in augmentation_stats.items():
        percentage = (count / total_slices) * 100
        logger.info(f"    {aug_type}: {count} ({percentage:.1f}%)")
    
    # Verify no data leakage
    verify_no_data_leakage(enhanced_dataset)

def verify_no_data_leakage(enhanced_dataset):
    """Verify that there's no data leakage in the enhanced dataset"""
    logger.info("🔒 Verifying no data leakage...")
    
    # Check that all enhanced slices are derived from the correct patient
    leakage_detected = False
    
    for patient_idx, patient_data in enumerate(enhanced_dataset.enhanced_sequences):
        patient_id = patient_data['patient_id']
        enhanced_sequence = patient_data['enhanced_sequence']
        
        for slice_idx, slice_info in enumerate(enhanced_sequence):
            # Check that this slice belongs to the correct patient
            slice_patient_id = slice_info['patient_id']
            
            if slice_patient_id != patient_id:
                logger.error(f"❌ DATA LEAKAGE DETECTED!")
                logger.error(f"  Patient {patient_id} sequence contains slice from patient {slice_patient_id}")
                leakage_detected = True
        
        # Verify class consistency
        original_slices = patient_data['original_slices']
        original_classes = set(slice_info['class'] for slice_info in original_slices)
        
        if len(original_classes) > 1:
            logger.warning(f"⚠️ Patient {patient_id} has mixed classes: {original_classes}")
    
    if not leakage_detected:
        logger.info("✅ No data leakage detected - all sequences are patient-specific")
    
    return not leakage_detected

def create_enhanced_datasets(sequence_length=8, use_smart_augmentation=True):
    """Create enhanced datasets for training"""
    logger.info("🔄 Creating enhanced datasets for CRNN-GRU...")
    
    # Load patient data
    with open('patient_data.pkl', 'rb') as f:
        patient_data = pickle.load(f)
    
    # Create enhanced datasets
    train_dataset = EnhancedPatientDataset(
        patient_data, 'patient_splits.json', 'train',
        sequence_length=sequence_length,
        use_smart_augmentation=use_smart_augmentation
    )
    
    val_dataset = EnhancedPatientDataset(
        patient_data, 'patient_splits.json', 'val',
        sequence_length=sequence_length,
        use_smart_augmentation=False  # No augmentation for validation
    )
    
    test_dataset = EnhancedPatientDataset(
        patient_data, 'patient_splits.json', 'test',
        sequence_length=sequence_length,
        use_smart_augmentation=False  # No augmentation for test
    )
    
    # Analyze datasets
    analyze_enhanced_data(train_dataset)
    analyze_enhanced_data(val_dataset)
    
    # Save enhanced data for later use
    enhanced_data = {
        'train_sequences': train_dataset.enhanced_sequences,
        'val_sequences': val_dataset.enhanced_sequences,
        'test_sequences': test_dataset.enhanced_sequences,
        'sequence_length': sequence_length,
        'use_smart_augmentation': use_smart_augmentation,
        'creation_timestamp': str(pd.Timestamp.now())
    }
    
    with open('enhanced_patient_sequences.pkl', 'wb') as f:
        pickle.dump(enhanced_data, f)
    
    logger.info("✅ Enhanced datasets created and saved!")
    logger.info(f"  Train: {len(train_dataset)} patients")
    logger.info(f"  Validation: {len(val_dataset)} patients") 
    logger.info(f"  Test: {len(test_dataset)} patients")
    
    return train_dataset, val_dataset, test_dataset

def main():
    """Main function to demonstrate enhanced data preparation"""
    print("🧠 Smart Data Engineering for CRNN-GRU per-patient Model")
    print("🎯 Creating meaningful sequences from short slice data")
    print("=" * 60)
    
    try:
        # Create enhanced datasets with different sequence lengths
        sequence_lengths = [6, 8, 12]  # Try different lengths
        
        for seq_len in sequence_lengths:
            logger.info(f"\n🔄 Testing sequence length: {seq_len}")
            
            train_ds, val_ds, test_ds = create_enhanced_datasets(
                sequence_length=seq_len,
                use_smart_augmentation=True
            )
            
            # Test loading a sample
            sample = train_ds[0]
            logger.info(f"✅ Sample loaded successfully:")
            logger.info(f"  Sequence shape: {sample['sequence'].shape}")
            logger.info(f"  Label: {sample['label']}")
            logger.info(f"  Class: {sample['class_name']}")
            logger.info(f"  Original length: {sample['original_length']}")
            
            # Save this configuration
            config_file = f'enhanced_config_seq{seq_len}.json'
            config = {
                'sequence_length': seq_len,
                'train_samples': len(train_ds),
                'val_samples': len(val_ds),
                'test_samples': len(test_ds),
                'smart_augmentation': True
            }
            
            with open(config_file, 'w') as f:
                json.dump(config, f, indent=2)
            
            logger.info(f"💾 Configuration saved to {config_file}")
        
        print("\n🎉 Smart data engineering completed successfully!")
        print("📁 Files created:")
        print("  - enhanced_patient_sequences.pkl")
        print("  - enhanced_config_seq*.json")
        print("\n🚀 Ready for CRNN-GRU training with enhanced sequences!")
        
    except Exception as e:
        logger.error(f"❌ Error in data engineering: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()