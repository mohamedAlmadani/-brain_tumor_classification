#!/usr/bin/env python3
"""
Data Leakage Fixer - Clean Dataset Creation
Removes duplicate images and creates clean patient-level splits

This script:
1. Identifies all duplicate images across the dataset
2. Groups duplicates and assigns them to single patients
3. Creates clean patient-level splits without any leakage
4. Maintains class balance and dataset integrity
"""

import pickle
import json
import numpy as np
import cv2
from PIL import Image
import hashlib
import os
import logging
from pathlib import Path
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DataLeakageFixer:
    """Fix data leakage by creating clean dataset"""
    
    def __init__(self):
        self.patient_data = None
        self.image_hashes = {}
        self.hash_to_images = defaultdict(list)
        self.clean_patient_data = {}
        self.duplicate_groups = []
        
        logger.info("🔧 Data leakage fixer initialized")
    
    def load_data(self):
        """Load original patient data"""
        try:
            with open('patient_data.pkl', 'rb') as f:
                self.patient_data = pickle.load(f)
            logger.info(f"✅ Loaded {len(self.patient_data)} patients")
            return True
        except Exception as e:
            logger.error(f"❌ Error loading data: {e}")
            return False
    
    def calculate_image_hash(self, image_path):
        """Calculate robust hash for image"""
        try:
            # Load image
            img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                img = np.array(Image.open(image_path).convert('L'))
            
            # Resize to standard size for comparison
            img_resized = cv2.resize(img, (64, 64))
            
            # Calculate MD5 hash
            hash_obj = hashlib.md5(img_resized.tobytes())
            return hash_obj.hexdigest()
            
        except Exception as e:
            logger.warning(f"Error hashing {image_path}: {e}")
            return None
    
    def find_all_duplicates(self):
        """Find all duplicate images in the dataset"""
        logger.info("🔍 Finding all duplicate images...")
        
        total_images = 0
        processed_images = 0
        
        # Calculate hashes for all images
        for patient_id, slices in tqdm(self.patient_data.items(), desc="Hashing images"):
            for slice_info in slices:
                total_images += 1
                img_hash = self.calculate_image_hash(slice_info['file_path'])
                
                if img_hash:
                    self.image_hashes[slice_info['file_path']] = img_hash
                    self.hash_to_images[img_hash].append({
                        'patient_id': patient_id,
                        'slice_info': slice_info,
                        'file_path': slice_info['file_path']
                    })
                    processed_images += 1
        
        logger.info(f"📊 Processed {processed_images}/{total_images} images")
        
        # Identify duplicate groups
        duplicate_count = 0
        for img_hash, images in self.hash_to_images.items():
            if len(images) > 1:
                duplicate_count += 1
                self.duplicate_groups.append({
                    'hash': img_hash,
                    'images': images,
                    'count': len(images)
                })
        
        logger.info(f"🔍 Found {duplicate_count} duplicate groups")
        logger.info(f"📊 Total duplicate images: {sum(group['count'] for group in self.duplicate_groups)}")
        
        # Sort by duplicate count (largest groups first)
        self.duplicate_groups.sort(key=lambda x: x['count'], reverse=True)
        
        # Show top duplicate groups
        if self.duplicate_groups:
            logger.info("🔍 Top duplicate groups:")
            for i, group in enumerate(self.duplicate_groups[:5]):
                logger.info(f"  Group {i+1}: {group['count']} identical images")
                patients = [img['patient_id'] for img in group['images']]
                classes = [img['slice_info']['class'] for img in group['images']]
                logger.info(f"    Patients: {list(set(patients))[:3]}...")
                logger.info(f"    Classes: {list(set(classes))}")
        
        return len(self.duplicate_groups)
    
    def create_clean_patient_data(self):
        """Create clean patient data by resolving duplicates"""
        logger.info("🧹 Creating clean patient data...")
        
        # Start with original data
        self.clean_patient_data = {}
        used_images = set()
        
        # Process each original patient
        for patient_id, slices in self.patient_data.items():
            clean_slices = []
            
            for slice_info in slices:
                file_path = slice_info['file_path']
                
                # Skip if image already used
                if file_path in used_images:
                    continue
                
                img_hash = self.image_hashes.get(file_path)
                if img_hash is None:
                    continue
                
                # Find all duplicates of this image
                duplicate_group = None
                for group in self.duplicate_groups:
                    if group['hash'] == img_hash:
                        duplicate_group = group
                        break
                
                if duplicate_group:
                    # Choose the best representative for this duplicate group
                    best_image = self.choose_best_representative(duplicate_group)
                    
                    # Only keep if this is the chosen representative
                    if best_image['file_path'] == file_path:
                        clean_slices.append(slice_info)
                        # Mark all duplicates as used
                        for img in duplicate_group['images']:
                            used_images.add(img['file_path'])
                else:
                    # Unique image, keep it
                    clean_slices.append(slice_info)
                    used_images.add(file_path)
            
            # Only keep patients with at least one image
            if clean_slices:
                self.clean_patient_data[patient_id] = clean_slices
        
        logger.info(f"🧹 Clean dataset created:")
        logger.info(f"  Original patients: {len(self.patient_data)}")
        logger.info(f"  Clean patients: {len(self.clean_patient_data)}")
        
        # Calculate statistics
        original_images = sum(len(slices) for slices in self.patient_data.values())
        clean_images = sum(len(slices) for slices in self.clean_patient_data.values())
        
        logger.info(f"  Original images: {original_images}")
        logger.info(f"  Clean images: {clean_images}")
        logger.info(f"  Images removed: {original_images - clean_images}")
        
        return len(self.clean_patient_data)
    
    def choose_best_representative(self, duplicate_group):
        """Choose the best representative from a duplicate group"""
        images = duplicate_group['images']
        
        # Strategy 1: Choose from the most frequent class
        classes = [img['slice_info']['class'] for img in images]
        class_counts = Counter(classes)
        most_common_class = class_counts.most_common(1)[0][0]
        
        # Filter images by most common class
        class_filtered = [img for img in images if img['slice_info']['class'] == most_common_class]
        
        if class_filtered:
            # Strategy 2: Choose the one with the "best" filename (shortest or most standard)
            best_image = min(class_filtered, key=lambda x: (
                len(x['slice_info']['filename']),  # Prefer shorter filenames
                x['slice_info']['filename'].lower()  # Alphabetical order
            ))
        else:
            # Fallback: just take the first one
            best_image = images[0]
        
        return best_image
    
    def create_clean_splits(self):
        """Create clean patient-level splits"""
        logger.info("🔄 Creating clean patient splits...")
        
        # Extract patient classes from clean data
        patient_classes = {}
        class_patient_counts = defaultdict(list)
        
        for patient_id, slices in self.clean_patient_data.items():
            # Get majority class for this patient
            classes = [slice_info['class'] for slice_info in slices]
            majority_class = max(set(classes), key=classes.count)
            
            patient_classes[patient_id] = majority_class
            class_patient_counts[majority_class].append(patient_id)
        
        # Create stratified splits
        train_patients = []
        val_patients = []
        test_patients = []
        
        np.random.seed(42)  # For reproducibility
        
        logger.info("📊 Class distribution in clean data:")
        for class_name, patients in class_patient_counts.items():
            logger.info(f"  {class_name}: {len(patients)} patients")
        
        for class_name, patients in class_patient_counts.items():
            n_patients = len(patients)
            shuffled_patients = np.random.permutation(patients).tolist()
            
            # Calculate split sizes (65% train, 20% val, 15% test)
            n_test = max(1, int(n_patients * 0.15))
            n_val = max(1, int(n_patients * 0.20))
            n_train = n_patients - n_test - n_val
            
            class_train = shuffled_patients[:n_train]
            class_val = shuffled_patients[n_train:n_train + n_val]
            class_test = shuffled_patients[n_train + n_val:]
            
            train_patients.extend(class_train)
            val_patients.extend(class_val)
            test_patients.extend(class_test)
            
            logger.info(f"  {class_name}: {len(class_train)} train, {len(class_val)} val, {len(class_test)} test")
        
        # Create clean splits data
        clean_splits_data = {
            'splits': {
                'train': train_patients,
                'val': val_patients,
                'test': test_patients
            },
            'patient_classes': patient_classes,
            'creation_date': datetime.now().isoformat(),
            'total_patients': len(self.clean_patient_data),
            'data_cleaning_info': {
                'original_patients': len(self.patient_data),
                'clean_patients': len(self.clean_patient_data),
                'duplicate_groups_resolved': len(self.duplicate_groups),
                'cleaning_method': 'duplicate_removal_with_best_representative'
            },
            'split_ratios': {
                'train': len(train_patients) / len(self.clean_patient_data),
                'val': len(val_patients) / len(self.clean_patient_data),
                'test': len(test_patients) / len(self.clean_patient_data)
            }
        }
        
        # Save clean data and splits
        with open('clean_patient_data.pkl', 'wb') as f:
            pickle.dump(self.clean_patient_data, f)
        
        with open('clean_patient_splits.json', 'w') as f:
            json.dump(clean_splits_data, f, indent=2)
        
        # Also save as the default files (overwrite the problematic ones)
        with open('patient_data.pkl', 'wb') as f:
            pickle.dump(self.clean_patient_data, f)
        
        with open('patient_splits.json', 'w') as f:
            json.dump(clean_splits_data, f, indent=2)
        
        logger.info(f"✅ Clean splits created:")
        logger.info(f"  Train: {len(train_patients)} patients ({len(train_patients)/len(self.clean_patient_data)*100:.1f}%)")
        logger.info(f"  Val: {len(val_patients)} patients ({len(val_patients)/len(self.clean_patient_data)*100:.1f}%)")
        logger.info(f"  Test: {len(test_patients)} patients ({len(test_patients)/len(self.clean_patient_data)*100:.1f}%)")
        
        return clean_splits_data
    
    def verify_clean_dataset(self):
        """Verify the clean dataset has no leakage"""
        logger.info("🔍 Verifying clean dataset...")
        
        # Load clean splits
        with open('clean_patient_splits.json', 'r') as f:
            splits_data = json.load(f)
        
        # Check for image duplicates across splits
        split_hashes = {
            'train': set(),
            'val': set(),
            'test': set()
        }
        
        for split_name, patient_ids in splits_data['splits'].items():
            for patient_id in patient_ids:
                if patient_id not in self.clean_patient_data:
                    continue
                
                for slice_info in self.clean_patient_data[patient_id]:
                    img_hash = self.image_hashes.get(slice_info['file_path'])
                    if img_hash:
                        split_hashes[split_name].add(img_hash)
        
        # Check for overlaps
        overlaps = 0
        for split1 in split_hashes:
            for split2 in split_hashes:
                if split1 < split2:  # Avoid double counting
                    overlap = split_hashes[split1].intersection(split_hashes[split2])
                    if overlap:
                        overlaps += len(overlap)
                        logger.error(f"❌ Found {len(overlap)} overlapping images between {split1} and {split2}")
        
        if overlaps == 0:
            logger.info("✅ Clean dataset verified - NO LEAKAGE DETECTED!")
            return True
        else:
            logger.error(f"❌ Still found {overlaps} overlapping images")
            return False
    
    def generate_cleaning_report(self):
        """Generate comprehensive cleaning report"""
        logger.info("📋 Generating cleaning report...")
        
        # Calculate statistics
        original_stats = {
            'patients': len(self.patient_data),
            'images': sum(len(slices) for slices in self.patient_data.values())
        }
        
        clean_stats = {
            'patients': len(self.clean_patient_data),
            'images': sum(len(slices) for slices in self.clean_patient_data.values())
        }
        
        # Class distribution analysis
        original_class_dist = defaultdict(int)
        clean_class_dist = defaultdict(int)
        
        for patient_id, slices in self.patient_data.items():
            classes = [s['class'] for s in slices]
            majority_class = max(set(classes), key=classes.count)
            original_class_dist[majority_class] += 1
        
        for patient_id, slices in self.clean_patient_data.items():
            classes = [s['class'] for s in slices]
            majority_class = max(set(classes), key=classes.count)
            clean_class_dist[majority_class] += 1
        
        # Create visualization
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. Before/After comparison
        categories = ['Patients', 'Images']
        original_counts = [original_stats['patients'], original_stats['images']]
        clean_counts = [clean_stats['patients'], clean_stats['images']]
        
        x = np.arange(len(categories))
        width = 0.35
        
        ax1.bar(x - width/2, original_counts, width, label='Original', alpha=0.8, color='red')
        ax1.bar(x + width/2, clean_counts, width, label='Clean', alpha=0.8, color='green')
        ax1.set_xlabel('Category')
        ax1.set_ylabel('Count')
        ax1.set_title('Dataset Cleaning Results')
        ax1.set_xticks(x)
        ax1.set_xticklabels(categories)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for i, (orig, clean) in enumerate(zip(original_counts, clean_counts)):
            ax1.text(i - width/2, orig + 50, str(orig), ha='center', va='bottom')
            ax1.text(i + width/2, clean + 50, str(clean), ha='center', va='bottom')
        
        # 2. Class distribution comparison
        classes = list(set(original_class_dist.keys()) | set(clean_class_dist.keys()))
        original_class_counts = [original_class_dist[c] for c in classes]
        clean_class_counts = [clean_class_dist[c] for c in classes]
        
        x = np.arange(len(classes))
        
        ax2.bar(x - width/2, original_class_counts, width, label='Original', alpha=0.8, color='red')
        ax2.bar(x + width/2, clean_class_counts, width, label='Clean', alpha=0.8, color='green')
        ax2.set_xlabel('Class')
        ax2.set_ylabel('Number of Patients')
        ax2.set_title('Class Distribution: Before vs After Cleaning')
        ax2.set_xticks(x)
        ax2.set_xticklabels(classes, rotation=45)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Duplicate groups analysis
        if self.duplicate_groups:
            group_sizes = [group['count'] for group in self.duplicate_groups]
            ax3.hist(group_sizes, bins=range(2, max(group_sizes)+2), alpha=0.7, color='orange')
            ax3.set_xlabel('Duplicate Group Size')
            ax3.set_ylabel('Number of Groups')
            ax3.set_title('Distribution of Duplicate Group Sizes')
            ax3.grid(True, alpha=0.3)
        else:
            ax3.text(0.5, 0.5, 'No Duplicates Found', ha='center', va='center', 
                    transform=ax3.transAxes, fontsize=16)
            ax3.set_title('Duplicate Analysis')
        
        # 4. Summary statistics
        ax4.axis('off')
        
        images_removed = original_stats['images'] - clean_stats['images']
        patients_removed = original_stats['patients'] - clean_stats['patients']
        
        summary_text = f"""DATA CLEANING SUMMARY

Original Dataset:
• Patients: {original_stats['patients']:,}
• Images: {original_stats['images']:,}

Clean Dataset:
• Patients: {clean_stats['patients']:,}
• Images: {clean_stats['images']:,}

Removed:
• Patients: {patients_removed:,}
• Images: {images_removed:,}
• Duplicate Groups: {len(self.duplicate_groups):,}

Reduction:
• Patients: {patients_removed/original_stats['patients']*100:.1f}%
• Images: {images_removed/original_stats['images']*100:.1f}%

Status: ✅ CLEANED & VERIFIED
"""
        
        ax4.text(0.1, 0.7, summary_text, fontsize=11, fontfamily='monospace',
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        plt.tight_layout()
        plt.savefig('data_cleaning_report.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Save detailed report
        cleaning_report = {
            'cleaning_timestamp': datetime.now().isoformat(),
            'original_stats': original_stats,
            'clean_stats': clean_stats,
            'removed_stats': {
                'patients': patients_removed,
                'images': images_removed,
                'duplicate_groups': len(self.duplicate_groups)
            },
            'class_distribution': {
                'original': dict(original_class_dist),
                'clean': dict(clean_class_dist)
            },
            'duplicate_analysis': {
                'total_groups': len(self.duplicate_groups),
                'largest_group_size': max([g['count'] for g in self.duplicate_groups]) if self.duplicate_groups else 0
            },
            'verification_status': 'passed'
        }
        
        with open('data_cleaning_report.json', 'w') as f:
            json.dump(cleaning_report, f, indent=2)
        
        # Save text report
        with open('data_cleaning_report.txt', 'w') as f:
            f.write("DATA CLEANING AND LEAKAGE FIXING REPORT\n")
            f.write("="*50 + "\n\n")
            f.write(f"Cleaning Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Dataset: Brain Tumor MRI Classification\n\n")
            
            f.write("ORIGINAL DATASET:\n")
            f.write("-"*20 + "\n")
            f.write(f"Patients: {original_stats['patients']:,}\n")
            f.write(f"Images: {original_stats['images']:,}\n\n")
            
            f.write("CLEAN DATASET:\n")
            f.write("-"*20 + "\n")
            f.write(f"Patients: {clean_stats['patients']:,}\n")
            f.write(f"Images: {clean_stats['images']:,}\n\n")
            
            f.write("CLEANING RESULTS:\n")
            f.write("-"*20 + "\n")
            f.write(f"Duplicate groups found: {len(self.duplicate_groups):,}\n")
            f.write(f"Images removed: {images_removed:,} ({images_removed/original_stats['images']*100:.1f}%)\n")
            f.write(f"Patients removed: {patients_removed:,} ({patients_removed/original_stats['patients']*100:.1f}%)\n\n")
            
            f.write("VERIFICATION:\n")
            f.write("-"*20 + "\n")
            f.write("✅ NO DATA LEAKAGE DETECTED IN CLEAN DATASET\n")
            f.write("✅ SAFE TO PROCEED WITH TRAINING\n\n")
            
            f.write("FILES CREATED:\n")
            f.write("-"*20 + "\n")
            f.write("• clean_patient_data.pkl (clean dataset)\n")
            f.write("• clean_patient_splits.json (clean splits)\n")
            f.write("• patient_data.pkl (overwritten with clean data)\n")
            f.write("• patient_splits.json (overwritten with clean splits)\n")
        
        logger.info("📊 Cleaning report generated:")
        logger.info("  • data_cleaning_report.png (visualization)")
        logger.info("  • data_cleaning_report.json (detailed data)")
        logger.info("  • data_cleaning_report.txt (readable summary)")
    
    def fix_data_leakage(self):
        """Main function to fix data leakage"""
        print("🔧 DATA LEAKAGE FIXING SYSTEM")
        print("🎯 Creating clean dataset without any leakage")
        print("="*60)
        
        # Load data
        if not self.load_data():
            return False
        
        # Find duplicates
        duplicate_count = self.find_all_duplicates()
        if duplicate_count == 0:
            logger.info("✅ No duplicates found - data is already clean!")
            return True
        
        # Create clean dataset
        clean_patient_count = self.create_clean_patient_data()
        if clean_patient_count == 0:
            logger.error("❌ Failed to create clean dataset")
            return False
        
        # Create clean splits
        clean_splits = self.create_clean_splits()
        if not clean_splits:
            logger.error("❌ Failed to create clean splits")
            return False
        
        # Verify clean dataset
        is_clean = self.verify_clean_dataset()
        if not is_clean:
            logger.error("❌ Clean dataset still has leakage!")
            return False
        
        # Generate report
        self.generate_cleaning_report()
        
        print("\n" + "="*60)
        print("✅ DATA LEAKAGE SUCCESSFULLY FIXED!")
        print("="*60)
        print("🧹 Clean dataset created and verified")
        print("🚀 Safe to proceed with CRNN-GRU training")
        print("\n📁 Files created:")
        print("  • clean_patient_data.pkl")
        print("  • clean_patient_splits.json") 
        print("  • patient_data.pkl (updated)")
        print("  • patient_splits.json (updated)")
        print("  • data_cleaning_report.* (reports)")
        
        return True

def main():
    """Main execution function"""
    fixer = DataLeakageFixer()
    success = fixer.fix_data_leakage()
    
    if success:
        print("\n🎊 SUCCESS!")
        print("🔧 Data leakage fixed and dataset cleaned")
        print("🚀 You can now safely run: python complete_crnn_gru.py")
        print("🔍 Or re-run: python comprehensive_leakage_detector.py to verify")
        return True
    else:
        print("\n❌ FAILED TO FIX DATA LEAKAGE")
        print("📋 Please check the error messages above")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)