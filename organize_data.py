"""
Script to organize brain tumor dataset
Use this if your data is not properly organized

Author: Mohammed Almadani
"""

import os
import shutil
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def organize_kaggle_dataset(source_path: str, target_path: str):
    """
    Organize dataset from Kaggle download
    
    Args:
        source_path: Path to downloaded/extracted dataset
        target_path: Target path for organized dataset
    """
    source = Path(source_path)
    target = Path(target_path)
    
    # Create required directory structure
    splits = ['Training', 'Testing']
    classes = ['glioma', 'meningioma', 'notumor', 'pituitary']
    
    for split in splits:
        for class_name in classes:
            target_dir = target / 'raw' / split / class_name
            target_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Created directory structure in: {target}")
    
    # Copy files
    for split in splits:
        source_split = source / split
        if source_split.exists():
            logger.info(f"Processing {split}...")
            
            for class_name in classes:
                source_class = source_split / class_name
                target_class = target / 'raw' / split / class_name
                
                if source_class.exists():
                    # Copy all images
                    image_files = list(source_class.glob('*.jpg')) + \
                                 list(source_class.glob('*.png')) + \
                                 list(source_class.glob('*.jpeg'))
                    
                    for img_file in image_files:
                        shutil.copy2(img_file, target_class)
                    
                    logger.info(f"  Copied {len(image_files)} images to {class_name}")
                else:
                    logger.warning(f"  Source directory not found: {source_class}")
    
    logger.info("✅ Dataset organization completed!")

def check_data_structure(data_path: str):
    """
    Check data structure and count files
    
    Args:
        data_path: Path to data directory
        
    Returns:
        bool: True if structure is correct and has data
    """
    data_dir = Path(data_path)
    
    logger.info(f"Checking data structure in: {data_dir}")
    
    splits = ['Training', 'Testing']
    classes = ['glioma', 'meningioma', 'notumor', 'pituitary']
    
    total_files = 0
    
    for split in splits:
        logger.info(f"\n{split.upper()}:")
        split_dir = data_dir / 'raw' / split
        
        if not split_dir.exists():
            logger.error(f"  ❌ Directory not found: {split_dir}")
            continue
        
        split_total = 0
        for class_name in classes:
            class_dir = split_dir / class_name
            
            if class_dir.exists():
                image_files = list(class_dir.glob('*.jpg')) + \
                             list(class_dir.glob('*.png')) + \
                             list(class_dir.glob('*.jpeg'))
                
                count = len(image_files)
                split_total += count
                total_files += count
                
                logger.info(f"  {class_name}: {count} images")
            else:
                logger.error(f"  ❌ Class directory not found: {class_dir}")
        
        logger.info(f"  Total {split}: {split_total} images")
    
    logger.info(f"\n📊 TOTAL DATASET: {total_files} images")
    
    return total_files > 0

def download_kaggle_dataset():
    """
    Instructions for downloading dataset from Kaggle
    """
    print("\n📥 To download the dataset from Kaggle:")
    print("1. Install kaggle API: pip install kaggle")
    print("2. Set up API credentials (kaggle.json)")
    print("3. Run: kaggle datasets download -d masoudnickparvar/brain-tumor-mri-dataset")
    print("4. Extract the downloaded zip file")
    print("5. Run this script to organize the data")

if __name__ == "__main__":
    # Check current data structure
    if check_data_structure("data"):
        print("✅ Data structure is correct!")
    else:
        print("❌ Data structure needs to be fixed.")
        
        # Check if user wants to download dataset
        response = input("\nDo you need to download the dataset? (y/n): ").lower()
        if response == 'y':
            download_kaggle_dataset()
        
        # Ask for source path if data exists elsewhere
        source_path = input("\nEnter path to your dataset (or press Enter to skip): ").strip()
        if source_path and os.path.exists(source_path):
            organize_kaggle_dataset(source_path, "data")
            
            # Check again after organization
            if check_data_structure("data"):
                print("✅ Data organized successfully!")
            else:
                print("❌ Data organization failed. Please check manually.")
        else:
            print("\nPlease organize your data manually with this structure:")
            print("data/")
            print("└── raw/")
            print("    ├── Training/")
            print("    │   ├── glioma/")
            print("    │   ├── meningioma/")
            print("    │   ├── notumor/")
            print("    │   └── pituitary/")
            print("    └── Testing/")
            print("        ├── glioma/")
            print("        ├── meningioma/")
            print("        ├── notumor/")
            print("        └── pituitary/")