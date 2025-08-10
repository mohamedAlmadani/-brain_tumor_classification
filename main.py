"""
Brain Tumor Classification Project
Main entry point for the project

Author: Mohammed Almadani
Date: January 2025
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.model_selection import train_test_split

def check_environment():
    """Check if the environment is set up correctly"""
    print("=" * 50)
    print("BRAIN TUMOR CLASSIFICATION PROJECT")
    print("=" * 50)
    
    # Check Python version
    print(f"Python version: {sys.version}")
    
    # Check TensorFlow
    print(f"TensorFlow version: {tf.__version__}")
    
    # Check GPU availability
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"GPU detected: {len(gpus)} device(s)")
        for gpu in gpus:
            print(f"  - {gpu}")
    else:
        print("No GPU detected - using CPU")
    
    # Check data directory
    data_dir = "data"
    if os.path.exists(data_dir):
        print(f"Data directory exists: {data_dir}")
    else:
        print(f"Creating data directory: {data_dir}")
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(os.path.join(data_dir, "raw"), exist_ok=True)
        os.makedirs(os.path.join(data_dir, "processed"), exist_ok=True)
        os.makedirs(os.path.join(data_dir, "augmented"), exist_ok=True)
    
    print("=" * 50)
    print("Environment check completed!")
    print("=" * 50)

def create_project_structure():
    """Create necessary directories"""
    directories = [
        "data/raw",
        "data/processed", 
        "data/augmented",
        "models",
        "preprocessing",
        "training",
        "notebooks",
        "results/plots",
        "results/models",
        "results/metrics"
    ]
    
    print("Creating project structure...")
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created directory: {directory}")

def create_init_files():
    """Create __init__.py files to make directories Python packages"""
    packages = ["models", "preprocessing", "training"]
    
    for package in packages:
        init_file = os.path.join(package, "__init__.py")
        if not os.path.exists(init_file):
            with open(init_file, 'w') as f:
                f.write(f'"""{package.title()} package for brain tumor classification"""\n')
            print(f"✓ Created {init_file}")

def main():
    """Main function"""
    print("🧠 Setting up Brain Tumor Classification Project...")
    
    # Check environment
    check_environment()
    
    # Create project structure
    create_project_structure()
    
    # Create init files
    create_init_files()
    
    print("\n🎯 Next steps:")
    print("1. Download the Brain Tumor MRI Dataset from Kaggle")
    print("2. Place the dataset in 'data/raw/' directory")
    print("3. Run the data exploration notebook")
    print("4. Start with preprocessing pipeline")
    
    print("\n🎉 Project setup completed successfully!")
    
    # Test imports
    try:
        import tensorflow as tf
        import numpy as np
        import pandas as pd
        import matplotlib.pyplot as plt
        import cv2
        print("\n✅ All required packages imported successfully!")
    except ImportError as e:
        print(f"\n❌ Import error: {e}")

if __name__ == "__main__":
    main()