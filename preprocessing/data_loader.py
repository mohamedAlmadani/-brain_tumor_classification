"""
Data Loader for Brain Tumor Classification - Fixed Version
"""

import tensorflow as tf
import numpy as np
import os
import logging
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List
import cv2

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BrainTumorDataLoader:
    """
    Data loader for brain tumor classification with proper batch handling
    """
    
    def __init__(self, 
                 train_path: str,
                 test_path: str,
                 img_size: Tuple[int, int] = (224, 224),
                 batch_size: int = 32,
                 validation_split: float = 0.2):
        """
        Initialize the data loader
        
        Args:
            train_path: Path to training data directory
            test_path: Path to testing data directory
            img_size: Target image size (height, width)
            batch_size: Batch size for training
            validation_split: Fraction of training data for validation
        """
        self.train_path = train_path
        self.test_path = test_path
        self.img_size = img_size
        self.batch_size = batch_size
        self.validation_split = validation_split
        
        # Class names (must match folder names)
        self.class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
        self.num_classes = len(self.class_names)
        
        logger.info("DataLoader initialized with:")
        logger.info(f"  Image size: {self.img_size}")
        logger.info(f"  Batch size: {self.batch_size}")
        logger.info(f"  Classes: {self.class_names}")
    
    def _load_images_from_directory(self, directory: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load images from a directory
        
        Args:
            directory: Path to directory containing class subdirectories
            
        Returns:
            Tuple of (images, labels) as numpy arrays
        """
        logger.info(f"Loading images from: {directory}")
        
        images = []
        labels = []
        
        for class_idx, class_name in enumerate(self.class_names):
            class_path = os.path.join(directory, class_name)
            
            if not os.path.exists(class_path):
                logger.warning(f"Directory not found: {class_path}")
                continue
            
            # Find image files
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp']:
                image_files.extend(Path(class_path).glob(ext))
                image_files.extend(Path(class_path).glob(ext.upper()))
            
            class_images = []
            for img_path in image_files:
                try:
                    # Read image
                    img = cv2.imread(str(img_path))
                    if img is None:
                        continue
                    
                    # Convert BGR to RGB
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    # Resize image
                    img = cv2.resize(img, self.img_size)
                    
                    # Normalize to [0, 1]
                    img = img.astype(np.float32) / 255.0
                    
                    class_images.append(img)
                    
                except Exception as e:
                    logger.warning(f"Failed to load image {img_path}: {e}")
                    continue
            
            if class_images:
                images.extend(class_images)
                labels.extend([class_idx] * len(class_images))
                logger.info(f"  {class_name}: {len(class_images)} images")
        
        images = np.array(images, dtype=np.float32)
        labels = np.array(labels, dtype=np.int32)
        
        logger.info(f"Loaded {len(images)} images with shape {images.shape}")
        
        return images, labels
    
    def prepare_datasets(self) -> Dict[str, tf.data.Dataset]:
        """
        Prepare all datasets (train, validation, test)
        
        Returns:
            Dictionary containing train, validation, and test datasets
        """
        logger.info("Preparing datasets...")
        
        # Load training data
        train_images, train_labels = self._load_images_from_directory(self.train_path)
        
        # Split training into train and validation
        X_train, X_val, y_train, y_val = train_test_split(
            train_images, train_labels,
            test_size=self.validation_split,
            stratify=train_labels,
            random_state=42
        )
        
        # Load test data
        test_images, test_labels = self._load_images_from_directory(self.test_path)
        
        logger.info("Data split:")
        logger.info(f"  Training: {len(X_train)} images")
        logger.info(f"  Validation: {len(X_val)} images")
        logger.info(f"  Testing: {len(test_images)} images")
        
        # Create TensorFlow datasets
        train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
        val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
        test_dataset = tf.data.Dataset.from_tensor_slices((test_images, test_labels))
        
        # Configure training dataset
        train_dataset = train_dataset.shuffle(len(X_train), seed=42)
        train_dataset = train_dataset.batch(self.batch_size, drop_remainder=True)
        train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)
        
        # Configure validation dataset
        val_dataset = val_dataset.batch(self.batch_size, drop_remainder=True)
        val_dataset = val_dataset.prefetch(tf.data.AUTOTUNE)
        
        # Configure test dataset
        test_dataset = test_dataset.batch(self.batch_size, drop_remainder=True)
        test_dataset = test_dataset.prefetch(tf.data.AUTOTUNE)
        
        # Calculate class weights
        self._calculate_class_weights(train_labels)
        
        return {
            'train': train_dataset,
            'validation': val_dataset,
            'test': test_dataset
        }
    
    def _calculate_class_weights(self, train_labels: np.ndarray) -> None:
        """
        Calculate class weights to handle class imbalance
        
        Args:
            train_labels: Training labels array
        """
        # Reload training data to get all labels for weight calculation
        _, train_labels_full = self._load_images_from_directory(self.train_path)
        
        # Calculate weights
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(train_labels_full),
            y=train_labels_full
        )
        
        self.class_weights = {i: weight for i, weight in enumerate(class_weights)}
        
        logger.info(f"Class weights: {self.class_weights}")
    
    def get_class_weights(self) -> Dict[int, float]:
        """
        Get class weights for training
        
        Returns:
            Dictionary mapping class indices to weights
        """
        return getattr(self, 'class_weights', {})
    
    def visualize_samples(self, dataset: tf.data.Dataset, num_samples: int = 8):
        """
        Visualize sample images from the dataset
        
        Args:
            dataset: TensorFlow dataset to sample from
            num_samples: Number of samples to display
        """
        # Create results directory if it doesn't exist
        os.makedirs('results/plots', exist_ok=True)
        
        plt.figure(figsize=(15, 10))
        
        # Take one batch
        for batch in dataset.take(1):
            images, labels = batch
            
            for i in range(min(num_samples, len(images))):
                plt.subplot(2, 4, i + 1)
                
                # Ensure values are in correct range
                img = images[i].numpy()
                img = np.clip(img, 0, 1)
                
                plt.imshow(img)
                plt.title(f'{self.class_names[labels[i]]}')
                plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('results/plots/sample_images.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        logger.info("Sample images saved to: results/plots/sample_images.png")