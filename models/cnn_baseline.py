"""
CNN Baseline Model for Brain Tumor Classification - Fixed Version

This module implements a baseline CNN model that classifies individual MRI slices
into one of four tumor categories: glioma, meningioma, pituitary, notumor.

Features:
1. Transfer learning with pre-trained models
2. Custom CNN architecture option
3. Model compilation and training setup
4. Performance evaluation utilities
5. Fixed metrics to avoid shape mismatch issues

"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, applications
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CNNBaseline:
    """
    CNN Baseline model for brain tumor classification
    """
    
    def __init__(self, 
                 input_shape: Tuple[int, int, int] = (224, 224, 3),
                 num_classes: int = 4,
                 model_type: str = 'custom'):
        """
        Initialize CNN baseline model
        
        Args:
            input_shape: Input image shape (height, width, channels)
            num_classes: Number of tumor classes
            model_type: Type of model ('custom', 'resnet50', 'efficientnet')
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model_type = model_type
        self.model = None
        self.history = None
        
        logger.info(f"CNN Baseline initialized:")
        logger.info(f"  Input shape: {input_shape}")
        logger.info(f"  Number of classes: {num_classes}")
        logger.info(f"  Model type: {model_type}")
    
    def build_custom_cnn(self) -> keras.Model:
        """
        Build a custom CNN architecture
        
        Returns:
            Compiled Keras model
        """
        model = models.Sequential([
            # Input layer
            layers.Input(shape=self.input_shape),
            
            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth convolutional block
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Global average pooling
            layers.GlobalAveragePooling2D(),
            
            # Dense layers
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        logger.info("Custom CNN architecture built")
        return model
    
    def build_resnet50_transfer(self) -> keras.Model:
        """
        Build ResNet50 with transfer learning
        
        Returns:
            Compiled Keras model
        """
        # Load pre-trained ResNet50 without top layers
        base_model = applications.ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=self.input_shape
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Add custom top layers
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        logger.info("ResNet50 transfer learning model built")
        return model
    
    def build_efficientnet_transfer(self) -> keras.Model:
        """
        Build EfficientNetB0 with transfer learning
        
        Returns:
            Compiled Keras model
        """
        # Load pre-trained EfficientNetB0 without top layers
        base_model = applications.EfficientNetB0(
            weights='imagenet',
            include_top=False,
            input_shape=self.input_shape
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Add custom top layers
        model = models.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        logger.info("EfficientNetB0 transfer learning model built")
        return model
    
    def build_model(self) -> keras.Model:
        """
        Build the model based on specified type
        
        Returns:
            Compiled Keras model
        """
        if self.model_type == 'custom':
            self.model = self.build_custom_cnn()
        elif self.model_type == 'resnet50':
            self.model = self.build_resnet50_transfer()
        elif self.model_type == 'efficientnet':
            self.model = self.build_efficientnet_transfer()
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        return self.model
    
    def compile_model(self, 
                     learning_rate: float = 0.001,
                     optimizer: str = 'adam') -> None:
        """
        Compile the model with optimizer and loss function
        Fixed metrics to avoid shape mismatch
        
        Args:
            learning_rate: Learning rate for optimizer
            optimizer: Optimizer type ('adam', 'sgd', 'rmsprop')
        """
        if self.model is None:
            self.build_model()
        
        # Define optimizer
        if optimizer == 'adam':
            opt = keras.optimizers.Adam(learning_rate=learning_rate)
        elif optimizer == 'sgd':
            opt = keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
        elif optimizer == 'rmsprop':
            opt = keras.optimizers.RMSprop(learning_rate=learning_rate)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer}")
        
        # Compile model with simplified metrics
        self.model.compile(
            optimizer=opt,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']  # Using accuracy only to avoid shape issues
        )
        
        logger.info(f"Model compiled with {optimizer} optimizer (lr={learning_rate})")
    
    def get_model_summary(self) -> None:
        """
        Print model summary and architecture
        """
        if self.model is None:
            self.build_model()
        
        print("\n" + "="*60)
        print(f"CNN BASELINE MODEL SUMMARY ({self.model_type.upper()})")
        print("="*60)
        
        self.model.summary()
        
        # Count parameters
        total_params = self.model.count_params()
        trainable_params = sum([tf.keras.backend.count_params(w) for w in self.model.trainable_weights])
        non_trainable_params = total_params - trainable_params
        
        print(f"\nModel Parameters:")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Non-trainable parameters: {non_trainable_params:,}")
        print("="*60)
    
    def create_callbacks(self, model_save_path: str = "results/models/cnn_baseline.h5") -> List:
        """
        Create training callbacks
        
        Args:
            model_save_path: Path to save the best model
            
        Returns:
            List of Keras callbacks
        """
        callbacks = [
            # Save best model
            keras.callbacks.ModelCheckpoint(
                filepath=model_save_path,
                monitor='val_accuracy',
                save_best_only=True,
                save_weights_only=False,
                mode='max',
                verbose=1
            ),
            
            # Early stopping
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Reduce learning rate on plateau
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            
            # CSV logger
            keras.callbacks.CSVLogger(
                'results/metrics/cnn_training_log.csv',
                append=True
            )
        ]
        
        return callbacks
    
    def train(self, 
              train_dataset: tf.data.Dataset,
              validation_dataset: tf.data.Dataset,
              epochs: int = 50,
              class_weights: Dict = None) -> keras.callbacks.History:
        """
        Train the CNN baseline model
        
        Args:
            train_dataset: Training dataset
            validation_dataset: Validation dataset
            epochs: Number of training epochs
            class_weights: Class weights for handling imbalance
            
        Returns:
            Training history
        """
        if self.model is None:
            self.build_model()
            self.compile_model()
        
        logger.info(f"Starting training for {epochs} epochs...")
        
        # Create callbacks
        callbacks = self.create_callbacks()
        
        # Train the model
        self.history = self.model.fit(
            train_dataset,
            validation_data=validation_dataset,
            epochs=epochs,
            callbacks=callbacks,
            class_weight=class_weights,
            verbose=1
        )
        
        logger.info("Training completed!")
        return self.history
    
    def evaluate(self, test_dataset: tf.data.Dataset) -> Dict:
        """
        Evaluate the model on test dataset
        
        Args:
            test_dataset: Test dataset
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        logger.info("Evaluating model on test dataset...")
        
        # Evaluate model
        test_results = self.model.evaluate(test_dataset, verbose=1)
        
        # Create results dictionary
        metric_names = self.model.metrics_names
        results = dict(zip(metric_names, test_results))
        
        # Get predictions for detailed metrics
        y_true = []
        y_pred = []
        
        for batch in test_dataset:
            images, labels = batch
            predictions = self.model.predict(images, verbose=0)
            y_true.extend(labels.numpy())
            y_pred.extend(np.argmax(predictions, axis=1))
        
        # Calculate additional metrics
        from sklearn.metrics import classification_report, confusion_matrix
        
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Classification report
        class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
        report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
        
        # Add detailed metrics to results
        results['precision'] = report['macro avg']['precision']
        results['recall'] = report['macro avg']['recall']
        results['f1_score'] = report['macro avg']['f1-score']
        
        logger.info("Evaluation completed!")
        for metric, value in results.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        return results
    
    def plot_training_history(self, save_path: str = None) -> None:
        """
        Plot training history
        
        Args:
            save_path: Path to save the plot
        """
        if self.history is None:
            raise ValueError("No training history found. Train the model first.")
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        fig.suptitle('CNN Baseline Training History', fontsize=16)
        
        # Plot accuracy
        axes[0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0].set_title('Model Accuracy')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True)
        
        # Plot loss
        axes[1].plot(self.history.history['loss'], label='Training Loss')
        axes[1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[1].set_title('Model Loss')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Training history plot saved to: {save_path}")
        
        plt.show()
    
    def save_model(self, save_path: str) -> None:
        """
        Save the trained model
        
        Args:
            save_path: Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save. Build and train model first.")
        
        self.model.save(save_path)
        logger.info(f"Model saved to: {save_path}")
    
    def load_model(self, model_path: str) -> None:
        """
        Load a pre-trained model
        
        Args:
            model_path: Path to the saved model
        """
        self.model = keras.models.load_model(model_path)
        logger.info(f"Model loaded from: {model_path}")

# Example usage
if __name__ == "__main__":
    # Initialize CNN baseline
    cnn_baseline = CNNBaseline(
        input_shape=(224, 224, 3),
        num_classes=4,
        model_type='custom'  # Try 'resnet50' or 'efficientnet' for transfer learning
    )
    
    # Build and compile model
    cnn_baseline.build_model()
    cnn_baseline.compile_model(learning_rate=0.001)
    
    # Display model summary
    cnn_baseline.get_model_summary()
    
    print("\nCNN Baseline model ready for training!")