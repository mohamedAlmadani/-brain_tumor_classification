import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
import time
import logging
from itertools import cycle
from collections import Counter
from pathlib import Path
import argparse

# Setup logging system
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# General settings for CNN Baseline
SEQUENCE_LENGTH = 1  # Single slice approach
IMAGE_SIZE = 128     # Smaller for baseline
BATCH_SIZE = 8       # Larger batch for single slices
NUM_EPOCHS = 50      # Less epochs for baseline
CHECKPOINT_PATH = "cnn_baseline_model_checkpoint.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "data/processed/patient_sequences/train"
VALIDATION_SPLIT = 0.2
LEARNING_RATE = 1e-3  # Higher LR for simpler model

# Additional settings for monitoring
EARLY_STOPPING_PATIENCE = 10  # Less patience for baseline
MIN_DELTA = 0.01
MAX_NO_IMPROVEMENT = 15

# Setup colors and fonts for plots
plt.style.use('default')
sns.set_palette("husl")

class EarlyStopping:
    """Early stopping for baseline CNN model"""
    def __init__(self, patience=10, min_delta=0.01, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_accuracy = 0
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, current_accuracy, model):
        if current_accuracy > self.best_accuracy + self.min_delta:
            self.best_accuracy = current_accuracy
            self.counter = 0
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            if self.restore_best_weights and self.best_weights:
                model.load_state_dict(self.best_weights)
            return True
        return False

class StratifiedSplit:
    """Custom stratified split for per-slice approach"""
    def __init__(self, labels, test_size=0.2, random_state=42):
        self.labels = np.array(labels)
        self.test_size = test_size
        self.random_state = random_state
        np.random.seed(random_state)
        
    def split(self, indices):
        """Split indices while maintaining class distribution"""
        train_indices = []
        val_indices = []
        
        unique_labels = np.unique(self.labels)
        
        for label in unique_labels:
            label_indices = indices[self.labels[indices] == label]
            n_val = max(1, int(len(label_indices) * self.test_size))
            
            # Shuffle indices for this label
            np.random.shuffle(label_indices)
            
            val_indices.extend(label_indices[:n_val])
            train_indices.extend(label_indices[n_val:])
        
        return np.array(train_indices), np.array(val_indices)

class CNNPerSliceDataset(Dataset):
    """Dataset for CNN per-slice approach (baseline model)"""
    def __init__(self, root_dir, image_size=128, transform=None, max_slices_per_patient=10):
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        self.transform = transform if transform else self._default_transforms()
        self.max_slices_per_patient = max_slices_per_patient

        self.samples = []  # Will store (image_path, label_idx)
        self.label2idx = {}
        self.idx2label = {}
        
        # Check directory existence
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Directory {self.root_dir} does not exist")
            
        labels = sorted(os.listdir(self.root_dir))
        if not labels:
            raise ValueError(f"No labels found in {self.root_dir}")
            
        # Build samples list - each image slice is a separate sample
        for idx, label in enumerate(labels):
            self.label2idx[label] = idx
            self.idx2label[idx] = label
            label_dir = self.root_dir / label
            
            if not label_dir.exists():
                logger.warning(f"Label directory {label_dir} does not exist")
                continue
                
            patients = os.listdir(label_dir)
            if not patients:
                logger.warning(f"No patients found in {label_dir}")
                continue
                
            for patient_folder in patients:
                patient_path = label_dir / patient_folder
                if patient_path.is_dir():
                    # Get all image files for this patient
                    image_files = sorted([f for f in os.listdir(patient_path) 
                                        if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                    
                    # Limit number of slices per patient for balanced approach
                    if len(image_files) > self.max_slices_per_patient:
                        # Take evenly spaced slices
                        step = len(image_files) // self.max_slices_per_patient
                        image_files = image_files[::step][:self.max_slices_per_patient]
                    
                    # Add each slice as a separate sample
                    for img_file in image_files:
                        img_path = patient_path / img_file
                        self.samples.append((img_path, idx))

        if not self.samples:
            raise ValueError("No valid samples found in the dataset")
            
        logger.info(f"CNN Baseline dataset loaded: {len(self.samples)} slice samples, {len(self.label2idx)} classes")
        self._log_class_distribution()

    def _default_transforms(self):
        # Simpler transforms for baseline
        return transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def _log_class_distribution(self):
        """Log the distribution of classes"""
        class_counts = Counter(label_idx for _, label_idx in self.samples)
        logger.info("Per-slice class distribution:")
        total = len(self.samples)
        for label_idx, count in sorted(class_counts.items()):
            label_name = self.idx2label[label_idx]
            percentage = count / total * 100
            logger.info(f"  {label_name}: {count} slices ({percentage:.1f}%)")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        try:
            img_path, label_idx = self.samples[idx]
            
            # Load and transform single image
            img = Image.open(img_path).convert("L")
            img = self.transform(img)
            
            return img, label_idx
            
        except Exception as e:
            logger.error(f"Error loading image {img_path}: {e}")
            # Return zeros in case of error
            empty_img = torch.zeros(1, self.image_size, self.image_size)
            return empty_img, 0

# Simple CNN Baseline Model (intentionally simpler than CRNN-GRU)
class CNNBaselineModel(nn.Module):
    """Simple CNN model for per-slice classification (baseline)"""
    def __init__(self, num_classes=4, dropout_rate=0.2):
        super(CNNBaselineModel, self).__init__()
        
        # Simpler CNN architecture (baseline)
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate * 0.5),
            
            # Block 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate * 0.5),
            
            # Block 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate),
        )
        
        # Calculate feature size
        self.feature_size = 64 * (IMAGE_SIZE // 8) * (IMAGE_SIZE // 8)
        
        # Simple classifier (intentionally simpler)
        self.classifier = nn.Sequential(
            nn.Linear(self.feature_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.classifier(x)
        return x

def create_balanced_dataloaders(dataset, validation_split=0.2, use_stratified=True):
    """Create balanced train and validation dataloaders for per-slice approach"""
    
    # Get labels for stratification
    labels = [label_idx for _, label_idx in dataset.samples]
    indices = np.arange(len(dataset))
    
    if use_stratified:
        # Use stratified split
        stratified_split = StratifiedSplit(labels, test_size=validation_split)
        train_indices, val_indices = stratified_split.split(indices)
    else:
        # Random split
        val_size = int(validation_split * len(dataset))
        train_size = len(dataset) - val_size
        np.random.shuffle(indices)
        train_indices = indices[:train_size]
        val_indices = indices[train_size:]
    
    # Create subset datasets
    train_subset = torch.utils.data.Subset(dataset, train_indices)
    val_subset = torch.utils.data.Subset(dataset, val_indices)
    
    # Create dataloaders (no weighted sampling for baseline simplicity)
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    logger.info(f"Created CNN baseline dataloaders: Train={len(train_subset)}, Val={len(val_subset)}")
    return train_loader, val_loader, train_subset, val_subset

def calculate_metrics(y_true, y_pred, y_prob, class_names):
    """Calculate all required metrics"""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
    
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, average=None)
    
    # Calculate Specificity for each class
    cm = confusion_matrix(y_true, y_pred)
    specificity = []
    
    for i in range(len(class_names)):
        tn = cm.sum() - (cm[i, :].sum() + cm[:, i].sum() - cm[i, i])
        fp = cm[:, i].sum() - cm[i, i]
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        specificity.append(spec)
    
    # AUC for multiclass
    try:
        auc_scores = []
        for i in range(len(class_names)):
            y_true_binary = (np.array(y_true) == i).astype(int)
            auc_score = roc_auc_score(y_true_binary, y_prob[:, i])
            auc_scores.append(auc_score)
    except:
        auc_scores = [0] * len(class_names)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'specificity': np.array(specificity),
        'f1': f1,
        'support': support,
        'auc': np.array(auc_scores)
    }

def plot_baseline_data_distribution(dataset, save_path="plots/baseline_data_distribution.png"):
    """Plot data distribution for baseline model"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Calculate class distribution
    label_counts = Counter(label_idx for _, label_idx in dataset.samples)
    labels = list(dataset.idx2label.values())
    counts = [label_counts.get(dataset.label2idx[label], 0) for label in labels]
    
    plt.figure(figsize=(12, 8))
    
    # Pie chart
    plt.subplot(2, 2, 1)
    colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
    plt.pie(counts, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
    plt.title('CNN Baseline: Slice Distribution by Tumor Type', fontsize=14, fontweight='bold')
    
    # Bar chart
    plt.subplot(2, 2, 2)
    bars = plt.bar(labels, counts, color=colors, alpha=0.8, edgecolor='black')
    plt.title('CNN Baseline: Slice Count per Tumor Type', fontsize=14, fontweight='bold')
    plt.xlabel('Tumor Type')
    plt.ylabel('Number of Slices')
    plt.xticks(rotation=45)
    
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(counts)*0.01,
                str(count), ha='center', va='bottom', fontweight='bold')
    
    # Percentage plot
    plt.subplot(2, 2, 3)
    total_slices = sum(counts)
    percentages = [count/total_slices*100 for count in counts]
    bars = plt.barh(labels, percentages, color=colors, alpha=0.8, edgecolor='black')
    plt.title('CNN Baseline: Percentage Distribution', fontsize=14, fontweight='bold')
    plt.xlabel('Percentage (%)')
    
    for bar, pct in zip(bars, percentages):
        plt.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{pct:.1f}%', ha='left', va='center', fontweight='bold')
    
    # Statistics
    plt.subplot(2, 2, 4)
    plt.axis('off')
    
    balance_ratio = min(counts) / max(counts) if max(counts) > 0 else 0
    
    stats_text = f"""
CNN Baseline Dataset Statistics:
──────────────────────────────
Total Slices: {total_slices}
Number of Classes: {len(labels)}
Avg Slices/Class: {total_slices/len(labels):.1f}
Max Class: {labels[np.argmax(counts)]} ({max(counts)} slices)
Min Class: {labels[np.argmin(counts)]} ({min(counts)} slices)
Balance Ratio: {balance_ratio:.3f}
Balance Status: {'Balanced' if balance_ratio > 0.7 else 'Imbalanced'}

Approach: Per-slice CNN (Baseline)
Image Size: {IMAGE_SIZE}x{IMAGE_SIZE}
Max Slices/Patient: 10
    """
    
    plt.text(0.1, 0.9, stats_text, transform=plt.gca().transAxes, 
             fontsize=11, verticalalignment='top', 
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Baseline data distribution plot saved to {save_path}")

def plot_baseline_training_history(history, save_path="plots/baseline_training_history.png"):
    """Plot training history for baseline model"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    epochs = history['epochs']
    train_acc = history['train_accuracy']
    val_acc = history['val_accuracy']
    train_loss = history['train_loss']
    val_loss = history['val_loss']
    
    plt.figure(figsize=(15, 10))
    
    # Plot accuracy
    plt.subplot(2, 3, 1)
    plt.plot(epochs, train_acc, 'b-', label='Train Accuracy', linewidth=2, marker='o', markersize=4)
    plt.plot(epochs, val_acc, 'r-', label='Validation Accuracy', linewidth=2, marker='s', markersize=4)
    plt.title('CNN Baseline: Model Accuracy During Training', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot loss
    plt.subplot(2, 3, 2)
    plt.plot(epochs, train_loss, 'b-', label='Train Loss', linewidth=2, marker='o', markersize=4)
    plt.plot(epochs, val_loss, 'r-', label='Validation Loss', linewidth=2, marker='s', markersize=4)
    plt.title('CNN Baseline: Model Loss During Training', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot overfitting gap
    plt.subplot(2, 3, 3)
    acc_gap = np.array(train_acc) - np.array(val_acc)
    plt.plot(epochs, acc_gap, 'g-', label='Accuracy Gap', linewidth=2, marker='D', markersize=4)
    plt.title('CNN Baseline: Overfitting Analysis', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Gap (Train - Val)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Plot improvement rate
    plt.subplot(2, 3, 4)
    if len(val_acc) > 1:
        improvement_rate = np.diff(val_acc)
        plt.plot(epochs[1:], improvement_rate, 'purple', linewidth=2, marker='*', markersize=6)
        plt.title('CNN Baseline: Accuracy Improvement Rate', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Improvement Rate')
        plt.grid(True, alpha=0.3)
        plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Plot learning curve comparison
    plt.subplot(2, 3, 5)
    plt.plot(epochs, train_acc, 'b-', linewidth=3, alpha=0.7, label='Train Accuracy')
    plt.plot(epochs, val_acc, 'r-', linewidth=3, alpha=0.7, label='Validation Accuracy')
    plt.fill_between(epochs, train_acc, val_acc, alpha=0.2, color='gray')
    plt.title('CNN Baseline: Learning Curve Analysis', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Training statistics
    plt.subplot(2, 3, 6)
    plt.axis('off')
    
    best_val_acc = max(val_acc)
    best_epoch = epochs[val_acc.index(best_val_acc)]
    final_val_acc = val_acc[-1]
    
    stats_text = f"""
CNN Baseline Training Statistics:
───────────────────────────────
Best Validation Accuracy: {best_val_acc:.4f}
Best Epoch: {best_epoch}
Final Accuracy: {final_val_acc:.4f}
Total Epochs: {len(epochs)}
Avg Train Accuracy: {np.mean(train_acc):.4f}
Avg Validation Accuracy: {np.mean(val_acc):.4f}
Validation Std Dev: {np.std(val_acc):.4f}

Model Type: CNN Per-Slice (Baseline)
Architecture: Simple CNN
Approach: Individual slice classification
    """
    
    plt.text(0.1, 0.9, stats_text, transform=plt.gca().transAxes, 
             fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Baseline training history plot saved to {save_path}")

def plot_baseline_confusion_matrix(y_true, y_pred, class_names, save_path="plots/baseline_confusion_matrix.png"):
    """Plot confusion matrix for baseline model"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(15, 12))
    
    # Original confusion matrix
    plt.subplot(2, 2, 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Sample Count'})
    plt.title('CNN Baseline: Confusion Matrix (Actual Count)', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    
    # Normalized confusion matrix
    plt.subplot(2, 2, 2)
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Reds',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Ratio'})
    plt.title('CNN Baseline: Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    
    # Plot accuracy per class
    plt.subplot(2, 2, 3)
    class_accuracy = cm.diagonal() / cm.sum(axis=1)
    bars = plt.bar(class_names, class_accuracy, color=plt.cm.viridis(np.linspace(0, 1, len(class_names))))
    plt.title('CNN Baseline: Accuracy per Class', fontsize=14, fontweight='bold')
    plt.xlabel('Class')
    plt.ylabel('Accuracy')
    plt.xticks(rotation=45)
    plt.ylim(0, 1)
    
    for bar, acc in zip(bars, class_accuracy):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Detailed statistics
    plt.subplot(2, 2, 4)
    plt.axis('off')
    
    total_samples = cm.sum()
    correct_predictions = cm.diagonal().sum()
    overall_accuracy = correct_predictions / total_samples
    
    stats_text = f"""
CNN Baseline Confusion Matrix Statistics:
────────────────────────────────────────
Total Samples: {total_samples}
Correct Predictions: {correct_predictions}
Overall Accuracy: {overall_accuracy:.4f}

Accuracy per Class:
"""
    
    for i, class_name in enumerate(class_names):
        class_acc = class_accuracy[i]
        stats_text += f"{class_name}: {class_acc:.3f}\n"
    
    stats_text += f"""
Model Type: CNN Per-Slice (Baseline)
Approach: Individual slice classification
Note: Lower complexity than CRNN-GRU model
    """
    
    plt.text(0.1, 0.9, stats_text, transform=plt.gca().transAxes, 
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Baseline confusion matrix plot saved to {save_path}")

def plot_baseline_performance_metrics(metrics, class_names, save_path="plots/baseline_performance_metrics.png"):
    """Plot performance metrics for baseline model"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.figure(figsize=(20, 12))
    
    # Plot all metrics
    plt.subplot(2, 4, 1)
    x = np.arange(len(class_names))
    width = 0.2
    
    plt.bar(x - 1.5*width, metrics['precision'], width, label='Precision', alpha=0.8)
    plt.bar(x - 0.5*width, metrics['recall'], width, label='Recall (Sensitivity)', alpha=0.8)
    plt.bar(x + 0.5*width, metrics['specificity'], width, label='Specificity', alpha=0.8)
    plt.bar(x + 1.5*width, metrics['f1'], width, label='F1-Score', alpha=0.8)
    
    plt.title('CNN Baseline: Performance Metrics per Class', fontsize=14, fontweight='bold')
    plt.xlabel('Class')
    plt.ylabel('Value')
    plt.xticks(x, class_names, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.05)
    
    # Plot AUC
    plt.subplot(2, 4, 2)
    bars = plt.bar(class_names, metrics['auc'], color=plt.cm.plasma(np.linspace(0, 1, len(class_names))))
    plt.title('CNN Baseline: Area Under Curve (AUC)', fontsize=14, fontweight='bold')
    plt.xlabel('Class')
    plt.ylabel('AUC')
    plt.xticks(rotation=45)
    plt.ylim(0, 1)
    
    for bar, auc in zip(bars, metrics['auc']):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{auc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot Support
    plt.subplot(2, 4, 3)
    bars = plt.bar(class_names, metrics['support'], color=plt.cm.Set2(np.linspace(0, 1, len(class_names))))
    plt.title('CNN Baseline: Sample Count per Class', fontsize=14, fontweight='bold')
    plt.xlabel('Class')
    plt.ylabel('Sample Count')
    plt.xticks(rotation=45)
    
    for bar, support in zip(bars, metrics['support']):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(metrics['support'])*0.01,
                str(support), ha='center', va='bottom', fontweight='bold')
    
    # Average metrics
    plt.subplot(2, 4, 4)
    avg_precision = np.mean(metrics['precision'])
    avg_recall = np.mean(metrics['recall'])
    avg_specificity = np.mean(metrics['specificity'])
    avg_f1 = np.mean(metrics['f1'])
    avg_auc = np.mean(metrics['auc'])
    
    metrics_names = ['Precision', 'Recall', 'Specificity', 'F1-Score', 'AUC']
    metrics_values = [avg_precision, avg_recall, avg_specificity, avg_f1, avg_auc]
    
    bars = plt.bar(metrics_names, metrics_values, color=plt.cm.tab10(np.linspace(0, 1, len(metrics_names))))
    plt.title('CNN Baseline: Average Metrics', fontsize=14, fontweight='bold')
    plt.ylabel('Value')
    plt.xticks(rotation=45)
    plt.ylim(0, 1)
    
    for bar, value in zip(bars, metrics_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Metrics heatmap
    plt.subplot(2, 4, 5)
    metrics_matrix = np.array([metrics['precision'], metrics['recall'], 
                              metrics['specificity'], metrics['f1'], metrics['auc']])
    
    sns.heatmap(metrics_matrix, annot=True, fmt='.3f', cmap='YlOrRd',
                xticklabels=class_names, 
                yticklabels=['Precision', 'Recall', 'Specificity', 'F1', 'AUC'])
    plt.title('CNN Baseline: Metrics Heatmap', fontsize=14, fontweight='bold')
    
    # Pie chart for overall accuracy
    plt.subplot(2, 4, 6)
    accuracy = metrics['accuracy']
    error_rate = 1 - accuracy
    
    plt.pie([accuracy, error_rate], labels=['Correct', 'Error'], 
            autopct='%1.2f%%', colors=['lightgreen', 'lightcoral'])
    plt.title(f'CNN Baseline: Overall Accuracy: {accuracy:.4f}', fontsize=14, fontweight='bold')
    
    # Model comparison info
    plt.subplot(2, 4, 7)
    plt.axis('off')
    
    model_info_text = f"""
CNN Baseline Model Information:
─────────────────────────────
Approach: Per-slice classification
Architecture: Simple CNN (3 blocks)
Input: Single MRI slice
Features: Spatial features only
Complexity: Lower than CRNN-GRU

Purpose: Baseline comparison
Expected: Lower performance than 
         sequential CRNN-GRU model

Training Epochs: {len(metrics.get('epochs', []))}
Early Stopping: Enabled
Batch Size: {BATCH_SIZE}
    """
    
    plt.text(0.1, 0.9, model_info_text, transform=plt.gca().transAxes, 
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8))
    
    # Detailed statistics
    plt.subplot(2, 4, 8)
    plt.axis('off')
    
    stats_text = f"""
CNN Baseline Performance Summary:
──────────────────────────────
Overall Accuracy: {accuracy:.4f}

Average Metrics:
• Precision: {np.mean(metrics['precision']):.3f}
• Recall: {np.mean(metrics['recall']):.3f}
• Specificity: {np.mean(metrics['specificity']):.3f}
• F1-Score: {np.mean(metrics['f1']):.3f}
• AUC: {np.mean(metrics['auc']):.3f}

Best Class (F1): {class_names[np.argmax(metrics['f1'])]} 
({np.max(metrics['f1']):.3f})

Weakest Class (F1): {class_names[np.argmin(metrics['f1'])]} 
({np.min(metrics['f1']):.3f})

Model Type: Baseline CNN
    """
    
    plt.text(0.1, 0.9, stats_text, transform=plt.gca().transAxes, 
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Baseline performance metrics plot saved to {save_path}")

def plot_baseline_roc_curves(y_true, y_prob, class_names, save_path="plots/baseline_roc_curves.png"):
    """Plot ROC curves for baseline model"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.figure(figsize=(15, 10))
    
    # ROC curves
    plt.subplot(2, 2, 1)
    colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'red', 'green', 'purple'])
    
    for i, color in zip(range(len(class_names)), colors):
        y_true_binary = (np.array(y_true) == i).astype(int)
        fpr, tpr, _ = roc_curve(y_true_binary, y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, color=color, lw=2, 
                label=f'{class_names[i]} (AUC = {roc_auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('CNN Baseline: ROC Curves for Multiclass', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    # Precision-Recall curves
    plt.subplot(2, 2, 2)
    colors = cycle(['aqua', 'darkorange', 'cornflowerblue', 'red', 'green', 'purple'])
    
    for i, color in zip(range(len(class_names)), colors):
        y_true_binary = (np.array(y_true) == i).astype(int)
        precision, recall, _ = precision_recall_curve(y_true_binary, y_prob[:, i])
        pr_auc = auc(recall, precision)
        
        plt.plot(recall, precision, color=color, lw=2,
                label=f'{class_names[i]} (AUC = {pr_auc:.3f})')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('CNN Baseline: Precision-Recall Curves', fontsize=14, fontweight='bold')
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    
    # AUC comparison
    plt.subplot(2, 2, 3)
    auc_scores = []
    for i in range(len(class_names)):
        y_true_binary = (np.array(y_true) == i).astype(int)
        fpr, tpr, _ = roc_curve(y_true_binary, y_prob[:, i])
        auc_scores.append(auc(fpr, tpr))
    
    bars = plt.bar(class_names, auc_scores, color=plt.cm.viridis(np.linspace(0, 1, len(class_names))))
    plt.title('CNN Baseline: AUC Values Comparison', fontsize=14, fontweight='bold')
    plt.xlabel('Class')
    plt.ylabel('AUC')
    plt.xticks(rotation=45)
    plt.ylim(0, 1)
    
    for bar, auc_score in zip(bars, auc_scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{auc_score:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # ROC statistics
    plt.subplot(2, 2, 4)
    plt.axis('off')
    
    avg_auc = np.mean(auc_scores)
    best_class = class_names[np.argmax(auc_scores)]
    worst_class = class_names[np.argmin(auc_scores)]
    
    stats_text = f"""
CNN Baseline ROC Statistics:
──────────────────────────
Average AUC: {avg_auc:.3f}
Best AUC: {np.max(auc_scores):.3f} ({best_class})
Worst AUC: {np.min(auc_scores):.3f} ({worst_class})

AUC Interpretation:
• 0.9 - 1.0: Excellent
• 0.8 - 0.9: Very Good  
• 0.7 - 0.8: Good
• 0.6 - 0.7: Fair
• 0.5 - 0.6: Poor

Overall Performance: {'Excellent' if avg_auc >= 0.9 else 'Very Good' if avg_auc >= 0.8 else 'Good' if avg_auc >= 0.7 else 'Fair' if avg_auc >= 0.6 else 'Poor'}

Model: CNN Per-Slice (Baseline)
Note: Expected to be lower than 
      CRNN-GRU sequential model
    """
    
    plt.text(0.1, 0.9, stats_text, transform=plt.gca().transAxes, 
             fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Baseline ROC curves plot saved to {save_path}")

def train_baseline_model():
    """Main training function for CNN baseline model"""
    
    try:
        # Load data for per-slice approach
        logger.info("Loading CNN baseline dataset (per-slice approach)...")
        full_dataset = CNNPerSliceDataset(
            DATA_DIR, 
            image_size=IMAGE_SIZE,
            max_slices_per_patient=10
        )
        
        # Create balanced dataloaders
        train_loader, val_loader, train_dataset, val_dataset = create_balanced_dataloaders(
            full_dataset, 
            validation_split=VALIDATION_SPLIT,
            use_stratified=True
        )
        
        num_classes = len(full_dataset.label2idx)
        logger.info(f"Number of classes: {num_classes}")
        logger.info(f"Train samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
        
        # Plot data distribution
        plot_baseline_data_distribution(full_dataset)
        
        # Setup model (simple baseline)
        logger.info("Initializing CNN baseline model...")
        model = CNNBaselineModel(num_classes=num_classes).to(DEVICE)
        
        # Simple loss and optimizer (no class weights for baseline simplicity)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
        
        # Check command line arguments for fresh start
        START_FRESH = False
        if len(sys.argv) > 1 and sys.argv[1] == '--fresh':
            START_FRESH = True
            logger.info("[FRESH] Fresh start requested via command line")
        
        # Resume training if checkpoint exists and START_FRESH is False
        start_epoch = 0
        best_accuracy = 0
        if os.path.exists(CHECKPOINT_PATH) and not START_FRESH:
            try:
                checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
                model.load_state_dict(checkpoint["model_state"])
                optimizer.load_state_dict(checkpoint["optimizer_state"])
                start_epoch = checkpoint.get("epoch", 0) + 1
                best_accuracy = checkpoint.get("best_accuracy", 0)
                logger.info(f"[RESUME] Resumed from epoch {start_epoch}, best accuracy: {best_accuracy*100:.2f}%")
            except Exception as e:
                logger.warning(f"Failed to load checkpoint: {e}. Starting fresh.")
                start_epoch = 0
        elif START_FRESH and os.path.exists(CHECKPOINT_PATH):
            logger.info("[FRESH] Starting fresh training (ignoring existing checkpoint)")
        else:
            logger.info("[NEW] Starting new CNN baseline training")
        
        # Setup Early Stopping
        early_stopping = EarlyStopping(patience=EARLY_STOPPING_PATIENCE, min_delta=MIN_DELTA)
        
        # Training monitoring variables
        training_history = {
            'epochs': [], 
            'train_accuracy': [], 
            'val_accuracy': [],
            'train_loss': [], 
            'val_loss': []
        }
        no_improvement_count = 0
        
        # Training loop
        logger.info("Starting CNN baseline training...")
        for epoch in range(start_epoch, NUM_EPOCHS):
            epoch_start_time = time.time()
            
            # Training phase
            model.train()
            train_loss = 0
            train_correct = 0
            train_total = 0
            
            for batch_idx, (x_batch, y_batch) in enumerate(train_loader):
                x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
                
                optimizer.zero_grad()
                outputs = model(x_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                train_correct += (preds == y_batch).sum().item()
                train_total += y_batch.size(0)
            
            # Validation phase
            model.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for x_batch, y_batch in val_loader:
                    x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
                    outputs = model(x_batch)
                    loss = criterion(outputs, y_batch)
                    
                    val_loss += loss.item()
                    preds = torch.argmax(outputs, dim=1)
                    val_correct += (preds == y_batch).sum().item()
                    val_total += y_batch.size(0)
            
            # Calculate metrics
            train_accuracy = train_correct / train_total if train_total > 0 else 0
            val_accuracy = val_correct / val_total if val_total > 0 else 0
            avg_train_loss = train_loss / len(train_loader) if len(train_loader) > 0 else float('inf')
            avg_val_loss = val_loss / len(val_loader) if len(val_loader) > 0 else float('inf')
            epoch_time = time.time() - epoch_start_time
            
            # Update scheduler
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            
            # Save history
            training_history['epochs'].append(epoch + 1)
            training_history['train_accuracy'].append(train_accuracy)
            training_history['val_accuracy'].append(val_accuracy)
            training_history['train_loss'].append(avg_train_loss)
            training_history['val_loss'].append(avg_val_loss)
            
            # Print results
            logger.info(f"[EPOCH] {epoch+1}/{NUM_EPOCHS} - "
                       f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy*100:.2f}% | "
                       f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_accuracy*100:.2f}% | "
                       f"LR: {current_lr:.2e}, Time: {epoch_time:.2f}s")
            
            # Save best model
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                no_improvement_count = 0
                logger.info(f"[BEST] New best validation accuracy: {best_accuracy*100:.2f}%")
                
                torch.save({
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_accuracy": best_accuracy,
                    "training_history": training_history
                }, CHECKPOINT_PATH)
            else:
                no_improvement_count += 1
            
            # Check stopping conditions
            stop_training = False
            stop_reason = ""
            
            # 1. Early Stopping
            if early_stopping(val_accuracy, model):
                stop_training = True
                stop_reason = f"[STOP] Early stopping triggered (no improvement for {EARLY_STOPPING_PATIENCE} epochs)"
            
            # 2. No improvement for long period
            elif no_improvement_count >= MAX_NO_IMPROVEMENT:
                stop_training = True
                stop_reason = f"[STOP] Training stopped (no improvement for {MAX_NO_IMPROVEMENT} epochs)"
            
            # 3. Exploding loss
            elif not np.isfinite(avg_val_loss) or avg_val_loss > 1000:
                stop_training = True
                stop_reason = f"[ERROR] Training stopped (unstable loss: {avg_val_loss})"
            
            if stop_training:
                logger.info(stop_reason)
                break
        
        # Plot training history
        plot_baseline_training_history(training_history)
        
        logger.info(f"[COMPLETE] CNN baseline training completed. Best validation accuracy: {best_accuracy*100:.2f}%")
        return model, training_history, val_dataset, full_dataset
        
    except Exception as e:
        logger.error(f"Critical error in baseline training: {e}")
        raise

def evaluate_baseline_model(model, val_dataset, full_dataset):
    """Evaluate baseline model with all plots"""
    logger.info("Evaluating CNN baseline model...")
    
    model.eval()
    loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(DEVICE)
            outputs = model(x_batch)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_probs = np.array(all_probs)
    class_names = list(full_dataset.label2idx.keys())
    
    # Calculate metrics
    metrics = calculate_metrics(all_labels, all_preds, all_probs, class_names)
    
    # Print classification report
    print("\n📊 CNN Baseline Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    print("\n🧩 CNN Baseline Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))
    
    # Generate all plots
    plot_baseline_confusion_matrix(all_labels, all_preds, class_names)
    plot_baseline_performance_metrics(metrics, class_names)
    plot_baseline_roc_curves(all_labels, all_probs, class_names)
    
    return all_preds, all_labels, all_probs, metrics

if __name__ == "__main__":
    try:
        logger.info(f"Using device: {DEVICE}")
        logger.info(f"PyTorch version: {torch.__version__}")
        logger.info("="*50)
        logger.info("CNN PER-SLICE BASELINE MODEL")
        logger.info("="*50)
        
        # Create plots directory
        os.makedirs("plots", exist_ok=True)
        
        # Training
        model, history, val_dataset, full_dataset = train_baseline_model()
        
        # Evaluation with all plots
        all_preds, all_labels, all_probs, metrics = evaluate_baseline_model(model, val_dataset, full_dataset)
        
        # Print final summary
        logger.info("="*50)
        logger.info("[SUCCESS] CNN Baseline process completed successfully!")
        logger.info(f"[RESULTS] CNN Baseline Final Results Summary:")
        logger.info(f"   Overall Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"   Average Precision: {np.mean(metrics['precision']):.4f}")
        logger.info(f"   Average Recall (Sensitivity): {np.mean(metrics['recall']):.4f}")
        logger.info(f"   Average Specificity: {np.mean(metrics['specificity']):.4f}")
        logger.info(f"   Average F1-Score: {np.mean(metrics['f1']):.4f}")
        logger.info(f"   Average AUC: {np.mean(metrics['auc']):.4f}")
        
        logger.info(f"[FILES] All baseline plots saved in 'plots/' directory:")
        logger.info(f"   - baseline_data_distribution.png")
        logger.info(f"   - baseline_training_history.png")
        logger.info(f"   - baseline_confusion_matrix.png")
        logger.info(f"   - baseline_performance_metrics.png")
        logger.info(f"   - baseline_roc_curves.png")
        
        logger.info("="*50)
        logger.info("NOTE: This is the BASELINE model for comparison")
        logger.info("Expected to have lower performance than CRNN-GRU model")
        logger.info("="*50)
        
    except KeyboardInterrupt:
        logger.info("[INTERRUPT] Training interrupted by user")
    except Exception as e:
        logger.error(f"[ERROR] Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)