import os
import sys
import torch
import shutil
import numpy as np
from PIL import Image
from torch import nn, optim
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.metrics import roc_curve, auc, precision_recall_curve
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import time
import logging
from itertools import cycle
from collections import Counter
import argparse

# Setup logging system
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# General settings
SEQUENCE_LENGTH = 20  # زيادة أكبر لطول التسلسل
IMAGE_SIZE = 256      # زيادة أكبر لحجم الصورة
BATCH_SIZE = 4        # زيادة حجم الدفعة
NUM_EPOCHS = 300      # زيادة أكبر لعدد العصور
CHECKPOINT_PATH = "crnn_gru_model_checkpoint.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "data/processed/patient_sequences/train"
VALIDATION_SPLIT = 0.10  # تقليل أكثر لنسبة التحقق

# Additional settings for monitoring
EARLY_STOPPING_PATIENCE = 35  # زيادة أكبر للصبر
MIN_DELTA = 0.003     # تحسين حساسية التحسن
MAX_NO_IMPROVEMENT = 40

# Setup colors and fonts for plots
plt.style.use('default')
sns.set_palette("husl")

class EarlyStopping:
    """Class for monitoring training and early stopping when needed"""
    def __init__(self, patience=15, min_delta=0.001, restore_best_weights=True):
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
    """Custom stratified split to ensure balanced distribution"""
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

class BalancedSyntheticPatientDataset(Dataset):
    def __init__(self, root_dir, sequence_length=10, image_size=128, transform=None, 
                 balance_strategy='oversample', min_samples_per_class=50):
        self.root_dir = Path(root_dir)
        self.sequence_length = sequence_length
        self.image_size = image_size
        self.transform = transform if transform else self._default_transforms()
        self.balance_strategy = balance_strategy
        self.min_samples_per_class = min_samples_per_class

        self.samples = []
        self.label2idx = {}
        self.idx2label = {}
        
        # Check directory existence
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Directory {self.root_dir} does not exist")
            
        labels = sorted(os.listdir(self.root_dir))
        if not labels:
            raise ValueError(f"No labels found in {self.root_dir}")
            
        # Build initial samples list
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
                    self.samples.append((patient_path, label))

        if not self.samples:
            raise ValueError("No valid samples found in the dataset")
        
        # Apply balancing strategy
        self._balance_dataset()
        
        logger.info(f"Balanced dataset loaded: {len(self.samples)} samples, {len(self.label2idx)} classes")
        self._log_class_distribution()

    def _default_transforms(self):
        # إضافة Data Augmentation أقوى
        return transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.RandomRotation(15),  # دوران عشوائي
            transforms.RandomHorizontalFlip(0.3),  # انعكاس أفقي
            transforms.ColorJitter(brightness=0.2, contrast=0.2),  # تغيير السطوع والتباين
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def _balance_dataset(self):
        """Balance the dataset using the specified strategy"""
        # Count samples per class
        class_counts = Counter(label for _, label in self.samples)
        
        if self.balance_strategy == 'oversample':
            self._oversample_classes(class_counts)
        elif self.balance_strategy == 'undersample':
            self._undersample_classes(class_counts)
        elif self.balance_strategy == 'hybrid':
            self._hybrid_balance(class_counts)
        
    def _oversample_classes(self, class_counts):
        """Oversample minority classes to match the majority class"""
        max_count = max(class_counts.values())
        target_count = max(max_count, self.min_samples_per_class)
        
        new_samples = []
        for label, count in class_counts.items():
            label_samples = [(path, lbl) for path, lbl in self.samples if lbl == label]
            
            if count < target_count:
                # Calculate how many times to replicate
                multiplier = target_count // count
                remainder = target_count % count
                
                # Add complete replications
                for _ in range(multiplier - 1):  # -1 because original samples are already included
                    new_samples.extend(label_samples)
                
                # Add partial replication for remainder
                if remainder > 0:
                    np.random.shuffle(label_samples)
                    new_samples.extend(label_samples[:remainder])
        
        self.samples.extend(new_samples)
        logger.info(f"Oversampling: Added {len(new_samples)} samples")
    
    def _undersample_classes(self, class_counts):
        """Undersample majority classes to match the minority class"""
        min_count = min(class_counts.values())
        target_count = max(min_count, self.min_samples_per_class)
        
        balanced_samples = []
        for label in class_counts.keys():
            label_samples = [(path, lbl) for path, lbl in self.samples if lbl == label]
            np.random.shuffle(label_samples)
            balanced_samples.extend(label_samples[:target_count])
        
        self.samples = balanced_samples
        logger.info(f"Undersampling: Reduced to {len(self.samples)} samples")
    
    def _hybrid_balance(self, class_counts):
        """Hybrid approach: oversample minorities and slightly undersample majorities"""
        median_count = int(np.median(list(class_counts.values())))
        target_count = max(median_count, self.min_samples_per_class)
        
        balanced_samples = []
        added_samples = []
        
        for label, count in class_counts.items():
            label_samples = [(path, lbl) for path, lbl in self.samples if lbl == label]
            
            if count < target_count:
                # Oversample minority classes
                multiplier = target_count // count
                remainder = target_count % count
                
                balanced_samples.extend(label_samples)
                for _ in range(multiplier - 1):
                    added_samples.extend(label_samples)
                
                if remainder > 0:
                    np.random.shuffle(label_samples)
                    added_samples.extend(label_samples[:remainder])
            else:
                # Keep all samples for majority classes (or slightly reduce if too many)
                if count > target_count * 1.5:  # Only reduce if significantly larger
                    np.random.shuffle(label_samples)
                    balanced_samples.extend(label_samples[:int(target_count * 1.2)])
                else:
                    balanced_samples.extend(label_samples)
        
        self.samples = balanced_samples + added_samples
        logger.info(f"Hybrid balancing: Final dataset has {len(self.samples)} samples")
    
    def _log_class_distribution(self):
        """Log the distribution of classes after balancing"""
        class_counts = Counter(label for _, label in self.samples)
        logger.info("Class distribution after balancing:")
        for label, count in sorted(class_counts.items()):
            percentage = count / len(self.samples) * 100
            logger.info(f"  {label}: {count} samples ({percentage:.1f}%)")

    def get_class_weights(self):
        """Calculate class weights for WeightedRandomSampler"""
        class_counts = Counter(label for _, label in self.samples)
        labels_list = [self.label2idx[label] for _, label in self.samples]
        
        # Calculate weights inversely proportional to class frequency
        class_weights = {}
        total_samples = len(self.samples)
        
        for label_name, count in class_counts.items():
            label_idx = self.label2idx[label_name]
            class_weights[label_idx] = total_samples / (len(class_counts) * count)
        
        # Create sample weights
        sample_weights = [class_weights[label_idx] for label_idx in labels_list]
        return torch.FloatTensor(sample_weights)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        try:
            patient_path, label = self.samples[idx]
            image_files = sorted([f for f in os.listdir(patient_path) 
                                if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            
            if not image_files:
                raise ValueError(f"No image files found in {patient_path}")
                
            image_files = image_files[:self.sequence_length]

            images = []
            for img_file in image_files:
                img_path = patient_path / img_file
                try:
                    img = Image.open(img_path).convert("L")
                    img = self.transform(img)
                    images.append(img)
                except Exception as e:
                    logger.warning(f"Error loading image {img_path}: {e}")
                    continue

            while len(images) < self.sequence_length:
                if images:
                    images.append(images[-1].clone())
                else:
                    empty_img = torch.zeros(1, self.image_size, self.image_size)
                    images.append(empty_img)

            image_sequence = torch.stack(images)
            return image_sequence, self.label2idx[label]
            
        except Exception as e:
            logger.error(f"Error in __getitem__ for index {idx}: {e}")
            empty_sequence = torch.zeros(self.sequence_length, 1, self.image_size, self.image_size)
            return empty_sequence, 0

# Enhanced CRNN-GRU Model with more capacity
class CRNNModel(nn.Module):
    def __init__(self, hidden_dim=128, num_classes=4, dropout_rate=0.4):  # زيادة المعاملات
        super(CRNNModel, self).__init__()
        
        # Enhanced CNN network with more layers
        self.cnn = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),  # زيادة الفلاتر
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),  # طبقة إضافية
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate * 0.3),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),  # طبقة إضافية
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate * 0.4),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),  # طبقة إضافية
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout_rate * 0.5),
            
            # Block 4 - طبقة جديدة
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((8, 8)),  # تقليل الحجم بشكل ثابت
        )
        
        self.feature_size = 256 * 8 * 8  # 16384
        
        # More powerful GRU
        self.gru = nn.GRU(
            input_size=self.feature_size,
            hidden_size=hidden_dim,
            num_layers=3,  # زيادة الطبقات
            batch_first=True,
            dropout=dropout_rate if hidden_dim > 1 else 0,
            bidirectional=True
        )
        
        # Enhanced Classifier with more layers
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),  # طبقة إضافية
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        cnn_features = self.cnn(x)
        cnn_features = cnn_features.view(B, T, -1)
        gru_out, hidden = self.gru(cnn_features)
        final_output = gru_out[:, -1, :]
        output = self.classifier(final_output)
        return output

def plot_data_distribution(dataset, save_path="plots/data_distribution.png"):
    """Plot data distribution"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Calculate class distribution
    label_counts = {}
    for patient_path, label in dataset.samples:
        label_idx = dataset.label2idx[label]
        if label_idx not in label_counts:
            label_counts[label_idx] = 0
        label_counts[label_idx] += 1
    
    labels = list(dataset.idx2label.values())
    counts = [label_counts.get(dataset.label2idx[label], 0) for label in labels]
    
    # Ensure there's data and no zero values causing issues
    if sum(counts) == 0:
        logger.warning("No data found for distribution plot")
        return
    
    # Remove classes with zero samples from pie chart
    non_zero_labels = []
    non_zero_counts = []
    for label, count in zip(labels, counts):
        if count > 0:
            non_zero_labels.append(label)
            non_zero_counts.append(count)
    
    plt.figure(figsize=(12, 8))
    
    # Pie chart - use only non-zero data
    plt.subplot(2, 2, 1)
    if non_zero_counts:
        colors = plt.cm.Set3(np.linspace(0, 1, len(non_zero_labels)))
        wedges, texts, autotexts = plt.pie(non_zero_counts, labels=non_zero_labels, autopct='%1.1f%%', 
                                           colors=colors, startangle=90)
        plt.title('Tumor Types Distribution', fontsize=14, fontweight='bold')
    else:
        plt.text(0.5, 0.5, 'No Data Available', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Tumor Types Distribution', fontsize=14, fontweight='bold')
    
    # Bar chart - use all classes
    plt.subplot(2, 2, 2)
    colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
    bars = plt.bar(labels, counts, color=colors, alpha=0.8, edgecolor='black')
    plt.title('Sample Count per Tumor Type', fontsize=14, fontweight='bold')
    plt.xlabel('Tumor Type')
    plt.ylabel('Number of Samples')
    plt.xticks(rotation=45)
    
    # Add values on bars
    for bar, count in zip(bars, counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                str(count), ha='center', va='bottom', fontweight='bold')
    
    # Percentage plot
    plt.subplot(2, 2, 3)
    total_samples = sum(counts)
    if total_samples > 0:
        percentages = [count/total_samples*100 for count in counts]
        bars = plt.barh(labels, percentages, color=colors, alpha=0.8, edgecolor='black')
        plt.title('Percentage Distribution of Tumor Types', fontsize=14, fontweight='bold')
        plt.xlabel('Percentage (%)')
        
        for i, (bar, pct) in enumerate(zip(bars, percentages)):
            plt.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                    f'{pct:.1f}%', ha='left', va='center', fontweight='bold')
    else:
        plt.text(0.5, 0.5, 'No Data Available', ha='center', va='center', transform=plt.gca().transAxes)
    
    # Additional statistics
    plt.subplot(2, 2, 4)
    plt.axis('off')
    
    if total_samples > 0:
        non_zero_counts_all = [c for c in counts if c > 0]
        balance_ratio = min(non_zero_counts_all) / max(non_zero_counts_all) if non_zero_counts_all else 0
        
        stats_text = f"""
Dataset Statistics:
─────────────────
Total Samples: {total_samples}
Number of Classes: {len(labels)}
Classes with Data: {len(non_zero_counts_all)}
Avg Samples/Class: {total_samples/len(non_zero_counts_all) if non_zero_counts_all else 0:.1f}
Largest Class: {labels[np.argmax(counts)]} ({max(counts)} samples)
Smallest Class (non-zero): {labels[counts.index(min(non_zero_counts_all))] if non_zero_counts_all else 'N/A'} ({min(non_zero_counts_all) if non_zero_counts_all else 0} samples)
Balance Ratio: {balance_ratio:.3f}
Balance Status: {'Balanced' if balance_ratio > 0.7 else 'Imbalanced'}
        """
    else:
        stats_text = """
Dataset Statistics:
─────────────────
No data available
        """
    
    plt.text(0.1, 0.9, stats_text, transform=plt.gca().transAxes, 
             fontsize=12, verticalalignment='top', 
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Data distribution plot saved to {save_path}")

def plot_training_history(history, save_path="plots/training_history.png"):
    """Plot training history"""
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
    plt.title('Model Accuracy During Training', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot loss
    plt.subplot(2, 3, 2)
    plt.plot(epochs, train_loss, 'b-', label='Train Loss', linewidth=2, marker='o', markersize=4)
    plt.plot(epochs, val_loss, 'r-', label='Validation Loss', linewidth=2, marker='s', markersize=4)
    plt.title('Model Loss During Training', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot overfitting gap
    plt.subplot(2, 3, 3)
    acc_gap = np.array(train_acc) - np.array(val_acc)
    loss_gap = np.array(val_loss) - np.array(train_loss)
    
    plt.plot(epochs, acc_gap, 'g-', label='Accuracy Gap', linewidth=2, marker='D', markersize=4)
    plt.title('Overfitting Gap Analysis', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Gap')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Plot improvement rate
    plt.subplot(2, 3, 4)
    if len(val_acc) > 1:
        improvement_rate = np.diff(val_acc)
        plt.plot(epochs[1:], improvement_rate, 'purple', linewidth=2, marker='*', markersize=6)
        plt.title('Accuracy Improvement Rate', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Improvement Rate')
        plt.grid(True, alpha=0.3)
        plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Plot trends
    plt.subplot(2, 3, 5)
    if len(epochs) > 5:
        # Calculate moving average
        window_size = min(5, len(epochs)//2)
        train_acc_smooth = np.convolve(train_acc, np.ones(window_size)/window_size, mode='valid')
        val_acc_smooth = np.convolve(val_acc, np.ones(window_size)/window_size, mode='valid')
        smooth_epochs = epochs[window_size-1:]
        
        plt.plot(smooth_epochs, train_acc_smooth, 'b-', linewidth=3, alpha=0.7, label='Train (Smoothed)')
        plt.plot(smooth_epochs, val_acc_smooth, 'r-', linewidth=3, alpha=0.7, label='Val (Smoothed)')
        plt.title('General Accuracy Trend', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (Smoothed)')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    # Training statistics
    plt.subplot(2, 3, 6)
    plt.axis('off')
    
    best_val_acc = max(val_acc)
    best_epoch = epochs[val_acc.index(best_val_acc)]
    final_val_acc = val_acc[-1]
    
    stats_text = f"""
Training Statistics:
─────────────────
Best Validation Accuracy: {best_val_acc:.4f}
Best Epoch: {best_epoch}
Final Accuracy: {final_val_acc:.4f}
Total Epochs: {len(epochs)}
Avg Train Accuracy: {np.mean(train_acc):.4f}
Avg Validation Accuracy: {np.mean(val_acc):.4f}
Validation Std Dev: {np.std(val_acc):.4f}
    """
    
    plt.text(0.1, 0.9, stats_text, transform=plt.gca().transAxes, 
             fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Training history plot saved to {save_path}")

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
        if len(class_names) == 2:
            auc_scores = [roc_auc_score(y_true, y_prob[:, 1])]
        else:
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

def plot_confusion_matrix(y_true, y_pred, class_names, save_path="plots/confusion_matrix.png"):
    """Plot enhanced confusion matrix"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(15, 12))
    
    # Original confusion matrix
    plt.subplot(2, 2, 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Sample Count'})
    plt.title('Confusion Matrix (Actual Count)', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    
    # Normalized confusion matrix
    plt.subplot(2, 2, 2)
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Reds',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Ratio'})
    plt.title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    
    # Plot accuracy per class
    plt.subplot(2, 2, 3)
    class_accuracy = cm.diagonal() / cm.sum(axis=1)
    bars = plt.bar(class_names, class_accuracy, color=plt.cm.viridis(np.linspace(0, 1, len(class_names))))
    plt.title('Accuracy per Class', fontsize=14, fontweight='bold')
    plt.xlabel('Class')
    plt.ylabel('Accuracy')
    plt.xticks(rotation=45)
    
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
Confusion Matrix Statistics:
─────────────────────────
Total Samples: {total_samples}
Correct Predictions: {correct_predictions}
Overall Accuracy: {overall_accuracy:.4f}

Accuracy per Class:
"""
    
    for i, class_name in enumerate(class_names):
        class_acc = class_accuracy[i]
        stats_text += f"{class_name}: {class_acc:.3f}\n"
    
    plt.text(0.1, 0.9, stats_text, transform=plt.gca().transAxes, 
             fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Confusion matrix plot saved to {save_path}")

def plot_performance_metrics(metrics, class_names, save_path="plots/performance_metrics.png"):
    """Plot all performance metrics"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.figure(figsize=(20, 12))
    
    # Plot Precision, Recall, Specificity, F1-Score
    plt.subplot(2, 4, 1)
    x = np.arange(len(class_names))
    width = 0.2
    
    plt.bar(x - 1.5*width, metrics['precision'], width, label='Precision', alpha=0.8)
    plt.bar(x - 0.5*width, metrics['recall'], width, label='Recall (Sensitivity)', alpha=0.8)
    plt.bar(x + 0.5*width, metrics['specificity'], width, label='Specificity', alpha=0.8)
    plt.bar(x + 1.5*width, metrics['f1'], width, label='F1-Score', alpha=0.8)
    
    plt.title('Performance Metrics per Class', fontsize=14, fontweight='bold')
    plt.xlabel('Class')
    plt.ylabel('Value')
    plt.xticks(x, class_names, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot AUC
    plt.subplot(2, 4, 2)
    bars = plt.bar(class_names, metrics['auc'], color=plt.cm.plasma(np.linspace(0, 1, len(class_names))))
    plt.title('Area Under Curve (AUC)', fontsize=14, fontweight='bold')
    plt.xlabel('Class')
    plt.ylabel('AUC')
    plt.xticks(rotation=45)
    
    for bar, auc in zip(bars, metrics['auc']):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{auc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot Support (sample count)
    plt.subplot(2, 4, 3)
    bars = plt.bar(class_names, metrics['support'], color=plt.cm.Set2(np.linspace(0, 1, len(class_names))))
    plt.title('Sample Count per Class', fontsize=14, fontweight='bold')
    plt.xlabel('Class')
    plt.ylabel('Sample Count')
    plt.xticks(rotation=45)
    
    for bar, support in zip(bars, metrics['support']):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                str(support), ha='center', va='bottom', fontweight='bold')
    
    # Compare metrics
    plt.subplot(2, 4, 4)
    avg_precision = np.mean(metrics['precision'])
    avg_recall = np.mean(metrics['recall'])
    avg_specificity = np.mean(metrics['specificity'])
    avg_f1 = np.mean(metrics['f1'])
    avg_auc = np.mean(metrics['auc'])
    
    metrics_names = ['Precision', 'Recall', 'Specificity', 'F1-Score', 'AUC']
    metrics_values = [avg_precision, avg_recall, avg_specificity, avg_f1, avg_auc]
    
    bars = plt.bar(metrics_names, metrics_values, color=plt.cm.tab10(np.linspace(0, 1, len(metrics_names))))
    plt.title('Average Metrics', fontsize=14, fontweight='bold')
    plt.ylabel('Value')
    plt.xticks(rotation=45)
    plt.ylim(0, 1)
    
    for bar, value in zip(bars, metrics_values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Heatmap for metrics
    plt.subplot(2, 4, 5)
    metrics_matrix = np.array([metrics['precision'], metrics['recall'], 
                              metrics['specificity'], metrics['f1'], metrics['auc']])
    
    sns.heatmap(metrics_matrix, annot=True, fmt='.3f', cmap='YlOrRd',
                xticklabels=class_names, 
                yticklabels=['Precision', 'Recall', 'Specificity', 'F1', 'AUC'])
    plt.title('Metrics Heatmap', fontsize=14, fontweight='bold')
    
    # Pie chart for overall accuracy
    plt.subplot(2, 4, 6)
    accuracy = metrics['accuracy']
    error_rate = 1 - accuracy
    
    plt.pie([accuracy, error_rate], labels=['Correct', 'Error'], 
            autopct='%1.2f%%', colors=['lightgreen', 'lightcoral'])
    plt.title(f'Overall Accuracy: {accuracy:.4f}', fontsize=14, fontweight='bold')
    
    # Detailed comparison plot
    plt.subplot(2, 4, 7)
    class_metrics = []
    for i in range(len(class_names)):
        class_metrics.append([
            metrics['precision'][i],
            metrics['recall'][i], 
            metrics['specificity'][i],
            metrics['f1'][i]
        ])
    
    class_metrics = np.array(class_metrics)
    x = np.arange(len(class_names))
    
    plt.plot(x, class_metrics[:, 0], 'o-', label='Precision', linewidth=2, markersize=6)
    plt.plot(x, class_metrics[:, 1], 's-', label='Recall', linewidth=2, markersize=6)
    plt.plot(x, class_metrics[:, 2], '^-', label='Specificity', linewidth=2, markersize=6)
    plt.plot(x, class_metrics[:, 3], 'D-', label='F1-Score', linewidth=2, markersize=6)
    
    plt.title('Metrics Comparison Across Classes', fontsize=14, fontweight='bold')
    plt.xlabel('Class')
    plt.ylabel('Value')
    plt.xticks(x, class_names, rotation=45)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.05)
    
    # Detailed statistics
    plt.subplot(2, 4, 8)
    plt.axis('off')
    
    stats_text = f"""
Detailed Statistics:
─────────────────
Overall Accuracy: {accuracy:.4f}

Average Metrics:
• Precision: {np.mean(metrics['precision']):.3f}
• Recall: {np.mean(metrics['recall']):.3f}
• Specificity: {np.mean(metrics['specificity']):.3f}
• F1-Score: {np.mean(metrics['f1']):.3f}
• AUC: {np.mean(metrics['auc']):.3f}

Best Class (F1):
{class_names[np.argmax(metrics['f1'])]} ({np.max(metrics['f1']):.3f})

Weakest Class (F1):
{class_names[np.argmin(metrics['f1'])]} ({np.min(metrics['f1']):.3f})
    """
    
    plt.text(0.1, 0.9, stats_text, transform=plt.gca().transAxes, 
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Performance metrics plot saved to {save_path}")

def plot_roc_curves(y_true, y_prob, class_names, save_path="plots/roc_curves.png"):
    """Plot ROC curves"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.figure(figsize=(15, 10))
    
    # ROC for multiclass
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
    plt.title('ROC Curves for Multiclass', fontsize=14, fontweight='bold')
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
    plt.title('Precision-Recall Curves', fontsize=14, fontweight='bold')
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    
    # AUC values comparison
    plt.subplot(2, 2, 3)
    auc_scores = []
    for i in range(len(class_names)):
        y_true_binary = (np.array(y_true) == i).astype(int)
        fpr, tpr, _ = roc_curve(y_true_binary, y_prob[:, i])
        auc_scores.append(auc(fpr, tpr))
    
    bars = plt.bar(class_names, auc_scores, color=plt.cm.viridis(np.linspace(0, 1, len(class_names))))
    plt.title('AUC Values Comparison', fontsize=14, fontweight='bold')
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
ROC Curves Statistics:
─────────────────────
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
    """
    
    plt.text(0.1, 0.9, stats_text, transform=plt.gca().transAxes, 
             fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"ROC curves plot saved to {save_path}")

def plot_balanced_data_analysis(train_dataset, val_dataset, full_dataset, save_path="plots/balanced_data_analysis.png"):
    """Enhanced data balance analysis"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.figure(figsize=(20, 15))
    
    # Get labels from datasets
    try:
        # Get class names
        class_names = list(full_dataset.label2idx.keys())
        
        # Extract train labels
        train_labels = []
        if hasattr(train_dataset, 'indices'):
            for idx in train_dataset.indices:
                _, label = train_dataset.dataset.samples[idx]
                train_labels.append(train_dataset.dataset.label2idx[label])
        else:
            for i in range(len(train_dataset)):
                _, label_idx = train_dataset[i]
                train_labels.append(label_idx)
        
        # Extract validation labels
        val_labels = []
        if hasattr(val_dataset, 'indices'):
            for idx in val_dataset.indices:
                _, label = val_dataset.dataset.samples[idx]
                val_labels.append(val_dataset.dataset.label2idx[label])
        else:
            for i in range(len(val_dataset)):
                _, label_idx = val_dataset[i]
                val_labels.append(label_idx)
        
        # Calculate distributions
        num_classes = len(class_names)
        train_counts = [train_labels.count(i) for i in range(num_classes)]
        val_counts = [val_labels.count(i) for i in range(num_classes)]
        total_counts = [train_counts[i] + val_counts[i] for i in range(num_classes)]
        
        # Distribution comparison
        plt.subplot(3, 4, 1)
        x = np.arange(len(class_names))
        width = 0.35
        
        bars1 = plt.bar(x - width/2, train_counts, width, label='Training', alpha=0.8, color='skyblue')
        bars2 = plt.bar(x + width/2, val_counts, width, label='Validation', alpha=0.8, color='lightcoral')
        
        plt.title('Sample Distribution: Train vs Validation', fontsize=12, fontweight='bold')
        plt.xlabel('Tumor Type')
        plt.ylabel('Sample Count')
        plt.xticks(x, class_names, rotation=45)
        plt.legend()
        
        # Add values on bars
        for bar, count in zip(bars1, train_counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    str(count), ha='center', va='bottom', fontsize=8)
        for bar, count in zip(bars2, val_counts):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    str(count), ha='center', va='bottom', fontsize=8)
        
        # Balance assessment
        plt.subplot(3, 4, 2)
        balance_ratios = []
        for i in range(num_classes):
            if max(total_counts) > 0:
                balance_ratios.append(total_counts[i] / max(total_counts))
            else:
                balance_ratios.append(0)
        
        colors = ['green' if ratio > 0.7 else 'orange' if ratio > 0.4 else 'red' for ratio in balance_ratios]
        bars = plt.bar(class_names, balance_ratios, color=colors, alpha=0.7)
        plt.title('Class Balance Assessment', fontsize=12, fontweight='bold')
        plt.ylabel('Balance Ratio')
        plt.xticks(rotation=45)
        plt.ylim(0, 1)
        plt.axhline(y=0.7, color='green', linestyle='--', alpha=0.5, label='Good Balance')
        plt.axhline(y=0.4, color='orange', linestyle='--', alpha=0.5, label='Fair Balance')
        plt.legend()
        
        for bar, ratio in zip(bars, balance_ratios):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{ratio:.2f}', ha='center', va='bottom', fontweight='bold')
        
        # Distribution differences
        plt.subplot(3, 4, 3)
        total_train = sum(train_counts) if sum(train_counts) > 0 else 1
        total_val = sum(val_counts) if sum(val_counts) > 0 else 1
        
        train_percentages = np.array(train_counts) / total_train * 100
        val_percentages = np.array(val_counts) / total_val * 100
        distribution_diff = np.abs(train_percentages - val_percentages)
        
        bars = plt.bar(class_names, distribution_diff, 
                      color=plt.cm.Reds(np.linspace(0.3, 0.9, len(class_names))))
        plt.title('Distribution Difference (Train vs Val)', fontsize=12, fontweight='bold')
        plt.ylabel('Absolute Difference (%)')
        plt.xticks(rotation=45)
        
        for bar, diff in zip(bars, distribution_diff):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{diff:.1f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')
        
        # Pie chart for overall distribution
        plt.subplot(3, 4, 4)
        if sum(total_counts) > 0:
            non_zero_classes = [(name, count) for name, count in zip(class_names, total_counts) if count > 0]
            if non_zero_classes:
                labels_nz, counts_nz = zip(*non_zero_classes)
                plt.pie(counts_nz, labels=labels_nz, autopct='%1.1f%%', startangle=90,
                        colors=plt.cm.Set3(np.linspace(0, 1, len(labels_nz))))
                plt.title('Overall Class Distribution', fontsize=12, fontweight='bold')
            else:
                plt.text(0.5, 0.5, 'No Data', ha='center', va='center', transform=plt.gca().transAxes)
                plt.title('Overall Class Distribution', fontsize=12, fontweight='bold')
        else:
            plt.text(0.5, 0.5, 'No Data', ha='center', va='center', transform=plt.gca().transAxes)
            plt.title('Overall Class Distribution', fontsize=12, fontweight='bold')
        
        # Train/Val split ratios per class
        plt.subplot(3, 4, 5)
        split_ratios = []
        for i in range(num_classes):
            total_class = train_counts[i] + val_counts[i]
            if total_class > 0:
                split_ratios.append(train_counts[i] / total_class)
            else:
                split_ratios.append(0)
        
        bars = plt.bar(class_names, split_ratios, 
                      color=plt.cm.Blues(np.linspace(0.3, 0.9, len(class_names))))
        plt.title('Train/Total Ratio per Class', fontsize=12, fontweight='bold')
        plt.ylabel('Training Ratio')
        plt.xticks(rotation=45)
        plt.ylim(0, 1)
        plt.axhline(y=0.8, color='green', linestyle='--', alpha=0.5, label='Target (80%)')
        plt.legend()
        
        for bar, ratio in zip(bars, split_ratios):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{ratio:.2f}', ha='center', va='bottom', fontweight='bold')
        
        # Balance quality metrics
        plt.subplot(3, 4, 6)
        plt.axis('off')
        
        # Calculate balance metrics
        avg_balance = np.mean(balance_ratios)
        min_balance = np.min(balance_ratios)
        max_diff = np.max(distribution_diff)
        avg_diff = np.mean(distribution_diff)
        
        balance_quality = "Excellent" if avg_balance > 0.8 and max_diff < 5 else \
                         "Good" if avg_balance > 0.6 and max_diff < 10 else \
                         "Fair" if avg_balance > 0.4 and max_diff < 15 else "Poor"
        
        stats_text = f"""
Balance Quality Assessment:
─────────────────────────
Average Balance Ratio: {avg_balance:.3f}
Minimum Balance Ratio: {min_balance:.3f}
Max Distribution Diff: {max_diff:.1f}%
Avg Distribution Diff: {avg_diff:.1f}%

Quality Rating: {balance_quality}

Recommendations:
{'[OK] Well balanced dataset' if balance_quality in ['Excellent', 'Good'] else '[!] Consider rebalancing'}
{'[OK] Stable split ratios' if max_diff < 10 else '[!] Check split strategy'}
        """
        
        plt.text(0.1, 0.9, stats_text, transform=plt.gca().transAxes, 
                 fontsize=10, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        # Data leakage risk assessment
        plt.subplot(3, 4, 7)
        plt.axis('off')
        
        # Statistical test for randomness
        from scipy.stats import chi2_contingency
        
        observed = np.array([train_counts, val_counts])
        try:
            chi2, p_value, dof, expected = chi2_contingency(observed)
            is_random = p_value > 0.05
        except:
            chi2, p_value = 0, 1
            is_random = True
        
        total_samples = sum(total_counts)
        train_ratio = sum(train_counts) / total_samples if total_samples > 0 else 0
        
        risk_level = "Low" if is_random and max_diff < 5 else \
                    "Medium" if max_diff < 10 else "High"
        
        risk_text = f"""
Data Leakage Risk Assessment:
───────────────────────────
Randomness Test:
• Chi-square: {chi2:.3f}
• p-value: {p_value:.3f}
• Result: {'Random' if is_random else 'Non-random'}

Split Quality:
• Train/Total Ratio: {train_ratio:.3f}
• Distribution Stability: {'Good' if avg_diff < 5 else 'Fair' if avg_diff < 10 else 'Poor'}

Risk Level: {risk_level}

{'[OK] Low leakage risk' if risk_level == 'Low' else '[!] Monitor for leakage' if risk_level == 'Medium' else '[WARNING] High leakage risk'}
        """
        
        plt.text(0.1, 0.9, risk_text, transform=plt.gca().transAxes, 
                 fontsize=10, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        # Sample weights visualization (if available)
        plt.subplot(3, 4, 8)
        try:
            sample_weights = full_dataset.get_class_weights()
            class_weights = []
            for i in range(num_classes):
                indices = [j for j, label in enumerate([full_dataset.label2idx[label] for _, label in full_dataset.samples]) if label == i]
                if indices:
                    class_weights.append(sample_weights[indices[0]].item())
                else:
                    class_weights.append(0)
            
            bars = plt.bar(class_names, class_weights, 
                          color=plt.cm.viridis(np.linspace(0, 1, len(class_names))))
            plt.title('Class Weights for Sampling', fontsize=12, fontweight='bold')
            plt.ylabel('Weight')
            plt.xticks(rotation=45)
            
            for bar, weight in zip(bars, class_weights):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{weight:.2f}', ha='center', va='bottom', fontweight='bold')
        except:
            plt.text(0.5, 0.5, 'Weights not available', ha='center', va='center', transform=plt.gca().transAxes)
            plt.title('Class Weights for Sampling', fontsize=12, fontweight='bold')
        
        # Comparison with ideal distribution
        plt.subplot(3, 4, 9)
        ideal_count = sum(total_counts) // num_classes if num_classes > 0 else 0
        ideal_counts = [ideal_count] * num_classes
        
        x = np.arange(len(class_names))
        width = 0.35
        
        bars1 = plt.bar(x - width/2, total_counts, width, label='Actual', alpha=0.8, color='lightblue')
        bars2 = plt.bar(x + width/2, ideal_counts, width, label='Ideal', alpha=0.8, color='lightgray')
        
        plt.title('Actual vs Ideal Distribution', fontsize=12, fontweight='bold')
        plt.xlabel('Class')
        plt.ylabel('Sample Count')
        plt.xticks(x, class_names, rotation=45)
        plt.legend()
        
        # Balanced accuracy potential
        plt.subplot(3, 4, 10)
        # Calculate potential balanced accuracy based on current distribution
        balanced_potential = []
        for i in range(num_classes):
            if total_counts[i] > 0:
                # Simulate balanced accuracy contribution
                weight = min(total_counts) / total_counts[i] if total_counts[i] > 0 else 0
                balanced_potential.append(weight)
            else:
                balanced_potential.append(0)
        
        bars = plt.bar(class_names, balanced_potential, 
                      color=plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(class_names))))
        plt.title('Balanced Accuracy Potential', fontsize=12, fontweight='bold')
        plt.ylabel('Potential Weight')
        plt.xticks(rotation=45)
        plt.ylim(0, 1)
        
        for bar, potential in zip(bars, balanced_potential):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{potential:.2f}', ha='center', va='bottom', fontweight='bold')
        
        # Final recommendations
        plt.subplot(3, 4, 11)
        plt.axis('off')
        
        recommendations = []
        if avg_balance < 0.6:
            recommendations.append("• Apply stronger balancing techniques")
        if max_diff > 10:
            recommendations.append("• Use stratified splitting")
        if min(total_counts) < 10:
            recommendations.append("• Collect more data for rare classes")
        if not is_random:
            recommendations.append("• Review data splitting methodology")
        
        if not recommendations:
            recommendations.append("• Dataset is well balanced")
            recommendations.append("• Current setup is appropriate")
        
        rec_text = f"""
Recommendations:
─────────────────
{chr(10).join(recommendations)}

Next Steps:
• Monitor training stability
• Check for overfitting patterns
• Validate on external test set
• Consider ensemble methods
        """
        
        plt.text(0.1, 0.9, rec_text, transform=plt.gca().transAxes, 
                 fontsize=10, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8))
        
        # Summary statistics
        plt.subplot(3, 4, 12)
        plt.axis('off')
        
        summary_text = f"""
Dataset Summary:
─────────────────
Total Samples: {sum(total_counts)}
Training Samples: {sum(train_counts)}
Validation Samples: {sum(val_counts)}
Number of Classes: {num_classes}

Balance Status: {balance_quality}
Risk Level: {risk_level}
Recommended Action: {'Proceed' if balance_quality in ['Excellent', 'Good'] else 'Rebalance'}
        """
        
        plt.text(0.1, 0.9, summary_text, transform=plt.gca().transAxes, 
                 fontsize=11, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='lightsteelblue', alpha=0.8))
        
    except Exception as e:
        logger.error(f"Error in balanced data analysis: {e}")
        plt.text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center', transform=plt.gca().transAxes)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Balanced data analysis plot saved to {save_path}")

def create_balanced_dataloaders(dataset, validation_split=0.2, use_stratified=True, use_weighted_sampling=True):
    """Create balanced train and validation dataloaders"""
    
    # Get labels for stratification
    labels = [dataset.label2idx[label] for _, label in dataset.samples]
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
    
    # Create dataloaders
    if use_weighted_sampling:
        # Calculate sample weights for training set
        train_labels = [labels[i] for i in train_indices]
        class_counts = Counter(train_labels)
        num_samples = len(train_labels)
        
        # Calculate weights
        weights = []
        for label in train_labels:
            weight = num_samples / (len(class_counts) * class_counts[label])
            weights.append(weight)
        
        sampler = WeightedRandomSampler(weights, len(weights), replacement=True)
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2)
    else:
        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    logger.info(f"Created balanced dataloaders: Train={len(train_subset)}, Val={len(val_subset)}")
    return train_loader, val_loader, train_subset, val_subset

def train_model():
    """Main training function with enhanced monitoring"""
    
    try:
        # Load data with balanced strategy
        logger.info("Loading balanced dataset...")
        full_dataset = BalancedSyntheticPatientDataset(
            DATA_DIR, 
            sequence_length=SEQUENCE_LENGTH, 
            image_size=IMAGE_SIZE,
            balance_strategy='oversample',  # تغيير إلى oversample للحصول على بيانات أكثر
            min_samples_per_class=70  # زيادة أكبر للحد الأدنى
        )
        
        # Create balanced dataloaders
        train_loader, val_loader, train_dataset, val_dataset = create_balanced_dataloaders(
            full_dataset, 
            validation_split=VALIDATION_SPLIT,
            use_stratified=True,
            use_weighted_sampling=True
        )
        
        num_classes = len(full_dataset.label2idx)
        logger.info(f"Number of classes: {num_classes}")
        logger.info(f"Train samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
        
        # Plot data distribution
        plot_data_distribution(full_dataset)
        plot_balanced_data_analysis(train_dataset, val_dataset, full_dataset)
        
        # Setup model
        logger.info("Initializing model...")
        model = CRNNModel(num_classes=num_classes).to(DEVICE)
        
        # Use class weights for loss function
        train_labels = []
        for idx in train_dataset.indices:
            _, label = full_dataset.samples[idx]
            train_labels.append(full_dataset.label2idx[label])
        
        unique_labels = np.array(sorted(list(set(train_labels))))
        train_labels = np.array(train_labels)
        class_weights = compute_class_weight('balanced', classes=unique_labels, y=train_labels)
        class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
        
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=0.1)  # إضافة Label Smoothing
        optimizer = optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)  # تحسين optimizer
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)  # scheduler محسن
        
        # Setup Early Stopping
        early_stopping = EarlyStopping(patience=EARLY_STOPPING_PATIENCE, min_delta=MIN_DELTA)
        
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
            logger.info(f"[INFO] Existing checkpoint found but will be overwritten")
        else:
            logger.info("[NEW] Starting new training")
        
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
        logger.info("Starting training...")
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
                
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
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
            scheduler.step()  # تغيير للـ scheduler الجديد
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
            
            # 3. Exploding or NaN loss
            elif not np.isfinite(avg_val_loss) or avg_val_loss > 1000:
                stop_training = True
                stop_reason = f"[ERROR] Training stopped (unstable loss: {avg_val_loss})"
            
            # 4. Learning rate too small
            elif current_lr < 1e-8:
                stop_training = True
                stop_reason = f"[STOP] Training stopped (learning rate too small: {current_lr:.2e})"
            
            if stop_training:
                logger.info(stop_reason)
                break
        
        # Plot training history
        plot_training_history(training_history)
        
        logger.info(f"[COMPLETE] Training completed. Best validation accuracy: {best_accuracy*100:.2f}%")
        return model, training_history, val_dataset, full_dataset
        
    except Exception as e:
        logger.error(f"Critical error in training: {e}")
        raise

def evaluate_model(model, val_dataset, full_dataset):
    """Evaluate model with all plots"""
    logger.info("Evaluating model...")
    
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
    print("\n📊 Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    
    print("\n🧩 Confusion Matrix:")
    print(confusion_matrix(all_labels, all_preds))
    
    # Generate all plots
    plot_confusion_matrix(all_labels, all_preds, class_names)
    plot_performance_metrics(metrics, class_names)
    plot_roc_curves(all_labels, all_probs, class_names)
    
    return all_preds, all_labels, all_probs, metrics

if __name__ == "__main__":
    try:
        logger.info(f"Using device: {DEVICE}")
        logger.info(f"PyTorch version: {torch.__version__}")
        
        # Create plots directory
        os.makedirs("plots", exist_ok=True)
        
        # Training
        model, history, val_dataset, full_dataset = train_model()
        
        # Evaluation with all plots
        all_preds, all_labels, all_probs, metrics = evaluate_model(model, val_dataset, full_dataset)
        
        # Print final summary
        logger.info("[SUCCESS] Process completed successfully!")
        logger.info(f"[RESULTS] Final Results Summary:")
        logger.info(f"   Overall Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"   Average Precision: {np.mean(metrics['precision']):.4f}")
        logger.info(f"   Average Recall (Sensitivity): {np.mean(metrics['recall']):.4f}")
        logger.info(f"   Average Specificity: {np.mean(metrics['specificity']):.4f}")
        logger.info(f"   Average F1-Score: {np.mean(metrics['f1']):.4f}")
        logger.info(f"   Average AUC: {np.mean(metrics['auc']):.4f}")
        
        logger.info(f"[FILES] All plots saved in 'plots/' directory:")
        logger.info(f"   - data_distribution.png")
        logger.info(f"   - training_history.png")
        logger.info(f"   - confusion_matrix.png")
        logger.info(f"   - performance_metrics.png")
        logger.info(f"   - roc_curves.png")
        logger.info(f"   - balanced_data_analysis.png")
        
    except KeyboardInterrupt:
        logger.info("[INTERRUPT] Training interrupted by user")
    except Exception as e:
        logger.error(f"[ERROR] Fatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)