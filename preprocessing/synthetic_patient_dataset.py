# ✅ كود متكامل لـ CRNN-GRU مع Oversampling و Weighted Loss
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SyntheticPatientDataset(Dataset):
    def __init__(self, root_dir, sequence_length=10, image_size=128, transform=None):
        self.root_dir = Path(root_dir)
        self.sequence_length = sequence_length
        self.image_size = image_size
        self.transform = transform if transform else self._default_transforms()

        self.samples = []
        self.label2idx = {}
        self.idx2label = {}

        labels = sorted(os.listdir(self.root_dir))
        for idx, label in enumerate(labels):
            self.label2idx[label] = idx
            self.idx2label[idx] = label
            label_dir = self.root_dir / label
            for patient_folder in os.listdir(label_dir):
                patient_path = label_dir / patient_folder
                if patient_path.is_dir():
                    self.samples.append((patient_path, label))

        # --- Oversampling لفئة notumor ---
        notumor_label = 'notumor'
        augmentation_factor = 3
        augmented_samples = []
        for path, label in self.samples:
            if label == notumor_label:
                augmented_samples.extend([(path, label)] * (augmentation_factor - 1))
        self.samples.extend(augmented_samples)
        logger.info(f"Oversampling applied: Added {len(augmented_samples)} extra samples for '{notumor_label}'")

    def _default_transforms(self):
        return transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        patient_path, label = self.samples[idx]
        image_files = sorted([f for f in os.listdir(patient_path) if f.endswith(('png', 'jpg', 'jpeg'))])[:self.sequence_length]
        images = []
        for img_file in image_files:
            img = Image.open(patient_path / img_file).convert("L")
            images.append(self.transform(img))
        while len(images) < self.sequence_length:
            images.append(images[-1].clone())
        image_sequence = torch.stack(images)
        return image_sequence, self.label2idx[label]

def compute_weighted_loss(full_dataset, device):
    labels = [full_dataset.label2idx[label] for _, label in full_dataset.samples]
    classes = np.unique(labels)
    class_weights = compute_class_weight(class_weight='balanced', classes=classes, y=labels)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    logger.info(f"Class weights: {dict(zip(full_dataset.idx2label.values(), class_weights.round(3)))}")
    return nn.CrossEntropyLoss(weight=class_weights_tensor)

def train_model(model, train_loader, val_loader, full_dataset, num_epochs=30, lr=1e-4):
    criterion = compute_weighted_loss(full_dataset, DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        model.train()
        train_loss, correct, total = 0, 0, 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        acc = 100. * correct / total
        logger.info(f"Epoch {epoch+1}/{num_epochs} - Loss: {train_loss/len(train_loader):.4f} - Accuracy: {acc:.2f}%")

    logger.info("✅ Training complete")
