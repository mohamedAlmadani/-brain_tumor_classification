import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from preprocessing.synthetic_patient_dataset import SyntheticPatientDataset

# إعدادات
SPLIT = "train"  # يمكن تغييره إلى "val" أو "test"
BATCH_SIZE = 2
IMAGE_SIZE = 128
SEQUENCE_LENGTH = 10

# المسار إلى بيانات المرضى الاصطناعيين
ROOT_DIR = f"data/processed/patient_sequences/{SPLIT}"

# تحميل البيانات
dataset = SyntheticPatientDataset(
    root_dir=ROOT_DIR,
    image_size=IMAGE_SIZE,
    sequence_length=SEQUENCE_LENGTH
)

# DataLoader
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# عرض دفعة واحدة من البيانات
for batch_idx, (image_seq, labels) in enumerate(loader):
    print(f"\n📦 Batch {batch_idx + 1}")
    print(f"Image sequence shape: {image_seq.shape}")  # (B, T, C, H, W)
    print(f"Labels: {labels}")
    
    # عرض الصور لأول مريض في الدفعة
    fig, axes = plt.subplots(1, SEQUENCE_LENGTH, figsize=(20, 4))
    for t in range(SEQUENCE_LENGTH):
        axes[t].imshow(image_seq[0][t].squeeze(0), cmap='gray')
        axes[t].axis('off')
        axes[t].set_title(f"T{t+1}")
    plt.suptitle(f"Label: {labels[0].item()}")
    plt.tight_layout()
    plt.show()
    
    break  # فقط أول دفعة
