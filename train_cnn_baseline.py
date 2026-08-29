# ========================= train_cnn_baseline.py =========================
import os, sys, time, logging, random, csv
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset, WeightedRandomSampler
from torchvision import transforms
from PIL import Image

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    confusion_matrix, classification_report, precision_recall_fscore_support,
    roc_curve, auc, precision_recall_curve
)

# ---------------------- إعدادات عامة ----------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("cnn_baseline")

ROOT_DIR = "data/processed/patient_sequences_clean"   # الجذر الذي يحتوي train / val / test (نظيف)
TRAIN_DIR = f"{ROOT_DIR}/train"
VAL_DIR   = f"{ROOT_DIR}/val"
TEST_DIR  = f"{ROOT_DIR}/test"

IMAGE_SIZE = 128
# لو GPU متاح نخلي batch أكبر
BATCH_SIZE = 64 if torch.cuda.is_available() else 32
NUM_EPOCHS = 80
VAL_RATIO  = 0.15          # (لن نستخدم تقسيم داخلي هنا لأن لدينا val على القرص، يظل احتياطي)
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4        # L2 regularization
CHECKPOINT_PATH = "cnn_baseline_model_checkpoint.pth"
PLOTS_DIR = "plots"

EARLY_STOPPING_PATIENCE = 10
MIN_DELTA = 0.002

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
plt.style.use('default'); sns.set_palette("husl")
os.makedirs(PLOTS_DIR, exist_ok=True)

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
set_seed(42)

# ---------------------- فحص التسريب (على المجلدات) ----------------------
def _collect_patients(split_dir: Path, use_class_in_id: bool = False) -> set:
    ids = set()
    if not split_dir.exists(): return ids
    for cls_dir in sorted([d for d in split_dir.iterdir() if d.is_dir()]):
        for p_dir in sorted([d for d in cls_dir.iterdir() if d.is_dir()]):
            pid = f"{cls_dir.name}__{p_dir.name}" if use_class_in_id else p_dir.name
            ids.add(pid)
    return ids

def leakage_check_patient_level(root_dir: str, use_class_in_id: bool = False):
    root = Path(root_dir)
    train_ids = _collect_patients(root / "train", use_class_in_id)
    val_ids   = _collect_patients(root / "val",   use_class_in_id)
    test_ids  = _collect_patients(root / "test",  use_class_in_id)

    def inter(a, b): return len(a & b)

    print("\n[LEAKAGE CHECK — patient level]")
    print(f"#Patients TRAIN: {len(train_ids)}")
    if val_ids: print(f"#Patients VAL:   {len(val_ids)}")
    print(f"#Patients TEST:  {len(test_ids)}")

    ab = inter(train_ids, val_ids) if val_ids else 0
    ac = inter(train_ids, test_ids)
    bc = inter(val_ids,  test_ids) if val_ids else 0

    print(f"|Train ∩ Val|  = {ab}")
    print(f"|Train ∩ Test| = {ac}")
    if val_ids: print(f"|Val ∩ Test|   = {bc}")

    leaked = (ab>0) or (ac>0) or (bc>0)
    if leaked:
        if ab>0 and val_ids: print("  → Examples Train/Val:", list(sorted(train_ids & val_ids))[:5])
        if ac>0:             print("  → Examples Train/Test:", list(sorted(train_ids & test_ids))[:5])
        if bc>0 and val_ids: print("  → Examples Val/Test:", list(sorted(val_ids & test_ids))[:5])
        raise RuntimeError("⚠️ Data leakage detected at PATIENT level — fix your splits.")
    else:
        print("✅ No patient-level leakage between splits.")

# ---------------------- Dataset per-slice ----------------------
class CNNPerSliceDataset(Dataset):
    """
    يتوقع بنية: root/<class>/<patient>/*.png|*.jpg
    يعيد كل شريحة كعينة مستقلة (Per-slice).
    """
    def __init__(self, root_dir, image_size=128, max_slices_per_patient=10, transform=None):
        self.root_dir = Path(root_dir)
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Directory not found: {self.root_dir}")

        self.image_size = image_size
        self.max_slices_per_patient = max_slices_per_patient
        self.transform = transform if transform else transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

        self.samples = []         # (path, label_idx)
        self.patient_ids = []     # موازية لـ samples
        self.label2idx = {}
        self.idx2label = {}

        labels = sorted([d for d in os.listdir(self.root_dir) if (self.root_dir/d).is_dir()])
        if not labels: raise ValueError(f"No class folders under {self.root_dir}")

        for idx, label in enumerate(labels):
            self.label2idx[label] = idx; self.idx2label[idx] = label
            class_dir = self.root_dir / label
            for patient in sorted(os.listdir(class_dir)):
                p_dir = class_dir / patient
                if not p_dir.is_dir(): continue
                imgs = sorted([f for f in os.listdir(p_dir) if f.lower().endswith((".png",".jpg",".jpeg"))])
                if len(imgs)==0: continue
                # تقليل الشرائح لكل مريض (منتقاة بالتباعد)
                if len(imgs) > self.max_slices_per_patient:
                    step = max(1, len(imgs)//self.max_slices_per_patient)
                    imgs = imgs[::step][:self.max_slices_per_patient]
                for f in imgs:
                    self.samples.append((p_dir/f, idx))
                    self.patient_ids.append(patient)

        if not self.samples: raise ValueError("No images found.")
        self._log_class_counts()

    def _log_class_counts(self):
        counts = Counter([lbl for _, lbl in self.samples])
        total  = len(self.samples)
        txt = " | ".join([f"{self.idx2label[i]}={counts.get(i,0)} ({counts.get(i,0)/total*100:.1f}%)"
                          for i in range(len(self.idx2label))])
        logger.info(f"{self.root_dir.name}: {len(self.samples)} slices | classes={len(self.label2idx)}")
        logger.info(f"Class distribution: {txt}")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("L")
        img = self.transform(img)
        return img, label

# ---------------------- Augment/Eval Transforms ----------------------
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

# ---------------------- Split/Dataloaders ----------------------
def patient_level_split(dataset: CNNPerSliceDataset, val_ratio=0.15):
    indices = np.arange(len(dataset))
    groups  = np.array(dataset.patient_ids)
    gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=42)
    train_idx, val_idx = next(gss.split(indices, groups=groups))
    # تأكيد عدم التسريب
    tr_p = set(groups[train_idx]); va_p = set(groups[val_idx])
    overlap = tr_p & va_p
    assert len(overlap)==0, f"[LEAKAGE] Overlap between internal train/val: {list(sorted(overlap))[:5]}"
    return train_idx, val_idx

def make_loader(subset, shuffle=False, sampler=None):
    return DataLoader(subset, batch_size=BATCH_SIZE, shuffle=(sampler is None and shuffle),
                      sampler=sampler, num_workers=2, pin_memory=torch.cuda.is_available())

# ---------------------- Helpers: counts/plots ----------------------
def count_by_class(subset: Subset, base_ds: CNNPerSliceDataset):
    idxs = subset.indices
    counts = Counter(base_ds.samples[i][1] for i in idxs)
    labels = [base_ds.idx2label[i] for i in range(len(base_ds.idx2label))]
    return labels, np.array([counts.get(i,0) for i in range(len(labels))])

def count_by_class_full(ds: CNNPerSliceDataset):
    counts = Counter(lbl for _, lbl in ds.samples)
    labels = [ds.idx2label[i] for i in range(len(ds.idx2label))]
    return labels, np.array([counts.get(i,0) for i in range(len(labels))])

def plot_counts_side_by_side(train_labels, train_counts, test_labels, test_counts, save_path):
    os.makedirs(Path(save_path).parent, exist_ok=True)
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.bar(train_labels, train_counts); plt.title("Number of TRAIN images per class"); plt.xticks(rotation=20); plt.ylabel("Count")
    for x,v in zip(range(len(train_labels)), train_counts): plt.text(x, v+1, str(int(v)), ha='center')
    plt.subplot(1,2,2)
    plt.bar(test_labels, test_counts, color='orange'); plt.title("Number of TEST images per class"); plt.xticks(rotation=20); plt.ylabel("Count")
    for x,v in zip(range(len(test_labels)), test_counts): plt.text(x, v+1, str(int(v)), ha='center')
    plt.tight_layout(); plt.savefig(save_path, dpi=300); plt.close()
    logger.info(f"Saved: {save_path}")

def plot_counts_grouped(train_labels, train_counts, test_labels, test_counts, save_path):
    os.makedirs(Path(save_path).parent, exist_ok=True)
    # توحيد الفئات
    all_labels = sorted(set(train_labels) | set(test_labels))
    tr_map = {l:int(c) for l,c in zip(train_labels, train_counts)}
    te_map = {l:int(c) for l,c in zip(test_labels, test_counts)}
    tr_vals = [tr_map.get(l,0) for l in all_labels]
    te_vals = [te_map.get(l,0) for l in all_labels]
    x = np.arange(len(all_labels)); w = 0.38
    plt.figure(figsize=(12,6))
    b1 = plt.bar(x-w/2, tr_vals, w, label="Train")
    b2 = plt.bar(x+w/2, te_vals, w, label="Test", color="orange")
    plt.xticks(x, all_labels, rotation=20); plt.ylabel("Number of images"); plt.title("Number of Images per Class (Train vs Test)"); plt.legend()
    for b in list(b1)+list(b2):
        h=b.get_height(); plt.text(b.get_x()+b.get_width()/2, h+max(tr_vals+te_vals)*0.01, str(int(h)), ha='center')
    plt.tight_layout(); plt.savefig(save_path, dpi=300); plt.close()
    logger.info(f"Saved: {save_path}")

def class_and_sample_weights(train_subset: Subset, base_ds: CNNPerSliceDataset):
    """ يُعيد:
        - class_counts: عدد العينات بكل فئة في Train
        - class_weights: وزن كل فئة = 1/count
        - sample_weights: وزن لكل عينة لاستخدام WeightedRandomSampler
    """
    idxs = train_subset.indices
    labels = [base_ds.samples[i][1] for i in idxs]
    counts = Counter(labels)
    num_classes = len(base_ds.idx2label)
    class_weights = np.zeros(num_classes, dtype=np.float32)
    for c in range(num_classes):
        class_weights[c] = 1.0 / max(1, counts.get(c, 0))
    sample_weights = np.array([class_weights[l] for l in labels], dtype=np.float32)
    sample_weights = sample_weights / sample_weights.mean()
    return counts, class_weights, sample_weights

# ---------------------- Model (CNN بسيط) ----------------------
class CNNBaselineModel(nn.Module):
    def __init__(self, num_classes=4, dropout_rate=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1,16,3,padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Dropout2d(dropout_rate*0.5),
            nn.Conv2d(16,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Dropout2d(dropout_rate*0.5),
            nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2), nn.Dropout2d(dropout_rate)
        )
        feat = 64*(IMAGE_SIZE//8)*(IMAGE_SIZE//8)
        self.classifier = nn.Sequential(
            nn.Linear(feat,256), nn.ReLU(inplace=True), nn.Dropout(dropout_rate),
            nn.Linear(256,num_classes)
        )
    def forward(self,x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

# ---------------------- Training / EarlyStopping ----------------------
class EarlyStopping:
    def __init__(self, patience=EARLY_STOPPING_PATIENCE, min_delta=MIN_DELTA):
        self.patience = patience; self.min_delta = min_delta
        self.best = -1e9; self.counter = 0
    def step(self, metric):
        improved = metric > self.best + self.min_delta
        if improved: self.best = metric; self.counter = 0
        else:        self.counter += 1
        return (not improved) and (self.counter >= self.patience)

def train(model, train_loader, val_loader, epochs=NUM_EPOCHS, lr=LEARNING_RATE, class_weights_tensor=None):
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)
    es = EarlyStopping()

    hist = {"epochs":[], "train_loss":[], "val_loss":[], "train_acc":[], "val_acc":[]}
    best_val = 0.0
    for epoch in range(1, epochs+1):
        t0=time.time()
        # Train
        model.train(); tr_loss=0; tr_correct=0; tr_total=0
        for x,y in train_loader:
            x,y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x); loss = criterion(out,y)
            loss.backward(); optimizer.step()
            tr_loss += loss.item()*x.size(0)
            tr_correct += (out.argmax(1)==y).sum().item()
            tr_total += y.size(0)
        tr_loss /= max(1,tr_total); tr_acc = tr_correct/max(1,tr_total)

        # Val
        model.eval(); va_loss=0; va_correct=0; va_total=0
        with torch.no_grad():
            for x,y in val_loader:
                x,y = x.to(DEVICE), y.to(DEVICE)
                out = model(x); loss = criterion(out,y)
                va_loss += loss.item()*x.size(0)
                va_correct += (out.argmax(1)==y).sum().item()
                va_total += y.size(0)
        va_loss /= max(1,va_total); va_acc = va_correct/max(1,va_total)

        hist["epochs"].append(epoch); hist["train_loss"].append(tr_loss); hist["val_loss"].append(va_loss)
        hist["train_acc"].append(tr_acc); hist["val_acc"].append(va_acc)

        logger.info(f"Epoch {epoch:02d}/{epochs} | Train loss {tr_loss:.4f} acc {tr_acc:.4f} | Val loss {va_loss:.4f} acc {va_acc:.4f} | {time.time()-t0:.1f}s")

        if va_acc > best_val:
            best_val = va_acc
            torch.save(model.state_dict(), CHECKPOINT_PATH)

        if es.step(va_acc):
            logger.info(f"Early stopping at epoch {epoch}. Best val acc={best_val:.4f}")
            break

        scheduler.step()

    # استرجاع أفضل وزن
    if Path(CHECKPOINT_PATH).exists():
        model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    return hist

# ---------------------- Metrics & Plots ----------------------
def calc_metrics(y_true, y_pred, y_prob, class_names):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    # specificity
    spec=[]
    for i in range(len(class_names)):
        tn = cm.sum() - (cm[i,:].sum() + cm[:,i].sum() - cm[i,i])
        fp = cm[:,i].sum() - cm[i,i]
        spec.append( tn/(tn+fp) if (tn+fp)>0 else 0.0 )
    # AUC one-vs-rest
    aucs=[]
    y_true_arr = np.array(y_true)
    for i in range(len(class_names)):
        y_bin = (y_true_arr==i).astype(int)
        fpr,tpr,_ = roc_curve(y_bin, y_prob[:,i])
        aucs.append( auc(fpr,tpr) )
    acc = (np.array(y_true)==np.array(y_pred)).mean()
    return {"cm":cm, "precision":np.array(precision), "recall":np.array(recall),
            "specificity":np.array(spec), "f1":np.array(f1), "support":np.array(support),
            "auc":np.array(aucs), "accuracy":acc}

def plot_training_history(hist, save_path=f"{PLOTS_DIR}/training_history.png"):
    os.makedirs(Path(save_path).parent, exist_ok=True)
    ep = hist["epochs"]
    plt.figure(figsize=(15,10))
    plt.subplot(2,3,1); plt.plot(ep, hist["train_acc"], 'b-o', label="Train Acc"); plt.plot(ep, hist["val_acc"], 'r-s', label="Val Acc"); plt.legend(); plt.title("Accuracy"); plt.grid(alpha=.3)
    plt.subplot(2,3,2); plt.plot(ep, hist["train_loss"], 'b-o', label="Train Loss"); plt.plot(ep, hist["val_loss"], 'r-s', label="Val Loss"); plt.legend(); plt.title("Loss"); plt.grid(alpha=.3)
    plt.subplot(2,3,3); gap=np.array(hist["train_acc"])-np.array(hist["val_acc"]); plt.plot(ep, gap, 'g-D'); plt.axhline(0, ls='--', c='k', alpha=.4); plt.title("Overfitting gap"); plt.grid(alpha=.3)
    plt.subplot(2,3,4); plt.plot(ep, hist["val_acc"], 'm-*'); plt.title("Val Acc trend"); plt.grid(alpha=.3)
    plt.subplot(2,3,5); plt.plot(ep, hist["val_loss"], 'm-*'); plt.title("Val Loss trend"); plt.grid(alpha=.3)
    plt.subplot(2,3,6); plt.axis('off'); plt.text(.02,.95,f"Best Val Acc: {max(hist['val_acc']):.4f}\nEpochs: {len(ep)}", fontsize=12, va='top')
    plt.tight_layout(); plt.savefig(save_path, dpi=300); plt.close(); logger.info(f"Saved: {save_path}")

def plot_confusion(cm, class_names, save_path=f"{PLOTS_DIR}/confusion_matrix.png"):
    os.makedirs(Path(save_path).parent, exist_ok=True)
    cm_norm = cm.astype(float)/cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(14,10))
    plt.subplot(1,2,1); sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names); plt.title("Confusion Matrix (Count)"); plt.xlabel("Predicted"); plt.ylabel("True")
    plt.subplot(1,2,2); sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Reds', xticklabels=class_names, yticklabels=class_names); plt.title("Confusion Matrix (Normalized)"); plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout(); plt.savefig(save_path, dpi=300); plt.close(); logger.info(f"Saved: {save_path}")

def plot_performance(m, class_names, save_path=f"{PLOTS_DIR}/performance_metrics.png"):
    os.makedirs(Path(save_path).parent, exist_ok=True)
    plt.figure(figsize=(18,10))
    x=np.arange(len(class_names)); w=0.18
    plt.subplot(2,3,1)
    plt.bar(x-1.5*w, m['precision'], w, label='Precision'); plt.bar(x-0.5*w, m['recall'], w, label='Recall'); plt.bar(x+0.5*w, m['specificity'], w, label='Specificity'); plt.bar(x+1.5*w, m['f1'], w, label='F1'); plt.xticks(x,class_names, rotation=30); plt.ylim(0,1.05); plt.legend(); plt.title("Per-class metrics")
    plt.subplot(2,3,2); plt.bar(class_names, m['auc']); plt.ylim(0,1.0); plt.title("Per-class ROC AUC")
    plt.subplot(2,3,3); plt.bar(class_names, m['support']); plt.title("Support (samples)")
    plt.subplot(2,3,4); av=[m['precision'].mean(), m['recall'].mean(), m['specificity'].mean(), m['f1'].mean(), m['auc'].mean()]
    plt.bar(['Prec','Rec','Spec','F1','AUC'], av); plt.ylim(0,1.05); plt.title("Averages")
    plt.subplot(2,3,5); plt.axis('off'); txt=(f"Overall Accuracy: {m['accuracy']:.4f}\n\n"
        f"Best class (F1): {class_names[int(np.argmax(m['f1']))]} = {m['f1'].max():.3f}\n"
        f"Worst class (F1): {class_names[int(np.argmin(m['f1']))]} = {m['f1'].min():.3f}")
    plt.text(.02,.95,txt, va='top', fontsize=12)
    plt.tight_layout(); plt.savefig(save_path, dpi=300); plt.close(); logger.info(f"Saved: {save_path}")

def plot_roc_pr(y_true, y_prob, class_names, save_path=f"{PLOTS_DIR}/roc_pr_curves.png"):
    os.makedirs(Path(save_path).parent, exist_ok=True)
    y_true=np.array(y_true); y_prob=np.array(y_prob)
    plt.figure(figsize=(16,10))
    # ROC
    plt.subplot(2,2,1)
    for i,name in enumerate(class_names):
        y_bin=(y_true==i).astype(int)
        fpr,tpr,_=roc_curve(y_bin, y_prob[:,i]); roc_auc=auc(fpr,tpr)
        plt.plot(fpr,tpr, label=f"{name} (AUC={roc_auc:.3f})")
    plt.plot([0,1],[0,1],'k--'); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC (one-vs-rest)"); plt.legend(loc='lower right')
    # PR
    plt.subplot(2,2,2)
    for i,name in enumerate(class_names):
        y_bin=(y_true==i).astype(int)
        prec,rec,_=precision_recall_curve(y_bin, y_prob[:,i]); pr_auc=auc(rec,prec)
        plt.plot(rec,prec,label=f"{name} (AUC={pr_auc:.3f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("Precision-Recall"); plt.legend(loc='lower left')
    # AUC bars
    plt.subplot(2,2,3)
    aucs=[]
    for i in range(len(class_names)):
        y_bin=(y_true==i).astype(int); fpr,tpr,_=roc_curve(y_bin, y_prob[:,i]); aucs.append(auc(fpr,tpr))
    plt.bar(class_names, aucs); plt.ylim(0,1.0); plt.title("ROC AUC by class")
    plt.tight_layout(); plt.savefig(save_path, dpi=300); plt.close(); logger.info(f"Saved: {save_path}")

# ---------------------- MAIN ----------------------
def main():
    logger.info(f"Using device: {DEVICE}")
    # 1) فحص التسريب على المجلدات
    leakage_check_patient_level(ROOT_DIR, use_class_in_id=False)

    # 2) تحميل الداتا
    ds_train_full_eval = CNNPerSliceDataset(TRAIN_DIR, image_size=IMAGE_SIZE, max_slices_per_patient=10, transform=EVAL_TRANSFORM)
    ds_val_eval        = CNNPerSliceDataset(VAL_DIR,   image_size=IMAGE_SIZE, max_slices_per_patient=10, transform=EVAL_TRANSFORM)
    ds_test_eval       = CNNPerSliceDataset(TEST_DIR,  image_size=IMAGE_SIZE, max_slices_per_patient=10, transform=EVAL_TRANSFORM)

    # نسخة للـ TRAIN فقط مع Augment (نفس الهيكل)
    ds_train_full_aug  = CNNPerSliceDataset(TRAIN_DIR, image_size=IMAGE_SIZE, max_slices_per_patient=10, transform=TRAIN_TRANSFORM)

    # بما أن لدينا val على القرص، لن نقسم داخليًا
    tr_idx = np.arange(len(ds_train_full_eval))
    va_idx = np.arange(len(ds_val_eval))

    ds_train = Subset(ds_train_full_aug,  tr_idx)   # Aug
    ds_val   = Subset(ds_val_eval,        va_idx)   # Eval
    ds_test  = ds_test_eval                            # Eval

    # 3) أوزان الفئات + WeightedRandomSampler
    train_counts, class_w, sample_w = class_and_sample_weights(Subset(ds_train_full_eval, tr_idx), ds_train_full_eval)
    logger.info("Train class counts: " + ", ".join([f"{ds_train_full_eval.idx2label[i]}={train_counts.get(i,0)}" for i in range(len(ds_train_full_eval.idx2label))]))
    class_weights_tensor = torch.tensor(class_w, dtype=torch.float32, device=DEVICE)

    sampler = WeightedRandomSampler(weights=torch.tensor(sample_w, dtype=torch.double),
                                    num_samples=len(sample_w), replacement=True)

    # 4) DataLoaders
    train_loader = make_loader(ds_train, sampler=sampler)
    val_loader   = make_loader(ds_val,   shuffle=False)
    test_loader  = DataLoader(ds_test, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=torch.cuda.is_available())

    # 5) عدّ الصور ورسم التوزيع (Train/Test + Grouped + CSV)
    tr_labels, tr_counts = count_by_class(Subset(ds_train_full_eval, tr_idx), ds_train_full_eval)
    te_labels, te_counts = count_by_class_full(ds_test)
    plot_counts_side_by_side(tr_labels, tr_counts, te_labels, te_counts, f"{PLOTS_DIR}/image_counts_train_test.png")
    plot_counts_grouped(tr_labels, tr_counts, te_labels, te_counts, f"{PLOTS_DIR}/image_counts_grouped.png")

    with open(f"{PLOTS_DIR}/image_counts_train_test.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["class","train_count","test_count"])
        all_labels = sorted(set(tr_labels)|set(te_labels))
        tr_map = dict(zip(tr_labels, tr_counts)); te_map = dict(zip(te_labels, te_counts))
        for lbl in all_labels:
            w.writerow([lbl, int(tr_map.get(lbl,0)), int(te_map.get(lbl,0))])

    # 6) نموذج + تدريب
    num_classes = len(ds_train_full_eval.label2idx)
    model = CNNBaselineModel(num_classes=num_classes).to(DEVICE)
    history = train(model, train_loader, val_loader, epochs=NUM_EPOCHS, lr=LEARNING_RATE,
                    class_weights_tensor=class_weights_tensor)
    plot_training_history(history, f"{PLOTS_DIR}/training_history.png")

    # 7) تقييم نهائي على TEST + الرسومات
    class_names = [ds_test.idx2label[i] for i in range(len(ds_test.idx2label))]
    model.eval(); y_true=[]; y_pred=[]; y_prob=[]
    with torch.no_grad():
        for x,y in test_loader:
            x = x.to(DEVICE); out = model(x)
            prob = torch.softmax(out, dim=1).cpu().numpy()
            y_prob.append(prob); y_true.extend(y.numpy()); y_pred.extend(out.argmax(1).cpu().numpy())
    y_prob = np.vstack(y_prob)

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion(cm, class_names, f"{PLOTS_DIR}/confusion_matrix.png")
    metrics = calc_metrics(y_true, y_pred, y_prob, class_names)
    plot_performance(metrics, class_names, f"{PLOTS_DIR}/performance_metrics.png")
    plot_roc_pr(y_true, y_prob, class_names, f"{PLOTS_DIR}/roc_pr_curves.png")

    print("\nClassification report (TEST):")
    print(classification_report(y_true, y_pred, target_names=class_names))
    logger.info(f"Overall TEST accuracy: {metrics['accuracy']:.4f}")
    logger.info("All plots saved under 'plots/'.")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)
# ======================================================================
