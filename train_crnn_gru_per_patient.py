# train_crnn_gru_per_patient.py
# -*- coding: utf-8 -*-
import os, sys, time, random, argparse, warnings
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Sampler
import torchvision.transforms as T
import torchvision.transforms.functional as TF

from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve, average_precision_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------ ثوابت ------------------
CLASSES = ["glioma","meningioma","notumor","pituitary"]
CLASS_TO_IDX = {c:i for i,c in enumerate(CLASSES)}

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def get_device():
    if torch.backends.mps.is_available(): return torch.device("mps")
    if torch.cuda.is_available(): return torch.device("cuda")
    return torch.device("cpu")

# ------------------ بيانات مريض-تسلسل ------------------
def list_patients(root_dir):
    items=[]
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"Not found: {root_dir}")
    for cls in CLASSES:
        cdir=os.path.join(root_dir,cls)
        if not os.path.isdir(cdir): continue
        for pid in sorted(os.listdir(cdir)):
            pdir=os.path.join(cdir,pid)
            if not os.path.isdir(pdir): continue
            imgs=[os.path.join(pdir,f) for f in sorted(os.listdir(pdir))
                  if f.lower().endswith((".png",".jpg",".jpeg",".bmp"))]
            if imgs: items.append((cls,pid,imgs))
    return items

def uniform_sample_indices(n,k):
    if k<=n:
        step=n/float(k)
        return [int(step*i+step/2) for i in range(k)]
    # pad mirrored
    idx=list(range(n))
    while len(idx)<k: idx+=idx[::-1]
    return idx[:k]

class BrainTumorSequenceDataset(Dataset):
    def __init__(self, root_dir, img_size=224, seq_len=10, augment=False):
        self.items=list_patients(root_dir)
        self.img_size=img_size; self.seq_len=seq_len; self.augment=augment
        self.resize=T.Resize((img_size,img_size), interpolation=T.InterpolationMode.BILINEAR)
        self.to_tensor=T.ToTensor()
        self.norm=T.Normalize([0.5],[0.5])  # رمادي
        if augment:
            self.aug_geo=T.RandomAffine(degrees=10, translate=(0.02,0.02),
                                        scale=(0.95,1.05), shear=5,
                                        interpolation=T.InterpolationMode.BILINEAR)
            self.hflip=T.RandomHorizontalFlip(p=0.5)
        else:
            self.aug_geo=None; self.hflip=None

    def __len__(self): return len(self.items)

    def __getitem__(self,idx):
        cls,pid,paths=self.items[idx]
        y=CLASS_TO_IDX[cls]
        n=len(paths); idxs=uniform_sample_indices(n,self.seq_len)
        frames=[]
        for i in idxs:
            im=Image.open(paths[i]).convert("L")
            im=self.resize(im)
            if self.augment:
                im=self.aug_geo(im); im=self.hflip(im)
            x=self.to_tensor(im); x=self.norm(x) # (1,H,W)
            frames.append(x)
        X=torch.stack(frames,dim=0) # (T,1,H,W)
        return X,y,pid,cls

def compute_patient_class_counts(items):
    per_class_patients=Counter([cls for cls,_,_ in items])
    per_class_images=defaultdict(int)
    for cls,_,imgs in items: per_class_images[cls]+=len(imgs)
    return per_class_patients, per_class_images

# ------------------ Sampler اختياري للتوازن ------------------
class ImbalancedPatientSampler(Sampler):
    def __init__(self, dataset:BrainTumorSequenceDataset):
        labels=[CLASS_TO_IDX[cls] for (cls,_,_) in dataset.items]
        counts=Counter(labels)
        self.weights=torch.DoubleTensor([1.0/counts[l] for l in labels])
        self.num_samples=len(labels)
    def __iter__(self):
        return (int(i) for i in torch.multinomial(self.weights, self.num_samples, replacement=True))
    def __len__(self): return self.num_samples

# ------------------ Encoder + GRU + Attention ------------------
class SimpleEncoder(nn.Module):
    """CNN رمادي + GlobalAvgPool -> 256-d (آمن على MPS)"""
    def __init__(self,out_dim=256):
        super().__init__()
        def blk(cin,cout): 
            return nn.Sequential(
                nn.Conv2d(cin,cout,3,1,1,bias=False),
                nn.BatchNorm2d(cout), nn.ReLU(inplace=True))
        self.feat=nn.Sequential(
            blk(1,32), blk(32,32), nn.MaxPool2d(2),     # 224->112
            blk(32,64), blk(64,64), nn.MaxPool2d(2),    # 112->56
            blk(64,128), blk(128,128), nn.MaxPool2d(2), # 56->28
            blk(128,256), blk(256,256), nn.MaxPool2d(2),# 28->14
            blk(256,256), blk(256,256)                  # 14->14
        )
        self.gap=nn.AdaptiveAvgPool2d((1,1))
        self.fc=nn.Linear(256,out_dim)
    def forward(self,x):     # (B*T,1,H,W)
        h=self.feat(x)
        h=self.gap(h).flatten(1)  # (B*T,256)
        z=self.fc(h)              # (B*T,out_dim)
        return z

class TemporalAttention(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.attn=nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim,dim//2), nn.Tanh(),
            nn.Linear(dim//2,1,bias=False))
    def forward(self,H):        # (B,T,D)
        a=self.attn(H).squeeze(-1)      # (B,T)
        w=torch.softmax(a,dim=1)        # (B,T)
        C=torch.bmm(w.unsqueeze(1),H).squeeze(1)  # (B,D)
        return C,w

class CRNN_GRU_Attn(nn.Module):
    def __init__(self,num_classes=4, enc_dim=256, hidden=256, n_layers=2, dropout=0.2):
        super().__init__()
        self.encoder=SimpleEncoder(out_dim=enc_dim)
        self.gru=nn.GRU(enc_dim, hidden, num_layers=n_layers, batch_first=True,
                        dropout=dropout if n_layers>1 else 0.0, bidirectional=True)
        self.attn=TemporalAttention(dim=hidden*2)
        self.head=nn.Sequential(nn.LayerNorm(hidden*2), nn.Linear(hidden*2,num_classes))
    def forward(self,X):    # (B,T,1,H,W)
        B,T,C,H,W=X.shape
        x=X.reshape(B*T,C,H,W)
        f=self.encoder(x).view(B,T,-1)   # (B,T,enc)
        Hs,_=self.gru(f)                  # (B,T,2*hidden)
        C,w=self.attn(Hs)                 # (B,2*hidden)
        logits=self.head(C)               # (B,C)
        return logits,w

# ------------------ خسارة (CE + أوزان) ------------------
def make_class_weights(train_items, device):
    counts=Counter([cls for cls,_,_ in train_items])
    # وزن عكسي للتكرار (أثقل للفئات الأقل)
    weights=[]
    total=sum(counts.values())
    for c in CLASSES:
        w = total/(len(CLASSES)*max(1,counts.get(c,1)))
        weights.append(w)
    w=torch.tensor(weights,dtype=torch.float32,device=device)
    w=w/w.mean()  # تطبيع نسبي
    return w

# ------------------ قياسات ورسم ------------------
def accuracy_from_logits(logits, y):
    return (logits.argmax(1)==y).float().mean().item()

def plot_training(history,outdir):
    os.makedirs(outdir,exist_ok=True)
    xs=range(1,len(history["loss"])+1)
    plt.figure()
    plt.plot(list(xs),history["loss"],label="train_loss")
    plt.plot(list(xs),history["acc"],label="train_acc")
    plt.xlabel("epoch"); plt.legend(); plt.grid(True,alpha=0.3)
    plt.savefig(os.path.join(outdir,"training_history.png"),dpi=140,bbox_inches="tight"); plt.close()

def plot_confusion(y_true,y_pred,outdir,name):
    cm=confusion_matrix(y_true,y_pred,labels=range(len(CLASSES)))
    fig,ax=plt.subplots(figsize=(5,5)); im=ax.imshow(cm,cmap="Blues")
    ax.set_xticks(range(len(CLASSES))); ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES,rotation=45,ha="right"); ax.set_yticklabels(CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center")
    ax.set_xlabel("Pred"); ax.set_ylabel("True")
    fig.colorbar(im,ax=ax,fraction=0.046)
    os.makedirs(outdir,exist_ok=True)
    plt.savefig(os.path.join(outdir,f"confusion_{name}.png"),dpi=150,bbox_inches="tight"); plt.close()

def plot_roc_pr(y_true, y_prob, outdir, name):
    y_true_oh=np.zeros_like(y_prob)
    for i,t in enumerate(y_true): y_true_oh[i,t]=1
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    for c in range(len(CLASSES)):
        fpr,tpr,_=roc_curve(y_true_oh[:,c],y_prob[:,c])
        auc=roc_auc_score(y_true_oh[:,c],y_prob[:,c])
        ax[0].plot(fpr,tpr,label=f"{CLASSES[c]} AUC={auc:.3f}")
    ax[0].plot([0,1],[0,1],"--",color="gray"); ax[0].set_title("ROC"); ax[0].legend(); ax[0].grid(True,alpha=0.3)
    for c in range(len(CLASSES)):
        pr,rc,_=precision_recall_curve(y_true_oh[:,c],y_prob[:,c])
        ap=average_precision_score(y_true_oh[:,c],y_prob[:,c])
        ax[1].plot(rc,pr,label=f"{CLASSES[c]} AP={ap:.3f}")
    ax[1].set_title("PR"); ax[1].legend(); ax[1].grid(True,alpha=0.3)
    os.makedirs(outdir,exist_ok=True)
    plt.savefig(os.path.join(outdir,f"roc_pr_{name}.png"),dpi=150,bbox_inches="tight"); plt.close()

def plot_counts(dct, title, path):
    plt.figure(); plt.bar(list(dct.keys()), list(dct.values()))
    plt.title(title); plt.grid(True,axis='y',alpha=0.3)
    plt.savefig(path,dpi=140,bbox_inches="tight"); plt.close()

# ------------------ TTA تقييم ------------------
@torch.no_grad()
def eval_once(model, loader, device, tta_n=8):
    model.eval()
    y_true=[]; y_pred=[]; probs=[]
    def tta_batch(X):
        outs=[]
        for k in range(tta_n):
            Xk=X
            if k%2==1: Xk=torch.flip(Xk,[-1])
            if k%4==2: Xk=torch.flip(Xk,[-2])
            outs.append(Xk)
        return outs
    for X,y,_,_ in loader:
        X=X.to(device); y=y.to(device)
        prob_sum=None
        for Xk in tta_batch(X):
            logits,_=model(Xk)
            pk=torch.softmax(logits,1)
            prob_sum=pk if prob_sum is None else (prob_sum+pk)
        p=(prob_sum/float(tta_n)).detach().cpu().numpy()
        y_true+=y.tolist()
        y_pred+=p.argmax(1).tolist()
        probs.append(p)
    probs=np.concatenate(probs,axis=0)
    rep=classification_report(y_true,y_pred,target_names=CLASSES,digits=3)
    acc=(np.array(y_true)==np.array(y_pred)).mean()
    return acc,rep,np.array(y_true),np.array(y_pred),probs

# ------------------ تسرّب + مخططات توزيع ------------------
def leakage_check(train_items, test_items):
    tr=set([pid for _,pid,_ in train_items])
    te=set([pid for _,pid,_ in test_items])
    overlap=len(tr.intersection(te))
    return (overlap==0, len(tr), len(te), overlap)

# ------------------ تدريب ------------------
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    losses=[]; accs=[]
    for X,y,_,_ in loader:
        X=X.to(device); y=y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits,_=model(X)
        loss=criterion(logits,y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        losses.append(loss.item())
        accs.append(accuracy_from_logits(logits.detach(), y))
    return float(np.mean(losses)), float(np.mean(accs))

# ------------------ main ------------------
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--train_dir",type=str,default="data/processed/patient_sequences_clean/train")
    parser.add_argument("--test_dir", type=str,default="data/processed/patient_sequences_clean/test")
    parser.add_argument("--img_size", type=int,default=224)
    parser.add_argument("--seq_len", type=int,default=10)
    parser.add_argument("--epochs",  type=int,default=48)
    parser.add_argument("--batch_train", type=int,default=4)
    parser.add_argument("--batch_eval",  type=int,default=1)
    parser.add_argument("--lr", type=float,default=3e-4)
    parser.add_argument("--weight_decay", type=float,default=1e-4)
    parser.add_argument("--tta_n", type=int,default=12)
    parser.add_argument("--oversample", type=int,default=1)   # 1 لتفعيل الـSampler
    parser.add_argument("--seed", type=int,default=42)
    parser.add_argument("--verify_only", action="store_true")
    args=parser.parse_args()

    set_seed(args.seed)
    DEVICE=get_device()

    ts=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{ts} - INFO - 🚀 Train-Only CRNN-GRU (Temporal Attention) — CE+Weights (MPS-safe)")
    print(f"{ts} - INFO - Device: {DEVICE.type} | Image Size: {args.img_size} | SeqLen: {args.seq_len}")
    print(f"{ts} - INFO - Batch(train/eval): {args.batch_train}/{args.batch_eval}")

    ds_train=BrainTumorSequenceDataset(args.train_dir, args.img_size, args.seq_len, augment=True)
    ds_test =BrainTumorSequenceDataset(args.test_dir,  args.img_size, args.seq_len, augment=False)

    ok, ntr, nte, inter = leakage_check(ds_train.items, ds_test.items)
    print(f"{ts} - INFO - [LEAKAGE] TRAIN patients: {ntr} | TEST patients: {nte} | overlap: {inter}")
    print("✅ No leakage between TRAIN/TEST." if ok else "❌ Leakage detected! Check your splits.")

    outdir="plots_train_only"; os.makedirs(outdir,exist_ok=True)
    tr_pc,tr_pi=compute_patient_class_counts(ds_train.items)
    te_pc,te_pi=compute_patient_class_counts(ds_test.items)
    plot_counts(tr_pi,"Train images/class",os.path.join(outdir,"image_counts_train.png"))
    plot_counts(te_pi,"Test images/class", os.path.join(outdir,"image_counts_test.png"))
    print(f"{ts} - INFO - 📊 Dataset sizes - Train: {len(ds_train)} | Test: {len(ds_test)}")

    model=CRNN_GRU_Attn(num_classes=len(CLASSES), enc_dim=256, hidden=256, n_layers=2, dropout=0.2).to(DEVICE)

    # sanity
    with torch.no_grad():
        X0, y0, _, _ = ds_train[0]
        _=model(X0.unsqueeze(0).to(DEVICE))
    print(f"{ts} - INFO - ✅ Quick model forward passed.")

    if args.verify_only: return

    # Loader
    if args.oversample:
        sampler=ImbalancedPatientSampler(ds_train)
        ld_train=DataLoader(ds_train, batch_size=args.batch_train, sampler=sampler,
                            num_workers=0, pin_memory=False, drop_last=False)
    else:
        ld_train=DataLoader(ds_train, batch_size=args.batch_train, shuffle=True,
                            num_workers=0, pin_memory=False, drop_last=False)
    ld_test =DataLoader(ds_test,  batch_size=args.batch_eval, shuffle=False,
                        num_workers=0, pin_memory=False, drop_last=False)

    # Loss: CrossEntropy + class weights + label smoothing (بسيط وفعّال)
    class_w=make_class_weights(ds_train.items, DEVICE)
    print(f"{ts} - INFO - Class weights: {class_w.detach().cpu().numpy().round(3)}")
    criterion=nn.CrossEntropyLoss(weight=class_w, label_smoothing=0.05)

    optimizer=optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # OneCycleLR مستقر على MPS
    steps_per_epoch=max(1,len(ld_train))
    scheduler=optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=steps_per_epoch)

    history={"loss":[], "acc":[]}
    snapshots=[]
    print("="*80); print("🚀 TRAINING (Train-only) + Snapshots (every 12 epochs)"); print("="*80)

    for epoch in range(1, args.epochs+1):
        model.train()
        ep_loss=[]; ep_acc=[]
        for X,y,_,_ in ld_train:
            X=X.to(DEVICE); y=y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits,_=model(X)
            loss=criterion(logits,y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            ep_loss.append(loss.item())
            ep_acc.append(accuracy_from_logits(logits.detach(), y))
        loss=float(np.mean(ep_loss)); acc=float(np.mean(ep_acc))
        history["loss"].append(loss); history["acc"].append(acc)
        print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - INFO - Epoch {epoch:02d}/{args.epochs} | train loss {loss:.4f} acc {acc:.4f} | lr ~{optimizer.param_groups[0]['lr']:.2e}")

        if epoch%12==0:
            os.makedirs("checkpoints_crnn",exist_ok=True)
            ckpt=f"checkpoints_crnn/crnn_cew_snapshot_epoch{epoch}.pth"
            torch.save({"epoch":epoch,"state_dict":model.state_dict()}, ckpt)
            snapshots.append(ckpt)
            print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - INFO - [SNAPSHOT] Saved: {ckpt}")

    plot_training(history,outdir)
    print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - INFO - Saved: {os.path.join(outdir,'training_history.png')}")

    # --------- التقييم (Single + Ensemble) ---------
    # Single = آخر سنابشوت إن وجد
    def load_state(m,path):
        sd=torch.load(path, map_location="cpu")["state_dict"]
        m.load_state_dict(sd)

    models=[("last_trained", model)]
    if len(snapshots)>0:
        last=snapshots[-1]
        load_state(model,last)
        models=[(f"snapshot@{os.path.basename(last)}", model)]

    # إن أردت إنسامبل: آخر 2-3
    for ck in snapshots[-3:-1]:
        if ck==snapshots[-1]: continue
        m=CRNN_GRU_Attn(num_classes=len(CLASSES), enc_dim=256, hidden=256, n_layers=2, dropout=0.2).to(DEVICE)
        load_state(m,ck); models.append((f"snapshot@{os.path.basename(ck)}", m))

    # Single
    name0,m0=models[0]
    acc0, rep0, y_true, y_pred0, prob0 = eval_once(m0, ld_test, DEVICE, tta_n=args.tta_n)
    print("\nClassification report (TEST, single):"); print(rep0)
    print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - INFO - Overall TEST accuracy (single): {acc0:.4f}")
    plot_confusion(y_true, y_pred0, outdir, "single")
    plot_roc_pr(y_true, prob0, outdir, "single")

    # Ensemble
    if len(models)>=2:
        probs=[prob0]
        for namei,mi in models[1:]:
            acci, repi, yt, yp, pi = eval_once(mi, ld_test, DEVICE, tta_n=args.tta_n)
            probs.append(pi)
        p=np.mean(probs,axis=0); y_pred=p.argmax(1); acc=(y_pred==y_true).mean()
        rep=classification_report(y_true,y_pred,target_names=CLASSES,digits=3)
        print("\nClassification report (TEST, ensemble):"); print(rep)
        print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - INFO - Overall TEST accuracy (ensemble): {acc:.4f}")
        plot_confusion(y_true, y_pred, outdir, "ensemble"); plot_roc_pr(y_true, p, outdir, "ensemble")

    print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - INFO - All plots saved under '{outdir}'.")
    print(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - INFO - Done.")

if __name__=="__main__":
    warnings.filterwarnings("ignore")
    main()
