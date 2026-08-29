# eval_crnn_performance.py
import os, numpy as np, torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score
from train_crnn_gru_per_patient import (
    BrainTumorSequenceDataset, CRNN_GRU_Attn, eval_once, CLASSES, get_device
)

TEST_DIR = "data/processed/patient_sequences_clean/test"
CKPT     = "checkpoints_crnn/crnn_cew_snapshot_epoch48.pth"  # <-- عدّل حسب ملفك
OUT_DIR  = "plots_train_only"; os.makedirs(OUT_DIR, exist_ok=True)
IMG_SIZE, SEQ_LEN, TTA = 224, 10, 12

def calc_metrics(y_true, y_pred, y_prob, class_names):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    spec=[]
    for i in range(len(class_names)):
        tn = cm.sum() - (cm[i,:].sum() + cm[:,i].sum() - cm[i,i])
        fp = cm[:,i].sum() - cm[i,i]
        spec.append(tn/(tn+fp) if (tn+fp)>0 else 0.0)
    y_true_oh = np.eye(len(class_names))[np.array(y_true)]
    aucs=[]
    for c in range(len(class_names)):
        try: aucs.append(roc_auc_score(y_true_oh[:,c], y_prob[:,c]))
        except ValueError: aucs.append(np.nan)
    acc = (np.array(y_true)==np.array(y_pred)).mean()
    return {"precision":np.array(prec),"recall":np.array(rec),"f1":np.array(f1),
            "specificity":np.array(spec),"auc":np.array(aucs),"support":np.array(sup),
            "accuracy":acc}

def plot_performance(m, class_names, out_path):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(18,10)); x=np.arange(len(class_names)); w=0.18
    plt.subplot(2,3,1)
    plt.bar(x-1.5*w,m['precision'],w,label='Precision')
    plt.bar(x-0.5*w,m['recall'],w,label='Recall')
    plt.bar(x+0.5*w,m['specificity'],w,label='Specificity')
    plt.bar(x+1.5*w,m['f1'],w,label='F1')
    plt.xticks(x,class_names,rotation=20); plt.ylim(0,1.05); plt.title("Per-class metrics"); plt.legend()
    plt.subplot(2,3,2); import numpy as np
    plt.bar(class_names, np.nan_to_num(m['auc'], nan=0.0)); plt.ylim(0,1.0); plt.title("Per-class ROC AUC")
    plt.subplot(2,3,3); plt.bar(class_names, m['support']); plt.title("Support (patients)")
    plt.subplot(2,3,4)
    av=[np.nanmean(m['precision']),np.nanmean(m['recall']),np.nanmean(m['specificity']),np.nanmean(m['f1']),np.nanmean(np.nan_to_num(m['auc'],nan=0.0))]
    plt.bar(['Prec','Rec','Spec','F1','AUC'], av); plt.ylim(0,1.05); plt.title("Averages")
    plt.subplot(2,3,5); plt.axis('off')
    best=int(np.nanargmax(m['f1'])); worst=int(np.nanargmin(m['f1']))
    txt=(f"Overall Accuracy: {m['accuracy']:.4f}\n\nBest class (F1): {class_names[best]} = {m['f1'][best]:.3f}\nWorst class (F1): {class_names[worst]} = {m['f1'][worst]:.3f}")
    plt.text(.02,.95,txt,va='top',fontsize=12)
    plt.tight_layout(); plt.savefig(out_path, dpi=220); plt.close()

if __name__=="__main__":
    DEVICE=get_device()
    ds_test=BrainTumorSequenceDataset(TEST_DIR, IMG_SIZE, SEQ_LEN, augment=False)
    ld_test=DataLoader(ds_test, batch_size=1, shuffle=False)
    model=CRNN_GRU_Attn(num_classes=len(CLASSES)).to(DEVICE)
    sd=torch.load(CKPT, map_location=DEVICE); model.load_state_dict(sd["state_dict"] if "state_dict" in sd else sd)
    acc, rep, y_true, y_pred, y_prob = eval_once(model, ld_test, DEVICE, tta_n=TTA)
    m=calc_metrics(y_true, y_pred, y_prob, CLASSES)
    out_path=os.path.join(OUT_DIR,"performance_metrics_single.png")
    plot_performance(m, CLASSES, out_path)
    print(f"Saved: {out_path}")
