import os, random
from pathlib import Path
from PIL import Image, ImageOps, ImageDraw
import numpy as np
import torch
import torchvision.transforms as T

# ========= إعدادات =========
# اجعل ROOT تلقائيًا بالنسبة لمكان السكربت:
ROOT   = (Path(__file__).resolve().parent / "data/processed/patient_sequences_clean").as_posix()
SPLIT  = "train"       # أو "val" أو "test"
CLASS  = "AUTO"        # "AUTO" لاختيار أول فئة موجودة تلقائيًا
PATIENT= "AUTO"        # "AUTO" لاختيار أول مريض موجود تلقائيًا
T_SEQ  = 10            # طول التسلسل للشكل الثاني

# ========= نفس الـpreprocessing من مشروعك =========
cnn_transform = T.Compose([
    T.Resize((128, 128), interpolation=T.InterpolationMode.BILINEAR),
    T.Grayscale(num_output_channels=1),
    T.ToTensor(),
    T.Normalize([0.5], [0.5]),
])

crnn_transform = T.Compose([
    T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR),
    T.Grayscale(num_output_channels=1),
    T.ToTensor(),
    T.Normalize([0.5], [0.5]),
])

def ensure_dir(p: Path):
    if not p.exists():
        raise FileNotFoundError(f"Not found: {p}")

def discover_class_and_patient(root, split, cls, patient):
    split_dir = Path(root)/split
    ensure_dir(split_dir)
    classes = [d.name for d in sorted(split_dir.iterdir()) if d.is_dir()]
    if not classes:
        raise RuntimeError(f"No class folders under {split_dir}")
    if cls == "AUTO":
        cls = classes[0]
    if cls not in classes:
        raise RuntimeError(f"CLASS='{cls}' not found. Available: {classes}")
    class_dir = split_dir/cls
    patients = [d.name for d in sorted(class_dir.iterdir()) if d.is_dir()]
    if not patients:
        raise RuntimeError(f"No patient folders under {class_dir}")
    if patient == "AUTO":
        patient = patients[0]   # أو random.choice(patients)
    if patient not in patients:
        raise RuntimeError(f"PATIENT='{patient}' not found in {class_dir}. Available: {patients[:10]} ...")
    return cls, patient

def list_images(patient_dir: Path):
    exts = (".png",".jpg",".jpeg",".bmp")
    files = [patient_dir/f for f in sorted(os.listdir(patient_dir)) if f.lower().endswith(exts)]
    if not files:
        raise FileNotFoundError(f"No images found in: {patient_dir}")
    return files

def to_vis_img(tensor_1xHxW):
    x = tensor_1xHxW.clone().detach().cpu().float()
    x = x * 0.5 + 0.5     # عكس Normalize لأغراض العرض فقط
    x = x.clamp(0, 1)
    x = (x.squeeze(0).numpy() * 255).astype(np.uint8)
    return Image.fromarray(x, mode="L")

def uniform_sample_indices(n, k):
    if k <= n:
        step = n / float(k)
        return [int(step*i + step/2) for i in range(k)]
    idx = list(range(n))
    while len(idx) < k:
        idx += idx[::-1]
    return idx[:k]

def make_fig_3_1(root, split, cls, patient, out_path="Fig_3_1_CNN_input.png"):
    pdir = Path(root)/split/cls/patient
    files = list_images(pdir)
    mid = files[len(files)//2]
    im  = Image.open(mid).convert("L")
    x   = cnn_transform(im)
    vis = to_vis_img(x)
    pad = 20
    canvas = Image.new("RGB", (vis.width+2*pad, vis.height+2*pad), (255,255,255))
    canvas.paste(ImageOps.colorize(vis, black="black", white="white"), (pad, pad))
    title = "Fig. 3.1 — Input to Model 1 (CNN): single preprocessed slice (128×128, normalized)"
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 5), title, fill=(0,0,0))
    canvas.save(out_path, dpi=(300,300))
    print(f"Saved: {out_path}")

def make_fig_3_2(root, split, cls, patient, T_seq=10, out_path="Fig_3_2_CRNN_input_T10.png"):
    pdir = Path(root)/split/cls/patient
    files = list_images(pdir)
    idxs  = uniform_sample_indices(len(files), T_seq)
    thumbs = []
    for i,idx in enumerate(idxs, 1):
        im  = Image.open(files[idx]).convert("L")
        x   = crnn_transform(im)
        vis = to_vis_img(x)
        vis_rgb = ImageOps.colorize(vis, black="black", white="white")
        d = ImageDraw.Draw(vis_rgb)
        d.rectangle([0,0,30,20], fill=(255,255,255))
        d.text((5,2), str(i), fill=(0,0,0))
        thumbs.append(vis_rgb)
    gap, pad_top = 6, 28
    W = sum(t.width for t in thumbs) + gap*(len(thumbs)-1)
    H = max(t.height for t in thumbs)
    canvas = Image.new("RGB", (W, H + pad_top), (255,255,255))
    draw = ImageDraw.Draw(canvas)
    title = f"Fig. 3.2 — Input to Model 2 (CRNN-GRU): sequence of {T_seq} preprocessed slices (224×224, normalized)"
    draw.text((10, 5), title, fill=(0,0,0))
    xoff = 0
    for t in thumbs:
        canvas.paste(t, (xoff, pad_top))
        xoff += t.width + gap
    canvas.save(out_path, dpi=(300,300))
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    try:
        cls, patient = discover_class_and_patient(ROOT, SPLIT, CLASS, PATIENT)
        print(f"Using: ROOT={ROOT} | SPLIT={SPLIT} | CLASS={cls} | PATIENT={patient}")
        make_fig_3_1(ROOT, SPLIT, cls, patient)
        make_fig_3_2(ROOT, SPLIT, cls, patient, T_seq=T_SEQ)
    except Exception as e:
        print(f"[ERROR] {e}")
        print("Tip: verify ROOT/SPLIT/CLASS/PATIENT, or set CLASS='AUTO', PATIENT='AUTO' to auto-discover.")
