# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A research project (thesis work) comparing two models for 4-class brain-tumor MRI
classification (`glioma`, `meningioma`, `notumor`, `pituitary`):

- **Model 1 — CNN baseline**: classifies a *single slice* (128×128 grayscale).
- **Model 2 — CRNN-GRU + temporal attention**: classifies a *patient sequence* of 10
  slices (224×224 grayscale).

Code comments and log strings are largely in Arabic; keep that style when editing
existing files.

## Environment

Use the Anaconda interpreter — it is the only one with the deps installed:

```bash
/opt/anaconda3/bin/python train_crnn_gru_per_patient.py --verify_only
```

`/opt/homebrew/bin/python3` has no `torch`. Anaconda has Python 3.12.7, torch 2.7.1,
torchvision 0.22.1, tensorflow 2.16.2.

`requirements.txt` and `.gitignore` were written by pasting a shell heredoc into the
file, so both start with a literal `cat > ... << EOF` line. `pip install -r
requirements.txt` will fail, and it lists the *legacy TensorFlow* deps anyway, not the
active PyTorch ones.

Device selection: `train_crnn_gru_per_patient.py:get_device()` prefers **MPS** → CUDA →
CPU. The encoder is deliberately kept simple ("MPS-safe") and `num_workers=0`
everywhere; changing that risks MPS-specific failures.

## Two generations of code

The repo contains an abandoned TensorFlow/Keras generation and an active PyTorch one.
**Only the root-level PyTorch scripts are live.**

| Active (PyTorch) | Legacy (TF/Keras — do not extend) |
| --- | --- |
| `train_cnn_baseline.py`, `train_crnn_gru_per_patient.py` | `main.py`, `config.py`, `models/`, `evaluate_crnn_gru.py`, `save_results_from_model.py` |
| `eval_crnn_performance.py`, `verify_data_crnn.py`, `make_clean_splits.py`, `test.py` | `evaluation/`, most of `preprocessing/`, `results/*.h5` |

The two trainers are **self-contained**: each defines its own Dataset, model, training
loop, metrics, and plotting. They do not import from `models/`, `preprocessing/`, or
`config.py`. Change a trainer by editing that one file.

## Data pipeline

Source data: the public Kaggle *Brain Tumor Classification (MRI)* release (Bhuvaji et
al., 2020) — 2,870 de-identified JPEG slices, `data/raw/brain-tumor-mri-dataset/all_images/`
(glioma 826, meningioma 822, pituitary 827, notumor 395). Provenance and licensing matter
for the manuscript; see `ETHICS_STATEMENT.md`. The other archive in `data/raw/` and the
`Tr-*`/`Te-*` files under `brain_tumor_pipeline/` come from a *different* Kaggle release
(Nickparvar, 2021) and are not used by the active pipeline.

Raw Kaggle MRI slices → per-class folders → **synthetic "patients"** → leak-free splits:

1. `data/processed/cleaned_split/{train,val,test}/<class>/*.jpg` — flat slices.
2. `preprocessing/create_synthetic_patients.py` — chunks the *sorted* slice list of each
   class into groups of `T=10`, producing
   `data/processed/patient_sequences/<split>/<class>/<class>_patient_NNN/`.
3. `make_clean_splits.py` — takes the union of patients across the old train/test,
   re-splits **by patient** with `GroupShuffleSplit` (20% test, then 15% val of the
   remainder), and copies whole patient folders into
   `data/processed/patient_sequences_clean/{train,val,test}/<class>/<patient>/`.

**`patient_sequences_clean` is the root every active script reads.** Every patient
folder holds exactly 10 `.jpg` slices; patient ids are class-prefixed
(`glioma_patient_007`), which is why the leakage checks can compare bare folder names.

Critical caveat when interpreting results: these "patients" are an artifact of chunking
sorted filenames, not real subjects. The patient-level leakage checks prove no slice
*group* is shared across splits; they do not establish real subject independence, and
adjacent chunks may still come from the same scan.

## Commands

```bash
cd /Users/mohammedalmadani/Desktop/brain_tumor_classification
P=/opt/anaconda3/bin/python

# Rebuild the clean splits (DESTRUCTIVE: rm -rf's patient_sequences_clean first)
$P make_clean_splits.py

# Inspect splits, class balance, leakage → plots_verify/
$P verify_data_crnn.py

# Model 1 — CNN baseline. No CLI; hyperparameters are constants at the top of the file.
# → cnn_baseline_model_checkpoint.pth, plots/
$P train_cnn_baseline.py

# Model 2 — CRNN-GRU. Fast sanity check: builds datasets, runs leakage check
# and one forward pass, then exits without training.
$P train_crnn_gru_per_patient.py --verify_only

# Model 2 — full run → checkpoints_crnn/crnn_cew_snapshot_epoch{12,24,36,48}.pth, plots_train_only/
$P train_crnn_gru_per_patient.py --epochs 48 --seq_len 10 --img_size 224 \
    --batch_train 4 --lr 3e-4 --tta_n 12 --oversample 1

# Re-evaluate a saved CRNN checkpoint (edit CKPT at the top of the file first)
$P eval_crnn_performance.py

# Regenerate the thesis input figures Fig_3_1_CNN_input.png / Fig_3_2_CRNN_input_T10.png
$P test.py
```

There is **no test framework and no linter**. Despite the names, `test.py` is a figure
generator, and `test_data_loading.py` / `preprocessing/test_*.py` are one-off scripts —
running `pytest` finds nothing meaningful.

## Architecture notes

**`train_cnn_baseline.py`** — per-slice. `CNNPerSliceDataset` walks
`root/<class>/<patient>/*.jpg` and emits each slice as an independent sample, subsampling
to `max_slices_per_patient=10` with even spacing. Class imbalance is handled twice: a
`WeightedRandomSampler` *and* `CrossEntropyLoss(weight=...)`. Model is 3 conv-BN-ReLU-pool
blocks → FC; the flattened feature size is `64*(IMAGE_SIZE//8)^2`, so changing
`IMAGE_SIZE` changes the classifier shape and invalidates the checkpoint. Trains with
early stopping on val accuracy, then evaluates once on TEST.

**`train_crnn_gru_per_patient.py`** — per-patient. `BrainTumorSequenceDataset` returns
`(T,1,H,W)` per patient, picking `seq_len` frames by uniform spacing (mirror-padding when
a patient has fewer). `CRNN_GRU_Attn` = `SimpleEncoder` (conv stack + GAP → 256-d, applied
to `B*T` frames) → 2-layer **bidirectional** GRU → `TemporalAttention` pooling over time →
linear head. Loss is weighted CE with `label_smoothing=0.05`, AdamW + OneCycleLR, grad
clipping at 5.0.

Notable: this trainer uses **train/test only — no validation split**. It snapshots every
12 epochs and, at the end, reports both a *single* model (last snapshot) and an *ensemble*
(averaged softmax over the last snapshots), each with `--tta_n` test-time augmentations.
Reported accuracy therefore comes from a model selected without a held-out val set.

`eval_crnn_performance.py` imports `BrainTumorSequenceDataset`, `CRNN_GRU_Attn`, and
`eval_once` directly from the trainer, so the model hyperparameters there
(`enc_dim=256, hidden=256, n_layers=2`) and `IMG_SIZE`/`SEQ_LEN` must match the checkpoint
being loaded.

Both trainers run a patient-level leakage check before anything else;
`train_cnn_baseline.py` **raises** on overlap, the CRNN one only prints a warning.

## Outputs

Plot directories are per-experiment and are overwritten in place: `plots/` (CNN),
`plots_train_only/` (CRNN current), `plots_verify/` (data checks),
`plots_optimized_88plus/` (older sweep). Checkpoints land in `checkpoints_crnn/` and at
the repo root (`crnn_gru_best.pth`, `cnn_baseline_model_checkpoint.pth`).

`.gitignore` excludes `data/` and `*.pth`, but `cnn_baseline_model_checkpoint.pth` and the
legacy Keras `.h5` models were committed before that rule existed and are still tracked —
avoid adding more large binaries.
