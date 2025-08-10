import numpy as np
from preprocessing.data_loader_sequence import load_patient_sequences

TRAIN_DIR = "data/processed/train_sequences"
TEST_DIR = "data/processed/test_sequences"
SEQ_LEN = 10
IMG_SIZE = (224, 224)
NUM_CLASSES = 4

X_train, y_train = load_patient_sequences(TRAIN_DIR, seq_len=SEQ_LEN, img_size=IMG_SIZE, num_classes=NUM_CLASSES)
X_test, y_test = load_patient_sequences(TEST_DIR, seq_len=SEQ_LEN, img_size=IMG_SIZE, num_classes=NUM_CLASSES)

print("Train label distribution (indices):", np.argmax(y_train, axis=1))
print("Test label distribution (indices):", np.argmax(y_test, axis=1))
print("Train counts:", np.bincount(np.argmax(y_train, axis=1)))
print("Test counts:", np.bincount(np.argmax(y_test, axis=1)))
print("Sample train image min/max:", X_train[0].min(), X_train[0].max())
print("Sample train image shape:", X_train[0].shape)
print("Sample label one-hot:", y_train[0])
