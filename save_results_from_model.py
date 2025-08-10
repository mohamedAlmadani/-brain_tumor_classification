import os
import numpy as np
import tensorflow as tf
import pickle

from preprocessing.data_loader_sequence import load_patient_sequences
from models.crnn_gru import build_crnn_gru

# 🔁 تحميل البيانات
_, test_labels = load_patient_sequences('data/processed/test_sequences')
test_data, _ = load_patient_sequences('data/processed/test_sequences')

# 🧠 تحميل النموذج المدرب
model = tf.keras.models.load_model('results/models/crnn_gru_final.keras')

# 📊 إجراء التوقعات
y_pred = model.predict(test_data)

# 📝 حفظ النتائج
os.makedirs("results", exist_ok=True)
np.save("results/y_true_crnn_gru.npy", test_labels)
np.save("results/y_pred_crnn_gru.npy", y_pred)

print("✅ Saved: y_true_crnn_gru.npy and y_pred_crnn_gru.npy")
