import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import accuracy_score, roc_auc_score
import os

# 🔁 تحميل النتائج المحفوظة
y_true = np.load("results/y_true_crnn_gru.npy")
y_pred = np.load("results/y_pred_crnn_gru.npy")

# 🧠 استرجاع الفئة المتوقعة من التوقعات one-hot
y_true_cls = np.argmax(y_true, axis=1)
y_pred_cls = np.argmax(y_pred, axis=1)

# 📊 التقرير الكامل
print("📋 Classification Report:")
print(classification_report(y_true_cls, y_pred_cls, target_names=["glioma", "meningioma", "notumor", "pituitary"]))

# 📊 Confusion Matrix
cm = confusion_matrix(y_true_cls, y_pred_cls)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["glioma", "meningioma", "notumor", "pituitary"])
disp.plot(cmap='Blues', values_format='d')
plt.title("Confusion Matrix - CRNN-GRU")
plt.savefig("results/confusion_matrix_crnn_gru.png")
plt.show()

# 🎯 Accuracy
acc = accuracy_score(y_true_cls, y_pred_cls)
print(f"✅ Accuracy: {acc:.4f}")
