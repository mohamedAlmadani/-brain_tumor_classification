import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from preprocessing.data_loader_sequence import load_patient_sequences

SEQUENCE_LENGTH = 20

# جرّب تحميل بيانات التدريب فقط
try:
    train_data, train_labels = load_patient_sequences('data/processed/train_sequences', seq_len=SEQUENCE_LENGTH)
    print("✅ تم تحميل بيانات التدريب بنجاح!")
    print(f"📦 شكل البيانات: {train_data.shape}")
    print(f"🔢 عدد التسميات: {len(train_labels)}")
except Exception as e:
    print(f"❌ حصل خطأ أثناء التحميل: {e}")
