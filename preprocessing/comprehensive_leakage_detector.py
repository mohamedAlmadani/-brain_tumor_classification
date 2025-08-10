import pickle
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns

# تحميل بيانات المرضى
with open('patient_data.pkl', 'rb') as f:
    patient_data = pickle.load(f)

# تحميل تقسيم المرضى
with open('data/processed/cleaned_split/patient_split.pkl', 'rb') as f:
    split = pickle.load(f)

# --- التحقق من عدد المرضى الكلي ---
total_patients = len(patient_data)
slices_count = sum(len(images) for images in patient_data.values())

# --- جمع كل معرفات المرضى في كل تقسيم ---
train_p = split['train']
val_p = split['val']
test_p = split['test']

# --- تحقق من التسرب ---
all_ids = train_p + val_p + test_p
unique_ids = set(all_ids)

issues = []
if len(all_ids) != len(unique_ids):
    issues.append("🔴 Duplicate patient IDs found across splits (possible leakage).")

if len(unique_ids) != total_patients:
    issues.append(f"🔴 CRITICAL: Missing patients in splits!\n    Expected: {total_patients}, Got: {len(unique_ids)}")

# --- طباعة ملخص ---
print("==========================================================")
print("🧠 LEAKAGE DETECTION SUMMARY")
print(f"Total Patients: {total_patients}")
print(f"Total Slices: {slices_count}\n")
print("Split Distribution:")
print(f"• Train: {len(train_p)} patients")
print(f"• Val:   {len(val_p)} patients")
print(f"• Test:  {len(test_p)} patients\n")
print(f"Issues Found: {len(issues)}")
print("Warnings: 0\n")

# --- حالة التسرب ---
if issues:
    print("Status: ❌ LEAKAGE DETECTED")
    print("\n".join(issues))
    print("\n🚫 TRAINING BLOCKED")
else:
    print("Status: ✅ NO LEAKAGE DETECTED")
    print("👍 You are safe to proceed with training.")

# --- رسم توزيع المرضى ---
plt.figure(figsize=(12, 6))

plt.subplot(1, 2, 1)
sns.barplot(x=['Train', 'Val', 'Test'], y=[len(train_p), len(val_p), len(test_p)])
plt.title("Patient Count per Split")
plt.ylabel("Number of Patients")

plt.subplot(1, 2, 2)
slice_counts = [
    sum(len(patient_data[pid]) for pid in train_p),
    sum(len(patient_data[pid]) for pid in val_p),
    sum(len(patient_data[pid]) for pid in test_p)
]
sns.barplot(x=['Train', 'Val', 'Test'], y=slice_counts)
plt.title("Slice Count per Split")
plt.ylabel("Number of Slices")

plt.tight_layout()
plt.show()
