# 📁 preprocessing/test_data.py
import os

def get_patient_ids(root_dir):
    patient_ids = set()
    for tumor_class in os.listdir(root_dir):
        class_path = os.path.join(root_dir, tumor_class)
        if not os.path.isdir(class_path):
            continue
        for patient in os.listdir(class_path):
            full_id = f"{tumor_class}/{patient}"
            patient_ids.add(full_id)
    return patient_ids

def test_no_data_leakage(train_dir, test_dir):
    train_ids = get_patient_ids(train_dir)
    test_ids = get_patient_ids(test_dir)
    intersection = train_ids.intersection(test_ids)
    assert len(intersection) == 0, f"❌ Leakage found! Shared patients: {intersection}"
    print("✅ No data leakage detected between training and testing sets.")

if __name__ == "__main__":
    test_no_data_leakage("data/processed/train_sequences", "data/processed/test_sequences")
