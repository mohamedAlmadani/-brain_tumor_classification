import os

BASE_DIR = "data/processed"
categories = ['glioma', 'meningioma', 'pituitary', 'notumor']

for split in ['train_sequences', 'test_sequences']:
    print(f"\n📂 معالجة: {split}")
    for category in categories:
        category_path = os.path.join(BASE_DIR, split, category)
        if not os.path.exists(category_path):
            print(f"❌ المجلد غير موجود: {category_path}")
            continue

        for patient_folder in os.listdir(category_path):
            patient_path = os.path.join(category_path, patient_folder)
            if not os.path.isdir(patient_path):
                continue

            label_file = os.path.join(patient_path, 'label.txt')
            if not os.path.exists(label_file):
                with open(label_file, 'w') as f:
                    f.write(category)
                print(f"✅ تم إنشاء: {label_file}")
            else:
                print(f"✔️ موجود مسبقًا: {label_file}")
