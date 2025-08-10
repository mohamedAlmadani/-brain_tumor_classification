import os
import shutil

SEQ_LENGTH = 20  # طول التسلسل لكل مريض
classes = ['glioma', 'meningioma', 'pituitary', 'notumor']

def organize_patient_sequences(input_dir, output_dir, seq_length):
    os.makedirs(output_dir, exist_ok=True)

    for cls in classes:
        class_input_dir = os.path.join(input_dir, cls)
        class_output_dir = os.path.join(output_dir, cls)
        os.makedirs(class_output_dir, exist_ok=True)

        images = sorted([img for img in os.listdir(class_input_dir) if img.endswith(('.jpg', '.jpeg', '.png'))])

        patient_id = 1
        for i in range(0, len(images), seq_length):
            patient_images = images[i:i + seq_length]

            # فقط نأخذ التسلسلات التي تحتوي على 15 صورة كاملة
            if len(patient_images) == seq_length:
                patient_folder = os.path.join(class_output_dir, f'Patient_{patient_id:03d}')
                os.makedirs(patient_folder, exist_ok=True)

                for img_name in patient_images:
                    src = os.path.join(class_input_dir, img_name)
                    dst = os.path.join(patient_folder, img_name)
                    shutil.copy(src, dst)

                patient_id += 1

if __name__ == '__main__':
    # تجهيز بيانات التدريب
    organize_patient_sequences('data/raw/Training', 'data/processed/train_sequences', SEQ_LENGTH)

    # تجهيز بيانات الاختبار
    organize_patient_sequences('data/raw/Testing', 'data/processed/test_sequences', SEQ_LENGTH)

    print("✅ تم تنظيم التسلسلات بنجاح!")
