import os
import numpy as np

def get_patient_sequences(dataset_path, sequence_length):
    patient_dirs = sorted([os.path.join(dataset_path, d) for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))])

    sequences = []
    labels = []

    label_map = {
        'glioma': 0,
        'meningioma': 1,
        'pituitary': 2,
        'no_tumor': 3
    }

    for patient_dir in patient_dirs:
        class_name = os.path.basename(patient_dir).lower()
        label = label_map.get(class_name)
        if label is None:
            continue

        image_paths = sorted([
            os.path.join(patient_dir, f)
            for f in os.listdir(patient_dir)
            if f.endswith((".png", ".jpg", ".jpeg"))
        ])

        # تقسيم الصور إلى تسلسلات بطول sequence_length
        for i in range(0, len(image_paths) - sequence_length + 1, sequence_length):
            sequence = image_paths[i:i + sequence_length]
            sequences.append(sequence)
            labels.append(label)

    return sequences, labels
