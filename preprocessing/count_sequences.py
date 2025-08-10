import os

def count_data(root_dir):
    stats = {}
    for split in ['train_sequences', 'test_sequences']:
        split_path = os.path.join(root_dir, split)
        stats[split] = {}
        for tumor in os.listdir(split_path):
            tumor_path = os.path.join(split_path, tumor)
            patients = os.listdir(tumor_path)
            num_patients = len(patients)
            slice_counts = []
            for p in patients:
                patient_dir = os.path.join(tumor_path, p)
                # assume each file is one slice image
                slice_counts.append(len(os.listdir(patient_dir)))
            stats[split][tumor] = {
                'num_patients': num_patients,
                'total_slices': sum(slice_counts),
                'avg_slices_per_patient': sum(slice_counts)/num_patients if num_patients else 0,
                'min_slices': min(slice_counts) if slice_counts else 0,
                'max_slices': max(slice_counts) if slice_counts else 0,
            }
    return stats

if __name__ == '__main__':
    import json
    root = os.path.join(os.getcwd(), 'data', 'processed')
    result = count_data(root)
    print(json.dumps(result, indent=4))
