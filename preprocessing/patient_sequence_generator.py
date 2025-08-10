# preprocessing/patient_sequence_generator.py

import numpy as np
import tensorflow as tf
import os

class PatientSequenceGenerator(tf.keras.utils.Sequence):
    def __init__(self, data_dir, batch_size=2, seq_len=20, img_size=(224, 224), num_classes=4, shuffle=True):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.img_size = img_size
        self.num_classes = num_classes
        self.shuffle = shuffle
        self.patient_dirs = [
            os.path.join(data_dir, d) for d in os.listdir(data_dir)
            if os.path.isdir(os.path.join(data_dir, d))
        ]
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.patient_dirs) / self.batch_size))

    def on_epoch_end(self):
        self.indices = np.arange(len(self.patient_dirs))
        if self.shuffle:
            np.random.shuffle(self.indices)

    def __getitem__(self, index):
        batch_indices = self.indices[index*self.batch_size:(index+1)*self.batch_size]
        batch_x, batch_y = [], []

        for idx in batch_indices:
            patient_path = self.patient_dirs[idx]
            images = sorted([
                os.path.join(patient_path, f) for f in os.listdir(patient_path)
                if f.endswith(('.jpg', '.png', '.jpeg'))
            ])[:self.seq_len]

            img_seq = []
            for img_path in images:
                img = tf.keras.utils.load_img(img_path, target_size=self.img_size)
                img = tf.keras.utils.img_to_array(img) / 255.0
                img_seq.append(img)

            while len(img_seq) < self.seq_len:
                img_seq.append(np.zeros((*self.img_size, 3)))

            img_seq = np.stack(img_seq)

            label_path = os.path.join(patient_path, "label.txt")
            with open(label_path, "r") as f:
                label = int(f.read().strip())

            batch_x.append(img_seq)
            batch_y.append(tf.keras.utils.to_categorical(label, num_classes=self.num_classes))

        return np.array(batch_x), np.array(batch_y)
