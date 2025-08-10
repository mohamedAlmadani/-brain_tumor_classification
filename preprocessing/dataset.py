import os
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import Sequence, load_img, img_to_array

from preprocessing.transforms import get_train_transforms, get_val_transforms
from preprocessing.utils import get_patient_sequences


class BrainTumorSeqDataset(Sequence):
    def __init__(self, data_dir, sequence_length, image_size, batch_size, transform=None, shuffle=True):
        self.data = list(get_patient_sequences(data_dir, sequence_length))
        self.sequence_length = sequence_length
        self.image_size = image_size if isinstance(image_size, tuple) else (image_size, image_size)
        self.batch_size = batch_size
        self.transform = transform
        self.shuffle = shuffle

        if self.shuffle:
            random.shuffle(self.data)

    def __len__(self):
        return int(np.ceil(len(self.data) / self.batch_size))

    def __getitem__(self, idx):
        batch = self.data[idx * self.batch_size: (idx + 1) * self.batch_size]
        images = [self._load_and_preprocess(p) for p in batch]
        labels = [p[1] for p in batch]
        return np.array(images), tf.keras.utils.to_categorical(labels, num_classes=4)

    def on_epoch_end(self):
        if self.shuffle:
            random.shuffle(self.data)

    def _load_and_preprocess(self, sequence):
        if not sequence or not sequence[0]:
            print(f"[⚠️ تحذير] تم تمرير تسلسل فارغ: {sequence}")
            return np.zeros((self.sequence_length, self.image_size[0], self.image_size[1], 1), dtype=np.float32)

        images = []
        for img_path in sequence[0]:
            img = load_img(img_path, color_mode="grayscale", target_size=self.image_size)
            img = img_to_array(img)
            img = img.astype("float32") / 255.0

            if self.transform:
                augmented = self.transform(image=img)
                img = augmented["image"]

            images.append(img)

        return np.array(images)
