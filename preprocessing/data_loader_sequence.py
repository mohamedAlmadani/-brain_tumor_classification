import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import to_categorical, load_img, img_to_array
import albumentations as A
import cv2
from sklearn.utils.class_weight import compute_class_weight
import random

class AdvancedDataLoader:
    def __init__(self, data_dir, seq_len=20, img_size=(384, 384), num_classes=4):
        self.data_dir = data_dir
        self.seq_len = seq_len
        self.img_size = img_size
        self.num_classes = num_classes
        self.label_map = {"glioma": 0, "meningioma": 1, "pituitary": 2, "notumor": 3}
        
    def get_advanced_augmentation(self, training=True):
        """تعريف التحسينات المتقدمة للصور"""
        if training:
            return A.Compose([
                # التحويلات الهندسية
                A.RandomRotate90(p=0.6),
                A.Flip(p=0.6),
                A.ShiftScaleRotate(
                    shift_limit=0.15, 
                    scale_limit=0.15, 
                    rotate_limit=25, 
                    border_mode=cv2.BORDER_REFLECT, 
                    p=0.7
                ),
                
                # التشويهات المتقدمة
                A.OneOf([
                    A.GridDistortion(num_steps=5, distort_limit=0.3, p=1.0),
                    A.ElasticTransform(alpha=120, sigma=120 * 0.05, alpha_affine=120 * 0.03, p=1.0),
                    A.OpticalDistortion(distort_limit=0.3, shift_limit=0.3, p=1.0),
                ], p=0.4),
                
                # التشويش والضبابية
                A.OneOf([
                    A.GaussNoise(var_limit=(20.0, 80.0), p=1.0),
                    A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
                    A.MultiplicativeNoise(multiplier=(0.9, 1.1), per_channel=True, p=1.0),
                ], p=0.4),
                
                A.OneOf([
                    A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                    A.MotionBlur(blur_limit=7, p=1.0),
                    A.MedianBlur(blur_limit=5, p=1.0),
                ], p=0.3),
                
                # تعديلات الألوان والإضاءة
                A.OneOf([
                    A.RandomBrightnessContrast(
                        brightness_limit=0.3, 
                        contrast_limit=0.3, 
                        p=1.0
                    ),
                    A.HueSaturationValue(
                        hue_shift_limit=15, 
                        sat_shift_limit=25, 
                        val_shift_limit=25, 
                        p=1.0
                    ),
                    A.ColorJitter(
                        brightness=0.2, 
                        contrast=0.2, 
                        saturation=0.2, 
                        hue=0.1, 
                        p=1.0
                    ),
                ], p=0.5),
                
                A.OneOf([
                    A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1.0),
                    A.Equalize(mode='cv', by_channels=True, p=1.0),
                    A.RandomGamma(gamma_limit=(70, 130), p=1.0),
                ], p=0.3),
                
                # قطع وإخفاء أجزاء
                A.OneOf([
                    A.CoarseDropout(
                        max_holes=12, 
                        max_height=40, 
                        max_width=40, 
                        min_holes=1,
                        min_height=8, 
                        min_width=8, 
                        fill_value=0, 
                        p=1.0
                    ),
                    A.Cutout(
                        num_holes=8, 
                        max_h_size=32, 
                        max_w_size=32, 
                        fill_value=0, 
                        p=1.0
                    ),
                ], p=0.4),
                
                # تحسينات الحواف والتفاصيل
                A.OneOf([
                    A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=1.0),
                    A.UnsharpMask(blur_limit=(3, 7), sigma_limit=0.0, alpha=(0.2, 0.5), threshold=10, p=1.0),
                ], p=0.2),
                
            ], p=1.0)
        else:
            # للاختبار: تحسينات بسيطة فقط
            return A.Compose([
                A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=0.5),
            ], p=0.3)
    
    def preprocess_image(self, img_path, transform=None):
        """تحميل ومعالجة الصورة مع التحسينات"""
        try:
            # تحميل الصورة
            img = load_img(img_path, target_size=self.img_size)
            img_array = img_to_array(img).astype(np.uint8)
            
            # تطبيق التحسينات
            if transform:
                img_array = transform(image=img_array)['image']
            
            # تطبيع القيم
            img_array = img_array.astype(np.float32) / 255.0
            
            # تحسين التباين (اختياري)
            img_array = self.enhance_contrast(img_array)
            
            return img_array
            
        except Exception as e:
            print(f"Error processing image {img_path}: {e}")
            return np.zeros((*self.img_size, 3), dtype=np.float32)
    
    def enhance_contrast(self, img, alpha=1.1, beta=10):
        """تحسين التباين بشكل بسيط"""
        img = np.clip(img * alpha + beta/255.0, 0, 1)
        return img
    
    def smart_sequence_sampling(self, image_files, seq_len):
        """اختيار ذكي للصور من التسلسل"""
        if len(image_files) <= seq_len:
            return image_files
        
        # استراتيجيات مختلفة للاختيار
        strategy = random.choice(['uniform', 'start_heavy', 'end_heavy', 'middle_heavy'])
        
        if strategy == 'uniform':
            # توزيع منتظم
            indices = np.linspace(0, len(image_files)-1, seq_len, dtype=int)
        elif strategy == 'start_heavy':
            # التركيز على البداية
            indices = np.concatenate([
                np.arange(0, min(seq_len//2, len(image_files))),
                np.linspace(seq_len//2, len(image_files)-1, seq_len - seq_len//2, dtype=int)
            ])
        elif strategy == 'end_heavy':
            # التركيز على النهاية
            indices = np.concatenate([
                np.linspace(0, len(image_files) - seq_len//2 - 1, seq_len - seq_len//2, dtype=int),
                np.arange(len(image_files) - seq_len//2, len(image_files))
            ])
        else:  # middle_heavy
            # التركيز على الوسط
            start = len(image_files) // 4
            end = 3 * len(image_files) // 4
            indices = np.linspace(start, end, seq_len, dtype=int)
        
        return [image_files[i] for i in indices[:seq_len]]
    
    def load_patient_sequences(self, augment=False, balance_classes=True):
        """تحميل تسلسلات الصور مع التحسينات المتقدمة"""
        X, y, patient_info = [], [], []
        transform = self.get_advanced_augmentation(training=augment) if augment else None
        
        # جمع معلومات الفئات أولاً لحساب الأوزان
        class_counts = {i: 0 for i in range(self.num_classes)}
        
        for category in sorted(os.listdir(self.data_dir)):
            category_path = os.path.join(self.data_dir, category)
            if not os.path.isdir(category_path): 
                continue
            
            label = self.label_map.get(category.lower())
            if label is None: 
                continue
            
            patients_in_category = [d for d in os.listdir(category_path) 
                                  if os.path.isdir(os.path.join(category_path, d))]
            
            for patient_folder in sorted(patients_in_category):
                patient_path = os.path.join(category_path, patient_folder)
                
                image_files = sorted([
                    os.path.join(patient_path, f) 
                    for f in os.listdir(patient_path)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.tiff'))
                ])
                
                if len(image_files) == 0:
                    continue
                
                # اختيار ذكي للصور
                selected_images = self.smart_sequence_sampling(image_files, self.seq_len)
                
                img_seq = []
                for img_path in selected_images:
                    img = self.preprocess_image(img_path, transform)
                    img_seq.append(img)
                
                # Padding للتسلسلات القصيرة
                while len(img_seq) < self.seq_len:
                    if len(img_seq) > 0:
                        # تكرار آخر صورة مع تشويش بسيط
                        last_img = img_seq[-1].copy()
                        if augment:
                            noise = np.random.normal(0, 0.01, last_img.shape)
                            last_img = np.clip(last_img + noise, 0, 1)
                        img_seq.append(last_img)
                    else:
                        img_seq.append(np.zeros((*self.img_size, 3), dtype=np.float32))
                
                X.append(np.stack(img_seq))
                y.append(to_categorical(label, num_classes=self.num_classes))
                patient_info.append({
                    'category': category,
                    'patient': patient_folder,
                    'num_images': len(image_files)
                })
                class_counts[label] += 1
        
        X = np.array(X)
        y = np.array(y)
        
        print(f"✅ Loaded {len(X)} sequences")
        print(f"📊 Class distribution: {class_counts}")
        
        if balance_classes and augment:
            X, y = self.balance_dataset(X, y, class_counts)
        
        return X, y, patient_info
    
    def balance_dataset(self, X, y, class_counts):
        """توازن البيانات عن طريق التكرار والتحسين"""
        max_samples = max(class_counts.values())
        balanced_X, balanced_y = [], []
        
        # تجميع العينات حسب الفئة
        class_samples = {i: [] for i in range(self.num_classes)}
        class_labels = {i: [] for i in range(self.num_classes)}
        
        for i, label_vec in enumerate(y):
            label = np.argmax(label_vec)
            class_samples[label].append(X[i])
            class_labels[label].append(label_vec)
        
        # إعادة أخذ عينات لكل فئة
        transform = self.get_advanced_augmentation(training=True)
        
        for class_idx in range(self.num_classes):
            current_samples = class_samples[class_idx]
            current_labels = class_labels[class_idx]
            
            if len(current_samples) == 0:
                continue
            
            # إضافة العينات الأصلية
            balanced_X.extend(current_samples)
            balanced_y.extend(current_labels)
            
            # إضافة عينات إضافية مع تحسينات متقدمة
            needed_samples = max_samples - len(current_samples)
            
            for _ in range(needed_samples):
                # اختيار عينة عشوائية للتكرار
                sample_idx = np.random.randint(0, len(current_samples))
                original_sequence = current_samples[sample_idx].copy()
                
                # تطبيق تحسينات على كل إطار في التسلسل
                augmented_sequence = []
                for frame in original_sequence:
                    # تحويل إلى uint8 للتحسين
                    frame_uint8 = (frame * 255).astype(np.uint8)
                    augmented_frame = transform(image=frame_uint8)['image']
                    augmented_frame = augmented_frame.astype(np.float32) / 255.0
                    augmented_sequence.append(augmented_frame)
                
                balanced_X.append(np.stack(augmented_sequence))
                balanced_y.append(current_labels[sample_idx])
        
        # خلط البيانات
        indices = np.random.permutation(len(balanced_X))
        balanced_X = np.array(balanced_X)[indices]
        balanced_y = np.array(balanced_y)[indices]
        
        print(f"📈 Balanced dataset: {len(balanced_X)} samples")
        return balanced_X, balanced_y
    
    def get_class_weights(self, y):
        """حساب أوزان الفئات للتدريب المتوازن"""
        y_flat = np.argmax(y, axis=1)
        class_weights = compute_class_weight(
            'balanced',
            classes=np.unique(y_flat),
            y=y_flat
        )
        return dict(enumerate(class_weights))
    
    def create_data_generator(self, X, y, batch_size=4, shuffle=True):
        """إنشاء مولد بيانات مخصص"""
        dataset = tf.data.Dataset.from_tensor_slices((X, y))
        
        if shuffle:
            dataset = dataset.shuffle(buffer_size=len(X))
        
        dataset = dataset.batch(batch_size)
        dataset = dataset.prefetch(tf.data.AUTOTUNE)
        
        return dataset

# دالة مساعدة لحفظ وتحميل البيانات المعالجة
def save_processed_data(X, y, patient_info, filepath):
    """حفظ البيانات المعالجة"""
    np.savez_compressed(
        filepath,
        X=X,
        y=y,
        patient_info=patient_info
    )
    print(f"✅ Data saved to {filepath}")

def load_processed_data(filepath):
    """تحميل البيانات المعالجة"""
    data = np.load(filepath, allow_pickle=True)
    return data['X'], data['y'], data['patient_info']

# مثال على الاستخدام
if __name__ == "__main__":
    # إعداد البيانات
    TRAIN_DIR = "data/processed/train_sequences"
    TEST_DIR = "data/processed/test_sequences"
    
    # تحميل بيانات التدريب
    train_loader = AdvancedDataLoader(
        TRAIN_DIR, 
        seq_len=20, 
        img_size=(384, 384), 
        num_classes=4
    )
    
    X_train, y_train, train_info = train_loader.load_patient_sequences(
        augment=True, 
        balance_classes=True
    )
    
    # تحميل بيانات الاختبار
    test_loader = AdvancedDataLoader(
        TEST_DIR, 
        seq_len=20, 
        img_size=(384, 384), 
        num_classes=4
    )
    
    X_test, y_test, test_info = test_loader.load_patient_sequences(
        augment=False, 
        balance_classes=False
    )
    
    # حساب أوزان الفئات
    class_weights = train_loader.get_class_weights(y_train)
    print(f"📊 Class weights: {class_weights}")
    
    # حفظ البيانات المعالجة (اختياري)
    save_processed_data(X_train, y_train, train_info, "processed_train_data.npz")
    save_processed_data(X_test, y_test, test_info, "processed_test_data.npz")
    
    print(f"✅ Final shapes - Train: {X_train.shape}, Test: {X_test.shape}")