import os
import re

# المسار إلى مجلد cleaned_split
root_dir = 'data/processed/cleaned_split'

# الكلمات التي تشير إلى التسرب
indicators = ['train', 'test', 'val']

renamed_count = 0

for split in ['train', 'val', 'test']:
    split_path = os.path.join(root_dir, split)
    for cls in os.listdir(split_path):
        cls_path = os.path.join(split_path, cls)
        if not os.path.isdir(cls_path):
            continue

        for filename in os.listdir(cls_path):
            old_path = os.path.join(cls_path, filename)

            # نحاول إزالة المؤشرات إن وجدت
            new_filename = re.sub(r'(train_|test_|val_|train-|test-|val-)', '', filename, flags=re.IGNORECASE)

            if new_filename != filename:
                new_path = os.path.join(cls_path, new_filename)
                os.rename(old_path, new_path)
                renamed_count += 1

print(f"✅ Done! Total files renamed: {renamed_count}")
