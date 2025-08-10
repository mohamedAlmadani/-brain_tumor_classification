import os
import re

base_dir = 'data/processed/cleaned_split'

# الأنماط التي يجب حذفها من أسماء الملفات
patterns = ['train_', 'test_', 'val_']

renamed_files = 0

for root, dirs, files in os.walk(base_dir):
    for fname in files:
        new_name = fname
        for p in patterns:
            new_name = new_name.replace(p, '')
        if new_name != fname:
            src = os.path.join(root, fname)
            dst = os.path.join(root, new_name)
            os.rename(src, dst)
            renamed_files += 1

print(f"✅ Done! Renamed {renamed_files} files.")
