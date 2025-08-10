import os
import re

root_dir = 'data/processed/cleaned_split'

# أنماط يجب حذفها من الأسماء
patterns_to_remove = [
    r'\btrain[_\-]?', r'\btest[_\-]?', r'\bval[_\-]?',
    r'\bTr[-_]', r'\bTe[-_]', r'Tr-', r'Te-', r'Tr_', r'Te_'
]

def clean_filename(filename):
    new_name = filename
    for pattern in patterns_to_remove:
        new_name = re.sub(pattern, '', new_name, flags=re.IGNORECASE)
    return new_name

renamed = 0
for root, _, files in os.walk(root_dir):
    for file in files:
        if any(re.search(p, file, flags=re.IGNORECASE) for p in patterns_to_remove):
            old_path = os.path.join(root, file)
            new_file = clean_filename(file)
            new_path = os.path.join(root, new_file)
            os.rename(old_path, new_path)
            renamed += 1

print(f"✅ Done! Renamed {renamed} files.")
