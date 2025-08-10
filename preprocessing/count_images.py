import os
from collections import defaultdict

def count_images_in_dataset(dataset_path):
    """
    Count number of images in each class subfolder under dataset_path.
    Args:
        dataset_path (str): Path to either Training or Testing folder.
    Returns:
        dict: Dictionary with class names and number of images.
    """
    class_counts = defaultdict(int)
    for class_name in sorted(os.listdir(dataset_path)):
        class_path = os.path.join(dataset_path, class_name)
        if os.path.isdir(class_path):
            images = [f for f in os.listdir(class_path) if f.endswith(('.jpg', '.png', '.jpeg'))]
            class_counts[class_name] = len(images)
    return class_counts

if __name__ == "__main__":
    training_dir = 'data/raw/Training'
    testing_dir = 'data/raw/Testing'

    print("📊 Training set:")
    training_counts = count_images_in_dataset(training_dir)
    for cls, count in training_counts.items():
        print(f"  {cls}: {count} images")

    print("\n📊 Testing set:")
    testing_counts = count_images_in_dataset(testing_dir)
    for cls, count in testing_counts.items():
        print(f"  {cls}: {count} images")
