import os
import shutil
import random

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

source_dir = os.path.join(BASE_DIR, "data")   # Folder containing your class subfolders
output_dir = os.path.join(BASE_DIR, "dataa")  # New folder that will be created
split_ratio = 0.8                             # 80% train, 20% val

if not os.path.isdir(source_dir):
    raise FileNotFoundError(f"Source dataset folder not found: {source_dir}")

random.seed(42)  # Keeps the split consistent if you run it again

for class_name in os.listdir(source_dir):
    class_path = os.path.join(source_dir, class_name)
    if not os.path.isdir(class_path):
        continue

    images = [
        f for f in os.listdir(class_path)
        if os.path.isfile(os.path.join(class_path, f))
    ]
    random.shuffle(images)

    split_index = int(len(images) * split_ratio)
    train_images = images[:split_index]
    val_images = images[split_index:]

    # Create train and val folders for this class
    train_dir = os.path.join(output_dir, "train", class_name)
    val_dir = os.path.join(output_dir, "val", class_name)
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    # Copy images
    for img in train_images:
        shutil.copy2(os.path.join(class_path, img), os.path.join(train_dir, img))
    for img in val_images:
        shutil.copy2(os.path.join(class_path, img), os.path.join(val_dir, img))

    print(f"{class_name}: {len(train_images)} train, {len(val_images)} val")

print("Done! Data split saved in:", output_dir)