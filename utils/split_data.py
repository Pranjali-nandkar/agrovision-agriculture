import os
import random
import shutil

# Path containing all class folders
SOURCE_DIR = "data/images/Raw"

# Output folders
TRAIN_DIR = "data/images/train"
VAL_DIR = "data/images/val"
TEST_DIR = "data/images/test"

# Split ratio
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

random.seed(42)

# Supported image extensions
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Iterate over every class folder
for class_name in os.listdir(SOURCE_DIR):

    class_path = os.path.join(SOURCE_DIR, class_name)

    # Skip if not a folder
    if not os.path.isdir(class_path):
        continue

    # Skip train/val/test folders if they already exist
    if class_name in ["train", "val", "test"]:
        continue

    # Get image list
    images = [
        img for img in os.listdir(class_path)
        if img.lower().endswith(IMAGE_EXTENSIONS)
    ]

    random.shuffle(images)

    total = len(images)

    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]

    # Create destination folders
    os.makedirs(os.path.join(TRAIN_DIR, class_name), exist_ok=True)
    os.makedirs(os.path.join(VAL_DIR, class_name), exist_ok=True)
    os.makedirs(os.path.join(TEST_DIR, class_name), exist_ok=True)

    # Copy files
    for img in train_images:
        shutil.copy2(
            os.path.join(class_path, img),
            os.path.join(TRAIN_DIR, class_name, img)
        )

    for img in val_images:
        shutil.copy2(
            os.path.join(class_path, img),
            os.path.join(VAL_DIR, class_name, img)
        )

    for img in test_images:
        shutil.copy2(
            os.path.join(class_path, img),
            os.path.join(TEST_DIR, class_name, img)
        )

    print(f"{class_name}: "
          f"Train={len(train_images)} "
          f"Val={len(val_images)} "
          f"Test={len(test_images)}")

print("\nDataset split completed successfully!")