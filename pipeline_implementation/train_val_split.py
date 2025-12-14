import os
import shutil
import random

# CONFIG
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Absolute paths for input
DATASET_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "dataset"))
IMAGE_DIR = os.path.join(DATASET_DIR, "images")
LABEL_DIR = os.path.join(DATASET_DIR, "labels")
YAML_SRC = os.path.join(DATASET_DIR, "data.yaml")

#  Absolute paths for output
OUTPUT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "dataset_split"))
TRAIN_RATIO = 0.8 

# Create output directories
for split in ["train", "val"]:
    os.makedirs(os.path.join(OUTPUT_DIR, "images", split), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "labels", split), exist_ok=True)

# Get image files
images = [f for f in os.listdir(IMAGE_DIR)
          if f.lower().endswith((".jpg", ".jpeg", ".png"))]

random.shuffle(images)
train_size = int(len(images) * TRAIN_RATIO)

train_files = images[:train_size]
val_files = images[train_size:]

# Copy files to test and val directories
def copy_pair(file_list, split):
    for img_name in file_list:
        img_src = os.path.join(IMAGE_DIR, img_name)
        img_dst = os.path.join(OUTPUT_DIR, "images", split, img_name)

        label_name = os.path.splitext(img_name)[0] + ".txt"
        label_src = os.path.join(LABEL_DIR, label_name)
        label_dst = os.path.join(OUTPUT_DIR, "labels", split, label_name)

        shutil.copy(img_src, img_dst)
        if os.path.exists(label_src):
            shutil.copy(label_src, label_dst)
        else:
            print(f"⚠️ Missing label for: {img_name}")

print("Copying train files...")
copy_pair(train_files, "train")

print("Copying validation files...")
copy_pair(val_files, "val")

# Copy data.yaml to output directory
if os.path.exists(YAML_SRC):
    print("Copying data.yaml...")
    YAML_DST = os.path.join(OUTPUT_DIR, "data.yaml")
    shutil.copy(YAML_SRC, YAML_DST)
    print(f"✅ data.yaml copied to {OUTPUT_DIR}")
else:
    print(f"❌ Error: data.yaml not found at {YAML_SRC}")

print("\n✅ Split Complete!")
print(f" - Train: {len(train_files)} images")
print(f" - Val:   {len(val_files)} images")