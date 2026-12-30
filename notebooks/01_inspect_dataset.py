
import os
import pandas as pd
from pathlib import Path

# ==================================
# DATASET PATH
# ==================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"

print("=" * 50)
print("       SIGNSENSE AI - DATASET INSPECTION")
print("=" * 50)

# ==================================
# CHECK DATASET FOLDER
# ==================================

if not DATASET_DIR.exists():
    raise FileNotFoundError("Dataset folder not found!")

print("\nDataset folder found:", DATASET_DIR)

# ==================================
# CHECK FOLDERS AND FILES
# ==================================

print("\n1. DATASET CONTENTS")

for item in DATASET_DIR.iterdir():

    if item.is_dir():
        image_count = sum(
            1 for file in item.rglob("*")
            if file.suffix.lower() in [".png", ".jpg", ".jpeg", ".ppm"]
        )

        print(f"{item.name} folder: {image_count} images")

    else:
        print(f"{item.name} file")

# ==================================
# INSPECT CSV FILES
# ==================================

print("\n2. CSV FILE INSPECTION")

for csv_name in ["Train.csv", "Test.csv", "Meta.csv"]:

    csv_path = DATASET_DIR / csv_name

    if csv_path.exists():

        df = pd.read_csv(csv_path)

        print(f"\n{csv_name}")
        print("Rows and columns:", df.shape)
        print("Column names:", list(df.columns))
        print(df.head(3))

    else:
        print(f"\n{csv_name} not found.")

# ==================================
# COUNT TRAINING CLASSES
# ==================================

train_dir = DATASET_DIR / "Train"

if train_dir.exists():

    class_folders = [
        folder for folder in train_dir.iterdir()
        if folder.is_dir()
    ]

    print("\n3. TRAINING CLASSES")
    print("Number of class folders:", len(class_folders))

    print("Class folder names:")
    print(sorted(folder.name for folder in class_folders))

print("\n" + "=" * 50)
print("       DATASET INSPECTION COMPLETED")
print("=" * 50)
