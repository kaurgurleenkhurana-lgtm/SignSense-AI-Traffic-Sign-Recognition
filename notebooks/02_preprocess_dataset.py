
import pandas as pd
import numpy as np
import cv2

from pathlib import Path
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical
# ==================================
# PROJECT PATHS
# ==================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_DIR / "dataset"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

IMG_SIZE = 32
NUM_CLASSES = 43

print("=" * 50)
print("       SIGNSENSE AI - IMAGE PREPROCESSING")
print("=" * 50)

# ==================================
# LOAD TRAINING CSV
# ==================================

train_df = pd.read_csv(DATASET_DIR / "Train.csv")

images = []
labels = []

print("\nLoading training images...")

for index, row in train_df.iterrows():

    image_path = DATASET_DIR / row["Path"]

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    # OpenCV uses BGR; convert to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize image
    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    images.append(image)
    labels.append(int(row["ClassId"]))

    if (index + 1) % 5000 == 0:
        print(f"Processed {index + 1} images")

# ==================================
# CONVERT TO NUMPY ARRAYS
# ==================================

X = np.array(images, dtype=np.float32)
y = np.array(labels, dtype=np.int32)

# Normalize pixel values
X = X / 255.0

# One-hot encode labels
y_encoded = to_categorical(y, num_classes=NUM_CLASSES)

print("\nTraining data loaded successfully!")
print("Image shape:", X.shape)
print("Label shape:", y_encoded.shape)

# ==================================
# TRAIN / VALIDATION SPLIT
# ==================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTRAINING AND VALIDATION SPLIT")
print("Training images:", X_train.shape)
print("Validation images:", X_val.shape)

# ==================================
# LOAD TEST DATA
# ==================================

test_df = pd.read_csv(DATASET_DIR / "Test.csv")

X_test = []
y_test = []

print("\nLoading test images...")

for index, row in test_df.iterrows():

    image_path = DATASET_DIR / row["Path"]

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not load image: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    X_test.append(image)
    y_test.append(int(row["ClassId"]))

    if (index + 1) % 3000 == 0:
        print(f"Processed {index + 1} test images")

X_test = np.array(X_test, dtype=np.float32) / 255.0
y_test = np.array(y_test, dtype=np.int32)

y_test_encoded = to_categorical(
    y_test,
    num_classes=NUM_CLASSES
)

print("\nTEST DATA LOADED")
print("Test images:", X_test.shape)
print("Test labels:", y_test_encoded.shape)

# ==================================
# SAVE PREPROCESSED DATA
# ==================================

np.savez_compressed(
    OUTPUT_DIR / "preprocessed_data.npz",
    X_train=X_train,
    X_val=X_val,
    y_train=y_train,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test_encoded
)

print("\nPreprocessed data saved successfully!")

print("=" * 50)
print("       PREPROCESSING COMPLETED")
print("=" * 50)
