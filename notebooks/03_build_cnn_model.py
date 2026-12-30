
import tensorflow as tf
from tensorflow.keras import layers, models
from pathlib import Path

# ==================================
# PROJECT CONFIGURATION
# ==================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

IMG_SIZE = 32
NUM_CLASSES = 43

print("=" * 50)
print("       SIGNSENSE AI - CNN MODEL")
print("=" * 50)

# ==================================
# BUILD CNN MODEL
# ==================================

model = models.Sequential([

    layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

    # First convolution block
    layers.Conv2D(
        32, (3, 3),
        activation="relu",
        padding="same"
    ),

    layers.BatchNormalization(),

    layers.Conv2D(
        32, (3, 3),
        activation="relu",
        padding="same"
    ),

    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Second convolution block
    layers.Conv2D(
        64, (3, 3),
        activation="relu",
        padding="same"
    ),

    layers.BatchNormalization(),

    layers.Conv2D(
        64, (3, 3),
        activation="relu",
        padding="same"
    ),

    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Third convolution block
    layers.Conv2D(
        128, (3, 3),
        activation="relu",
        padding="same"
    ),

    layers.BatchNormalization(),

    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),

    # Classification layers
    layers.Flatten(),

    layers.Dense(256, activation="relu"),

    layers.Dropout(0.5),

    layers.Dense(
        NUM_CLASSES,
        activation="softmax"
    )

])

# ==================================
# COMPILE MODEL
# ==================================

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# ==================================
# DISPLAY MODEL
# ==================================

model.summary()

# ==================================
# SAVE MODEL ARCHITECTURE
# ==================================

model.save(
    MODEL_DIR / "signsense_cnn_untrained.keras"
)

print("\nCNN model created successfully!")
print("Model saved inside models folder.")

print("=" * 50)
