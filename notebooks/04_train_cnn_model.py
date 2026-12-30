
import numpy as np
import tensorflow as tf

from pathlib import Path
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

# ==================================
# PROJECT PATHS
# ==================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "outputs" / "preprocessed_data.npz"
MODEL_PATH = PROJECT_DIR / "models" / "signsense_best_model.keras"
HISTORY_PATH = PROJECT_DIR / "outputs" / "training_history.npy"

print("=" * 50)
print("       SIGNSENSE AI - CNN TRAINING")
print("=" * 50)

# ==================================
# LOAD PREPROCESSED DATA
# ==================================

print("\nLoading preprocessed data...")

data = np.load(DATA_PATH)

X_train = data["X_train"]
X_val = data["X_val"]

y_train = data["y_train"]
y_val = data["y_val"]

print("Training images:", X_train.shape)
print("Validation images:", X_val.shape)

# ==================================
# LOAD CNN MODEL
# ==================================

model_path = PROJECT_DIR / "models" / "signsense_cnn_untrained.keras"

model = tf.keras.models.load_model(model_path)

print("\nCNN model loaded successfully!")

# ==================================
# CALLBACKS
# ==================================

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=0.00001,
    verbose=1
)

# ==================================
# TRAIN MODEL
# ==================================

print("\nStarting CNN training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=64,
    callbacks=[
        early_stopping,
        checkpoint,
        reduce_lr
    ],
    verbose=1
)

# ==================================
# SAVE TRAINING HISTORY
# ==================================

np.save(
    HISTORY_PATH,
    history.history
)

print("\nTraining completed!")

print("Best model saved at:", MODEL_PATH)
print("Training history saved at:", HISTORY_PATH)

print("=" * 50)
