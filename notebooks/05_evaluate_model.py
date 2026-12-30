
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# ==================================
# PROJECT PATHS
# ==================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "outputs" / "preprocessed_data.npz"
MODEL_PATH = PROJECT_DIR / "models" / "signsense_best_model.keras"
OUTPUT_DIR = PROJECT_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 50)
print("       SIGNSENSE AI - MODEL EVALUATION")
print("=" * 50)

# ==================================
# LOAD TEST DATA
# ==================================

data = np.load(DATA_PATH)

X_test = data["X_test"]
y_test = np.argmax(data["y_test"], axis=1)

print("\nTest images:", X_test.shape)
print("Test labels:", y_test.shape)

# ==================================
# LOAD TRAINED MODEL
# ==================================

model = tf.keras.models.load_model(MODEL_PATH)

print("\nTrained model loaded successfully!")

# ==================================
# EVALUATE MODEL
# ==================================

loss, accuracy = model.evaluate(
    X_test,
    tf.keras.utils.to_categorical(y_test, 43),
    verbose=1
)

print("\nFINAL TEST RESULTS")
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Test Loss: {loss:.4f}")

# ==================================
# PREDICTIONS
# ==================================

predictions = model.predict(X_test, verbose=1)

y_pred = np.argmax(predictions, axis=1)

print("\nClassification Accuracy:")
print(f"{accuracy_score(y_test, y_pred) * 100:.2f}%")

# ==================================
# CLASSIFICATION REPORT
# ==================================

report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

with open(
    OUTPUT_DIR / "classification_report.txt",
    "w"
) as file:
    file.write(report)

# ==================================
# CONFUSION MATRIX
# ==================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(16, 13))

sns.heatmap(
    cm,
    cmap="Blues",
    annot=False,
    fmt="d"
)

plt.title("SignSense AI - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300
)

plt.show()

print("\nConfusion matrix saved successfully!")

print("\nMODEL EVALUATION COMPLETED!")
print("=" * 50)
