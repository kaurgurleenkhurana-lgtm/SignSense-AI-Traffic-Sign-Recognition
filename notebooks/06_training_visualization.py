
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
HISTORY_PATH = PROJECT_DIR / "outputs" / "training_history.npy"
OUTPUT_DIR = PROJECT_DIR / "outputs"

# Load training history
history = np.load(HISTORY_PATH, allow_pickle=True).item()

print("Training history loaded successfully!")
print("Available metrics:", list(history.keys()))

# 1. Accuracy graph
plt.figure(figsize=(10, 6))

plt.plot(history["accuracy"], label="Training Accuracy")
plt.plot(history["val_accuracy"], label="Validation Accuracy")

plt.title("SignSense AI - Model Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "training_accuracy.png", dpi=300)
plt.show()

# 2. Loss graph
plt.figure(figsize=(10, 6))

plt.plot(history["loss"], label="Training Loss")
plt.plot(history["val_loss"], label="Validation Loss")

plt.title("SignSense AI - Model Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "training_loss.png", dpi=300)
plt.show()

print("\nBoth graphs saved successfully!")
print("Location: outputs folder")
