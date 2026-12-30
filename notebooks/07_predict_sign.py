
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from pathlib import Path
from tkinter import Tk, filedialog
from PIL import Image

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "signsense_best_model.keras"

# Load trained model
print("Loading SignSense AI model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

# Traffic sign class names
CLASS_NAMES = [
    "Speed limit (20 km/h)",
    "Speed limit (30 km/h)",
    "Speed limit (50 km/h)",
    "Speed limit (60 km/h)",
    "Speed limit (70 km/h)",
    "Speed limit (80 km/h)",
    "End of speed limit (80 km/h)",
    "Speed limit (100 km/h)",
    "Speed limit (120 km/h)",
    "No passing",
    "No passing for vehicles over 3.5 tons",
    "Right-of-way at intersection",
    "Priority road",
    "Yield",
    "Stop",
    "No vehicles",
    "Vehicles over 3.5 tons prohibited",
    "No entry",
    "General caution",
    "Dangerous curve to the left",
    "Dangerous curve to the right",
    "Double curve",
    "Bumpy road",
    "Slippery road",
    "Road narrows on the right",
    "Road work",
    "Traffic signals",
    "Pedestrians",
    "Children crossing",
    "Bicycles crossing",
    "Beware of ice/snow",
    "Wild animals crossing",
    "End of all speed and passing limits",
    "Turn right ahead",
    "Turn left ahead",
    "Ahead only",
    "Go straight or right",
    "Go straight or left",
    "Keep right",
    "Keep left",
    "Roundabout mandatory",
    "End of no passing",
    "End of no passing by vehicles over 3.5 tons"
]

# Open file picker
root = Tk()
root.withdraw()
root.attributes("-topmost", True)

image_path = filedialog.askopenfilename(
    title="Select a Traffic Sign Image",
    filetypes=[
        ("Image files", "*.jpg *.jpeg *.png *.bmp"),
        ("All files", "*.*")
    ]
)

root.destroy()

if not image_path:
    print("No image selected. Prediction cancelled.")
    raise SystemExit

# Load and preprocess image
image = Image.open(image_path).convert("RGB")
display_image = image.copy()

image = image.resize((32, 32))
image_array = np.array(image, dtype=np.float32) / 255.0
image_array = np.expand_dims(image_array, axis=0)

# Predict
predictions = model.predict(image_array, verbose=0)

predicted_class = int(np.argmax(predictions[0]))
confidence = float(np.max(predictions[0])) * 100

# Display result
print("\n" + "=" * 45)
print("       SIGNSENSE AI - PREDICTION")
print("=" * 45)

print("Selected image:", Path(image_path).name)
print("Predicted sign:", CLASS_NAMES[predicted_class])
print(f"Confidence: {confidence:.2f}%")

print("=" * 45)

# Show selected image and prediction
plt.figure(figsize=(7, 6))
plt.imshow(display_image)
plt.title(
    f"Prediction: {CLASS_NAMES[predicted_class]}\n"
    f"Confidence: {confidence:.2f}%"
)
plt.axis("off")
plt.tight_layout()
plt.show()
