import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt

# === Load trained model ===
MODEL_PATH = "plant_disease_mobilenetv2.h5"
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# === Class names (same as your training dataset folders) ===
class_names = [
    "Bacterial_Leaf_Spot",
    "Bacterial_Wilt",
    "Cucumber_Mosaic_Virus",
    "Healthy",
    "Leaf_Rust",
    "Powdery_Mildew",
    "Tobacco_Mosaic_Virus"
]

# === Pathogen type mapping ===
PATHOGEN_MAP = {
    "Powdery_Mildew": "Fungal",
    "Leaf_Rust": "Fungal",
    "Bacterial_Wilt": "Bacterial",
    "Bacterial_Leaf_Spot": "Bacterial",
    "Tobacco_Mosaic_Virus": "Viral",
    "Cucumber_Mosaic_Virus": "Viral",
    "Healthy": "Healthy"
}

# === Function to open file dialog ===
def select_image():
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Select a Leaf Image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png")]
    )
    return file_path

# === Function to predict ===
def predict_image(img_path):
    if not img_path:
        print("❌ No file selected.")
        return

    # Load and preprocess
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    preds = model.predict(img_array)
    pred_class = class_names[np.argmax(preds)]
    confidence = np.max(preds)
    pathogen_type = PATHOGEN_MAP.get(pred_class, "Unknown")

    # Display image and prediction
    plt.imshow(image.load_img(img_path))
    plt.axis('off')
    plt.title(f"{pred_class} ({pathogen_type})\n Confidence: {confidence:.2f}")
    plt.show()

    print(f"🪴 Predicted Disease: {pred_class}")
    print(f"🔬 Pathogen Type: {pathogen_type}")
    print(f"📈 Confidence: {confidence:.2f}")

# === Run ===
if __name__ == "__main__":
    img_path = select_image()
    predict_image(img_path)
