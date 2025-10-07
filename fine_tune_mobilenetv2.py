import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
import os
import matplotlib.pyplot as plt

# === Paths ===
DATASET_DIR = r"C:\Users\cheth\PycharmProjects\Mobilenetv2 model\dataset"
MODEL_PATH = r"C:\Users\cheth\PycharmProjects\Mobilenetv2 model\plant_disease_mobilenetv2.h5"
FINE_TUNED_MODEL_PATH = r"C:\Users\cheth\PycharmProjects\Mobilenetv2 model\plant_disease_mobilenetv2_finetuned.h5"

# === Reload dataset ===
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    horizontal_flip=True,
    zoom_range=0.2
)

train_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    subset='training'
)

val_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    subset='validation'
)

# === Load your previous model ===
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# === Unfreeze deeper layers of MobileNetV2 ===
base_model = model.layers[0]  # MobilenetV2 base
fine_tune_from = 100  # Unfreeze last 40 layers
for layer in base_model.layers[:fine_tune_from]:
    layer.trainable = False
for layer in base_model.layers[fine_tune_from:]:
    layer.trainable = True

# === Compile with a smaller learning rate ===
model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# === Continue training (fine-tuning) ===
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10,
    verbose=1
)

# === Save fine-tuned model ===
model.save(FINE_TUNED_MODEL_PATH)
print(f"💾 Fine-tuned model saved at: {FINE_TUNED_MODEL_PATH}")

# === Plot accuracy and loss ===
plt.figure(figsize=(8, 5))
plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title('Fine-Tuned Model Accuracy')
plt.legend()
plt.show()
