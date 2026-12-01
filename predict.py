
import os
import sys
import json
import numpy as np
import tensorflow as tf

from PIL import Image

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "model.h5")
CLASS_PATH = os.path.join(BASE_DIR, "class_names.json")

IMAGE_SIZE = 224

# ==========================================
# 2. GPU CONFIGURATION
# ==========================================

gpus = tf.config.list_physical_devices("GPU")

for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

print("Available GPU:", gpus)

# ==========================================
# 3. LOAD MODEL
# ==========================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("model.h5 not found. Train your model first.")

if not os.path.exists(CLASS_PATH):
    raise FileNotFoundError("class_names.json not found. Train your model first.")

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

print("Model loaded successfully!")
print("Classes:", class_names)

# ==========================================
# 4. PREDICTION FUNCTION
# ==========================================

def predict_image(image_path):

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Match training/API resizing and central crop
    img = Image.open(image_path).convert("RGB")
    img = img.resize((256, 256))
    left = (256 - IMAGE_SIZE) // 2
    top = (256 - IMAGE_SIZE) // 2
    img = img.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))

    img_array = np.array(img, dtype=np.float32)

    img_array = np.expand_dims(img_array, axis=0)

    # Model includes ResNet50 preprocessing internally.
    predictions = model.predict(img_array, verbose=0)

    predicted_index = np.argmax(predictions[0])

    predicted_class = class_names[predicted_index]

    confidence = predictions[0][predicted_index] * 100

    print("\n========== PREDICTION ==========")
    print("Image:", os.path.basename(image_path))
    print("Predicted class:", predicted_class)
    print("Confidence:", f"{confidence:.2f}%")

    print("\nAll class probabilities:")

    for i, name in enumerate(class_names):
        print(f"{name}: {predictions[0][i] * 100:.2f}%")

    return predicted_class, confidence


# ==========================================
# 5. TEST IMAGE
# ==========================================

if __name__ == "__main__":
    test_image = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE_DIR, "image.jpg")
    predict_image(test_image)
