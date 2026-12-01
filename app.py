
import os
import json
import numpy as np
import tensorflow as tf

from flask import Flask, request, jsonify
from PIL import Image
from io import BytesIO

# =====================================
# 1. CONFIGURATION
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "model.h5")
CLASS_PATH = os.path.join(BASE_DIR, "class_names.json")

IMAGE_SIZE = 224
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

# =====================================
# 2. LOAD TRAINED MODEL
# =====================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("model.h5 not found!")

if not os.path.exists(CLASS_PATH):
    raise FileNotFoundError("class_names.json not found!")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

with open(CLASS_PATH, "r") as f:
    class_names = json.load(f)

print("Model loaded successfully!")
print("Classes:", class_names)

# =====================================
# 3. IMAGE PREPROCESSING
# =====================================

def preprocess_image(image_file):

    image = Image.open(
        BytesIO(image_file.read())
    ).convert("RGB")

    # Match training dataset resizing
    image = image.resize((256, 256))

    # Match validation central crop
    left = (256 - IMAGE_SIZE) // 2
    top = (256 - IMAGE_SIZE) // 2

    image = image.crop((
        left,
        top,
        left + IMAGE_SIZE,
        top + IMAGE_SIZE
    ))

    image_array = np.array(image, dtype=np.float32)

    # Batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    return image_array

# =====================================
# 4. HOME API
# =====================================

@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "message": "Image Classification API is running",
        "model": "ResNet50",
        "classes": class_names
    })

# =====================================
# 5. PREDICTION API
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        if "image" not in request.files:
            return jsonify({
                "success": False,
                "error": "Please upload an image using the key 'image'"
            }), 400

        image_file = request.files["image"]

        if not image_file.filename:
            return jsonify({
                "success": False,
                "error": "No image selected"
            }), 400

        if image_file.mimetype not in [
            "image/jpeg",
            "image/png",
            "image/jpg",
            "image/webp"
        ]:
            return jsonify({
                "success": False,
                "error": "Unsupported image format"
            }), 400

        # Preprocess image
        processed_image = preprocess_image(image_file)

        # Model prediction
        predictions = model.predict(
            processed_image,
            verbose=0
        )

        # Get predicted class
        predicted_index = int(np.argmax(predictions[0]))

        predicted_class = class_names[predicted_index]

        confidence = float(
            predictions[0][predicted_index] * 100
        )

        # All class probabilities
        probabilities = {
            class_names[i]: round(
                float(predictions[0][i] * 100), 2
            )
            for i in range(len(class_names))
        }

        return jsonify({
            "success": True,
            "filename": image_file.filename,
            "prediction": predicted_class,
            "confidence": round(confidence, 2),
            "all_predictions": probabilities
        }), 200

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

# =====================================
# 6. RUN SERVER
# =====================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
