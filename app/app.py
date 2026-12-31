
import os
import sys
import json
import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request
from werkzeug.utils import secure_filename
from PIL import Image

# =====================================
# CONFIGURATION
# =====================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SRC_DIR = os.path.join(BASE_DIR, "src")
sys.path.insert(0, SRC_DIR)

from mobilenet_model import build_mobilenetv2
from vgg16_model import build_vgg16

MODEL_DIR = os.path.join(BASE_DIR, "models", "subset_11k")

CLASS_NAMES_PATH = os.path.join(
    BASE_DIR,
    "results",
    "subset_11k",
    "subset_11k_class_names.json"
)

UPLOAD_FOLDER = os.path.join(
    BASE_DIR, "app", "static", "uploads"
)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}


# =====================================
# LOAD MODEL WEIGHTS
# =====================================

def load_model_with_npz(model_builder, weights_filename):

    model = model_builder()

    weights_path = os.path.join(
        MODEL_DIR,
        weights_filename
    )

    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Model weights not found: {weights_path}"
        )

    saved_weights = np.load(weights_path)

    model.set_weights([
        saved_weights[key]
        for key in saved_weights.files
    ])

    saved_weights.close()

    return model


print("Loading MobileNetV2...")

mobilenet_model = load_model_with_npz(
    build_mobilenetv2,
    "mobilenetv2_subset11k_weights.npz"
)

print("MobileNetV2 loaded successfully!")


print("Loading VGG16...")

vgg16_model = load_model_with_npz(
    build_vgg16,
    "vgg16_subset11k_weights.npz"
)

print("VGG16 loaded successfully!")


# =====================================
# LOAD CLASS NAMES
# =====================================

with open(CLASS_NAMES_PATH, "r") as file:
    class_names = json.load(file)

print("Number of classes:", len(class_names))


# =====================================
# IMAGE UTILITIES
# =====================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


def preprocess_image(image_path):

    image = Image.open(image_path).convert("RGB")

    image = image.resize((224, 224))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# =====================================
# PREDICTION
# =====================================


def predict_image(image_array, model):

    predictions = model.predict(
        image_array,
        verbose=0
    )[0]

    predicted_index = int(np.argmax(predictions))
    confidence = float(predictions[predicted_index]) * 100

    if confidence < 50:
        return {
            "recognized": False,
            "class_name": "Gambar tidak dikenali",
            "confidence": confidence
        }

    return {
        "recognized": True,
        "class_name": class_names[predicted_index],
        "confidence": confidence
    }

# =====================================
# ROUTES
# =====================================

@app.route("/", methods=["GET", "POST"])
def index():

    result = None
    error = None

    if request.method == "POST":

        if "image" not in request.files:

            error = "Please select an image."

        else:

            file = request.files["image"]

            if file.filename == "":

                error = "No image selected."

            elif not allowed_file(file.filename):

                error = (
                    "Only JPG, JPEG, and PNG files are allowed."
                )

            else:

                filename = secure_filename(file.filename)

                image_path = os.path.join(
                    app.config["UPLOAD_FOLDER"],
                    filename
                )

                try:

                    file.save(image_path)

                    image_array = preprocess_image(
                        image_path
                    )

                    mobilenet_prediction = predict_image(
                        image_array,
                        mobilenet_model
                    )

                    vgg16_prediction = predict_image(
                        image_array,
                        vgg16_model
                    )

                    result = {
                        "image": filename,
                        "mobilenet": mobilenet_prediction,
                        "vgg16": vgg16_prediction
                    }
                except Exception as e:

                    error = f"Prediction failed: {str(e)}"

    return render_template(
        "index.html",
        result=result,
        error=error
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
