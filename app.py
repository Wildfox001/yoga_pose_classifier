import base64
import io
from pathlib import Path

import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from PIL import Image

from yoga_pose_classifier import (
    CLASS_NAMES_PATH,
    IMAGE_SIZE,
    MODEL_PATH,
    find_dataset_dir,
    prepare_dataset_structure,
)


app = Flask(__name__)
model = None
class_names = None
LOW_CONFIDENCE_THRESHOLD = 40.0


def load_class_names():
    """Load class names saved during training, or rebuild them from the dataset."""
    class_names_file = Path(CLASS_NAMES_PATH)
    if class_names_file.exists():
        return np.load(class_names_file, allow_pickle=True).tolist()

    dataset_dir = prepare_dataset_structure(find_dataset_dir())
    detected_class_names = sorted(
        [folder.name for folder in dataset_dir.iterdir() if folder.is_dir()]
    )
    np.save(CLASS_NAMES_PATH, np.array(detected_class_names))
    return detected_class_names


def load_model_and_labels():
    """Load the trained model and class names."""
    global model
    global class_names

    if model is None:
        model_path = Path(MODEL_PATH)
        if not model_path.exists():
            raise FileNotFoundError(
                "Trained model not found. Please run yoga_pose_classifier.py first "
                "to create yoga_model.keras."
            )
        model = tf.keras.models.load_model(model_path, compile=False)

    if class_names is None:
        class_names = load_class_names()


def preprocess_uploaded_image(file_storage):
    """Convert uploaded image into model input."""
    image_bytes = file_storage.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    resized_image = image.resize(IMAGE_SIZE)
    image_array = np.array(resized_image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    encoded_image = base64.b64encode(image_bytes).decode("utf-8")
    image_data_url = f"data:{file_storage.mimetype};base64,{encoded_image}"

    return image_array, image_data_url


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    image_url = None
    error_message = None
    low_confidence = False

    if request.method == "POST":
        uploaded_file = request.files.get("image")

        if uploaded_file is None or uploaded_file.filename == "":
            error_message = "Please choose an image file first."
        else:
            try:
                load_model_and_labels()
                image_array, image_url = preprocess_uploaded_image(uploaded_file)

                predictions = model.predict(image_array, verbose=0)
                predicted_index = int(np.argmax(predictions[0]))
                prediction = class_names[predicted_index]
                confidence = float(np.max(predictions[0]) * 100)
                low_confidence = confidence < LOW_CONFIDENCE_THRESHOLD
            except Exception as error:
                error_message = str(error)

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        image_url=image_url,
        error_message=error_message,
        low_confidence=low_confidence,
    )


if __name__ == "__main__":
    app.run(debug=True)
