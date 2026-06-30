from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import tensorflow as tf
import numpy as np
import cv2
import os
import h5py
from werkzeug.utils import secure_filename

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ensure upload folder exists
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


# Load model with compatibility fix for quantization_config
try:
    model = tf.keras.models.load_model(
        "gesture_model.h5",
        compile=False
    )
except (ValueError, TypeError) as e:
    if "quantization_config" in str(e):
        # Handle compatibility issue by removing quantization_config
        with h5py.File("gesture_model.h5", "r+") as f:
            if "model_config" in f.attrs:
                import json
                config = json.loads(f.attrs["model_config"])
                
                def remove_quantization(obj):
                    if isinstance(obj, dict):
                        if "quantization_config" in obj:
                            del obj["quantization_config"]
                        for v in obj.values():
                            remove_quantization(v)
                    elif isinstance(obj, list):
                        for item in obj:
                            remove_quantization(item)
                
                remove_quantization(config)
                f.attrs["model_config"] = json.dumps(config)
        
        # Retry loading
        model = tf.keras.models.load_model(
            "gesture_model.h5",
            compile=False
        )
    else:
        raise

with open("labels.txt", "r") as f:
    labels = [line.strip() for line in f.readlines()]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    file = request.files.get("image")

    if not file or file.filename == "":
        return render_template("index.html")

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)

    file.save(filepath)

    img = cv2.imread(filepath)
    img = cv2.resize(img, (64, 64))
    img = img / 255.0

    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)

    class_index = np.argmax(prediction)

    result = labels[class_index]

    return render_template(
        "index.html",
        prediction=result,
        image=filepath
    )

if __name__ == "__main__":
    app.run(debug=True)