import os
import io
import json
from PIL import Image
import numpy as np
from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename
from flask_cors import CORS

UPLOAD_FOLDER = "/tmp/uploads"
ALLOWED_EXT = {"png", "jpg", "jpeg"}

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 6 * 1024 * 1024 
CORS(app)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

labels_path = os.path.join(os.path.dirname(__file__), "class_labels.json")
if os.path.exists(labels_path):
    with open(labels_path, "r") as f:
        CLASS_LABELS = json.load(f)
else:
    CLASS_LABELS = ["CF", "CFRD", "Diabetes", "Normal"]

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "diabetes_cnn_model.h5")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model tidak ditemukan di {MODEL_PATH}")

model = load_model(MODEL_PATH)
model.make_predict_function()

TARGET_SIZE = (128, 128)

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT

def preprocess_image(img: Image.Image):
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize(TARGET_SIZE)
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200

@app.route("/predict", methods=["POST"])
def predict():
    if "file" in request.files:
        file = request.files["file"]
    elif "image" in request.files:
        file = request.files["image"]
    else:
        if request.data:
            try:
                img = Image.open(io.BytesIO(request.data))
                arr = preprocess_image(img)
                preds = model.predict(arr)
                idx = int(np.argmax(preds[0]))
                confidence = float(np.max(preds[0]))
                return jsonify({
                    "class_index": idx,
                    "class_label": CLASS_LABELS[idx] if idx < len(CLASS_LABELS) else str(idx),
                })
            except Exception as e:
                return jsonify({"error": "invalid image body", "detail": str(e)}), 400
        return jsonify({"error": "No file uploaded"}), 400

    if file.filename == "":
        return jsonify({"error": "No filename"}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": "File format not allowed"}), 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)

    try:
        img = Image.open(save_path)
        arr = preprocess_image(img)
        preds = model.predict(arr)
        idx = int(np.argmax(preds[0]))

        result = {
            "class_index": idx,
            "class_label": CLASS_LABELS[idx] if idx < len(CLASS_LABELS) else str(idx),
        }
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": "processing_failed", "detail": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
