"""
Brain Tumor Classification and Severity Detection — Flask backend
Serves the frontend and exposes /api/predict for MRI tumor classification.
"""

import os
import time

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

from model_utils import (
    ModelWrapper,
    read_image_from_bytes,
    compute_severity,
    LABEL_INFO,
    CATEGORIES,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model_kaggle.h5")
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp"}
MAX_FILE_SIZE_MB = 15

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_MB * 1024 * 1024

wrapper = ModelWrapper(MODEL_PATH)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html", demo_mode=wrapper.demo_mode)


@app.route("/api/status")
def status():
    return jsonify({
        "ok": True,
        "demo_mode": wrapper.demo_mode,
        "categories": CATEGORIES,
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"ok": False, "error": "No image file received."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"ok": False, "error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"ok": False, "error": "Unsupported file type. Please upload a JPG, PNG, or BMP."}), 400

    try:
        start = time.time()
        img_bytes = file.read()
        bgr_img = read_image_from_bytes(img_bytes)

        probs = wrapper.predict(bgr_img)
        predicted_label = max(probs, key=probs.get)
        confidence = probs[predicted_label]

        severity = compute_severity(bgr_img, predicted_label, confidence)
        elapsed_ms = round((time.time() - start) * 1000, 1)

        response = {
            "ok": True,
            "demo_mode": wrapper.demo_mode,
            "prediction": {
                "label": predicted_label,
                "display_name": LABEL_INFO[predicted_label]["display"],
                "description": LABEL_INFO[predicted_label]["description"],
                "confidence": round(confidence * 100, 2),
            },
            "probabilities": [
                {
                    "label": cat,
                    "display_name": LABEL_INFO[cat]["display"],
                    "confidence": round(probs[cat] * 100, 2),
                }
                for cat in CATEGORIES
            ],
            "severity": severity,
            "meta": {
                "inference_ms": elapsed_ms,
                "image_dims": f"{bgr_img.shape[1]}x{bgr_img.shape[0]}",
            },
        }
        return jsonify(response)

    except ValueError as ve:
        return jsonify({"ok": False, "error": str(ve)}), 400
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("Prediction failed")
        return jsonify({"ok": False, "error": "Inference failed on the server. Check server logs."}), 500


@app.errorhandler(413)
def too_large(_e):
    return jsonify({"ok": False, "error": f"File too large. Max size is {MAX_FILE_SIZE_MB}MB."}), 413


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
