"""
Brain Tumor Classification and Severity Detection — model utilities
Handles model loading, preprocessing (matched to the training pipeline),
prediction, and an OpenCV-based severity heuristic.
"""

import os
import random
import numpy as np
import cv2

IMG_SIZE = 224
CATEGORIES = ["glioma", "meningioma", "notumor", "pituitary"]

LABEL_INFO = {
    "glioma": {
        "display": "Glioma",
        "description": "A tumor arising from glial (supportive) brain cells. "
                        "Grade and treatment vary widely by subtype and location.",
    },
    "meningioma": {
        "display": "Meningioma",
        "description": "A tumor forming in the meninges, the membranes covering the "
                        "brain and spinal cord. Most are slow-growing and non-cancerous.",
    },
    "notumor": {
        "display": "No Tumor Detected",
        "description": "No radiographic features consistent with glioma, meningioma, "
                        "or pituitary tumor were identified in this scan.",
    },
    "pituitary": {
        "display": "Pituitary Tumor",
        "description": "A growth in the pituitary gland, which regulates hormone "
                        "production. Most are benign adenomas.",
    },
}


class ModelWrapper:
    """Wraps the trained Keras model, or runs in DEMO_MODE if no model file
    is found so the frontend can still be exercised end-to-end."""

    def __init__(self, model_path):
        self.model_path = model_path
        self.model = None
        self.demo_mode = True
        self._try_load()

    def _try_load(self):
        if not os.path.exists(self.model_path):
            print(f"[BTC-SD] No model found at '{self.model_path}'.")
            print("[BTC-SD] Starting in DEMO MODE — predictions are simulated.")
            print("[BTC-SD] Drop your trained model_kaggle.h5 into /models to enable real inference.")
            return
        try:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(self.model_path)
            self.demo_mode = False
            print(f"[BTC-SD] Loaded model from '{self.model_path}'. Live inference enabled.")
        except Exception as exc:  # noqa: BLE001
            print(f"[BTC-SD] Failed to load model: {exc}")
            print("[BTC-SD] Falling back to DEMO MODE.")
            self.model = None
            self.demo_mode = True

    def predict(self, bgr_img):
        """Returns a dict of {category: probability} summing to ~1.0"""
        if self.demo_mode or self.model is None:
            return self._demo_predict()

        resized = cv2.resize(bgr_img, (IMG_SIZE, IMG_SIZE))
        arr = resized.astype("float32") / 255.0
        arr = np.expand_dims(arr, axis=0)
        preds = self.model.predict(arr, verbose=0)[0]
        return {cat: float(p) for cat, p in zip(CATEGORIES, preds)}

    @staticmethod
    def _demo_predict():
        # Simulated but plausible-looking softmax distribution for UI testing.
        weights = [random.random() ** 2 for _ in CATEGORIES]
        total = sum(weights)
        probs = [w / total for w in weights]
        # Sharpen so one class dominates, like a real trained model would.
        winner = probs.index(max(probs))
        probs[winner] = min(0.99, probs[winner] + 0.35)
        total = sum(probs)
        probs = [p / total for p in probs]
        return {cat: p for cat, p in zip(CATEGORIES, probs)}


def read_image_from_bytes(file_bytes):
    """Decode uploaded file bytes into a BGR OpenCV image (matches cv2.imread
    color order used throughout the training pipeline)."""
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. Please upload a valid JPG/PNG MRI scan.")
    return img


def compute_severity(bgr_img, predicted_label, confidence):
    """
    Lightweight OpenCV heuristic that estimates a 'severity' signal from the
    largest bright contiguous region in the scan. This is NOT a clinical
    measurement — it's a rough visual-area heuristic meant to give the UI
    something concrete to render, and is clearly labeled as such.
    """
    if predicted_label == "notumor":
        return {"level": "none", "score": 0.0, "area_pct": 0.0}

    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        score = 12.0
    else:
        largest = max(contours, key=cv2.contourArea)
        frame_area = gray.shape[0] * gray.shape[1]
        area_ratio = cv2.contourArea(largest) / frame_area
        score = min(100.0, area_ratio * 380.0)

    # Blend in model confidence — a low-confidence call shouldn't read as severe.
    score = round(score * (0.55 + 0.45 * confidence), 1)

    if score < 18:
        level = "low"
    elif score < 42:
        level = "moderate"
    else:
        level = "high"

    return {"level": level, "score": score, "area_pct": round(score / 3.8, 1)}
