# Brain Tumor Classification and Severity Detection

A full-stack MRI brain-tumor classification console: Flask backend + a
dependency-free HTML/CSS/JS frontend styled as a diagnostic scan console
(corner-bracket scan frame, animated sweep line, signal-meter confidence
bars, arc severity gauge).

Classifies MRI scans into four classes: **glioma, meningioma, no tumor,
pituitary** — matching the Kaggle `masoudnickparvar/brain-tumor-mri-dataset`
folder structure and the DenseNet121 training script this project pairs with.

---

## 1. Project structure

```
brain-tumor-classification-severity-detection/
├── app.py                 # Flask app — routes + /api/predict
├── model_utils.py         # model loading, preprocessing, severity heuristic
├── requirements.txt
├── models/
│   └── model_kaggle.h5    # <- put your trained model here (not included)
├── templates/
│   └── index.html
└── static/
    ├── css/style.css
    └── js/script.js
```

## 2. Setup

```bash
cd brain-tumor-classification-severity-detection
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Add your trained model

Copy the `.h5` file your training script saves (e.g. `model_kaggle.h5`) into
`models/`:

```
brain-tumor-classification-severity-detection/models/model_kaggle.h5
```

**No model yet?** The app still runs — it starts in **DEMO MODE** and serves
simulated (but realistic-looking) predictions so you can build/test the UI
before training finishes. A banner at the top of the page makes this obvious.
Console logs on startup also tell you which mode is active.

> The preprocessing in `model_utils.py` matches the training script exactly:
> `cv2.imread` (BGR channel order), resize to 224×224, scale to `[0, 1]`.
> If you change preprocessing in training, update `model_utils.py` to match.

## 4. Run

```bash
python app.py
```

Open **http://localhost:5000** in your browser.

For a production-style run:

```bash
gunicorn -w 2 -b 0.0.0.0:5000 app:app
```

## 5. How it works

- **Upload** — drag & drop or click to browse (JPG/PNG/BMP, up to 15MB).
- **Analyze** — `POST /api/predict` sends the image as `multipart/form-data`;
  the backend runs the model and returns class probabilities, the top
  prediction, a severity estimate, and timing metadata as JSON.
- **Severity gauge** — a heuristic (Otsu threshold + largest-contour area
  ratio, scaled by model confidence) implemented with OpenCV in
  `compute_severity()`. This is **not a clinical measurement** — it's a
  rough visual indicator, and the UI labels it as such.
- **Demo mode** — if `models/model_kaggle.h5` is missing or fails to load,
  `ModelWrapper` transparently falls back to simulated predictions so the
  full request/response/animation cycle still works.

## 6. API reference

### `GET /api/status`
```json
{ "ok": true, "demo_mode": false, "categories": ["glioma","meningioma","notumor","pituitary"] }
```

### `POST /api/predict`
Form field: `image` (file)

```json
{
  "ok": true,
  "demo_mode": false,
  "prediction": {
    "label": "glioma",
    "display_name": "Glioma",
    "description": "...",
    "confidence": 91.42
  },
  "probabilities": [
    { "label": "glioma", "display_name": "Glioma", "confidence": 91.42 },
    { "label": "meningioma", "display_name": "Meningioma", "confidence": 4.11 },
    { "label": "notumor", "display_name": "No Tumor Detected", "confidence": 2.90 },
    { "label": "pituitary", "display_name": "Pituitary Tumor", "confidence": 1.57 }
  ],
  "severity": { "level": "moderate", "score": 34.2, "area_pct": 9.0 },
  "meta": { "inference_ms": 182.3, "image_dims": "512x512" }
}
```

## 7. Notes on extending

- **Ensemble models**: your earlier work used an EfficientNetB0 + DenseNet121
  ensemble. To wire that in, load both models in `ModelWrapper`, average
  (or weight) their softmax outputs in `predict()`, and everything downstream
  (API + frontend) keeps working unchanged.
- **Grad-CAM overlay**: the scan frame in the UI already has a dedicated
  layer (`.preview-wrap`) ready to host a heatmap `<img>`/`<canvas>` overlay
  if you add Grad-CAM output to the API response later.
- **Deployment**: for real deployment behind HTTPS, put this behind
  gunicorn + nginx (or similar) and set `debug=False` in `app.py`.

## 8. Disclaimer

This is a research / educational demo, **not a diagnostic medical device**.
It must never be used to make or defer real clinical decisions — always
consult a qualified radiologist or physician. The frontend surfaces this
disclaimer permanently in the footer.
