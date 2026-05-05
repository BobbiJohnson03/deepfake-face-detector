"""
Flask web app for fake image detection with EXIF metadata scanner.

Serves an upload form at `/` and returns AI-generated vs Real confidence
scores for each submitted image, along with hardware metadata analysis.
"""

import io
import os
from pathlib import Path

import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request
from PIL import Image
from PIL.ExifTags import TAGS
from torchvision import models, transforms


# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH = os.environ.get("MODEL_PATH", "fake_detector.pt")
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_UPLOAD_MB = 10

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


# ── Model loading ─────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _build_architecture() -> nn.Module:
    """Same architecture used for training (ResNet50 with 2-class head)."""
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def _load_model(path: str):
    """Load weights. Returns (model, class_names)."""
    model = _build_architecture()
    class_names = ["fake", "real"]  # default

    ckpt_path = Path(path)
    if ckpt_path.exists():
        checkpoint = torch.load(ckpt_path, map_location=DEVICE)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
            class_names = checkpoint.get("class_names", class_names)
            val_acc = checkpoint.get("val_acc", None)
            print(f"[info] Loaded {path}"
                  + (f" (val_acc={val_acc:.4f})" if val_acc else ""))
        else:
            model.load_state_dict(checkpoint)
            print(f"[info] Loaded {path} (plain state_dict)")
    else:
        print(f"[warn] {path} not found — running with untrained head.")

    model.to(DEVICE).eval()
    return model, class_names


MODEL, CLASS_NAMES = _load_model(MODEL_PATH)

# Preprocessing
PREPROCESS = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


# ── Helper Tools ──────────────────────────────────────────────────────────────
def _get_exif_data(pil_image: Image.Image) -> str:
    """Extract hardware and software metadata from image."""
    exif_data = pil_image._getexif()
    if not exif_data:
        return "Brak metadanych EXIF (typowe dla AI lub grafik z sieci)."

    metadata = {}
    for tag, value in exif_data.items():
        decoded = TAGS.get(tag, tag)
        metadata[decoded] = value

    # Wybieramy kluczowe informacje "dowodowe"
    tags_of_interest = ["Make", "Model", "Software", "DateTime", "LensModel"]
    found_info = [f"{t}: {metadata[t]}" for t in tags_of_interest if t in metadata]

    if not found_info:
        return "Znaleziono metadane, ale brak informacji o urządzeniu/oprogramowaniu."

    return " | ".join(found_info)


# ── Prediction ────────────────────────────────────────────────────────────────
@torch.no_grad()
def predict_image(pil_image: Image.Image) -> dict:
    """Return prediction metrics and labels."""
    x = PREPROCESS(pil_image.convert("RGB")).unsqueeze(0).to(DEVICE)
    logits = MODEL(x)
    probs = torch.softmax(logits, dim=1)[0].cpu().tolist()
    
    result = {name: float(p) for name, p in zip(CLASS_NAMES, probs)}
    top_idx = int(torch.tensor(probs).argmax().item())
    
    return {
        "fake": result.get("fake", 0.0),
        "real": result.get("real", 0.0),
        "label": CLASS_NAMES[top_idx],
        "confidence": float(probs[top_idx]),
    }


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded."}), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Empty filename."}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return jsonify({
            "error": f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXT))}"
        }), 400

    try:
        image_bytes = file.read()
        pil_image = Image.open(io.BytesIO(image_bytes))
        
        # 1. Analiza AI
        ai_result = predict_image(pil_image)
        
        # 2. Analiza Metadanych
        metadata_info = _get_exif_data(pil_image)
        
    except Exception as e:
        return jsonify({"error": f"Could not process image: {e}"}), 400

    return jsonify({
        "filename": file.filename,
        "ai_generated_pct": round(ai_result["fake"] * 100, 2),
        "real_pct": round(ai_result["real"] * 100, 2),
        "label": ai_result["label"],
        "confidence_pct": round(ai_result["confidence"] * 100, 2),
        "metadata_info": metadata_info
    })


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "device": str(DEVICE),
        "model_loaded": Path(MODEL_PATH).exists(),
        "classes": CLASS_NAMES,
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)