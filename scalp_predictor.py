"""Image checks and prediction for the close-up scalp model."""
import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

MODELS = Path(__file__).parent / "models"
MODEL = tf.keras.models.load_model(MODELS / "scalp_closeup.keras", compile=False)
INFO = json.loads((MODELS / "scalp_closeup.json").read_text(encoding="utf-8"))



def tier_of(test):
    """How far a check can be trusted, from its measured test results.

    These cut-offs are this project's own rules, not a medical standard.
    """
    auc = test.get("roc_auc") or 0
    if auc >= 0.80 and test["precision"] >= 0.70:
        return "good"
    if auc >= 0.70 and test["accuracy"] > test["always_guess_majority"]:
        return "moderate"
    return "unavailable"


def grad_cam(x, index, img):
    """Overlay showing which areas pushed one class score up."""
    layers = tf.keras.layers
    base_at = next(i for i, l in enumerate(MODEL.layers) if isinstance(l, tf.keras.Model))
    for layer in MODEL.layers[:base_at]:
        if not isinstance(layer, layers.InputLayer):
            x = layer(x)
    with tf.GradientTape() as tape:
        features = MODEL.layers[base_at](x, training=False)
        tape.watch(features)
        y = features
        for layer in MODEL.layers[base_at + 1:]:
            y = layer(y, training=False)
        score = y[:, index]
    weights = tf.reduce_mean(tape.gradient(score, features), axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1))[0].numpy()
    cam = cam / (cam.max() + 1e-8)

    view = img.copy()
    view.thumbnail((640, 640))
    heat = cv2.applyColorMap(np.uint8(255 * cv2.resize(cam, view.size)), cv2.COLORMAP_JET)
    mixed = cv2.addWeighted(cv2.cvtColor(np.asarray(view), cv2.COLOR_RGB2BGR), 0.6, heat, 0.4, 0)
    jpg = cv2.imencode(".jpg", mixed)[1]
    return "data:image/jpeg;base64," + base64.b64encode(jpg.tobytes()).decode()


def analyse(raw: bytes) -> dict:
    """Raise ValueError for unusable images. Nothing is saved to disk."""
    try:
        img = Image.open(io.BytesIO(raw))
        if img.format not in ("JPEG", "PNG"):
            raise ValueError("Please use a JPG or PNG image.")
        img = ImageOps.exif_transpose(img).convert("RGB")
    except (OSError, Image.DecompressionBombError):
        raise ValueError("This file is not a readable image.")

    if min(img.size) < 200:
        raise ValueError("The image is too small. Use at least 200 x 200 pixels.")
    gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (640, 480))
    if gray.mean() < 40:
        raise ValueError("The image is too dark. Add more light and retake it.")
    if gray.mean() > 225:
        raise ValueError("The image is too bright. Reduce glare and retake it.")
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 30:
        raise ValueError("The image looks blurry. Hold the camera steady and retake it.")

    # Resize the same way as in training
    x = tf.image.resize(np.asarray(img, dtype="float32"), (224, 224))[None]
    scores = MODEL.predict(x, verbose=0)[0]

    results = []
    for name, score, threshold in zip(INFO["classes"], scores, INFO["thresholds"]):
        test = INFO["results"][name]
        tier = tier_of(test)
        if tier == "unavailable":
            status = "Coming soon"
        elif abs(score - threshold) < 0.07:
            status = "Close call"
        elif score >= threshold:
            status = "Seen"
        else:
            status = "Not seen"
        results.append({"sign": name, "status": status, "tier": tier,
                        "accuracy": round(test["accuracy"] * 100),
                        "score": round(float(score), 2)})

    # The heatmap is drawn only for a sign the app reports as seen
    seen = [i for i, r in enumerate(results) if r["status"] == "Seen"]
    output = {"results": results, "test_images": INFO["test_images"],
              "heatmap": None, "heatmap_sign": None}
    if seen:
        top = max(seen, key=lambda i: scores[i])
        output.update(heatmap=grad_cam(x, top, img), heatmap_sign=INFO["classes"][top])
    return output
