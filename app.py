import os
import io
import base64
import csv
from datetime import datetime

from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
from werkzeug.utils import secure_filename

import numpy as np
from PIL import Image

# CNN
import tensorflow as tf
from tensorflow.keras.models import load_model

# Tabular ML
import joblib

# Optional: pandas for tracking export/preview
import pandas as pd

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(APP_ROOT, 'static', 'images', 'uploads')
HISTORY_CSV = os.path.join(APP_ROOT, 'user_history.csv')
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

# Ensure folders exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "super-secret-key-change-me")
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# ===== Load Models =====
MODEL_CNN_PATH = os.path.join(APP_ROOT, 'model.h5')
MODEL_TABULAR_PATH = os.path.join(APP_ROOT, 'hairfall_model.lib')

cnn_model = None
hairfall_model = None
img_size = (224, 224)  # Adjust if your CNN expects a different size

try:
    if os.path.exists(MODEL_CNN_PATH):
        cnn_model = load_model(MODEL_CNN_PATH)
    else:
        app.logger.warning("model.h5 not found — image predictions disabled until added.")
except Exception as e:
    app.logger.error(f"Error loading CNN model: {e}")

try:
    if os.path.exists(MODEL_TABULAR_PATH):
        hairfall_model = joblib.load(MODEL_TABULAR_PATH)
    else:
        app.logger.warning("hairfall_model.lib not found — questionnaire predictions disabled until added.")
except Exception as e:
    app.logger.error(f"Error loading hairfall model: {e}")

# ===== Helpers =====

def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image_for_cnn(pil_img: Image.Image) -> np.ndarray:
    img = pil_img.convert('RGB').resize(img_size)
    arr = np.asarray(img).astype('float32') / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr


def decode_data_url_to_image(data_url: str) -> Image.Image:
    # data:image/png;base64,....
    header, encoded = data_url.split(',', 1)
    bytes_img = base64.b64decode(encoded)
    return Image.open(io.BytesIO(bytes_img))


# Map CNN output to labels & helpful text
CLASS_NAMES = ['not_bald', 'bald']  # Ensure this matches your training order!
DISEASE_INFO = {
    'bald': {
        'title': 'Pattern Hair Loss (Androgenetic Alopecia)',
        'desc': (
            'Common progressive thinning typically starting at temples/crown. '
            'Often driven by genetics and hormones.'
        ),
        'solutions': [
            'Consult dermatologist or trichologist for diagnosis',
            'Topicals: Minoxidil (as prescribed)',
            'Orals: Finasteride/Dutasteride (men; only under medical supervision)',
            'Low-level laser therapy (LLLT) devices',
            'Nutritional optimization (iron, vitamin D, protein, biotin if deficient)',
            'PRP therapy / Hair transplant (advanced cases)'
        ]
    },
    'not_bald': {
        'title': 'No Visible Balding',
        'desc': (
            'Your image does not show clear signs of balding. Maintain healthy '
            'hair-care practices and monitor for changes.'
        ),
        'solutions': [
            'Gentle hair care (avoid harsh chemicals/heat)',
            'Balanced diet rich in protein and micronutrients',
            'Manage stress and sleep well',
            'Seek medical advice if you notice sudden shedding or scalp issues'
        ]
    }
}

# Questionnaire Feature Order — must match your training pipeline
QUESTION_FEATURES = [
    'Genetics',
    'Hormonal Changes',
    'Medical Conditions',
    'Medications & Treatments',
    'Nutritional Deficiencies',
    'Stress',
    'Age',
    'Poor Hair Care Habits',
    'Environmental Factors',
    'Smoking',
    'Weight Loss'
]

# Simple encoders for demo (replace with your real preprocessing if needed)
# Expected input scales (0/1, 0-4 etc.) — keep consistent with model training
ENCODING_HINTS = {
    'Genetics': (0, 1),
    'Hormonal Changes': (0, 4),
    'Medical Conditions': (0, 4),
    'Medications & Treatments': (0, 4),
    'Nutritional Deficiencies': (0, 4),
    'Stress': (0, 4),
    'Age': (10, 80),
    'Poor Hair Care Habits': (0, 4),
    'Environmental Factors': (0, 4),
    'Smoking': (0, 1),
    'Weight Loss': (0, 4)
}


def parse_form_to_features(form) -> np.ndarray:
    values = []
    for feat in QUESTION_FEATURES:
        raw = form.get(feat)
        if raw is None or raw == "":
            # default to 0 if missing
            raw = 0
        try:
            val = float(raw)
        except ValueError:
            val = 0.0
        values.append(val)
    return np.array([values], dtype=np.float32)


def save_history(entry: dict):
    # Append to CSV; create header if not present
    file_exists = os.path.exists(HISTORY_CSV)
    with open(HISTORY_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(entry.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(entry)


# ===== Routes =====

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload')
def upload():
    return render_template('upload.html')
@app.route('/upload_file', methods=['POST'])
def upload_file():
    file = request.files.get('file')
    if not file or file.filename == '':
        return { 'error': 'No file provided' }, 400
    if not allowed_file(file.filename):
        return { 'error': 'Unsupported file type' }, 400
    filename = secure_filename(file.filename)
    base, ext = os.path.splitext(filename)
    filename = f"upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}{ext.lower()}"
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(save_path)
    return { 'filename': filename }

@app.route('/capture', methods=['POST'])
def capture():
    # Handle camera POST from dataURL
    data_url = request.form.get('imageData')
    if not data_url:
        flash('Could not read camera image.', 'error')
        return redirect(url_for('upload'))
    try:
        img = decode_data_url_to_image(data_url)
        filename = f"camera_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        img.save(path)
        return redirect(url_for('predict_image', filename=filename))
    except Exception as e:
        app.logger.error(e)
        flash('Camera upload failed.', 'error')
        return redirect(url_for('upload'))


@app.route('/predict_image/<filename>')
def predict_image(filename):
    # Run CNN on a saved file
    if cnn_model is None:
        flash('CNN model not loaded. Add model.h5 to the project root.', 'error')
        return redirect(url_for('upload'))

    path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    if not os.path.exists(path):
        flash('Image not found.', 'error')
        return redirect(url_for('upload'))

    try:
        pil = Image.open(path)
        arr = preprocess_image_for_cnn(pil)
        preds = cnn_model.predict(arr)
        # Handle binary or softmax
        if preds.shape[-1] == 1:
            prob_bald = float(preds[0][0])
            pred_idx = int(prob_bald >= 0.5)
            probs = [1.0 - prob_bald, prob_bald]
        else:
            probs = preds[0].tolist()
            pred_idx = int(np.argmax(probs))

        label = CLASS_NAMES[pred_idx]
        info = DISEASE_INFO.get(label, {})

        # Save history entry
        entry = {
            'timestamp': datetime.now().isoformat(timespec='seconds'),
            'type': 'image',
            'filename': filename,
            'cnn_label': label,
            'prob_not_bald': round(float(probs[0]), 4),
            'prob_bald': round(float(probs[1]), 4),
        }
        save_history(entry)

        return render_template(
            'results.html',
            mode='image',
            image_file=f"images/uploads/{filename}",
            label=label,
            probs=probs,
            info=info
        )
    except Exception as e:
        app.logger.error(e)
        flash('Prediction failed. Check logs.', 'error')
        return redirect(url_for('upload'))


@app.route('/form')
def form():
    return render_template('form.html', features=QUESTION_FEATURES, hints=ENCODING_HINTS)


@app.route('/predict_form', methods=['POST'])
def predict_form():
    if hairfall_model is None:
        flash('Hair fall model not loaded. Add hairfall_model.lib to the project root.', 'error')
        return redirect(url_for('form'))

    try:
        X = parse_form_to_features(request.form)
        # If your model requires scaling/encoding, load that pipeline inside hairfall_model
        y_proba = None
        pred = None
        if hasattr(hairfall_model, "predict_proba"):
            y_proba = hairfall_model.predict_proba(X)
            # Assume binary: columns [0] no/low risk, [1] high risk
            risk = float(y_proba[0][1])
        else:
            # Fallback regression-style score in [0,1]
            risk = float(hairfall_model.predict(X)[0])
            risk = max(0.0, min(1.0, risk))

        risk_pct = round(risk * 100, 2)

        # Save history
        answers = {feat: request.form.get(feat, '') for feat in QUESTION_FEATURES}
        entry = {
            'timestamp': datetime.now().isoformat(timespec='seconds'),
            'type': 'form',
            'risk_pct': risk_pct,
            **answers
        }
        save_history(entry)

        # Guidance buckets
        if risk < 0.33:
            band = 'Low'
            advice = [
                'Maintain gentle hair care routine',
                'Balanced diet & hydration',
                'Monitor shedding; consult professional if sudden changes occur'
            ]
        elif risk < 0.66:
            band = 'Moderate'
            advice = [
                'Address contributory factors (stress, deficiencies, hair habits)',
                'Consider clinical evaluation for scalp/hormonal checks',
                'Introduce evidence-based topicals as advised by a doctor'
            ]
        else:
            band = 'High'
            advice = [
                'Consult dermatologist/trichologist promptly',
                'Discuss medical therapies (minoxidil, finasteride – if appropriate)',
                'Consider lab tests for deficiencies and hormonal imbalance'
            ]

        return render_template(
            'results.html',
            mode='form',
            risk_pct=risk_pct,
            band=band,
            advice=advice
        )
    except Exception as e:
        app.logger.error(e)
        flash('Form prediction failed. Check that your model pipeline matches form encodings.', 'error')
        return redirect(url_for('form'))


@app.route('/project')
def project():
    return render_template('project.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/contact')
def contact():
    return render_template('contact.html')


@app.route('/track')
def track():
    # Load history table if present
    rows = []
    if os.path.exists(HISTORY_CSV):
        try:
            df = pd.read_csv(HISTORY_CSV)
            rows = df.fillna('').to_dict(orient='records')
        except Exception:
            # fallback to CSV reader if pandas fails
            with open(HISTORY_CSV, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
    return render_template('track.html', rows=rows)


@app.route('/download/history.csv')
def download_history():
    if os.path.exists(HISTORY_CSV):
        return send_from_directory(APP_ROOT, 'user_history.csv', as_attachment=True)
    flash('No history found yet.', 'warning')
    return redirect(url_for('track'))


# Static file helpers (optional)
@app.route('/static/images/uploads/<path:filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)

































