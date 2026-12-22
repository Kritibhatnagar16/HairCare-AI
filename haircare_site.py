"""HairCare AI website. Run: py haircare_site.py"""
import csv
import json
from pathlib import Path

from flask import Flask, abort, jsonify, render_template, request

import os

import accounts
import advice
import records
from scalp_predictor import analyse

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
app.secret_key = records.secret_key()
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("HC_HTTPS") == "1"
app.register_blueprint(records.bp)
app.register_blueprint(accounts.bp)
app.jinja_env.globals["csrf_token"] = records.csrf_token

## Questionnaire choices: use the CSV locally when available.
# On deployment, use these defaults if the CSV is not included.
csv_path = Path("Predict Hair Fall.csv")

if csv_path.exists():
    with open(csv_path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    QUESTIONS = {
        col: sorted({r[col].strip() for r in rows if r[col].strip()})
        for col in rows[0]
        if col.strip() not in ("Id", "Age", "Hair Loss")
    }
else:
    QUESTIONS = {
        "Genetics": ["No", "Yes"],
        "Hormonal Changes": ["No", "Yes"],
        "Medical Conditions": ["No known condition", "Eczema", "Psoriasis", "Other"],
        "Medications & Treatments": ["None", "Antibiotics", "Other"],
        "Nutritional Deficiencies ": [
            "No known deficiency", "Iron deficiency",
            "Protein deficiency", "Biotin deficiency", "Other"
        ],
        "Stress": ["Low", "Moderate", "High"],
        "Poor Hair Care Habits ": ["No", "Yes"],
        "Environmental Factors": ["No", "Yes"],
        "Smoking": ["No", "Yes"],
        "Weight Loss ": ["No", "Yes"]
    }

# (group, condition, status)
CONDITIONS = [
    ("Hair loss and thinning", "Baldness", "Planned"),
    ("Hair loss and thinning", "Hair thinning", "Planned"),
    ("Hair loss and thinning", "Low hair density", "Planned"),
    ("Hair loss and thinning", "Receding hairline", "Planned"),
    ("Hair colour", "Grey hair", "Planned"),
    ("Hair colour", "White hair", "Planned"),
    ("Hair colour", "Premature greying", "Planned"),
    ("Scalp", "Dandruff-like flakes", "Experimental"),
    ("Scalp", "Visible scaling", "In development"),
    ("Scalp", "Oiliness", "Experimental"),
    ("Scalp", "Redness", "Planned"),
    ("Scalp", "Possible irritation", "Planned"),
    ("Hair quality", "Dry-looking hair", "Planned"),
    ("Hair quality", "Damaged hair", "Planned"),
    ("Hair quality", "Split ends", "Planned"),
    ("Hair quality", "Low hair volume", "Planned"),
]


@app.get("/")
def home():
    info = json.loads(Path("models/scalp_closeup.json").read_text(encoding="utf-8"))
    oil = info["results"].get("oiliness", {})
    flakes = info["results"].get("flakes", {})
    stats = {"images": info["test_images"], "accuracy": round(oil.get("accuracy", 0) * 100),
             "guess": round(oil.get("always_guess_majority", 0) * 100),
             "flakes": round(flakes.get("accuracy", 0) * 100)}
    return render_template("hc/home.html", conditions=CONDITIONS, stats=stats)


@app.get("/analysis")
def analysis():
    return render_template("hc/analysis.html")


@app.post("/analyse")
def analyse_route():
    records.check_csrf()
    file = request.files.get("image")
    if not file:
        return jsonify(error="Choose or capture an image first."), 400
    try:
        raw = file.read()
        output = analyse(raw)
        if request.form.get("save") == "1":
            output["record"] = records.save(raw, output["results"])
        return jsonify(output)
    except ValueError as e:
        return jsonify(error=str(e)), 400


@app.route("/assessment", methods=["GET", "POST"])
def assessment():
    answers = request.form.to_dict() if request.method == "POST" else None
    return render_template("hc/assessment.html", questions=QUESTIONS, answers=answers)


@app.get("/care/<sign>")
def care(sign):
    guide = advice.guide(sign)
    if not guide:
        abort(404)
    page = "hc/care_body.html" if request.args.get("embed") else "hc/care.html"
    return render_template(page, g=guide, products=advice.products_for(sign))


@app.get("/education")
def education():
    return render_template("hc/education.html")


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="The file is larger than 5 MB."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001)
