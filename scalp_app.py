"""Run with: py scalp_app.py  then open http://127.0.0.1:5001"""
from flask import Flask, jsonify, render_template, request

from scalp_predictor import analyse

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB


@app.get("/")
def home():
    return render_template("scalp.html")


@app.post("/analyse")
def analyse_route():
    file = request.files.get("image")
    if not file:
        return jsonify(error="Choose or capture an image first."), 400
    try:
        return jsonify(analyse(file.read()))
    except ValueError as e:
        return jsonify(error=str(e)), 400


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="The file is larger than 5 MB."), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001)
