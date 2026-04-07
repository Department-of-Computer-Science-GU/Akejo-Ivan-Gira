"""
Phishing URL Detector — Flask API Backend
Run: python app.py
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import os
import re
from urllib.parse import urlparse

app = Flask(__name__, static_folder="static")
CORS(app)

# ── Load model artifacts ──────────────────────────────────────────────────────
MODEL_PATH      = os.path.join("model", "phishing_model.pkl")
VECTORIZER_PATH = os.path.join("model", "tfidf_vectorizer.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model not found. Please run  python train_model.py  first."
    )

model      = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)
print("✅ Model & vectorizer loaded.")


# ── Helper: extract URL features for display ─────────────────────────────────
def url_features(url: str) -> dict:
    try:
        parsed = urlparse(url if url.startswith("http") else "http://" + url)
        domain = parsed.netloc or url.split("/")[0]
    except Exception:
        domain = ""

    return {
        "domain":       domain,
        "url_length":   len(url),
        "has_ip":       bool(re.search(r"\d{1,3}(\.\d{1,3}){3}", url)),
        "num_dots":     url.count("."),
        "num_hyphens":  url.count("-"),
        "num_slashes":  url.count("/"),
        "num_at":       url.count("@"),
        "num_query":    url.count("?"),
        "num_digits":   sum(c.isdigit() for c in url),
        "has_https":    url.lower().startswith("https"),
    }


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    url  = (data.get("url") or "").strip()

    if not url:
        return jsonify({"error": "No URL provided."}), 400

    try:
        vec        = vectorizer.transform([url])
        pred       = model.predict(vec)[0]
        prob       = model.predict_proba(vec)[0]
        confidence = round(float(max(prob)) * 100, 2)

        result = {
            "url":        url,
            "prediction": "phishing" if pred == 1 else "safe",
            "confidence": confidence,
            "prob_phishing": round(float(prob[1]) * 100, 2),
            "prob_safe":     round(float(prob[0]) * 100, 2),
            "features":   url_features(url),
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("🌐 Starting server → http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
