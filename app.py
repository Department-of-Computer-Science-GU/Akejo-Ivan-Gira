"""
Phishing URL Detector — Flask API Backend
Run: python3 app.py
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
THRESHOLD_PATH  = os.path.join("model", "threshold.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model not found. Please run  python3 train_model.py  first."
    )

model      = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)
# Load the optimised threshold (fallback to 0.5 for old models)
threshold  = joblib.load(THRESHOLD_PATH) if os.path.exists(THRESHOLD_PATH) else 0.5
print(f"✅ Model & vectorizer loaded.  Decision threshold: {threshold:.3f}")

# ── Trusted domain whitelist ──────────────────────────────────────────────────
# Well-known legitimate domains – never flag these as phishing.
TRUSTED_DOMAINS = {
    # Search / Tech
    "google.com", "www.google.com", "mail.google.com", "drive.google.com",
    "github.com", "www.github.com", "gist.github.com",
    "youtube.com", "www.youtube.com",
    "wikipedia.org", "www.wikipedia.org", "en.wikipedia.org",
    "microsoft.com", "www.microsoft.com", "docs.microsoft.com",
    "apple.com", "www.apple.com",
    "stackoverflow.com", "www.stackoverflow.com",
    # Shopping
    "amazon.com", "www.amazon.com",
    "ebay.com", "www.ebay.com",
    # Social
    "facebook.com", "www.facebook.com",
    "twitter.com", "www.twitter.com", "x.com",
    "linkedin.com", "www.linkedin.com",
    "reddit.com", "www.reddit.com",
    "instagram.com", "www.instagram.com",
    "tiktok.com", "www.tiktok.com",
    # Finance
    "paypal.com", "www.paypal.com",
    # Entertainment
    "netflix.com", "www.netflix.com",
    "spotify.com", "www.spotify.com",
    # Dev tools
    "gitlab.com", "www.gitlab.com",
    "npmjs.com", "www.npmjs.com",
    "pypi.org", "www.pypi.org",
    # Cloud
    "aws.amazon.com", "cloud.google.com", "azure.microsoft.com",
}

# Common reputable TLDs — a clean, short URL ending in these is likely safe
SAFE_TLDS = {".gov", ".edu", ".mil"}


def _is_structurally_safe(url: str, prob_phish: float) -> bool:
    """Return True if the URL looks structurally clean and the model is
    not highly confident it is phishing (prob < 0.80)."""
    if prob_phish >= 0.80:
        return False  # model is very sure — trust it
    try:
        parsed = urlparse(url if url.startswith("http") else "http://" + url)
        domain = parsed.netloc.lower() or url.split("/")[0].lower()
    except Exception:
        return False
    # Safe if a government / education / military TLD
    for tld in SAFE_TLDS:
        if domain.endswith(tld):
            return True
    # Safe if no suspicious characters and very short URL (bare domain only)
    suspicious = ["@", "//", "%", "=", "?", "&"]
    if len(url) < 30 and not any(c in url for c in suspicious):
        dots = domain.count(".")
        if dots <= 1:               # e.g. google.com or just google
            return True
    return False

# ── Heuristic phishing signals ────────────────────────────────────────────────
def heuristic_signals(url: str) -> dict:
    """Return a dict of red-flag signals in the URL."""
    try:
        parsed = urlparse(url if url.startswith("http") else "http://" + url)
        domain = parsed.netloc or url.split("/")[0]
    except Exception:
        domain = ""

    signals = {}
    signals["has_ip_address"]     = bool(re.search(r'\b\d{1,3}(\.\d{1,3}){3}\b', url))
    signals["excessive_subdomains"] = domain.count(".") > 3
    signals["has_at_symbol"]      = "@" in url
    signals["long_url"]           = len(url) > 120
    signals["many_hyphens"]       = url.count("-") > 4
    signals["suspicious_words"]   = bool(re.search(
        r'(paypal|login|signin|bank|secure|account|update|verify|ebay|'
        r'confirm|password|credential|wallet|reset|support)',
        url.lower()
    )) and not any(td in domain.lower() for td in TRUSTED_DOMAINS)
    signals["hex_chars"]          = bool(re.search(r'%[0-9a-fA-F]{2}', url))
    signals["double_slash"]       = "//" in url.replace("://", "")
    return signals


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
        "has_ip":       bool(re.search(r'\d{1,3}(\.\d{1,3}){3}', url)),
        "num_dots":     url.count("."),
        "num_hyphens":  url.count("-"),
        "num_slashes":  url.count("/"),
        "num_at":       url.count("@"),
        "num_query":    url.count("?"),
        "num_digits":   sum(c.isdigit() for c in url),
        "has_https":    url.lower().startswith("https"),
    }


def get_domain(url: str) -> str:
    try:
        parsed = urlparse(url if url.startswith("http") else "http://" + url)
        return (parsed.netloc or url.split("/")[0]).lower().lstrip("www.")
    except Exception:
        return ""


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
        # ── Step 1: Check whitelist ──
        raw_domain = get_domain(url)
        full_netloc = urlparse(url if url.startswith("http") else "http://" + url).netloc.lower()
        if full_netloc in TRUSTED_DOMAINS or raw_domain in TRUSTED_DOMAINS:
            return jsonify({
                "url":          url,
                "prediction":   "safe",
                "confidence":   99.0,
                "prob_phishing": 0.5,
                "prob_safe":    99.5,
                "features":     url_features(url),
                "signals":      heuristic_signals(url),
                "note":         "Trusted domain — whitelisted as safe.",
            })

        # ── Step 1b: Check structural safety (gov/edu/mil & bare short domains) ──
        vec        = vectorizer.transform([url])
        prob       = model.predict_proba(vec)[0]
        prob_phish = float(prob[1])
        if _is_structurally_safe(url, prob_phish):
            return jsonify({
                "url":          url,
                "prediction":   "safe",
                "confidence":   round((1 - prob_phish) * 100, 2),
                "prob_phishing": round(prob_phish * 100, 2),
                "prob_safe":    round(float(prob[0]) * 100, 2),
                "features":     url_features(url),
                "signals":      heuristic_signals(url),
                "note":         "Structurally clean URL — heuristic override.",
            })

        # ── Step 2: ML model prediction (vec & prob already computed above) ──
        prob_safe  = float(prob[0])

        # ── Step 3: Apply optimised threshold (not always 0.5) ──
        is_phishing = prob_phish >= threshold

        # ── Step 4: Heuristic boosting ──
        # If the model is uncertain (40%–60%), let heuristics decide
        signals = heuristic_signals(url)
        red_flags = sum(1 for v in signals.values() if v)
        if not is_phishing and prob_phish >= 0.35 and red_flags >= 3:
            is_phishing = True   # heuristics push it over the line
        elif is_phishing and prob_phish < 0.60 and red_flags == 0:
            is_phishing = False  # model is not confident and no red flags

        confidence = round(float(max(prob)) * 100, 2)

        result = {
            "url":           url,
            "prediction":    "phishing" if is_phishing else "safe",
            "confidence":    confidence,
            "prob_phishing": round(prob_phish * 100, 2),
            "prob_safe":     round(prob_safe * 100, 2),
            "features":      url_features(url),
            "signals":       signals,
            "red_flags":     red_flags,
        }
        return jsonify(result)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("🌐 Starting server → http://127.0.0.1:5000")
    app.run(debug=True, port=5000)
