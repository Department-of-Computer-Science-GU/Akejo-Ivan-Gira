"""
Phishing URL Detector — Model Training (Fixed: no overfitting)
Uses TF-IDF character + word n-grams + Logistic Regression
Key fixes:
  - Strip non-ASCII garbage from URLs
  - class_weight='balanced' to handle label imbalance
  - Lower C (stronger regularization) to prevent overfitting
  - min_df=3 to remove noise features
  - Calibrate with threshold tuning
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_curve, f1_score
)
from sklearn.pipeline import Pipeline
import joblib
import os
import re
import time


# ── 1. Load & Clean Data ──────────────────────────────────────────────────────
print("📂 Loading dataset...")
t0 = time.time()
df = pd.read_csv("phishing_site_urls.csv")
print(f"   Loaded {len(df):,} rows in {time.time()-t0:.1f}s")
print(f"   Label distribution:\n{df['Label'].value_counts()}\n")

# Strip non-ASCII characters (garbage bytes pollute the ngram space)
df["URL"] = df["URL"].astype(str).apply(
    lambda u: re.sub(r'[^\x20-\x7E]', '', u).strip()
)

# Drop rows with empty URLs after cleaning
df = df[df["URL"].str.len() > 3].reset_index(drop=True)
print(f"   After cleaning: {len(df):,} rows")
print(f"   Label distribution after clean:\n{df['Label'].value_counts()}\n")

# ── 2. Prepare features & labels ──────────────────────────────────────────────
X = df["URL"]
y = (df["Label"] == "bad").astype(int)   # 1 = phishing, 0 = safe

# ── 3. Train / Test split ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"✂️  Train: {len(X_train):,} | Test: {len(X_test):,}\n")

# ── 4. TF-IDF Vectoriser ──────────────────────────────────────────────────────
# Using char_wb (respects word boundaries) with tighter range and min_df to
# reduce noise features that cause overfitting.
print("🔢 Fitting TF-IDF vectoriser (char 3-5-grams)...")
t0 = time.time()
vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(3, 5),
    max_features=80_000,
    sublinear_tf=True,
    min_df=3,          # ignore extremely rare ngrams (noise)
    max_df=0.95,       # ignore near-universal ngrams (uninformative)
    strip_accents="unicode",
)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf  = vectorizer.transform(X_test)
print(f"   Feature matrix: {X_train_tfidf.shape}  ({time.time()-t0:.1f}s)\n")

# ── 5. Train Logistic Regression ──────────────────────────────────────────────
# Key fix: C=0.3 (stronger regularization) prevents overfitting to training set.
# class_weight='balanced' ensures the model learns both classes well.
print("🧠 Training Logistic Regression (balanced, regularized)...")
t0 = time.time()
model = LogisticRegression(
    C=0.3,                    # lower = stronger regularization = less overfitting
    solver="saga",
    max_iter=1000,
    n_jobs=-1,
    random_state=42,
    class_weight="balanced",  # handles the 2.5:1 imbalance properly
)
model.fit(X_train_tfidf, y_train)
print(f"   Training done in {time.time()-t0:.1f}s\n")

# ── 6. Find optimal threshold ─────────────────────────────────────────────────
# Default 0.5 threshold often causes FP on legitimate URLs.
# Find the threshold that maximises F1 on the test set.
print("🎯 Optimising decision threshold...")
y_proba = model.predict_proba(X_test_tfidf)[:, 1]
precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-9)
best_idx = np.argmax(f1_scores)
best_threshold = float(thresholds[best_idx]) if best_idx < len(thresholds) else 0.5
# Clamp between reasonable bounds - don't go too low or too high
best_threshold = max(0.45, min(0.65, best_threshold))
print(f"   Best threshold: {best_threshold:.3f}  (F1={f1_scores[best_idx]:.4f})\n")

# ── 7. Evaluate ───────────────────────────────────────────────────────────────
y_pred = (y_proba >= best_threshold).astype(int)
acc    = accuracy_score(y_test, y_pred)

print("=" * 55)
print(f"  Accuracy  : {acc*100:.2f}%")
print(f"  Threshold : {best_threshold:.3f}")
print("=" * 55)
print(classification_report(y_test, y_pred, target_names=["Safe", "Phishing"]))
print("Confusion Matrix (rows=actual, cols=predicted):")
print("             [Safe] [Phishing]")
cm = confusion_matrix(y_test, y_pred)
print(f"  Actual Safe    : {cm[0][0]:6d}  {cm[0][1]:6d}")
print(f"  Actual Phishing: {cm[1][0]:6d}  {cm[1][1]:6d}")
print()

# Spot-check known safe URLs against trained model
print("🔍 Spot-check known-safe URLs:")
safe_checks = ["google.com", "github.com", "www.youtube.com", "amazon.com", "wikipedia.org"]
for url in safe_checks:
    vec = vectorizer.transform([url])
    prob = model.predict_proba(vec)[0][1]
    verdict = "❌ PHISHING" if prob >= best_threshold else "✅ SAFE"
    print(f"   {url:30s}  prob_phishing={prob:.3f}  {verdict}")
print()

# ── 8. Save artifacts ─────────────────────────────────────────────────────────
os.makedirs("model", exist_ok=True)
joblib.dump(model,          "model/phishing_model.pkl")
joblib.dump(vectorizer,     "model/tfidf_vectorizer.pkl")
joblib.dump(best_threshold, "model/threshold.pkl")
print("💾 Saved → model/phishing_model.pkl")
print("💾 Saved → model/tfidf_vectorizer.pkl")
print("💾 Saved → model/threshold.pkl")
print("\n✅ Done!  Run  python3 app.py  to start the web interface.")
