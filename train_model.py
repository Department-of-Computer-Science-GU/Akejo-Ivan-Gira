"""
Phishing URL Detector — Model Training
Uses TF-IDF character n-grams + Logistic Regression
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix
)
import joblib
import os
import time

# ── 1. Load Data ─────────────────────────────────────────────────────────────
print("📂 Loading dataset...")
t0 = time.time()
df = pd.read_csv("phishing_site_urls.csv")
print(f"   Loaded {len(df):,} rows in {time.time()-t0:.1f}s")
print(f"   Columns: {list(df.columns)}")
print(f"   Label distribution:\n{df['Label'].value_counts()}\n")

# ── 2. Prepare features & labels ──────────────────────────────────────────────
X = df["URL"].astype(str)
y = (df["Label"] == "bad").astype(int)   # 1 = phishing, 0 = safe

# ── 3. Train / Test split ─────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"✂️  Train: {len(X_train):,} | Test: {len(X_test):,}\n")

# ── 4. TF-IDF Vectoriser (character n-grams) ──────────────────────────────────
print("🔢 Fitting TF-IDF vectoriser (char 3–5-grams)…")
t0 = time.time()
vectorizer = TfidfVectorizer(
    analyzer="char_wb",   # character n-grams (respects word boundaries)
    ngram_range=(3, 5),
    max_features=100_000,
    sublinear_tf=True,
)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf  = vectorizer.transform(X_test)
print(f"   Feature matrix: {X_train_tfidf.shape}  ({time.time()-t0:.1f}s)\n")

# ── 5. Train Logistic Regression ──────────────────────────────────────────────
print("🧠 Training Logistic Regression…")
t0 = time.time()
model = LogisticRegression(
    C=5.0,
    solver="saga",
    max_iter=1000,
    n_jobs=-1,
    random_state=42,
)
model.fit(X_train_tfidf, y_train)
print(f"   Training done in {time.time()-t0:.1f}s\n")

# ── 6. Evaluate ───────────────────────────────────────────────────────────────
y_pred = model.predict(X_test_tfidf)
acc    = accuracy_score(y_test, y_pred)

print("=" * 55)
print(f"  Accuracy : {acc*100:.2f}%")
print("=" * 55)
print(classification_report(y_test, y_pred, target_names=["Safe", "Phishing"]))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print()

# ── 7. Save artifacts ─────────────────────────────────────────────────────────
os.makedirs("model", exist_ok=True)
joblib.dump(model,      "model/phishing_model.pkl")
joblib.dump(vectorizer, "model/tfidf_vectorizer.pkl")
print("💾 Saved → model/phishing_model.pkl")
print("💾 Saved → model/tfidf_vectorizer.pkl")
print("\n✅ Done!  Run  python app.py  to start the web interface.")
