import pandas as pd
import joblib
from scipy.sparse import hstack
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

from src.preprocess import load_and_clean_data
from src.feature_engineering import extra_features


def train_model():
    print("🚀 TRAINING PIPELINE STARTED")

    # -------------------------------
    # LOAD DATA
    # -------------------------------
    df = load_and_clean_data("data/raw_emails.csv")
    print(f"Dataset loaded: {df.shape}")

    # -------------------------------
    # EXTRA FEATURES
    # -------------------------------
    extra = df["text"].apply(extra_features).apply(pd.Series)

    X_text = df["clean_text"]
    X_extra = extra
    y = df["label"]

    # -------------------------------
    # TRAIN TEST SPLIT
    # -------------------------------
    X_train_text, X_test_text, y_train, y_test, X_train_extra, X_test_extra = train_test_split(
        X_text,
        y,
        X_extra,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    print("✅ Data split completed")

    # -------------------------------
    # TEXT VECTORIZATION
    # -------------------------------
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words="english"
    )

    X_train_vec = vectorizer.fit_transform(X_train_text)
    X_test_vec = vectorizer.transform(X_test_text)

    print("✅ Text vectorization done")

    # -------------------------------
    # SCALE EXTRA FEATURES
    # -------------------------------
    scaler = StandardScaler()
    X_train_extra_scaled = scaler.fit_transform(X_train_extra)
    X_test_extra_scaled = scaler.transform(X_test_extra)

    # -------------------------------
    # COMBINE FEATURES
    # -------------------------------
    X_train_final = hstack([X_train_vec, X_train_extra_scaled])
    X_test_final = hstack([X_test_vec, X_test_extra_scaled])

    print("✅ Feature combination completed")

    # -------------------------------
    # MODEL (CLASS BALANCED)
    # -------------------------------
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"  # 🔥 fixes bias
    )

    # -------------------------------
    # CROSS VALIDATION (REAL PROOF)
    # -------------------------------
    print("\n🔍 Running Cross-Validation...")
    cv_scores = cross_val_score(model, X_train_final, y_train, cv=5)

    print(f"📊 CV Accuracy Scores: {cv_scores}")
    print(f"🔥 Mean CV Accuracy: {np.mean(cv_scores):.4f}")

    # -------------------------------
    # TRAIN FINAL MODEL
    # -------------------------------
    model.fit(X_train_final, y_train)
    print("✅ Model training completed")

    # -------------------------------
    # TEST EVALUATION
    # -------------------------------
    y_pred = model.predict(X_test_final)

    acc = accuracy_score(y_test, y_pred)
    print(f"\n🔥 Test Accuracy: {acc:.4f}")

    print("\n📊 Classification Report:\n")
    print(classification_report(y_test, y_pred, zero_division=0))

    print("\n📊 Confusion Matrix:\n")
    print(confusion_matrix(y_test, y_pred))

    # -------------------------------
    # FEATURE IMPORTANCE (INSIGHT)
    # -------------------------------
    print("\n🧠 Feature Importance (Top Signals):")
    importances = model.feature_importances_
    print("Top importance values:", sorted(importances, reverse=True)[:10])

    # -------------------------------
    # SAVE EVERYTHING
    # -------------------------------
    joblib.dump(model, "models/phishing_model.pkl")
    joblib.dump(vectorizer, "models/vectorizer.pkl")
    joblib.dump(scaler, "models/scaler.pkl")

    print("💾 Model + Vectorizer + Scaler saved")

    return model, X_test_final, y_test