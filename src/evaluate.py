from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import joblib
from scipy.sparse import hstack

from src.feature_engineering import extra_features


def evaluate_model(model, X_test, y_test):
    print("\n📊 Evaluating model on test split...")

    y_pred = model.predict(X_test)

    print("\nTest Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n",
          classification_report(y_test, y_pred, zero_division=0))

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Safe', 'Phishing'],
                yticklabels=['Safe', 'Phishing'])

    plt.title("Confusion Matrix (Test Split)")

    plt.savefig("assets/confusion_matrix.png")
    print("📁 Confusion matrix saved to assets/")

    plt.close()

    # -------------------------------
    # 🔥 REAL-WORLD TEST
    # -------------------------------
    print("\n🌍 Evaluating on UNSEEN REALISTIC DATA...")

    df = pd.read_csv("data/unseen_test.csv")

    vectorizer = joblib.load("models/vectorizer.pkl")
    scaler = joblib.load("models/scaler.pkl")

    X_text = df["text"]

    X_vec = vectorizer.transform(X_text)

    extra = df["text"].apply(extra_features).apply(pd.Series)
    extra_scaled = scaler.transform(extra)

    X_final = hstack([X_vec, extra_scaled])

    y_true = df["label"]
    y_pred_real = model.predict(X_final)

    print("\n🔥 Real-world Accuracy:", accuracy_score(y_true, y_pred_real))
    print("\nClassification Report:\n",
          classification_report(y_true, y_pred_real, zero_division=0))

    # Save real-world confusion matrix too
    cm_real = confusion_matrix(y_true, y_pred_real)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm_real, annot=True, fmt='d', cmap='Oranges',
                xticklabels=['Safe', 'Phishing'],
                yticklabels=['Safe', 'Phishing'])
    plt.title("Confusion Matrix (Real-world Test)")
    plt.savefig("assets/confusion_matrix_real.png")
    plt.close()
    print("📁 Real-world confusion matrix saved to assets/")