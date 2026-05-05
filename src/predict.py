import joblib
import pandas as pd
from scipy.sparse import hstack

from src.preprocess import TextCleaner
from src.feature_engineering import extra_features


def predict_email(text, model_path="models/phishing_model.pkl", vectorizer_path="models/vectorizer.pkl", scaler_path="models/scaler.pkl"):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    scaler = joblib.load(scaler_path)

    cleaner = TextCleaner()
    clean = cleaner.clean(text)
    X_text = [clean]

    # Extra features
    extra = pd.DataFrame([extra_features(text)])
    X_extra = scaler.transform(extra)

    # Vectorize text
    X_vec = vectorizer.transform(X_text)

    # Combine
    X_final = hstack([X_vec, X_extra])

    prediction = model.predict(X_final)[0]
    return prediction
