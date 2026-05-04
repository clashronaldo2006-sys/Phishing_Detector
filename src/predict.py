import joblib

from src.preprocess import clean_text


def predict_email(text, model_path="models/phishing_model.pkl", vectorizer_path="models/vectorizer.pkl"):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    clean = clean_text(text)
    X = vectorizer.transform([clean])

    prediction = model.predict(X)[0]
    return prediction
