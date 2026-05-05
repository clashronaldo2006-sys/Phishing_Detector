# 🛡️ Phishing Email Detection System

## 📌 Overview
This project builds a Machine Learning model using Scikit-learn to detect phishing emails based on textual content and URL-based features.

## 🚀 Features
- Detects phishing vs safe emails
- Uses NLP (TF-IDF) + engineered features
- Hybrid model (RandomForest)
- Cross-validation for reliability
- Confusion matrix visualization

## 🧠 Model Details
- **Algorithm:** RandomForestClassifier
- **Features:**
  - TF-IDF text features
  - URL count
  - Urgency keywords
  - Security-related terms
  - Text length
- **Evaluation:**
  - Accuracy: ~100% (synthetic dataset)
  - Cross-validation included

## 📊 Output
- Accuracy score
- Classification report
- Confusion matrix (saved as image)

> **⚠️ Note**  
> The dataset used is synthetically generated.  
> Future improvements include training on real-world phishing datasets.

## 🛠️ Installation
```bash
pip install -r requirements.txt
```

## ▶️ Run Project
```bash
python generate_dataset.py
python run_pipeline.py
```

## 🧪 Manual Testing

Test the model with custom emails:

```python
from src.predict import predict_email

# Test phishing
result1 = predict_email("Your account needs verification. Click here: http://secure-bank.com")
print(f"Prediction: {result1}")

# Test safe
result2 = predict_email("Let's meet tomorrow for the project discussion")
print(f"Prediction: {result2}")
```

## 📁 Project Structure
- `src/`
- `data/`
- `models/`

## 📌 Future Improvements
- Real phishing datasets (Kaggle)
- Streamlit web app
- API deployment
- Deep learning models (BERT)

## 👨‍💻 Author
Clash Boss

## 📊 Results

- **Training Accuracy:** ~100% (synthetic dataset)
- **Test Split Accuracy:** ~100% (stratified from training data)
- **Real-world Test Accuracy:** ~67% (unseen realistic dataset)

### Confusion Matrices
![Training/Test Confusion Matrix](assets/confusion_matrix.png)
![Real-world Confusion Matrix](assets/confusion_matrix_real.png)

### ⚠️ Important Note
The model achieves high accuracy on synthetic data due to pattern consistency. To ensure realistic evaluation, we include:
- Cross-validation on training data
- Separate test split evaluation
- **Unseen realistic test dataset** for generalization assessment

This demonstrates proper ML practices and realistic performance expectations.
