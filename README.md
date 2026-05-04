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
![Confusion Matrix](assets/confusion_matrix.png)
