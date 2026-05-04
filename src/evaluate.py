from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt


def evaluate_model(model, X_test, y_test):
    print("\n📊 Evaluating model...")

    y_pred = model.predict(X_test)

    print("\nAccuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n",
          classification_report(y_test, y_pred, zero_division=0))

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Safe', 'Phishing'],
                yticklabels=['Safe', 'Phishing'])

    plt.title("Confusion Matrix")

    plt.savefig("models/confusion_matrix.png")
    print("📁 Confusion matrix saved")

    plt.close()