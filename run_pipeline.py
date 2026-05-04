import os
import time
import traceback

from src.train import train_model
from src.evaluate import evaluate_model


def check_artifacts():
    required = [
        "models/phishing_model.pkl",
        "models/vectorizer.pkl",
        "models/scaler.pkl",  # from upgraded train.py
    ]

    print("\n🔍 Verifying saved artifacts...")
    missing = []
    for path in required:
        if os.path.exists(path):
            print(f"✅ Found: {path}")
        else:
            print(f"❌ Missing: {path}")
            missing.append(path)

    if missing:
        raise FileNotFoundError(f"Missing artifacts: {missing}")


def main():
    print("🚀 PIPELINE STARTED\n")
    start = time.time()

    try:
        # -------------------------------
        # TRAIN
        # -------------------------------
        model, X_test, y_test = train_model()

        # -------------------------------
        # EVALUATE
        # -------------------------------
        evaluate_model(model, X_test, y_test)

        # -------------------------------
        # VERIFY OUTPUTS
        # -------------------------------
        check_artifacts()

        elapsed = time.time() - start
        print(f"\n⏱️ Pipeline completed in {elapsed:.2f} seconds")
        print("🎉 SUCCESS: Training + Evaluation finished")

    except Exception as e:
        print("\n❌ PIPELINE FAILED")
        print(f"Error: {e}")
        print("\n🔎 Traceback:")
        traceback.print_exc()


if __name__ == "__main__":
    main()