from src.predict import predict_email


def run_cli():
    print("=== Phishing Email Detector ===")
    while True:
        text = input("\nEnter email content (or 'exit'): ")
        if text.strip().lower() == "exit":
            break
        if not text.strip():
            print("Please enter a non-empty email message.")
            continue

        result = predict_email(text)
        print(f"Prediction: {result.upper()}")


if __name__ == "__main__":
    run_cli()
