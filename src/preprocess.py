import pandas as pd
import re
import csv
import logging
from typing import List, Optional

# -------------------------------
# CONFIG
# -------------------------------
DEFAULT_TEXT_COLS = ["text", "email", "content", "message"]
DEFAULT_LABEL_COLS = ["label", "target", "class"]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s"
)

# -------------------------------
# TEXT CLEANER (ROBUST)
# -------------------------------
class TextCleaner:
    def __init__(self):
        self.url_pattern = re.compile(r"http\S+|www\S+")
        self.email_pattern = re.compile(r"\S+@\S+")
        self.number_pattern = re.compile(r"\d+")
        self.special_pattern = re.compile(r"[^\w\s]")

    def clean(self, text: str) -> str:
        try:
            text = str(text).lower()

            text = self.url_pattern.sub(" URL ", text)
            text = self.email_pattern.sub(" EMAIL ", text)
            text = self.number_pattern.sub(" NUMBER ", text)
            text = self.special_pattern.sub(" ", text)

            text = re.sub(r"\s+", " ", text).strip()

            return text

        except Exception as e:
            logging.warning(f"Text cleaning failed: {e}")
            return ""


# -------------------------------
# STREAM-SAFE CSV LOADER (NO PANDAS BUG)
# -------------------------------
class RobustCSVLoader:
    def __init__(self, path: str):
        self.path = path

    def load(self) -> pd.DataFrame:
        logging.info("🔄 Using streaming CSV loader (safe mode)...")

        rows = []
        headers = None

        try:
            with open(self.path, "r", encoding="utf-8", errors="replace") as f:
                reader = csv.reader(f)

                for i, row in enumerate(reader):
                    if i == 0:
                        headers = row
                        continue

                    # Skip bad rows
                    if not row or len(row) != len(headers):
                        logging.warning(f"Skipping malformed row {i}")
                        continue

                    rows.append(row)

                    if i % 100 == 0:
                        logging.info(f"Loaded {i} rows...")

        except Exception as e:
            logging.error(f"❌ Failed to read file: {e}")
            raise

        if headers is None:
            raise Exception("❌ CSV file is empty or invalid")

        if not rows:
            raise Exception("❌ No valid rows found in CSV")

        df = pd.DataFrame(rows, columns=headers)

        logging.info(f"✅ Dataset loaded safely: {df.shape}")

        return df


# -------------------------------
# COLUMN DETECTION
# -------------------------------
def detect_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col
    return None


# -------------------------------
# MAIN PREPROCESSING PIPELINE
# -------------------------------
class PreprocessingPipeline:
    def __init__(self, path: str):
        self.path = path
        self.cleaner = TextCleaner()

    def run(self) -> pd.DataFrame:
        logging.info("🚀 Starting preprocessing pipeline...")

        # Step 1: Load dataset
        loader = RobustCSVLoader(self.path)
        df = loader.load()

        logging.info(f"Initial dataset shape: {df.shape}")

        # Step 2: Detect columns
        text_col = detect_column(df, DEFAULT_TEXT_COLS)
        label_col = detect_column(df, DEFAULT_LABEL_COLS)

        if text_col is None:
            raise Exception("❌ No valid text column found")

        if label_col is None:
            logging.warning("⚠️ No label column found → creating default")
            df["label"] = "unknown"
            label_col = "label"

        logging.info(f"Using text column: {text_col}")
        logging.info(f"Using label column: {label_col}")

        # Step 3: Clean text safely
        cleaned_texts = []
        for i, text in enumerate(df[text_col]):
            if i % 100 == 0:
                logging.info(f"Processing row {i}")

            cleaned_texts.append(self.cleaner.clean(text))

        df["clean_text"] = cleaned_texts

        # Step 4: Remove invalid rows
        df = df.dropna(subset=["clean_text"])
        df = df[df["clean_text"].str.strip() != ""]

        logging.info(f"Final dataset shape: {df.shape}")

        # Step 5: Normalize labels
        df[label_col] = df[label_col].astype(str).str.lower()

        return df[[text_col, "clean_text", label_col]]


# -------------------------------
# ENTRY FUNCTION (USED BY TRAIN)
# -------------------------------
def load_and_clean_data(path: str) -> pd.DataFrame:
    pipeline = PreprocessingPipeline(path)
    return pipeline.run()