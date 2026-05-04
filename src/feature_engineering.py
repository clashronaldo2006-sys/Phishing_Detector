import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# -------------------------------
# TEXT FEATURE HELPERS
# -------------------------------

def extra_features(text):
    import re
    import math
    from collections import Counter

    if not isinstance(text, str):
        text = ""

    text_lower = text.lower()

    entropy = 0.0
    if text:
        freqs = Counter(text)
        length = len(text)
        entropy = -sum((count / length) * math.log2(count / length) for count in freqs.values())

    return {
        "url_count": len(re.findall(r"http|hxxp|www", text_lower)),
        "obfuscated_url": int(bool(re.search(r"hxxp|\[\.\]", text_lower))),
        "has_urgent": int("urgent" in text_lower or "immediately" in text_lower),
        "has_money": int(any(word in text_lower for word in ["win", "free", "prize", "gift"])),
        "has_security": int(any(word in text_lower for word in ["verify", "account", "password", "login", "bank"])),
        "text_length": len(text),
        "char_entropy": entropy
    }


# -------------------------------
# VECTORIZATION
# -------------------------------

def vectorize_text(X_train, X_test):
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),   # 🔥 BIG BOOST
        stop_words="english"
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    return X_train_vec, X_test_vec, vectorizer