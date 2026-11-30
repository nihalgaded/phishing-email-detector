import re
from typing import List
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer

URGENT_KEYWORDS = {
    "urgent",
    "immediately",
    "verify",
    "suspended",
    "suspend",
    "expire",
    "expires",
    "expiration",
    "password",
    "credentials",
    "pin",
    "account",
    "bank",
    "invoice",
    "refund",
    "reward",
    "won",
    "click",
    "confirm",
    "alert",
    "overdue",
}

SUSPICIOUS_TLDS = (".xyz", ".top", ".biz", ".click", ".ru", ".tk", ".gq", ".ml")
URL_PATTERN = re.compile(r"https?://[^\s]+|www\.[^\s]+", re.IGNORECASE)


def extract_numeric_feature_matrix(emails: List[str]) -> csr_matrix:
    """Extracts structured URL, keyword, and formatting features per email."""
    rows: List[List[float]] = []

    for text in emails:
        lower = text.lower()
        urls = URL_PATTERN.findall(text)
        url_count = float(len(urls))
        has_http_plain = 1.0 if "http://" in lower else 0.0
        has_suspicious_tld = 1.0 if any(u.lower().endswith(SUSPICIOUS_TLDS) or any(tld in u.lower() for tld in SUSPICIOUS_TLDS) for u in urls) else 0.0

        words = re.findall(r"[a-zA-Z0-9']+", lower)
        keyword_hits = float(sum(1 for w in words if w in URGENT_KEYWORDS))

        char_len = float(len(text))
        exclamation_count = float(text.count("!"))
        question_count = float(text.count("?"))

        letters = [c for c in text if c.isalpha()]
        uppercase_ratio = (
            sum(1.0 for c in letters if c.isupper()) / float(len(letters))
            if letters
            else 0.0
        )

        rows.append([
            url_count,
            has_http_plain,
            has_suspicious_tld,
            keyword_hits,
            char_len,
            exclamation_count,
            question_count,
            uppercase_ratio,
        ])

    return csr_matrix(np.array(rows, dtype=np.float64))


class HybridEmailFeatureExtractor(BaseEstimator, TransformerMixin):
    """Combines word/n-gram TF-IDF features with hand-crafted phishing/URL indicators."""

    def __init__(self, max_features: int = 800) -> None:
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=max_features,
        )

    def fit(self, X: List[str], y=None):
        self.vectorizer.fit(X)
        return self

    def transform(self, X: List[str]):
        tfidf_mat = self.vectorizer.transform(X)
        numeric_mat = extract_numeric_feature_matrix(X)
        return hstack([tfidf_mat, numeric_mat]).tocsr()