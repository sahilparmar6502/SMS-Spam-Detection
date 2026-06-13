"""Text preprocessing utilities for the SMS Spam Detection System."""

import re
import string
from typing import Iterable
from nltk.corpus import stopwords
from nltk.tokenize import wordpunct_tokenize
from nltk.stem import WordNetLemmatizer

def normalize_text(text: object) -> str:
    """Clean and normalize raw SMS text for vectorization."""
    if text is None:
        return ""

    cleaned = str(text).lower()
    cleaned = re.sub(r"http\S+|www\.\S+", " urltoken ", cleaned)
    cleaned = re.sub(r"\b\d+([.,]\d+)?\b", " numbertoken ", cleaned)
    cleaned = cleaned.translate(str.maketrans("", "", string.punctuation))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def preprocess_text(text: object) -> str:
    """Preprocess one message with tokenization, stopword removal, and stemming."""
    cleaned = normalize_text(text)
    stop_words = set(stopwords.words('english'))
    lm = WordNetLemmatizer()

    tokens = wordpunct_tokenize(cleaned)
    processed_tokens = [
        lm.lemmatize(token)
        for token in tokens
        if token.isalpha() and token not in stop_words and len(token) > 1
    ]
    return " ".join(processed_tokens)


def preprocess_corpus(messages: Iterable[object]) -> list[str]:
    """Preprocess a sequence of SMS messages."""
    return [preprocess_text(message) for message in messages]
