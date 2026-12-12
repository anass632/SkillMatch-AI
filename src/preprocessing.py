"""Text preprocessing for CVs (mirrors notebooks/02_cv_matching.ipynb)."""

import string
from functools import lru_cache

import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Keep '+' and '#' so that skills such as "C++" and "C#" survive cleaning.
PUNCTUATION_TO_STRIP: str = string.punctuation.replace("+", "").replace("#", "")


@lru_cache(maxsize=1)
def get_lemmatizer() -> WordNetLemmatizer:
    """Return a WordNet lemmatizer, downloading WordNet data if missing."""
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
    return WordNetLemmatizer()


def preprocess_text(text: str) -> tuple[list[str], list[str], str]:
    """Clean a raw text for TF-IDF matching.

    Steps: lowercase -> whitespace tokenization -> stop-word removal ->
    punctuation stripping -> WordNet lemmatization.

    Returns:
        (raw tokens, cleaned lemmatized tokens, cleaned text joined by spaces)
    """
    tokens = text.lower().split()
    tokens_clean = [word for word in tokens if word not in ENGLISH_STOP_WORDS]
    tokens_clean = [
        word.strip(PUNCTUATION_TO_STRIP)
        for word in tokens_clean
        if word.strip(PUNCTUATION_TO_STRIP)
    ]

    lemmatizer = get_lemmatizer()
    tokens_lemmatized = [lemmatizer.lemmatize(word) for word in tokens_clean]
    return tokens, tokens_lemmatized, " ".join(tokens_lemmatized)
