"""Text preprocessing shared by job descriptions and CVs.

The same function is used to build ``job_desc_final`` in the processed
dataset (see src/prepare_data.py) and to clean uploaded CVs, so both live in
the same TF-IDF vocabulary.
"""

import re
import string
from functools import lru_cache

import nltk
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Keep '+' and '#' so that skills such as "C++" and "C#" survive cleaning.
PUNCTUATION_TO_STRIP: str = string.punctuation.replace("+", "").replace("#", "")

# Technical terms that WordNet would wrongly "singularize"
# (e.g. pandas -> panda, cs -> c, js -> j, keras -> kera).
PROTECTED_TERMS: frozenset[str] = frozenset({
    "aks", "analytics", "aws", "cs", "css", "devops", "ds", "gis", "ios",
    "js", "keras", "kubernetes", "mlops", "mops", "ms", "pandas", "tts", "vs",
})

# Personal / contact noise that carries no matching signal.
_EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
_URL_RE = re.compile(
    r"(?:https?://|www\.)\S+"                                  # explicit URLs
    # Domain + path (linkedin.com/in/..., github.com/user). Bare domains are
    # kept because some are tool names (e.g. "make.com").
    r"|\b[\w-]+(?:\.[\w-]+)*\.(?:com|org|net|io|dev|tn|fr)/\S*",
    re.IGNORECASE,
)
_PHONE_CANDIDATE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
MIN_PHONE_DIGITS = 9  # avoids removing year ranges such as "2023 - 2026"


@lru_cache(maxsize=1)
def get_lemmatizer() -> WordNetLemmatizer:
    """Return a WordNet lemmatizer, downloading WordNet data if missing."""
    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
    return WordNetLemmatizer()


def remove_contact_details(text: str) -> str:
    """Remove e-mail addresses, URLs and phone numbers."""
    text = _EMAIL_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    return _PHONE_CANDIDATE_RE.sub(
        lambda m: " " if sum(ch.isdigit() for ch in m.group()) >= MIN_PHONE_DIGITS else m.group(),
        text,
    )


def lemmatize_token(token: str) -> str:
    """Lemmatize a token unless it is a protected technical term."""
    if token in PROTECTED_TERMS:
        return token
    return get_lemmatizer().lemmatize(token)


def preprocess_text(text: str) -> tuple[list[str], list[str], str]:
    """Clean a raw text for TF-IDF matching.

    Steps: remove contact details -> lowercase -> whitespace tokenization ->
    punctuation stripping -> stop-word removal -> lemmatization (protected
    technical terms are kept as-is).

    Returns:
        (raw tokens, cleaned lemmatized tokens, cleaned text joined by spaces)
    """
    raw_tokens = text.lower().split()
    tokens = remove_contact_details(text).lower().split()
    tokens = [token.strip(PUNCTUATION_TO_STRIP) for token in tokens]
    tokens = [token for token in tokens if token and token not in ENGLISH_STOP_WORDS]
    tokens = [lemmatize_token(token) for token in tokens]
    return raw_tokens, tokens, " ".join(tokens)
