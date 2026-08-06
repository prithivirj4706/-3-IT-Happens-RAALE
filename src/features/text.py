"""
Soup construction + TF-IDF vectorisation — the input to the similarity
engine (similarity.py) and, optionally, to the v1.1 classifier feature set.
docs/02-trd.md §4.3.
"""
import re

from sklearn.feature_extraction.text import TfidfVectorizer

W_GENRE = 3
W_LANGUAGE = 1
W_TAG = 2
W_TITLE = 1

_TOKEN_RE = re.compile(r"[^a-z0-9]+")


def _atomic(token: str) -> str:
    """Collapse a multiword category into one token so TF-IDF treats it atomically."""
    return _TOKEN_RE.sub("", token.lower())


def duration_bucket(minutes: float) -> str:
    if minutes <= 15:
        return "dur_short"
    if minutes <= 40:
        return "dur_mid"
    if minutes <= 90:
        return "dur_long"
    return "dur_feature"


def build_soup(title: str, genre_tokens: list[str], language: str, tags: list[str],
                duration_minutes: float) -> str:
    parts: list[str] = []
    parts += [_atomic(g) for g in genre_tokens] * W_GENRE
    if language:
        parts += [_atomic(language)] * W_LANGUAGE
    parts += [_atomic(t) for t in tags] * W_TAG
    title_tokens = [w for w in re.split(r"\s+", title.lower()) if w]
    parts += [_atomic(w) for w in title_tokens] * W_TITLE
    parts.append(duration_bucket(duration_minutes))
    return " ".join(p for p in parts if p)


def new_vectorizer() -> TfidfVectorizer:
    # dtype left at the sklearn default (float64): TfidfVectorizer's IDF
    # diagonal multiplication silently upcasts float32 back to float64
    # internally anyway (with a warning) — requesting it buys nothing.
    return TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 1),
        min_df=2,
        sublinear_tf=True,
    )
