"""
Turns a cleaned row (+ its precomputed neighbour features) into the dense
feature vector the classifier sees. Categorical vocabularies and the numeric
scaler are fit on TRAIN only — see docs/02-trd.md §6.2 for the feature
table this implements.

This plays the role docs/05-backend-schema.md §6 calls "column_transformer";
it is a hand-written encoder rather than sklearn's ColumnTransformer because
the fields are heterogeneous (multi-label categorical, single categorical,
numeric, precomputed) in a way ColumnTransformer does not model cleanly.
"""
import math
from collections import Counter

import numpy as np

from src.features.temporal import FEATURE_NAMES as TEMPORAL_NAMES, temporal_features
from src.features.text import duration_bucket

GENRE_VOCAB_SIZE = 25
LANGUAGE_VOCAB_SIZE = 20
DURATION_BUCKETS = ["dur_short", "dur_mid", "dur_long", "dur_feature"]

# columns collectively standard-scaled (mean/std fit on TRAIN)
_SCALED_NUMERIC = [
    "duration_log1p", "tag_count", "tag_char_mean",
    "title_len_chars", "title_word_count", "title_upper_ratio",
    "neighbour_support",
]


def _title_stats(title: str) -> dict:
    words = title.split()
    upper_letters = sum(1 for c in title if c.isupper())
    letters = sum(1 for c in title if c.isalpha())
    return {
        "title_len_chars": len(title),
        "title_word_count": len(words),
        "title_has_digit": 1.0 if any(c.isdigit() for c in title) else 0.0,
        "title_upper_ratio": (upper_letters / letters) if letters else 0.0,
        "title_has_question": 1.0 if "?" in title else 0.0,
        "title_has_exclaim": 1.0 if "!" in title else 0.0,
    }


def _tag_stats(tags: list[str]) -> dict:
    return {
        "tag_count": len(tags),
        "tag_char_mean": (sum(len(t) for t in tags) / len(tags)) if tags else 0.0,
        "has_tags": 1.0 if tags else 0.0,
    }


class FeatureEncoder:
    def __init__(self):
        self.genre_vocab: list[str] = []
        self.language_vocab: list[str] = []
        self.numeric_mean: np.ndarray | None = None
        self.numeric_std: np.ndarray | None = None
        self.feature_names: list[str] = []
        self._fitted = False

    def fit(self, rows: list[dict]) -> "FeatureEncoder":
        genre_counts = Counter(g for r in rows for g in r["genre_tokens"])
        self.genre_vocab = [g for g, _ in genre_counts.most_common(GENRE_VOCAB_SIZE)]

        lang_counts = Counter(r["language"] for r in rows if r["language"])
        self.language_vocab = [l for l, _ in lang_counts.most_common(LANGUAGE_VOCAB_SIZE)]

        self.feature_names = (
            [f"genre={g}" for g in self.genre_vocab] + ["genre=__other__", "genre=__missing__"]
            + [f"language={l}" for l in self.language_vocab] + ["language=__other__", "language=__missing__"]
            + [f"duration_bucket={b}" for b in DURATION_BUCKETS]
            + TEMPORAL_NAMES
            + ["has_tags", "title_has_digit", "title_has_question", "title_has_exclaim"]
            + _SCALED_NUMERIC
            + ["neighbour_trending_rate", "neighbour_max_similarity"]
        )

        raw_numeric = np.array([self._raw_scaled_block(r) for r in rows], dtype=np.float64)
        self.numeric_mean = raw_numeric.mean(axis=0) if len(rows) else np.zeros(len(_SCALED_NUMERIC))
        std = raw_numeric.std(axis=0) if len(rows) else np.ones(len(_SCALED_NUMERIC))
        self.numeric_std = np.where(std < 1e-8, 1.0, std)
        self._fitted = True
        return self

    def _raw_scaled_block(self, row: dict) -> list[float]:
        tag_stats = _tag_stats(row["tags"])
        title_stats = _title_stats(row["title"])
        return [
            math.log1p(row["duration_minutes"]),
            tag_stats["tag_count"],
            tag_stats["tag_char_mean"],
            title_stats["title_len_chars"],
            title_stats["title_word_count"],
            title_stats["title_upper_ratio"],
            row.get("neighbour_support", 0),
        ]

    def transform_row(self, row: dict) -> tuple[np.ndarray, dict]:
        assert self._fitted, "FeatureEncoder.transform called before fit"

        genre_vec = np.zeros(len(self.genre_vocab) + 2)
        genre_set = set(row["genre_tokens"])
        matched = False
        for i, g in enumerate(self.genre_vocab):
            if g in genre_set:
                genre_vec[i] = 1.0
                matched = True
        unmatched_present = bool(genre_set) and not genre_set.issubset(set(self.genre_vocab))
        genre_vec[-2] = 1.0 if unmatched_present else 0.0   # __other__
        genre_vec[-1] = 1.0 if not genre_set else 0.0        # __missing__

        lang_vec = np.zeros(len(self.language_vocab) + 2)
        lang = row["language"]
        lang_oov = False
        if not lang:
            lang_vec[-1] = 1.0
        elif lang in self.language_vocab:
            lang_vec[self.language_vocab.index(lang)] = 1.0
        else:
            lang_vec[-2] = 1.0
            lang_oov = True

        bucket = duration_bucket(row["duration_minutes"])
        bucket_vec = np.array([1.0 if b == bucket else 0.0 for b in DURATION_BUCKETS])

        temporal_vec = np.array(temporal_features(row["upload_time"]))

        tag_stats = _tag_stats(row["tags"])
        title_stats = _title_stats(row["title"])
        binary_vec = np.array([
            tag_stats["has_tags"], title_stats["title_has_digit"],
            title_stats["title_has_question"], title_stats["title_has_exclaim"],
        ])

        raw_scaled = np.array(self._raw_scaled_block(row))
        scaled = (raw_scaled - self.numeric_mean) / self.numeric_std

        neighbour_vec = np.array([
            row.get("neighbour_trending_rate", 0.0),
            row.get("neighbour_max_similarity", 0.0),
        ])

        vector = np.concatenate([genre_vec, lang_vec, bucket_vec, temporal_vec, binary_vec, scaled, neighbour_vec])

        fields_oov = []
        if unmatched_present:
            fields_oov.append("genre")
        if lang_oov:
            fields_oov.append("language")
        oov_report = {
            "fields_total": 2,
            "fields_oov": len(fields_oov),
            "oov_fields": fields_oov,
            "oov_ratio": len(fields_oov) / 2.0,
        }
        return vector, oov_report

    def transform(self, rows: list[dict]) -> tuple[np.ndarray, list[dict]]:
        vectors, reports = [], []
        for row in rows:
            v, r = self.transform_row(row)
            vectors.append(v)
            reports.append(r)
        matrix = np.vstack(vectors) if vectors else np.zeros((0, len(self.feature_names)))
        return matrix, reports
