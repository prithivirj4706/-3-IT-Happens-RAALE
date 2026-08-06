"""
Per-row coercion, validation and error capture — docs/02-trd.md §12 and
docs/03-app-flow.md §6.5. Runs against a raw DataFrame (post column-mapping)
and returns (clean_df, row_errors). A row is excluded only when one of the
three fields that a temporal/duration feature cannot function without is
missing or invalid; genre/language/tags/description are defaulted instead
of failing the row, because a missing tag list is not the same class of
problem as a missing upload time.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

MAX_DURATION_MINUTES = 1000
MIN_TITLE_LEN = 1
MAX_TITLE_LEN = 500
MAX_TAGS = 100
MAX_TAG_LEN = 100


@dataclass
class RowError:
    row_index: int
    reason: str
    raw_excerpt: str


def _split_multi(value) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    text = str(value).strip()
    if not text:
        return []
    for sep in ("|", ","):
        if sep in text:
            return [t.strip().lower() for t in text.split(sep) if t.strip()]
    return [text.lower()]


def _coerce_duration(raw) -> tuple[float | None, str | None]:
    """Returns (minutes, warning). None minutes means the row is invalid."""
    try:
        minutes = float(raw)
    except (TypeError, ValueError):
        return None, None
    if np.isnan(minutes) or minutes <= 0:
        return None, None
    if minutes > MAX_DURATION_MINUTES:
        return float(MAX_DURATION_MINUTES), "duration_clipped"
    return minutes, None


def _coerce_upload_time(raw) -> tuple[pd.Timestamp | None, str | None]:
    if raw is None or (isinstance(raw, float) and np.isnan(raw)) or str(raw).strip() == "":
        return None, None
    ts = pd.to_datetime(raw, errors="coerce", utc=False)
    if ts is None or pd.isna(ts):
        return None, None
    warning = None
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
        warning = "naive_timestamp_assumed_utc"
    else:
        ts = ts.tz_convert("UTC")
    return ts, warning


def clean_dataframe(df: pd.DataFrame, require_label: bool) -> tuple[pd.DataFrame, list[RowError]]:
    """
    df must already have canonical column names applied (schema.apply_column_mapping).
    Missing optional canonical columns are treated as entirely absent (defaulted per row).
    """
    rows = []
    errors: list[RowError] = []

    has_id = "id" in df.columns
    has_label = "label" in df.columns
    if require_label and not has_label:
        raise ValueError("label column is required for training and was not found "
                          "(accepted names: label, is_trending, trending, target, y)")

    for idx, raw in df.iterrows():
        title = str(raw.get("title", "")).strip() if pd.notna(raw.get("title")) else ""
        if not (MIN_TITLE_LEN <= len(title) <= MAX_TITLE_LEN):
            errors.append(RowError(idx, "invalid_title", str(raw.get("title"))[:200]))
            continue

        duration, duration_warning = _coerce_duration(raw.get("duration_minutes"))
        if duration is None:
            errors.append(RowError(idx, "invalid_duration_minutes", str(raw.get("duration_minutes"))[:200]))
            continue

        upload_time, time_warning = _coerce_upload_time(raw.get("upload_time"))
        if upload_time is None:
            errors.append(RowError(idx, "invalid_upload_time", str(raw.get("upload_time"))[:200]))
            continue

        genre_tokens = _split_multi(raw.get("genre"))
        language = str(raw.get("language", "")).strip().lower() if pd.notna(raw.get("language")) else ""
        tags = _split_multi(raw.get("tags"))[:MAX_TAGS]
        tags = [t[:MAX_TAG_LEN] for t in tags]
        description = str(raw.get("description", "")) if pd.notna(raw.get("description")) else ""

        label = None
        if has_label:
            try:
                label = int(raw.get("label"))
                if label not in (0, 1):
                    raise ValueError
            except (TypeError, ValueError):
                errors.append(RowError(idx, "invalid_label", str(raw.get("label"))[:200]))
                continue

        row_id = str(raw.get("id")).strip() if has_id and pd.notna(raw.get("id")) else None

        rows.append({
            "row_index": idx,
            "id": row_id,
            "title": title,
            "genre_tokens": genre_tokens,
            "language": language,
            "duration_minutes": duration,
            "upload_time": upload_time,
            "tags": tags,
            "description": description,
            "label": label,
            "degraded": bool(duration_warning or time_warning),
            "degraded_reason": duration_warning or time_warning,
        })

    clean_df = pd.DataFrame(rows)
    return clean_df, errors
