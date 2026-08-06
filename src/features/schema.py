"""
The input contract — docs/02-trd.md §6.1 — plus column-name aliasing so a
judge's differently-named CSV doesn't fail outright. The applied mapping is
returned to the caller and logged, never silently swallowed.
"""
import re

REQUIRED_FIELDS = ["title", "genre", "duration_minutes", "upload_time", "language"]
OPTIONAL_FIELDS = ["tags", "description", "id", "label"]
ALL_FIELDS = REQUIRED_FIELDS + OPTIONAL_FIELDS

# canonical -> accepted aliases (case-insensitive, matched after stripping non-alnum)
ALIASES = {
    "title": ["title", "name", "movie_title", "video_title"],
    "genre": ["genre", "genres", "category"],
    "duration_minutes": ["duration_minutes", "runtime", "duration", "length_minutes"],
    "upload_time": ["upload_time", "publish_time", "release_date", "published_at", "upload_date"],
    "language": ["language", "original_language", "lang"],
    "tags": ["tags", "keywords", "tag_list"],
    "description": ["description", "overview", "summary"],
    "id": ["id", "video_id", "tmdb_id", "movie_id"],
    "label": ["label", "is_trending", "trending", "target", "y"],
}


def _normalise(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.strip().lower())


def apply_column_mapping(columns: list[str]) -> dict[str, str]:
    """
    Returns {source_column_name: canonical_name} for every column we recognise.
    Unrecognised columns are simply not in the returned mapping (left as-is,
    ignored by downstream cleaning).
    """
    normalised_lookup = {_normalise(c): c for c in columns}
    mapping: dict[str, str] = {}
    for canonical, aliases in ALIASES.items():
        for alias in aliases:
            key = _normalise(alias)
            if key in normalised_lookup:
                mapping[normalised_lookup[key]] = canonical
                break
    return mapping


def missing_required_fields(mapped_columns: set[str]) -> list[str]:
    return [f for f in REQUIRED_FIELDS if f not in mapped_columns]
