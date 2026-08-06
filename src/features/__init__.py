"""
Feature pipeline package. Bump SCHEMA_VERSION whenever the produced feature
vector changes shape or meaning — docs/02-trd.md §3. A version mismatch
between a loaded encoder bundle and this constant is a readiness failure
(feature_schema_mismatch), never a silent wrong answer.
"""

SCHEMA_VERSION = 1

# Columns that must never reach the feature transformer: they either don't
# exist at inference time (engagement counts on a brand-new upload) or they
# define/near-define the label. docs/02-trd.md §6.4 — enforced, not advised.
FEATURE_DENYLIST = frozenset({
    "views", "view_count", "likes", "dislikes", "comment_count", "comments",
    "popularity", "vote_average", "vote_count", "revenue", "trending_date",
    "trending_rank", "engagement_rate", "watch_time", "subscribers", "is_trending",
})


class LeakageError(ValueError):
    """Raised when a denylisted column reaches the feature transformer."""


def assert_no_denylisted_columns(columns) -> None:
    hit = FEATURE_DENYLIST.intersection(c.lower() for c in columns)
    if hit:
        raise LeakageError(f"denylisted columns reached the feature pipeline: {sorted(hit)}")
