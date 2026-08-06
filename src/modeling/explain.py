"""
top_features for a single prediction — docs/02-trd.md §7.1, FR-7.

For the linear baseline this is a true per-instance explanation
(coefficient * feature value). For the random-forest candidate, sklearn
gives us no per-instance attribution without an extra dependency (SHAP) we
decided against for image-size reasons (docs/02-trd.md §7.5) — so tree
models fall back to global feature_importances_. That is a real limitation,
stated here rather than hidden: it answers "what does this model generally
weigh" instead of "what moved this specific score."
"""
import numpy as np


def _humanize(name: str, row: dict) -> str:
    if name.startswith("genre="):
        return name
    if name.startswith("language="):
        return name
    if name.startswith("duration_bucket="):
        return "duration=" + name.split("=", 1)[1].replace("dur_", "")
    if name in ("upload_hour_sin", "upload_hour_cos"):
        return f"upload_hour={row['upload_time'].hour}"
    if name in ("upload_dow_sin", "upload_dow_cos"):
        return f"upload_day={row['upload_time'].strftime('%A')}"
    if name in ("upload_month_sin", "upload_month_cos"):
        return f"upload_month={row['upload_time'].strftime('%B')}"
    if name == "is_weekend":
        return "weekend_upload"
    if name == "is_prime_slot":
        return "prime_time_upload"
    if name == "tag_count":
        return f"tag_count={len(row['tags'])}"
    if name == "neighbour_trending_rate":
        return f"similar_content_trending_rate={row.get('neighbour_trending_rate', 0):.2f}"
    if name == "neighbour_max_similarity":
        return f"closest_match_similarity={row.get('neighbour_max_similarity', 0):.2f}"
    return name


def top_features(model, vector, feature_names: list[str], row: dict, n: int = 3) -> list[str]:
    if hasattr(vector, "toarray"):
        vector = vector.toarray()
    vector = np.asarray(vector).reshape(-1)

    if hasattr(model, "coef_"):
        contributions = model.coef_[0] * vector
        order = np.argsort(-np.abs(contributions))[:n]
        seen, out = set(), []
        for i in order:
            label = _humanize(feature_names[i], row)
            if label not in seen:
                seen.add(label)
                out.append(label)
        return out

    if hasattr(model, "feature_importances_"):
        order = np.argsort(-model.feature_importances_)[:n]
        return [_humanize(feature_names[i], row) for i in order]

    return []
