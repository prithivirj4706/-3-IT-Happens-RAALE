"""
upload_time -> cyclical + calendar features. Pure functions of the row's own
timestamp — no fitting, no leakage risk, identical at fit and transform time.
docs/02-trd.md §6.2.
"""
import math

import pandas as pd

FEATURE_NAMES = [
    "upload_hour_sin", "upload_hour_cos",
    "upload_dow_sin", "upload_dow_cos",
    "upload_month_sin", "upload_month_cos",
    "is_weekend", "is_prime_slot",
]


def _cyclical(value: float, period: float) -> tuple[float, float]:
    angle = 2 * math.pi * (value / period)
    return math.sin(angle), math.cos(angle)


def temporal_features(ts: pd.Timestamp) -> list[float]:
    hour_sin, hour_cos = _cyclical(ts.hour + ts.minute / 60.0, 24.0)
    dow_sin, dow_cos = _cyclical(ts.dayofweek, 7.0)
    month_sin, month_cos = _cyclical(ts.month - 1, 12.0)
    is_weekend = 1.0 if ts.dayofweek >= 5 else 0.0
    is_prime_slot = 1.0 if 17 <= ts.hour < 22 else 0.0
    return [hour_sin, hour_cos, dow_sin, dow_cos, month_sin, month_cos, is_weekend, is_prime_slot]
