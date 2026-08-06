"""Shared request-scoped helpers — docs/03-app-flow.md §8."""
import time

APP_START_TIME = time.monotonic()


def uptime_s() -> float:
    return time.monotonic() - APP_START_TIME
