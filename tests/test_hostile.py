"""
The hostile-input matrix — docs/03-app-flow.md §6.6 (H1-H12) and handout
§6.7. Each case here is also run by hand with curl in the pre-freeze
checklist (docs/06-implementation-plan.md §7); this is the automated half.
"""
import time

import pytest
from fastapi.testclient import TestClient

from src import config
from tests.conftest import FIXTURES


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "app.db"))
    monkeypatch.setattr(config, "MODEL_STORE_PATH", str(tmp_path / "models"))
    monkeypatch.setattr(config, "CACHE_PATH", str(tmp_path / "cache"))

    from src.api.main import app
    with TestClient(app) as c:
        yield c


def _wait_for_terminal(client, job_id, timeout=30):
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = client.get("/status", params={"job_id": job_id})
        status = r.json()["status"]
        if status in ("complete", "failed"):
            return r.json()
        time.sleep(0.3)
    raise TimeoutError(f"job {job_id} did not reach a terminal state within {timeout}s")


# --- H1: empty CSV ---
def test_h1_empty_csv_rejected_at_intake(client):
    resp = client.post("/train", files={"file": ("empty.csv", b"", "text/csv")})
    assert resp.status_code == 400
    assert resp.json()["error"] == "empty_file"


# --- H2: header-only CSV ---
def test_h2_header_only_csv_fails_honestly(client):
    content = (FIXTURES / "sample_header_only.csv").read_bytes()
    resp = client.post("/train", files={"file": ("header.csv", content, "text/csv")})
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    assert resp.json()["rows_received"] == 0
    final = _wait_for_terminal(client, job_id)
    assert final["status"] == "failed"
    assert final["reason"] == "no_data_rows"


# --- H3: missing required field ---
def test_h3_predict_missing_field_returns_422_naming_it(client):
    resp = client.post("/predict", json={
        "title": "X", "duration_minutes": 24, "upload_time": "2026-08-06T18:30:00Z", "language": "en",
    })
    assert resp.status_code == 422
    assert "genre" in resp.json()["fields"]


# --- H5: predict before any training ---
def test_h5_predict_before_training_returns_ungrounded_200(client):
    resp = client.post("/predict", json={
        "title": "X", "genre": "Drama", "duration_minutes": 24,
        "upload_time": "2026-08-06T18:30:00Z", "language": "en",
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["grounded"] is False
    assert body["ungrounded_reason"] == "no_model_loaded"
    assert body["predicted_label"] == "unknown"


def test_health_is_503_before_training(client):
    resp = client.get("/health")
    assert resp.status_code == 503
    assert resp.json()["status"] == "degraded"


# --- H6: malformed rows mixed with good rows ---
def test_h6_malformed_rows_counted_not_silently_dropped(client):
    content = (FIXTURES / "sample_broken.csv").read_bytes()
    resp = client.post("/train", files={"file": ("broken.csv", content, "text/csv")})
    job_id = resp.json()["job_id"]
    final = _wait_for_terminal(client, job_id)
    assert final["rows_failed"] > 0
    assert final["rows_processed"] + final["rows_failed"] == final["rows_total"]
    assert len(final["row_error_sample"]) > 0


# --- a CSV carrying outcome/leakage columns (e.g. a raw, unprocessed source
# export with popularity/vote_average/vote_count) must fail cleanly with a
# specific, actionable reason — not fall through to a generic "internal_error" ---
def test_denylisted_columns_in_upload_fails_cleanly_not_as_internal_error(client):
    import pandas as pd
    df = pd.read_csv(FIXTURES / "train_medium.csv")
    df["popularity"] = 1.0
    df["vote_average"] = 5.0
    content = df.to_csv(index=False).encode()

    resp = client.post("/train", files={"file": ("poisoned.csv", content, "text/csv")})
    assert resp.status_code == 202
    final = _wait_for_terminal(client, resp.json()["job_id"])

    assert final["status"] == "failed"
    assert final["reason"] == "denylisted_columns_present"
    assert final["reason"] != "internal_error"
    assert len(final["row_error_sample"]) > 0
    assert "popularity" in final["row_error_sample"][0]["raw_excerpt"]


# --- H7: single-class label ---
def test_h7_single_class_label_fails_cleanly(client):
    content = (FIXTURES / "single_class.csv").read_bytes()
    resp = client.post("/train", files={"file": ("single.csv", content, "text/csv")})
    job_id = resp.json()["job_id"]
    final = _wait_for_terminal(client, job_id)
    assert final["status"] == "failed"
    assert final["reason"] == "single_class_label"


# --- H8: invalid duration ---
def test_h8_negative_duration_rejected(client):
    resp = client.post("/predict", json={
        "title": "X", "genre": "Drama", "duration_minutes": -5,
        "upload_time": "2026-08-06T18:30:00Z", "language": "en",
    })
    assert resp.status_code == 422
    assert "duration_minutes" in resp.json()["fields"]


# --- H9: tags wrong type ---
def test_h9_tags_as_string_rejected(client):
    resp = client.post("/predict", json={
        "title": "X", "genre": "Drama", "duration_minutes": 24,
        "upload_time": "2026-08-06T18:30:00Z", "language": "en", "tags": "suspense",
    })
    assert resp.status_code == 422
    assert "tags" in resp.json()["fields"]


def test_malformed_upload_time_rejected(client):
    resp = client.post("/predict", json={
        "title": "X", "genre": "Drama", "duration_minutes": 24,
        "upload_time": "not-a-date", "language": "en",
    })
    assert resp.status_code == 422
    assert "upload_time" in resp.json()["fields"]


# --- H10: concurrent training ---
def test_h10_concurrent_train_returns_409(client):
    content = (FIXTURES / "train_medium.csv").read_bytes()
    r1 = client.post("/train", files={"file": ("a.csv", content, "text/csv")})
    assert r1.status_code == 202
    r2 = client.post("/train", files={"file": ("b.csv", content, "text/csv")})
    assert r2.status_code == 409
    assert r2.json()["error"] == "job_in_progress"
    _wait_for_terminal(client, r1.json()["job_id"])  # drain before teardown


# --- unparseable CSV ---
def test_unparseable_csv_rejected(client):
    resp = client.post("/train", files={"file": ("bad.csv", b"\x00\x01\x02not,a,csv\n\x00", "text/csv")})
    assert resp.status_code in (400, 202)  # some binary blobs still parse as 1-column CSV — either is honest
    if resp.status_code == 202:
        final = _wait_for_terminal(client, resp.json()["job_id"])
        assert final["status"] == "failed"


# --- full happy path: train -> promote -> grounded predict -> unseen-category predict ---
def test_full_cycle_train_then_grounded_and_ungrounded_predict(client):
    content = (FIXTURES / "train_medium.csv").read_bytes()
    resp = client.post("/train", files={"file": ("train.csv", content, "text/csv")})
    job_id = resp.json()["job_id"]
    final = _wait_for_terminal(client, job_id, timeout=60)
    assert final["status"] == "complete"
    assert final["promoted"] is True

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    grounded_resp = client.post("/predict", json={
        "title": "Midnight Run", "genre": "drama", "duration_minutes": 90,
        "upload_time": "2026-08-06T18:30:00Z", "language": "en", "tags": ["suspense"],
    })
    assert grounded_resp.status_code == 200
    body = grounded_resp.json()
    assert body["model_version"] is not None
    assert 0.0 <= body["trending_probability"] <= 1.0
    assert body["predicted_label"] in ("trending", "not_trending", "uncertain")

    ungrounded_resp = client.post("/predict", json={
        "title": "Weird Flick", "genre": "Mumblecore-Nonexistent-Genre", "duration_minutes": 24,
        "upload_time": "2026-08-06T18:30:00Z", "language": "xx-nonexistent", "tags": [],
    })
    assert ungrounded_resp.status_code == 200
    ubody = ungrounded_resp.json()
    assert ubody["grounded"] is False
    assert ubody["ungrounded_reason"] == "unseen_categories"

    similar_resp = client.get("/similar", params={
        "title": "Midnight Run", "genre": "drama", "language": "en", "k": 5,
    })
    assert similar_resp.status_code == 200
    assert len(similar_resp.json()["neighbours"]) <= 5

    models_resp = client.get("/models")
    assert models_resp.status_code == 200
    assert len(models_resp.json()) >= 1
