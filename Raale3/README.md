# Content Trending Predictor

> **IT Happens @ RAALE #3** — Hackathon Submission
> A production-grade AI system that predicts whether a movie or short-form content will become trending, with Explainable AI and a data-driven Recommendation Engine.

[![Python](https://img.shields.io/badge/Python-3.11+-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-green)](https://fastapi.tiangolo.com)
[![scikit-learn](https://img.shields.io/badge/sklearn-1.3+-orange)](https://scikit-learn.org)
[![Tests](https://img.shields.io/badge/Tests-33%20passing-brightgreen)](#testing)

---

## Project Overview

Content Trending Predictor is a full MLOps pipeline that classifies whether a content item (movie or short-form video) will trend, using its metadata and early engagement signals. The system is designed to be:

- **Explainable** — every prediction includes the top 5 feature attributions with impact direction
- **Actionable** — non-trending predictions return data-grounded improvement recommendations
- **Production-ready** — FastAPI REST service, Docker container, 33 automated tests
- **Reproducible** — seeded splits, versioned artifacts, centralized config

---

## Architecture

```
data/raw/train_full.csv
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│  src/data/cleaner.py                                          │
│  9-stage cleaning: dedup · null imputation · coercion         │
└───────────────────────────────┬───────────────────────────────┘
                                │
                                ▼
┌───────────────────────────────────────────────────────────────┐
│  src/features/engineering.py                                  │
│  Temporal cyclical · Title signals · Text soup · Genre/Lang   │
└───────────────────────────────┬───────────────────────────────┘
                                │
                                ▼
┌───────────────────────────────────────────────────────────────┐
│  src/features/preprocessor.py   ColumnTransformer             │
│  TF-IDF (3 000 features) · StandardScaler · OneHotEncoder     │
└───────────────────────────────┬───────────────────────────────┘
                                │
                                ▼
┌───────────────────────────────────────────────────────────────┐
│  src/models/train.py                                          │
│  Logistic Regression · Random Forest · XGBoost  (5-fold CV)  │
└───────────────────────────────┬───────────────────────────────┘
                                │
                                ▼
┌───────────────────────────────────────────────────────────────┐
│  src/models/evaluate.py                                       │
│  Accuracy · Precision · Recall · F1 · ROC-AUC                 │
│  → Champion model selected by ROC-AUC                        │
└───────────────────────────────┬───────────────────────────────┘
                                │
                        ┌───────┴────────┐
                        │                │
                        ▼                ▼
             ┌────────────────┐  ┌──────────────────────┐
             │  src/          │  │  src/pipelines/      │
             │  explainability│  │  recommender.py      │
             │  /explain.py   │  │  9 data-grounded     │
             │  XAI feature   │  │  improvement rules   │
             │  attributions  │  └──────────────────────┘
             └───────┬────────┘
                     │
                     ▼
┌───────────────────────────────────────────────────────────────┐
│  api/  —  FastAPI REST Service                                │
│  POST /api/v1/predict   ·   GET /api/v1/health                │
│  Pydantic validation  ·  Structured JSON response             │
└───────────────────────────────────────────────────────────────┘
```

---

## Folder Structure

```
content-trending-predictor/
│
├── api/                       FastAPI service layer
│   ├── app.py                 Application factory & lifespan
│   ├── router.py              /predict and /health endpoints
│   └── schemas.py             Pydantic request/response models
│
├── config/
│   └── config.yaml            Centralized project configuration
│
├── data/
│   ├── raw/                   Immutable source data (gitignored)
│   ├── processed/             Cleaned output (gitignored)
│   ├── validated/             Schema-validated data (gitignored)
│   ├── features/              Engineered feature store (gitignored)
│   └── external/              Third-party data (gitignored)
│
├── models/
│   ├── production/            Champion model artifacts (gitignored)
│   ├── baseline/              Baseline model binaries (gitignored)
│   └── encoders/              Fitted preprocessor artifacts (gitignored)
│
├── notebooks/                 Exploratory analysis notebooks
│
├── reports/                   Generated evaluation reports
│
├── src/
│   ├── data/
│   │   └── cleaner.py         9-stage data cleaning pipeline
│   ├── features/
│   │   ├── engineering.py     Feature extraction & transformation
│   │   └── preprocessor.py    ColumnTransformer pipeline builder
│   ├── models/
│   │   ├── train.py           Model training & cross-validation
│   │   └── evaluate.py        Metric computation & champion selection
│   ├── explainability/
│   │   └── explain.py         LR/RF/XGB feature attribution (XAI)
│   ├── pipelines/
│   │   ├── train_pipeline.py  End-to-end training orchestrator
│   │   ├── predict_pipeline.py Enriched inference pipeline
│   │   └── recommender.py     Data-driven recommendation engine
│   └── utils/
│       ├── logger.py          Structured logging (console + file)
│       └── io.py              YAML, joblib, JSON helpers
│
├── tests/
│   ├── fixtures/              Test CSV fixtures
│   ├── unit/                  Unit tests (cleaner, predict pipeline)
│   ├── integration/           End-to-end pipeline tests
│   └── test_api.py            FastAPI endpoint tests
│
├── train.py                   CLI training entry point
├── Makefile                   Workflow automation commands
├── Dockerfile                 Production container definition
├── requirements.txt           Pinned Python dependencies
├── .gitignore                 Excludes data, models, caches
└── README.md                  This file
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-org>/content-trending-predictor.git
cd content-trending-predictor

# Install dependencies
make setup
# or: pip install -r requirements.txt
```

**Requirements**: Python 3.11+, pip

---

## Training

```bash
# Run the full ML training pipeline
make train
# or: python3 train.py

# With a custom config path
python3 train.py --config config/config.yaml
```

The pipeline executes 11 sequential stages:

1. Config loading
2. Raw data ingestion (`data/raw/train_full.csv`)
3. Data cleaning (deduplication, imputation, coercion)
4. Feature engineering (temporal, text, title, genre, language)
5. Feature matrix preparation
6. Stratified train/test split (80/20)
7. Preprocessor fitting (TF-IDF + StandardScaler + OHE)
8. Model training — Logistic Regression, Random Forest, XGBoost
9. 5-fold cross-validation evaluation
10. Champion model selection by ROC-AUC
11. Artifact serialization

**Output artifacts** (in `models/`):
- `models/production/best_model.joblib` — champion pipeline
- `models/encoders/preprocessor.joblib` — standalone preprocessor
- `models/production/metrics.json` — full evaluation report
- `models/production/feature_names.json` — all feature names

---

## Prediction

### CLI / Python

```python
from src.pipelines.predict_pipeline import predict

result = predict({
    "title": "Inception",
    "genre": "Action|Thriller|Science Fiction",
    "tags": "dream|heist|layers|time|mind",
    "description": "A thief who enters the dreams of others to steal secrets.",
    "language": "en",
    "duration_minutes": 148,
    "upload_time": "2024-08-01T20:00:00Z"
})
```

### REST API

```bash
# Start the server
make serve
# or: uvicorn api.app:app --reload --port 8000

# Single prediction
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Inception",
    "genre": "Action|Thriller|Science Fiction",
    "tags": "dream|heist|layers|time|mind",
    "description": "A thief who enters the dreams of others.",
    "language": "en",
    "duration_minutes": 148,
    "upload_time": "2024-08-01T20:00:00Z"
  }'
```

---

## API Response

```json
{
  "prediction": "Trending",
  "probability": 0.8509,
  "trend_score": 85,
  "confidence": "High",
  "top_features": [
    { "feature": "English language content", "impact": "+" },
    { "feature": "Language",                 "impact": "+" },
    { "feature": "Duration category",        "impact": "+" },
    { "feature": "Content duration",         "impact": "+" },
    { "feature": "Upload day-of-week",       "impact": "+" }
  ],
  "recommendations": [],
  "model_input": { "title": "Inception", "..." : "..." }
}
```

| Field | Type | Description |
|---|---|---|
| `prediction` | string | `"Trending"` or `"Not Trending"` |
| `probability` | float [0–1] | Raw model probability |
| `trend_score` | int [0–100] | Probability × 100 |
| `confidence` | string | `"High"` (≥0.80), `"Medium"` (0.60–0.80), `"Low"` (<0.60) |
| `top_features` | list | Top 5 XAI feature attributions |
| `recommendations` | list | Data-grounded improvement tips |
| `model_input` | dict | Sanitized request echo |

---

## Model Comparison

| Model | ROC-AUC | F1 Score | Precision | Recall | Accuracy |
|---|---|---|---|---|---|
| **Logistic Regression** 🏆 | **0.8685** | 0.4368 | 0.3167 | 0.7037 | 83.67% |
| XGBoost | 0.8660 | **0.5086** | **0.4758** | 0.5463 | **90.50%** |
| Random Forest | 0.8544 | 0.4211 | 0.3077 | 0.6667 | 83.50% |

> **Champion selection uses ROC-AUC**, not Accuracy. The dataset is 91% non-trending — a trivial "always predict No" classifier would achieve 91% accuracy without any learning.

---

## Evaluation Metrics

| Metric | Description | Why it matters here |
|---|---|---|
| **ROC-AUC** | Area under the ROC curve | Best overall measure for imbalanced binary classification |
| **Precision** | Of all predicted trending, how many actually trend | Reduces false alarms |
| **Recall** | Of all actual trending, how many were caught | Critical for discovery |
| **F1 Score** | Harmonic mean of Precision and Recall | Balanced imbalanced metric |
| **Accuracy** | Overall correct predictions | Misleading on 9% positive class — reported for completeness |

---

## Explainability (XAI)

Every prediction returns the top 5 feature attributions explaining **why** the model made its decision.

**Strategy by model type:**
- **Logistic Regression**: `contribution[i] = coef[i] × transformed_value[i]`
  — signed, per-instance, mathematically exact
- **Random Forest / XGBoost**: `contribution[i] = feature_importance[i] × sign(value[i])`
  — approximation; add SHAP for per-instance accuracy

**Feature name humanization** (raw → readable):
| Raw preprocessor name | Human label |
|---|---|
| `text__tfidf__dream` | `Keyword: "dream"` |
| `binary__is_english` | `English language content` |
| `numeric__log_duration` | `Content duration` |
| `binary__is_weekend` | `Weekend upload` |
| `categorical__primary_genre_action` | `Genre` |

---

## Recommendation Engine

When trending probability < 0.80, the engine applies 9 data-grounded rules:

| Signal | Trigger condition | Recommendation |
|---|---|---|
| Upload timing | Not 18:00–22:00 UTC | Upload during peak engagement hours |
| Tags | < 4 tags | Add 5–8 descriptive keyword tags |
| Description | < 80 characters | Write a richer description |
| Title length | > 60 characters | Shorten the title |
| Title brevity | < 3 words | Use a more descriptive title |
| Genre | Missing | Specify at least one genre |
| Duration (long) | > 150 minutes | Consider shorter content |
| Duration (short) | < 20 minutes | Increase content length |
| Language | Non-English | Consider an English release |

---

## Testing

```bash
# Run all 33 tests
make test
# or: pytest tests/ -v --cov=src

# Test coverage includes:
# - Unit: data cleaner, confidence tiers, input validation
# - Integration: full pipeline E2E, artifact existence, metrics structure
# - API: health endpoint, predict endpoint, schema validation, error handling
```

---

## Docker

```bash
# Build container
make docker-build

# Run container
docker run -p 8000:8000 trending-predictor:latest
```

---

## Future Improvements

- [ ] **SHAP integration** — per-instance exact attributions for all model types
- [ ] **LightGBM / CatBoost** — additional tree ensemble candidates
- [ ] **Optuna hyperparameter tuning** — automated search for optimal parameters
- [ ] **TMDB API enrichment** — real-time metadata augmentation at inference
- [ ] **Streaming inference** — low-latency scoring for live content feeds
- [ ] **Model versioning** — `MANIFEST.json`-based promotion gate
- [ ] **Monitoring** — prediction drift detection and data quality alerts
- [ ] **CI/CD pipeline** — GitHub Actions for automated training and deployment

---

## Screenshots

> _(Add API response screenshots, feature importance plots, and confusion matrices here)_

---

## Team Members

> _(Add team member names and roles here)_

---

## License

MIT License — see `LICENSE` for details.
