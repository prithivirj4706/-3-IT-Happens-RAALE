.PHONY: setup train test serve docker-build help

help:
	@echo ""
	@echo "Content Trending Predictor - MLOps Commands"
	@echo "--------------------------------------------"
	@echo "make setup        - Install all Python dependencies"
	@echo "make train        - Run the full ML training pipeline"
	@echo "make test         - Run unit + integration test suite"
	@echo "make serve        - Launch FastAPI REST server (port 8000)"
	@echo "make docker-build - Build production Docker container"
	@echo ""

setup:
	pip install -r requirements.txt

train:
	python train.py

test:
	pytest tests/ -v --cov=src --cov-report=term-missing

serve:
	uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload

docker-build:
	docker build -t trending-predictor:latest .
