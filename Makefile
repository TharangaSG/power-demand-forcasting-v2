.PHONY: install setup-dirs data-pipeline train-pipeline inference-pipeline kafka-up kafka-down kafka-build test test-data test-model clean help

# ==========================================
# DEVELOPMENT OPERATIONS
# ==========================================

help:
	@echo "=========================================================="
	@echo "⚡ POWER DEMAND FORECASTING SYSTEM MAKEFILE ⚡"
	@echo "=========================================================="
	@echo "install            - Install the project in editable mode"
	@echo "setup-dirs         - Create all required pipeline directories"
	@echo "data-pipeline      - Execute the raw data preprocessing pipeline"
	@echo "train-pipeline     - Train the LightGBM production model"
	@echo "inference-pipeline - Run batch forecasting inference"
	@echo "kafka-up           - Start KRaft Kafka broker, UI & microservices"
	@echo "kafka-down         - Stop the Kafka streaming cluster"
	@echo "kafka-build        - Build Docker containers for the streaming services"
	@echo "test               - Run all data/model validation test suites"
	@echo "test-data          - Validate incoming data and drift"
	@echo "test-model         - Validate trained model performance gate"
	@echo "clean              - Clean build cache and temporary parquets"

install:
	pip install -e .

setup-dirs:
	mkdir -p data/raw data/transformed models logs reports artifacts

data-pipeline:
	python pipelines/data_pipeline.py

train-pipeline:
	python pipelines/training_pipeline.py

inference-pipeline:
	python pipelines/inference_pipeline.py

# ==========================================
# KAFKA / STREAMING OPERATIONS
# ==========================================

kafka-build:
	docker-compose -f docker-compose.kafka.yml build

kafka-up:
	docker-compose -f docker-compose.kafka.yml up -d

kafka-down:
	docker-compose -f docker-compose.kafka.yml down

# ==========================================
# QUALITY & VALIDATION CHECKS
# ==========================================

test:
	pytest tests/ -v

test-data:
	pytest tests/validate_data.py -v

test-model:
	pytest tests/validate_model.py -v

clean:
	rm -rf .pytest_cache .coverage htmlcov .ipypy_cache
	rm -rf data/cache/*
	find . -type d -name "__pycache__" -exec rm -r {} +
	find . -type f -name "*.pyc" -delete
