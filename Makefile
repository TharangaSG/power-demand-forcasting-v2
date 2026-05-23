.PHONY: install setup-dirs data-pipeline train-pipeline inference-pipeline check-db check-tables check-table-data kafka-up kafka-down kafka-build test test-data test-model clean help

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
	@echo "check-db           - Check local database file, tables, and row counts"
	@echo "check-tables       - Verify required local database tables exist"
	@echo "check-table-data   - Show sample rows from required local database tables"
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

data-pipeline: setup-dirs
	python pipelines/data_pipeline.py

train-pipeline: setup-dirs
	python pipelines/training_pipeline.py

inference-pipeline: setup-dirs
	python pipelines/inference_pipeline.py

check-db: setup-dirs
	@test -f data/local.db && echo "Database: data/local.db" || (echo "Database file missing: data/local.db" && exit 1)
	@echo "Tables:"
	@sqlite3 data/local.db ".tables"
	@echo "Row counts:"
	@sqlite3 data/local.db "SELECT 'power_demand_predictions', COUNT(*) FROM power_demand_predictions;"
	@sqlite3 data/local.db "SELECT 'prediction_metrics_hourly', COUNT(*) FROM prediction_metrics_hourly;"
	@sqlite3 data/local.db "SELECT 'high_error_alerts', COUNT(*) FROM high_error_alerts;"

check-tables: setup-dirs
	@test -f data/local.db && echo "Database: data/local.db" || (echo "Database file missing: data/local.db" && exit 1)
	@sqlite3 data/local.db "SELECT name FROM sqlite_master WHERE type='table' AND name='power_demand_predictions';" | grep -qx "power_demand_predictions" || (echo "Missing table: power_demand_predictions" && exit 1)
	@sqlite3 data/local.db "SELECT name FROM sqlite_master WHERE type='table' AND name='prediction_metrics_hourly';" | grep -qx "prediction_metrics_hourly" || (echo "Missing table: prediction_metrics_hourly" && exit 1)
	@sqlite3 data/local.db "SELECT name FROM sqlite_master WHERE type='table' AND name='high_error_alerts';" | grep -qx "high_error_alerts" || (echo "Missing table: high_error_alerts" && exit 1)
	@echo "All required tables exist."

check-table-data: setup-dirs
	@test -f data/local.db && echo "Database: data/local.db" || (echo "Database file missing: data/local.db" && exit 1)
	@echo "power_demand_predictions:"
	@sqlite3 -header -column data/local.db "SELECT * FROM power_demand_predictions ORDER BY id DESC LIMIT 5;"
	@echo ""
	@echo "prediction_metrics_hourly:"
	@sqlite3 -header -column data/local.db "SELECT * FROM prediction_metrics_hourly ORDER BY id DESC LIMIT 5;"
	@echo ""
	@echo "high_error_alerts:"
	@sqlite3 -header -column data/local.db "SELECT * FROM high_error_alerts ORDER BY id DESC LIMIT 5;"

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
