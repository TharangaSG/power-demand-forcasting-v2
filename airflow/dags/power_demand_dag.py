"""
Power Demand Forecasting Airflow DAGs
Defines workflows for hourly data collection/preprocessing and daily model training/validation.
Uses BashOperator to run pipeline scripts with the project python interpreter.
"""

import os
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator

# Get path of current project root dynamically
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PYTHON_INTERPRETER = "python"  # Use standard python in PATH or virtualenv

default_args = {
    "owner": "power_demand_team",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=2),
    "start_date": datetime(2026, 1, 1),
    "catchup": False
}

# ==========================================
# DAG 1: Hourly Data Pipeline & Validation
# ==========================================
with DAG(
    dag_id="power_demand_data_pipeline_hourly",
    default_args=default_args,
    schedule="0 * * * *",  # Run hourly at minute 0
    max_active_runs=1,
    dagrun_timeout=timedelta(minutes=30),
    description="Preprocess electricity and weather data hourly and validate schema/quality",
    tags=["power_demand", "hourly", "data_preprocessing", "data_validation"]
) as data_dag:

    preprocess_data = BashOperator(
        task_id="preprocess_data",
        bash_command=f"cd {PROJECT_ROOT} && {PYTHON_INTERPRETER} pipelines/data_pipeline.py",
        execution_timeout=timedelta(minutes=15)
    )

    validate_data = BashOperator(
        task_id="validate_data",
        bash_command=f"cd {PROJECT_ROOT} && pytest tests/validate_data.py -v",
        execution_timeout=timedelta(minutes=5)
    )

    preprocess_data >> validate_data

# ==========================================
# DAG 2: Daily Model Retraining & Performance Gate
# ==========================================
with DAG(
    dag_id="power_demand_model_training_daily",
    default_args=default_args,
    schedule="0 2 * * *",  # Run daily at 02:00 AM
    max_active_runs=1,
    dagrun_timeout=timedelta(hours=1),
    description="Retrain forecasting model daily and check performance gates",
    tags=["power_demand", "daily", "model_training", "optuna", "mlflow", "model_validation"]
) as train_dag:

    retrain_model = BashOperator(
        task_id="retrain_model",
        bash_command=f"cd {PROJECT_ROOT} && {PYTHON_INTERPRETER} pipelines/training_pipeline.py",
        execution_timeout=timedelta(minutes=45)
    )

    validate_model = BashOperator(
        task_id="validate_model",
        bash_command=f"cd {PROJECT_ROOT} && pytest tests/validate_model.py -v",
        execution_timeout=timedelta(minutes=10)
    )

    retrain_model >> validate_model
