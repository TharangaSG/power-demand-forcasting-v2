from __future__ import annotations

import pickle
from pathlib import Path

from sklearn.pipeline import Pipeline

from src.logger import get_logger
from src.paths import MODELS_DIR
from utils.mlflow_utils import MLflowTracker

logger = get_logger("model_registry_api")


def get_model_registry() -> str:
    return "mlflow_local_registry"


def push_model_to_registry(model: Pipeline, model_name: str) -> int:
    model_file = MODELS_DIR / "model.pkl"
    with open(model_file, "wb") as f:
        pickle.dump(model, f)

    logger.info("Saved model locally to %s", model_file)

    try:
        tracker = MLflowTracker()
        tracker.transition_model_stage(stage="Production")
        logger.info("Transitioned MLflow model '%s' to Production.", model_name)
    except Exception as exc:
        logger.warning("Could not transition MLflow model '%s': %s", model_name, exc)

    return 1


def get_latest_model_version(model_name: str, status: str) -> str:
    return "local"


def get_latest_model_from_registry(model_name: str, status: str):
    try:
        tracker = MLflowTracker()
        return tracker.load_model_from_registry(model_name=model_name, stage=status)
    except Exception as exc:
        logger.warning("Could not load model '%s' from MLflow stage '%s': %s", model_name, status, exc)

    model_path = MODELS_DIR / "model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"No local model found at {model_path}.")

    with open(model_path, "rb") as f:
        return pickle.load(f)
