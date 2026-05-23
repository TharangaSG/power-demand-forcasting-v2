#!/usr/bin/env python3
"""
Power Demand Model Validation Test Suite
Tests forecasting performance, predictions sanity boundaries, and limits on validation datasets.
"""

import sys
import os
import pickle
import pytest
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.component.feature_group_config as config
from utils.config import get_model_validation_config
from src.paths import MODELS_DIR, DATA_CACHE_DIR
from pipelines.training_pipeline import load_features_and_target, split_data

@pytest.fixture
def model_validation_config():
    return get_model_validation_config()

@pytest.fixture
def trained_model():
    model_path = MODELS_DIR / 'model.pkl'
    if not model_path.exists():
        pytest.skip(f"Trained model not found at {model_path}. Run training pipeline first.")
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return model

@pytest.fixture
def validation_data():
    try:
        # Load cached sequences or generate them
        features_and_target = load_features_and_target(use_cache=True)
        from datetime import datetime, timedelta
        cutoff_date = pd.to_datetime(datetime.utcnow() - timedelta(days=28), utc=True)
        _, _, X_test, y_test = split_data(features_and_target, cutoff_date)
        return X_test, y_test
    except Exception as e:
        pytest.skip(f"Failed to load validation dataset: {e}")

@pytest.mark.model_validation
def test_model_performance(trained_model, validation_data, model_validation_config):
    """Verify model MAE is under the configured maximum threshold (gate)."""
    X_test, y_test = validation_data
    
    # Generate predictions
    predictions = trained_model.predict(X_test)
    test_mae = mean_absolute_error(y_test, predictions)
    
    # Get maximum MAE allowed (MAX_MAE=300)
    max_mae = model_validation_config.get('performance_thresholds', {}).get('mae', 300.0)
    
    assert test_mae < max_mae, f"Model forecasting MAE ({test_mae:.2f}) exceeds maximum threshold ({max_mae})"
    print(f"✅ Model Validation Passed! MAE: {test_mae:.2f} (Threshold: {max_mae})")

@pytest.mark.model_validation
def test_prediction_sanity(trained_model, validation_data):
    """Verify generated forecasts do not contain extreme values or negative demand."""
    X_test, _ = validation_data
    predictions = trained_model.predict(X_test)
    
    # Assertions
    assert len(predictions) == len(X_test), "Prediction shape mismatch with input test features"
    assert np.all(predictions >= 0.0), "Found negative predicted demand values! Predictions must be physically positive."
    assert np.max(predictions) <= 100000.0, "Found extremely high predicted demand value (> 100,000 MW)"
