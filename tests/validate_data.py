#!/usr/bin/env python3
"""
Power Demand Data Validation Test Suite
Validates schema, value boundaries, null percentages, and drift of electricity demand datasets.
"""

import sys
import os
import pytest
import pandas as pd
import numpy as np
from scipy.stats import ks_2samp

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import get_validation_config
from src.paths import TRANSFORMED_DATA_DIR

@pytest.fixture
def data_config():
    return get_validation_config()

@pytest.fixture
def current_dataset():
    input_file = TRANSFORMED_DATA_DIR / 'electricity_demand.parquet'
    if not input_file.exists():
        pytest.skip(f"Transformed data not found at {input_file}. Run data pipeline first.")
    return pd.read_parquet(input_file)

@pytest.mark.data_validation
def test_schema_and_columns(current_dataset, data_config):
    """Verify all critical columns exist and match expected types."""
    logger_cols = ['date', 'demand', 'sub_region_code', 'temperature_2m']
    for col in logger_cols:
        assert col in current_dataset.columns, f"Missing critical column: {col}"
        
    assert pd.api.types.is_numeric_dtype(current_dataset['demand']), "demand column must be numeric"
    assert pd.api.types.is_numeric_dtype(current_dataset['temperature_2m']), "temperature_2m column must be numeric"

@pytest.mark.data_validation
def test_data_volume(current_dataset, data_config):
    """Verify that dataset contains a minimum number of records."""
    min_rows = data_config.get('data_quality', {}).get('min_rows', 100)
    assert len(current_dataset) >= min_rows, f"Dataset has too few rows ({len(current_dataset)} < {min_rows})"

@pytest.mark.data_validation
def test_missing_values(current_dataset, data_config):
    """Verify missing values percentage is within allowed limits."""
    max_missing_pct = data_config.get('data_quality', {}).get('max_missing_percentage', 5.0)
    
    for col in current_dataset.columns:
        missing_pct = (current_dataset[col].isnull().sum() / len(current_dataset)) * 100
        assert missing_pct <= max_missing_pct, f"Column '{col}' has too many missing values ({missing_pct:.2f}% > {max_missing_pct}%)"

@pytest.mark.data_validation
def test_value_boundaries(current_dataset, data_config):
    """Verify that feature values lie within realistic physical limits."""
    ranges = data_config.get('value_ranges', {})
    
    # Validate demand limits
    demand_range = ranges.get('demand', {})
    assert current_dataset['demand'].min() >= demand_range.get('min', 0.0), "Found negative power demand values"
    assert current_dataset['demand'].max() <= demand_range.get('max', 100000.0), "Power demand exceeds maximum realistic threshold"
    
    # Validate temperature limits
    temp_range = ranges.get('temperature_2m', {})
    assert current_dataset['temperature_2m'].min() >= temp_range.get('min', -50.0), "Temperature is below physical limit"
    assert current_dataset['temperature_2m'].max() <= temp_range.get('max', 60.0), "Temperature exceeds physical limit"

@pytest.mark.data_validation
def test_data_drift(current_dataset, data_config):
    """Run Kolmogorov-Smirnov test to detect significant feature distribution drift."""
    if not data_config.get('drift_detection', {}).get('enabled', True):
        pytest.skip("Drift detection is disabled in config.")
        
    significance_level = data_config.get('drift_detection', {}).get('significance_level', 0.05)
    
    # Use first half of data as historical baseline, second half as current target
    mid_point = len(current_dataset) // 2
    baseline = current_dataset.iloc[:mid_point]
    target = current_dataset.iloc[mid_point:]
    
    drift_columns = data_config.get('drift_detection', {}).get('columns_to_check', ['demand', 'temperature_2m'])
    
    for col in drift_columns:
        if col in current_dataset.columns:
            stat, p_val = ks_2samp(baseline[col].dropna(), target[col].dropna())
            # A very small p-value (p < alpha) means the distributions differ significantly (drift detected)
            if p_val < significance_level:
                print(f"⚠️ Drift detected on feature '{col}' (p-value={p_val:.4f} < {significance_level})")
            else:
                print(f"✅ No significant drift on '{col}' (p-value={p_val:.4f})")
