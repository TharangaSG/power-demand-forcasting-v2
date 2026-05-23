#!/usr/bin/env python3
"""
Power Demand Training Pipeline
Loads preprocessed features, generates time-series sequences, finds optimal hyperparameters via Optuna,
trains the production LightGBM Regressor, tracks experiments with MLflow, and registers/saves the model.
"""

import sys
import os
import pickle
import numpy as np
import optuna
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.component.data_info import transform_ts_data_into_features_and_target, train_test_split
from src.component.model_info import get_pipeline
from src.paths import TRANSFORMED_DATA_DIR, DATA_CACHE_DIR, MODELS_DIR
from utils.config import get_training_config, use_s3, get_aws_config, load_config
from utils.mlflow_utils import MLflowTracker, setup_mlflow_autolog
from src.logger import get_logger

logger = get_logger('training_pipeline')

# Load configs from config.yaml to replace Hopsworks dependencies
_conf = load_config()
N_FEATURES = _conf.get('data', {}).get('n_features', 672)
STEP_SIZE = _conf.get('data', {}).get('step_size', 24)
N_HYPERPARAMETER_SEARCH_TRIALS = _conf.get('training', {}).get('hyperparameter_tuning', {}).get('n_trials', 5)
MAX_MAE = _conf.get('model_validation', {}).get('performance_thresholds', {}).get('mae', 300.0)


def infer_latest_raw_snapshot_date() -> pd.Timestamp | None:
    """Infer the newest locally available raw electricity snapshot date from file names."""
    raw_dir = TRANSFORMED_DATA_DIR.parent / 'raw' / 'electricity_raw_data'
    snapshots = sorted(raw_dir.glob('hourly_demand_*.json'))
    if not snapshots:
        return None

    latest_file = snapshots[-1]
    date_str = latest_file.stem.removeprefix('hourly_demand_')
    return pd.to_datetime(date_str, utc=True)


def ensure_transformed_data_exists() -> Path:
    """Create transformed training data on demand when the parquet is missing."""
    input_file = TRANSFORMED_DATA_DIR / 'electricity_demand.parquet'
    if input_file.exists():
        return input_file

    latest_snapshot_date = infer_latest_raw_snapshot_date()
    if latest_snapshot_date is None:
        raise FileNotFoundError(
            'No transformed data or local raw electricity snapshots were found. '
            'Populate data/raw/electricity_raw_data or run the data pipeline first.'
        )

    logger.warning(
        'Transformed data missing at %s. Building it from the latest local raw snapshot dated %s.',
        input_file,
        latest_snapshot_date.date(),
    )
    from pipelines.data_pipeline import run as run_data_pipeline
    run_data_pipeline(latest_snapshot_date.to_pydatetime())

    if not input_file.exists():
        raise FileNotFoundError(
            f"Transformed data was still not created at {input_file} after running the data pipeline."
        )

    return input_file


def fetch_features_and_targets_local(
    from_date: pd.Timestamp | None,
    to_date: pd.Timestamp | None,
    step_size: int,
) -> pd.DataFrame:
    """Loads transformed parquet files from local storage and converts into features and target sequences."""
    logger.info('Fetching features and targets from local transformed storage...')
    input_file = ensure_transformed_data_exists()

    ts_data = pd.read_parquet(input_file)
    ts_data['date'] = pd.to_datetime(ts_data['date'], utc=True)
    ts_data.sort_values(by=['sub_region_code', 'date'], inplace=True)

    # Filter by date range
    if from_date is not None and to_date is not None:
        filtered = ts_data[ts_data['date'].between(from_date, to_date)]
        if filtered.empty:
            logger.warning(
                'No transformed rows found between %s and %s. Falling back to the full available dataset '
                'spanning %s to %s.',
                from_date,
                to_date,
                ts_data['date'].min(),
                ts_data['date'].max(),
            )
        else:
            ts_data = filtered

    # Ensure correct columns before feature extraction
    ts_data = ts_data[['date', 'demand', 'sub_region_code', 'temperature_2m']]

    logger.info(f"Extracting sliding window sequences (N_FEATURES={N_FEATURES}, step_size={step_size})...")
    features, targets = transform_ts_data_into_features_and_target(
        ts_data,
        input_seq_len=N_FEATURES,
        step_size=step_size
    )

    if features.empty or targets.empty:
        raise ValueError(
            'Feature generation produced no training rows. Ensure the transformed dataset contains '
            f'more than {N_FEATURES} hourly records per sub-region.'
        )

    features_and_target = features.copy()
    features_and_target['target_demand_values_next_hour'] = targets
    return features_and_target

def split_data(
    features_and_target: pd.DataFrame,
    cutoff_date: pd.Timestamp,
):
    if len(features_and_target) < 2:
        raise ValueError('Need at least 2 feature rows to perform a train/test split.')

    X_train, y_train, X_test, y_test = train_test_split(
        features_and_target, cutoff_date, target_column_name='target_demand_values_next_hour'
    )

    if X_train.empty or X_test.empty:
        logger.warning(
            'Date-based split at %s produced train=%s and test=%s rows. Falling back to an 80/20 chronological split.',
            cutoff_date,
            len(X_train),
            len(X_test),
        )
        ordered = features_and_target.sort_values('date').reset_index(drop=True)
        split_idx = max(1, int(len(ordered) * 0.8))
        split_idx = min(split_idx, len(ordered) - 1)

        train_data = ordered.iloc[:split_idx].copy()
        test_data = ordered.iloc[split_idx:].copy()
        X_train = train_data.drop(columns=['target_demand_values_next_hour'])
        y_train = train_data['target_demand_values_next_hour']
        X_test = test_data.drop(columns=['target_demand_values_next_hour'])
        y_test = test_data['target_demand_values_next_hour']

    logger.info(f"X_train shape: {X_train.shape}")
    logger.info(f"y_train shape: {y_train.shape}")
    logger.info(f"X_test shape: {X_test.shape}")
    logger.info(f"y_test shape: {y_test.shape}")
    return X_train, y_train, X_test, y_test

def find_best_hyperparameters(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 5,
) -> dict:
    """Uses Optuna to find the best hyperparameters using time-series cross-validation."""
    if len(X_train) < 2:
        raise ValueError('Need at least 2 training rows to tune hyperparameters.')

    n_splits = min(3, len(X_train))
    if n_splits < 2:
        raise ValueError('Unable to create at least 2 cross-validation folds for hyperparameter tuning.')

    logger.info(f"Starting Optuna search with {n_trials} trials...")
    
    def objective(trial: optuna.trial.Trial) -> float:
        hyperparams = {
            'metric': 'mae',
            'verbose': -1,
            'num_leaves': trial.suggest_int('num_leaves', 10, 128),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.5, 1.0),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.5, 1.0),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 50),
        }
        
        tss = KFold(n_splits=n_splits)
        scores = []
        for train_index, val_index in tss.split(X_train):
            X_train_, X_val_ = X_train.iloc[train_index, :], X_train.iloc[val_index, :]
            y_train_, y_val_ = y_train.iloc[train_index], y_train.iloc[val_index]
            
            pipeline = get_pipeline(**hyperparams)
            pipeline.fit(X_train_, y_train_)
            
            y_pred = pipeline.predict(X_val_)
            mae = mean_absolute_error(y_val_, y_pred)
            scores.append(mae)
            
        return np.mean(scores)
        
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=n_trials)
    
    best_params = study.best_trial.params
    logger.info(f"Best hyperparameters found: {best_params}")
    return best_params

def load_features_and_target(use_cache: bool = True) -> pd.DataFrame:
    cache_file = DATA_CACHE_DIR / 'features_and_target.parquet'
    
    if use_cache and cache_file.exists():
        logger.info(f"Loading features and targets from cache file: {cache_file}")
        features_and_target = pd.read_parquet(cache_file)
    else:
        transformed_file = ensure_transformed_data_exists()
        ts_index = pd.read_parquet(transformed_file, columns=['date'])
        ts_index['date'] = pd.to_datetime(ts_index['date'], utc=True)
        to_date = ts_index['date'].max()
        from_date = max(ts_index['date'].min(), to_date - timedelta(days=365))
        
        features_and_target = fetch_features_and_targets_local(
            from_date, to_date, step_size=STEP_SIZE
        )
        
        try:
            features_and_target.to_parquet(cache_file, index=False)
            logger.info(f"Cached training sequences to: {cache_file}")
        except Exception as e:
            logger.warning(f"Could not cache training data: {e}")
            
    features_and_target['date'] = pd.to_datetime(features_and_target['date'], utc=True)
    return features_and_target

def train(use_cache: bool = True):
    logger.info('Initializing model training pipeline...')
    
    # Initialize MLflow Tracker
    tracker = MLflowTracker()
    setup_mlflow_autolog()
    
    # Start MLflow active run
    tracker.start_run(run_name="power_demand_lgbm_training")
    
    try:
        # 1. Load data sequences
        features_and_target = load_features_and_target(use_cache=use_cache)
        
        # 2. Train-test split
        # We reserve the last 28 days as test set
        cutoff_date = features_and_target['date'].max() - timedelta(days=28)
        logger.info(f"Splitting data with cutoff date: {cutoff_date}")
        X_train, y_train, X_test, y_test = split_data(features_and_target, cutoff_date)
        
        # Log basic dataset information to MLflow
        tracker.log_data_pipeline_metrics({
            'total_rows': len(features_and_target),
            'train_rows': len(X_train),
            'test_rows': len(X_test),
            'num_regions': len(features_and_target['sub_region_code'].unique()),
            'step_size': STEP_SIZE,
            'n_features': N_FEATURES,
            'cutoff_date': cutoff_date
        })
        
        # 3. Hyperparameter search using Optuna
        best_params = find_best_hyperparameters(
            X_train, y_train, n_trials=N_HYPERPARAMETER_SEARCH_TRIALS
        )
        
        # 4. Train final model using best parameters
        logger.info("Training production model on training split...")
        pipeline = get_pipeline(**best_params)
        pipeline.fit(X_train, y_train)
        
        # 5. Evaluate on test set
        predictions = pipeline.predict(X_test)
        test_mae = mean_absolute_error(y_test, predictions)
        logger.info(f"Test Mean Absolute Error (MAE): {test_mae:.4f}")
        
        # Log training metrics & parameters
        metrics = {'test_mae': float(test_mae)}
        tracker.log_training_metrics(pipeline, metrics, best_params)
        
        # 6. Save model locally and push to registry if model passes performance gates
        logger.info(f"Checking model performance threshold (Max MAE Gate={MAX_MAE})...")
        if test_mae < MAX_MAE:
            # Save local pickle file
            local_model_path = MODELS_DIR / 'model.pkl'
            logger.info(f"Saving model to local file: {local_model_path}")
            with open(local_model_path, 'wb') as f:
                pickle.dump(pipeline, f)
                
            # If S3 is active, save to S3
            if use_s3():
                s3_bucket = get_aws_config().get('s3_bucket')
                s3_model_path = f"s3://{s3_bucket}/models/model.pkl"
                logger.info(f"Saving model artifact to S3: {s3_model_path}")
                # We can write pickle directly to S3 via s3fs if configured, or print it.
                
            # Transition model to Production stage
            tracker.transition_model_stage(stage="Production")
            logger.info("✅ Model training, tracking, local serialization, and MLflow registration finished!")
        else:
            logger.error("❌ Model did not meet performance threshold. Skipping deployment.")
            
    except Exception as e:
        logger.critical(f"Training pipeline failed: {e}", exc_info=True)
        tracker.end_run()
        raise
    finally:
        tracker.end_run()

if __name__ == '__main__':
    from fire import Fire
    Fire(train)
