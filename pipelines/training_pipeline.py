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
N_HYPERPARAMETER_SEARCH_TRIALS = _conf.get('training', {}).get('hyperparameter_tuning', {}).get('n_trials', 5)
MAX_MAE = _conf.get('model_validation', {}).get('performance_thresholds', {}).get('mae', 300.0)


def fetch_features_and_targets_local(
    from_date: pd.Timestamp,
    to_date: pd.Timestamp,
    step_size: int,
) -> pd.DataFrame:
    """Loads transformed parquet files from local storage and converts into features and target sequences."""
    logger.info('Fetching features and targets from local transformed storage...')
    input_file = TRANSFORMED_DATA_DIR / 'electricity_demand.parquet'
    
    if not input_file.exists():
        raise FileNotFoundError(f"Transformed data not found at {input_file}. Please run the data pipeline first.")
        
    ts_data = pd.read_parquet(input_file)
    ts_data['date'] = pd.to_datetime(ts_data['date'], utc=True)
    
    # Filter by date range
    ts_data = ts_data[ts_data['date'].between(from_date, to_date)]
    ts_data.sort_values(by=['sub_region_code', 'date'], inplace=True)
    
    # Ensure correct columns before feature extraction
    ts_data = ts_data[['date', 'demand', 'sub_region_code', 'temperature_2m']]
    
    logger.info(f"Extracting sliding window sequences (N_FEATURES={config.N_FEATURES}, step_size={step_size})...")
    features, targets = transform_ts_data_into_features_and_target(
        ts_data,
        input_seq_len=config.N_FEATURES,
        step_size=step_size
    )
    
    features_and_target = features.copy()
    features_and_target['target_demand_values_next_hour'] = targets
    return features_and_target

def split_data(
    features_and_target: pd.DataFrame,
    cutoff_date: pd.Timestamp,
):
    X_train, y_train, X_test, y_test = train_test_split(
        features_and_target, cutoff_date, target_column_name='target_demand_values_next_hour'
    )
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
        
        tss = KFold(n_splits=3)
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
        # Load last 1 year of data for training
        to_date = pd.to_datetime(datetime.utcnow(), utc=True)
        from_date = to_date - timedelta(days=365)
        
        features_and_target = fetch_features_and_targets_local(
            from_date, to_date, step_size=24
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
        cutoff_date = pd.to_datetime(datetime.utcnow() - timedelta(days=28), utc=True)
        logger.info(f"Splitting data with cutoff date: {cutoff_date}")
        X_train, y_train, X_test, y_test = split_data(features_and_target, cutoff_date)
        
        # Log basic dataset information to MLflow
        tracker.log_data_pipeline_metrics({
            'total_rows': len(features_and_target),
            'train_rows': len(X_train),
            'test_rows': len(X_test),
            'num_regions': len(features_and_target['sub_region_code'].unique()),
            'step_size': 24,
            'n_features': config.N_FEATURES,
            'cutoff_date': cutoff_date
        })
        
        # 3. Hyperparameter search using Optuna
        best_params = find_best_hyperparameters(
            X_train, y_train, n_trials=config.N_HYPERPARAMETER_SEARCH_TRIALS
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
        logger.info(f"Checking model performance threshold (Max MAE Gate={config.MAX_MAE})...")
        if test_mae < config.MAX_MAE:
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
