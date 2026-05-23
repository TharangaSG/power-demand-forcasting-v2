#!/usr/bin/env python3
"""
Power Demand Batch Inference Pipeline
Loads recent features locally, retrieves the latest LightGBM model from MLflow (or local backup),
makes batch forecasts, and writes predictions to the SQLite/PostgreSQL database.
"""

import sys
import os
import argparse
import pickle
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import load_config
from utils.processing_engine import resolve_processing_engine
from utils.spark_session import get_or_create_spark_session, stop_spark_session
from utils.mlflow_utils import MLflowTracker
from utils.db_manager import create_db_manager
from src.paths import TRANSFORMED_DATA_DIR, MODELS_DIR
from src.logger import get_logger

logger = get_logger('inference_pipeline')

_conf = load_config()
N_FEATURES = _conf.get('data', {}).get('n_features', 672)
INFERENCE_ENGINE = _conf.get('processing', {}).get('inference_engine', 'auto')

def load_batch_of_features_local(current_date: pd.Timestamp, processing_engine: str | None = None) -> pd.DataFrame:
    """Fetches and prepares the sliding window features up to current_date for batch inference."""
    current_date = pd.to_datetime(current_date, utc=True)
    engine = resolve_processing_engine(processing_engine or INFERENCE_ENGINE)
    logger.info(f"Preparing batch features locally for target prediction date: {current_date}")
    logger.info("Selected inference processing engine: %s", engine)
    
    input_file = TRANSFORMED_DATA_DIR / 'electricity_demand.parquet'
    if not input_file.exists():
        raise FileNotFoundError(f"Processed data file not found at {input_file}. Run data pipeline first.")
        
    if engine == "pyspark":
        try:
            from pyspark.sql import functions as F

            spark = get_or_create_spark_session(app_name="PowerDemandInferencePipeline")
            spark_df = spark.read.parquet(str(input_file))
            spark_df = (
                spark_df
                .withColumn("date", F.to_timestamp("date"))
                .orderBy("sub_region_code", "date")
            )
            ts_data = spark_df.toPandas()
            stop_spark_session(spark)
        except Exception as e:
            logger.warning("PySpark inference loading failed, falling back to pandas: %s", e)
            ts_data = pd.read_parquet(input_file)
    else:
        ts_data = pd.read_parquet(input_file)

    ts_data['date'] = pd.to_datetime(ts_data['date'], utc=True)
    ts_data.sort_values(by=['sub_region_code', 'date'], inplace=True)
    
    # We need the last 28 days of hourly reading prior to current_date
    fetch_to = current_date - timedelta(hours=1)
    fetch_from = current_date - timedelta(days=28)
    
    filtered = ts_data[ts_data['date'].between(fetch_from, fetch_to)]
    if filtered.empty:
        latest_available = ts_data['date'].max()
        fetch_to = latest_available
        fetch_from = latest_available - timedelta(days=28)
        logger.warning(
            "No transformed rows found for requested inference window ending at %s. "
            "Falling back to latest available window ending at %s.",
            current_date,
            latest_available,
        )
        filtered = ts_data[ts_data['date'].between(fetch_from, fetch_to)]

    ts_data = filtered.copy()
    
    # Verify sub-regions have enough records (672 hourly values)
    counts = ts_data.groupby('sub_region_code').size()
    valid_regions = counts[counts == N_FEATURES].index
    
    if len(valid_regions) == 0:
        logger.warning("No sub-regions have complete 28-day history. Using all available regions and bootstrapping missing hours.")
        valid_regions = ts_data['sub_region_code'].unique()
        
    ts_data = ts_data[ts_data['sub_region_code'].isin(valid_regions)]
    
    location_ids = ts_data['sub_region_code'].unique()
    x = []
    temperature_values = []
    
    for loc_id in location_ids:
        df_loc = ts_data[ts_data.sub_region_code == loc_id].sort_values(by='date')
        demands = df_loc['demand'].values[-N_FEATURES:]
        
        # Bootstrap if counts are incomplete
        if len(demands) < N_FEATURES:
            missing_hours = N_FEATURES - len(demands)
            demands = np.pad(demands, (missing_hours, 0), mode='edge')
            
        x.append(demands)
        temperature_values.append(df_loc['temperature_2m'].iloc[-1] if not df_loc.empty else 20.0)
        
    features = pd.DataFrame(
        np.array(x, dtype=np.float32),
        columns=[f'demand_previous_{i+1}_hour' for i in reversed(range(N_FEATURES))]
    )
    features['temperature_2m'] = temperature_values
    features['date'] = current_date
    features['sub_region_code'] = location_ids
    return features

def run_inference(current_date: pd.Timestamp):
    logger.info(f"Starting batch inference pipeline for {current_date}...")
    
    # 1. Load batch features
    features = load_batch_of_features_local(current_date)
    if features.empty:
        logger.error("No features generated. Exiting inference pipeline.")
        return
        
    # 2. Load model
    logger.info("Loading trained production model...")
    model = None
    
    # Try loading from MLflow Model Registry first
    try:
        tracker = MLflowTracker()
        model = tracker.load_model_from_registry(stage="Production")
    except Exception as e:
        logger.warning(f"Could not connect to MLflow registry: {e}")
        
    # Fallback to local pickle model
    if model is None:
        local_model_path = MODELS_DIR / 'model.pkl'
        if local_model_path.exists():
            logger.info(f"📂 Loading model from local file: {local_model_path}")
            with open(local_model_path, 'rb') as f:
                model = pickle.load(f)
        else:
            raise FileNotFoundError(f"No serialised model found in registry or at {local_model_path}.")
            
    # 3. Generate predictions
    logger.info("Generating forecasts using LightGBM model...")
    preds = model.predict(features)
    
    results = pd.DataFrame()
    results['sub_region_code'] = features['sub_region_code'].values
    results['predicted_demand'] = np.round(preds, 0)
    results['temperature_2m'] = features['temperature_2m'].values
    
    # 4. Save to Database
    logger.info("Writing batch forecasts to database...")
    db = create_db_manager()
    
    try:
        for _, row in results.iterrows():
            query = """
                INSERT INTO power_demand_predictions 
                (predicted_at, sub_region_code, predicted_demand, temperature_2m, model_version)
                VALUES (%s, %s, %s, %s, %s)
            """
            db.execute(query, (
                current_date.isoformat(),
                int(row['sub_region_code']),
                float(row['predicted_demand']),
                float(row['temperature_2m']),
                '1.0.0'
            ))
        logger.info("✅ Batch inference and database storage completed successfully!")
    finally:
        db.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Power Demand Batch Inference")
    parser.add_argument(
        '--datetime',
        type=str,
        default=None,
        help='Datetime argument in the format of YYYY-MM-DD HH:MM:SS',
    )
    args = parser.parse_args()
    
    if args.datetime:
        current_date = pd.to_datetime(args.datetime, utc=True)
    else:
        current_date = pd.to_datetime(datetime.utcnow(), utc=True).floor('h')
        
    run_inference(current_date)
