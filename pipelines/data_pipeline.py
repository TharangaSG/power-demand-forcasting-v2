#!/usr/bin/env python3
"""
Power Demand Data Pipeline
Fetches raw electricity demand and weather data, merges them, and saves the output to local storage (or S3).
"""

import sys
import os
import argparse
import math
from datetime import datetime, timedelta
import pandas as pd

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.component.data_info import (
    fetch_demand_values_from_data_warehouse,
    transform_ts_data_into_features_and_target,
)
from utils.config import use_s3, get_aws_config, load_config
from utils.processing_engine import resolve_processing_engine
from utils.spark_session import get_or_create_spark_session, stop_spark_session
from src.paths import TRANSFORMED_DATA_DIR, DATA_CACHE_DIR
from src.logger import get_logger

logger = get_logger('data_pipeline')

_conf = load_config()
N_FEATURES = _conf.get('data', {}).get('n_features', 672)
STEP_SIZE = _conf.get('data', {}).get('step_size', 24)
TRAINING_LOOKBACK_DAYS = _conf.get('training', {}).get('lookback_days', 365)
TEST_SPLIT_DAYS = _conf.get('training', {}).get('test_split_days', 28)
PROCESSING_ENGINE = _conf.get('processing', {}).get('data_processing_engine', 'auto')


def build_training_cache(demand_values: pd.DataFrame) -> None:
    """Create the parquet cache that training reads when available."""
    required_columns = ['date', 'demand', 'sub_region_code', 'temperature_2m']
    ts_data = demand_values[required_columns].copy()
    ts_data['date'] = pd.to_datetime(ts_data['date'], utc=True)
    ts_data.sort_values(by=['sub_region_code', 'date'], inplace=True)

    min_points_per_region = N_FEATURES + 2
    counts = ts_data.groupby('sub_region_code').size()
    eligible_regions = counts[counts >= min_points_per_region].index

    if len(eligible_regions) == 0:
        logger.warning(
            'Skipping training cache creation because no sub-region has at least %s hourly rows.',
            min_points_per_region,
        )
        return

    ts_data = ts_data[ts_data['sub_region_code'].isin(eligible_regions)].copy()
    features, targets = transform_ts_data_into_features_and_target(
        ts_data,
        input_seq_len=N_FEATURES,
        step_size=STEP_SIZE,
    )

    if features.empty or targets.empty:
        logger.warning('Skipping training cache creation because feature engineering produced no rows.')
        return

    features_and_target = features.copy()
    features_and_target['target_demand_values_next_hour'] = targets

    cache_file = DATA_CACHE_DIR / 'features_and_target.parquet'
    features_and_target.to_parquet(cache_file, index=False)
    logger.info('Saved training feature cache to: %s', cache_file)


def preprocess_and_save_transformed_data(demand_values: pd.DataFrame, processing_engine: str) -> pd.DataFrame:
    output_file = TRANSFORMED_DATA_DIR / 'electricity_demand.parquet'

    if processing_engine == "pyspark":
        try:
            from pyspark.sql import functions as F

            spark = get_or_create_spark_session(app_name="PowerDemandDataPipeline")
            spark_df = spark.createDataFrame(demand_values.copy())
            spark_df = (
                spark_df
                .withColumn("date", F.to_timestamp("date"))
                .withColumn("seconds", F.col("date").cast("long"))
                .orderBy("sub_region_code", "date")
            )
            logger.info("Saving preprocessed data with PySpark to: %s", output_file)
            spark_df.write.mode("overwrite").parquet(str(output_file))
            processed = spark_df.toPandas()
            processed['date'] = pd.to_datetime(processed['date'], utc=True)
            stop_spark_session(spark)
            return processed
        except Exception as e:
            logger.warning("PySpark preprocessing failed, falling back to pandas: %s", e)

    demand_values = demand_values.copy()
    demand_values['date'] = pd.to_datetime(demand_values['date'], utc=True)
    demand_values['seconds'] = demand_values['date'].astype('int64') // 10**9
    demand_values.sort_values(by=['sub_region_code', 'date'], inplace=True)
    logger.info("Saving preprocessed data with pandas to: %s", output_file)
    demand_values.to_parquet(output_file, index=False)
    return demand_values

def run(target_date: datetime):
    logger.info(f"Running data pipeline for date: {target_date}")
    processing_engine = resolve_processing_engine(PROCESSING_ENGINE)
    logger.info("Selected data processing engine: %s", processing_engine)
    
    # Fetch enough history for sliding-window features and a holdout test split.
    minimum_feature_days = math.ceil((N_FEATURES + 2) / 24)
    lookback_days = max(TRAINING_LOOKBACK_DAYS, minimum_feature_days + TEST_SPLIT_DAYS)
    from_date = target_date - timedelta(days=lookback_days)
    to_date = target_date
    
    logger.info(f"Fetching raw demand and weather data from {from_date} to {to_date}...")
    try:
        demand_values = fetch_demand_values_from_data_warehouse(
            from_date,
            to_date,
            processing_engine=processing_engine,
        )
        
        if demand_values.empty:
            logger.error("No raw data fetched from warehouse. Exiting pipeline.")
            return
            
        logger.info(f"Loaded {len(demand_values)} raw records.")
        
        demand_values = preprocess_and_save_transformed_data(demand_values, processing_engine)

        build_training_cache(demand_values)
        
        # Optional: Save to AWS S3 if enabled in config
        if use_s3():
            s3_bucket = get_aws_config().get('s3_bucket')
            s3_path = f"s3://{s3_bucket}/data/processed/electricity_demand.parquet"
            logger.info(f"Uploading preprocessed data to S3 at: {s3_path}")
            # Use pandas direct S3 writer
            demand_values.to_parquet(s3_path, index=False)
            
        logger.info("Data pipeline completed successfully!")
        
    except Exception as e:
        logger.error(f"Error executing data pipeline: {e}", exc_info=True)
        raise

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Power Demand Data Pipeline")
    parser.add_argument(
        '--datetime',
        type=str,
        default=None,
        help='Datetime argument in the format of YYYY-MM-DD HH:MM:SS',
    )
    args = parser.parse_args()
    
    if args.datetime:
        current_date = pd.to_datetime(args.datetime)
    else:
        current_date = pd.to_datetime(datetime.utcnow()).floor('H')
        
    run(current_date)
