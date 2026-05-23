#!/usr/bin/env python3
"""
Power Demand Data Pipeline
Fetches raw electricity demand and weather data, merges them, and saves the output to local storage (or S3).
Replaces the Hopsworks feature store injection.
"""

import sys
import os
import argparse
from datetime import datetime, timedelta
import pandas as pd

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.component.data_info import fetch_demand_values_from_data_warehouse
from utils.config import get_data_paths, get_config, use_s3, get_aws_config
from src.paths import TRANSFORMED_DATA_DIR
from src.logger import get_logger

logger = get_logger('data_pipeline')

def run(target_date: datetime):
    logger.info(f"Running data pipeline for date: {target_date}")
    
    # We fetch the last 28 days to match feature engineering sequence length
    from_date = target_date - timedelta(days=28)
    to_date = target_date
    
    logger.info(f"Fetching raw demand and weather data from {from_date} to {to_date}...")
    try:
        demand_values = fetch_demand_values_from_data_warehouse(from_date, to_date)
        
        if demand_values.empty:
            logger.error("No raw data fetched from warehouse. Exiting pipeline.")
            return
            
        logger.info(f"Loaded {len(demand_values)} raw records.")
        
        # Preprocessing: Ensure date formats and calculate Unix seconds
        demand_values['date'] = pd.to_datetime(demand_values['date'], utc=True)
        demand_values['seconds'] = demand_values['date'].astype('int64') // 10**9
        
        # Save output to transformed data directory
        output_file = TRANSFORMED_DATA_DIR / 'electricity_demand.parquet'
        logger.info(f"Saving preprocessed data to: {output_file}")
        demand_values.to_parquet(output_file, index=False)
        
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
