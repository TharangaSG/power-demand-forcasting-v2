#!/usr/bin/env python3
"""
Power Demand Real-time Inference Service
Consumes hourly events, maintains a sliding window of historical demand values,
generates real-time forecasts using the trained model, and writes them to the DB and predictions topic.
"""

import sys
import os
import time
import argparse
import pickle
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import get_kafka_config, get_mlflow_config
from utils.kafka_utils import NativeKafkaConsumer, NativeKafkaProducer, check_kafka_connection
from utils.mlflow_utils import MLflowTracker
from utils.db_manager import create_db_manager
from src.logger import get_logger

logger = get_logger('kafka_inference')

class PowerDemandInferenceService:
    def __init__(self, model_path: str = None, max_messages: int = None):
        self.max_messages = max_messages
        self.k_config = get_kafka_config()
        self.mlflow_config = get_mlflow_config()
        
        # Kafka topics
        topics_dict = self.k_config.get('topics', {})
        self.input_topic = topics_dict.get('power_demand_events', 'power-demand-events')
        self.output_topic = topics_dict.get('power_demand_predictions', 'power-demand-predictions')
        
        # Load DB Manager
        self.db = create_db_manager()
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Initialize consumer/producer
        self.consumer = NativeKafkaConsumer(
            group_id=self.k_config.get('consumer', {}).get('group_id', 'power-demand-inference-group'),
            topics=[self.input_topic]
        )
        self.producer = NativeKafkaProducer()
        
        # In-memory sliding window cache per sub-region
        # Key: sub_region_code, Value: List of tuples (date_str, demand_val)
        self.window_cache = {}
        self.n_features = 672  # 28 days of hourly data required by LGBMRegressor
        
        self._hydrate_cache_from_db()
        
    def _load_model(self, model_path: str = None):
        """Loads LightGBM model from MLflow registry or local backup."""
        # Method 1: Try loading from MLflow registry
        logger.info("Loading model from MLflow registry...")
        try:
            tracker = MLflowTracker()
            model = tracker.load_model_from_registry()
            if model is not None:
                logger.info("✅ Model loaded successfully from MLflow model registry.")
                return model
        except Exception as e:
            logger.warning(f"Failed to load model from MLflow: {e}")
            
        # Method 2: Try local custom path or default path
        if model_path is None:
            project_root = Path(__file__).parent.parent if '__file__' in locals() else Path(".")
            model_path = str(project_root / "models" / "model.pkl")
            
        from pathlib import Path
        if os.path.exists(model_path):
            logger.info(f"📂 Loading model from local file: {model_path}")
            try:
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
                logger.info("✅ Model loaded successfully from local file.")
                return model
            except Exception as e:
                logger.error(f"Failed to load local model: {e}")
                
        # Fallback Method 3: Simple Mock Regressor (LGBM Regressor or linear fallback) if no model exists
        logger.warning("⚠️ No model found in MLflow or local files. Creating a simple fallback model for streaming continuity.")
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import FunctionTransformer
        from sklearn.linear_model import LinearRegression
        from src.component.model_info import TemporalFeaturesEngineer, average_demand_last_4_weeks
        
        # Build simple fallback pipeline
        add_average = FunctionTransformer(average_demand_last_4_weeks, validate=False)
        add_temporal = TemporalFeaturesEngineer()
        
        # Fit dummy model with dummy data to serialize/use
        dummy_X = pd.DataFrame({
            f'demand_previous_{i+1}_hour': [1000.0] * 2 for i in range(self.n_features)
        })
        dummy_X['date'] = [datetime.utcnow(), datetime.utcnow()]
        dummy_X['sub_region_code'] = [0, 1]
        dummy_X['temperature_2m'] = [20.0, 22.0]
        dummy_y = pd.Series([1000.0, 1000.0])
        
        fallback_model = make_pipeline(add_average, add_temporal, LinearRegression())
        fallback_model.fit(dummy_X, dummy_y)
        return fallback_model
        
    def _hydrate_cache_from_db(self):
        """Pre-populate rolling windows using predictions/events stored in DB if available."""
        logger.info("Hydrating sliding window caches from database...")
        try:
            # Query recent values from database if we have tables
            query = """
                SELECT predicted_at, sub_region_code, predicted_demand as demand, temperature_2m 
                FROM power_demand_predictions 
                ORDER BY predicted_at DESC 
                LIMIT 5000
            """
            rows = self.db.fetchall(query)
            if rows:
                for row in reversed(rows):
                    region = row['sub_region_code']
                    if region not in self.window_cache:
                        self.window_cache[region] = []
                    self.window_cache[region].append((row['predicted_at'], float(row['demand'])))
                logger.info(f"Caches hydrated with data from DB.")
        except Exception as e:
            logger.info(f"No DB data available for cache hydration: {e}. Caches will hydrate dynamically.")
            
    def process_event(self, event: dict):
        """Process a single incoming hourly power demand event."""
        try:
            subba = event.get('sub_region_code')
            date_str = event.get('date')
            demand = float(event.get('demand'))
            temp = float(event.get('temperature_2m'))
            
            if subba is None or date_str is None or demand is None:
                logger.warning(f"Malformed event received: {event}")
                return
                
            # Initialize cache for region if not present
            if subba not in self.window_cache:
                self.window_cache[subba] = []
                
            # Append new record to cache
            self.window_cache[subba].append((date_str, demand))
            
            # Limit cache to N_FEATURES (672 values)
            if len(self.window_cache[subba]) > self.n_features:
                self.window_cache[subba].pop(0)
                
            logger.info(f"Cache size for region {subba}: {len(self.window_cache[subba])}/{self.n_features}")
            
            # Check if we have a full history sequence to forecast
            if len(self.window_cache[subba]) < self.n_features:
                # Bootstrapping: fill missing history with mean/simulated values to continue predictions
                logger.warning(f"Region {subba} history is incomplete ({len(self.window_cache[subba])}/{self.n_features}). Hydrating missing hours with current demand value.")
                missing_count = self.n_features - len(self.window_cache[subba])
                bootstrap_date = pd.to_datetime(date_str)
                for i in range(missing_count):
                    back_date = bootstrap_date - timedelta(hours=i+1)
                    self.window_cache[subba].insert(0, (back_date.isoformat(), demand))
                    
            # Extract sliding window features
            demands_history = [val for date_s, val in self.window_cache[subba]]
            
            # LGBM model expect features: N_FEATURES previous demand values, date, sub_region_code, temperature_2m
            feature_cols = [f'demand_previous_{i+1}_hour' for i in reversed(range(self.n_features))]
            feature_dict = {col: [demands_history[idx]] for idx, col in enumerate(feature_cols)}
            feature_dict['date'] = [pd.to_datetime(date_str)]
            feature_dict['sub_region_code'] = [subba]
            feature_dict['temperature_2m'] = [temp]
            
            features_df = pd.DataFrame(feature_dict)
            
            # Predict
            pred = self.model.predict(features_df)[0]
            pred_val = max(0.0, float(pred))
            
            logger.info(f"🎯 Forecast generated for Region {subba} at {date_str}: Predicted Demand={pred_val:.2f}")
            
            # Create prediction event payload
            prediction_payload = {
                'predicted_at': date_str,
                'sub_region_code': int(subba),
                'predicted_demand': pred_val,
                'actual_demand': demand,  # For streaming monitoring
                'temperature_2m': temp,
                'model_version': '1.0.0',
                'error': abs(pred_val - demand)
            }
            
            # 1. Produce prediction to Kafka predictions topic
            key = f"region_{subba}"
            self.producer.send_message(self.output_topic, prediction_payload, key=key)
            
            # 2. Store prediction in SQLite/PostgreSQL
            query = """
                INSERT INTO power_demand_predictions 
                (predicted_at, sub_region_code, predicted_demand, actual_demand, temperature_2m, model_version, error)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """
            self.db.execute(query, (
                prediction_payload['predicted_at'],
                prediction_payload['sub_region_code'],
                prediction_payload['predicted_demand'],
                prediction_payload['actual_demand'],
                prediction_payload['temperature_2m'],
                prediction_payload['model_version'],
                prediction_payload['error']
            ))
            
        except Exception as e:
            logger.error(f"Error processing event for inference: {e}", exc_info=True)
            
    def run(self):
        logger.info(f"Inference consumer started. Listening on: {self.input_topic}")
        events_processed = 0
        
        try:
            while True:
                if self.max_messages and events_processed >= self.max_messages:
                    logger.info("Reached maximum messages, exiting.")
                    break
                    
                events = self.consumer.consume_batch(max_messages=1, timeout=2.0)
                if not events:
                    continue
                    
                for event in events:
                    # Exclude kafka metadata field from payload processing
                    event.pop('_kafka_metadata', None)
                    logger.info(f"Received stream event: {event}")
                    self.process_event(event)
                    events_processed += 1
        finally:
            self.consumer.close()
            self.producer.close()
            self.db.close()
            logger.info("Inference service stopped.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Kafka Power Demand Inference Service")
    parser.add_argument('--model-path', type=str, default=None, help="Path to local trained model.pkl file")
    parser.add_argument('--max-messages', type=int, default=None, help="Maximum events to process before exiting")
    
    args = parser.parse_args()
    
    logger.info("Verifying Kafka connection before launching service...")
    retries = 5
    connected = False
    while retries > 0:
        if check_kafka_connection():
            connected = True
            break
        logger.warning("Kafka not reachable. Retrying in 5 seconds...")
        time.sleep(5)
        retries -= 1
        
    if not connected:
        logger.critical("Could not connect to Kafka. Exiting service.")
        sys.exit(1)
        
    service = PowerDemandInferenceService(model_path=args.model_path, max_messages=args.max_messages)
    service.run()
