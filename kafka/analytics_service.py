#!/usr/bin/env python3
"""
Power Demand Real-time Analytics & Alerting Service
Consumes forecasts, aggregates hourly error metrics, and triggers alerts for anomalous prediction errors.
"""

import sys
import os
import time
import argparse
from datetime import datetime
import pandas as pd

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import get_kafka_config
from utils.kafka_utils import NativeKafkaConsumer, check_kafka_connection
from utils.db_manager import create_db_manager
from src.logger import get_logger

logger = get_logger('kafka_analytics')

class PowerDemandAnalyticsService:
    def __init__(self, max_messages: int = None, error_threshold: float = 300.0):
        self.max_messages = max_messages
        self.error_threshold = error_threshold  # MAE threshold to trigger alert (corresponds to MAX_MAE)
        
        self.k_config = get_kafka_config()
        topics_dict = self.k_config.get('topics', {})
        self.predictions_topic = topics_dict.get('power_demand_predictions', 'power-demand-predictions')
        
        # Connect to SQLite/PostgreSQL
        self.db = create_db_manager()
        
        # Initialize consumer
        self.consumer = NativeKafkaConsumer(
            group_id="power-demand-analytics-group",
            topics=[self.predictions_topic]
        )
        
        # Analytics aggregator state (hourly)
        self.hourly_metrics = {}  # key: hour_timestamp_str, value: list of errors
        
    def process_prediction(self, payload: dict):
        """Processes a prediction event for real-time monitoring and alerting."""
        try:
            pred_time = payload.get('predicted_at')
            subba = payload.get('sub_region_code')
            predicted = float(payload.get('predicted_demand'))
            actual = float(payload.get('actual_demand'))
            error = float(payload.get('error', abs(predicted - actual)))
            
            if pred_time is None or subba is None:
                return
                
            # Parse hour bucket
            dt = pd.to_datetime(pred_time)
            hour_bucket = dt.floor('H').isoformat()
            
            # Update hourly aggregation in memory
            if hour_bucket not in self.hourly_metrics:
                self.hourly_metrics[hour_bucket] = []
            self.hourly_metrics[hour_bucket].append(error)
            
            # Check for high error alert
            if error >= self.error_threshold:
                logger.warning(
                    f"⚠️ HIGH PREDICTION ERROR ALERT: Region={subba} at {pred_time}. "
                    f"Error={error:.2f} (Threshold={self.error_threshold:.2f})."
                )
                
                # Write alert to DB
                alert_query = """
                    INSERT INTO high_error_alerts (detected_at, sub_region_code, prediction_error, threshold)
                    VALUES (%s, %s, %s, %s)
                """
                self.db.execute(alert_query, (pred_time, int(subba), error, self.error_threshold))
                
            # Periodic update of aggregate statistics in database
            self._update_hourly_stats(hour_bucket)
            
        except Exception as e:
            logger.error(f"Error processing analytics event: {e}")
            
    def _update_hourly_stats(self, hour_bucket: str):
        """Aggregates and writes hourly prediction metrics to the database."""
        try:
            errors = self.hourly_metrics[hour_bucket]
            total = len(errors)
            mae = float(sum(errors) / total) if total > 0 else 0.0
            high_error_count = sum(1 for err in errors if err >= self.error_threshold)
            
            logger.info(f"📊 Hourly Stats [{hour_bucket}]: Total Forecasts={total}, MAE={mae:.2f}, Alerts={high_error_count}")
            
            # Update database record (UPSERT pattern)
            # Try updating first
            update_query = """
                UPDATE prediction_metrics_hourly 
                SET total_predictions = %s, avg_error_mae = %s, high_error_count = %s 
                WHERE hour_timestamp = %s
            """
            cursor = self.db.execute(update_query, (total, mae, high_error_count, hour_bucket))
            
            # If nothing was updated, insert it
            # We can select first or check rowcount. In SQLite and PG, rowcount is available.
            rowcount = cursor.rowcount if cursor else 0
            if rowcount == 0:
                insert_query = """
                    INSERT INTO prediction_metrics_hourly (hour_timestamp, total_predictions, avg_error_mae, high_error_count)
                    VALUES (%s, %s, %s, %s)
                """
                self.db.execute(insert_query, (hour_bucket, total, mae, high_error_count))
                
        except Exception as e:
            logger.error(f"Failed to update hourly statistics: {e}")
            
    def run(self):
        logger.info(f"Analytics & Alerting service started. Listening on: {self.predictions_topic}")
        processed = 0
        
        try:
            while True:
                if self.max_messages and processed >= self.max_messages:
                    logger.info("Reached maximum messages, exiting.")
                    break
                    
                events = self.consumer.consume_batch(max_messages=1, timeout=2.0)
                if not events:
                    continue
                    
                for event in events:
                    event.pop('_kafka_metadata', None)
                    logger.info(f"Analyzing prediction event: {event}")
                    self.process_prediction(event)
                    processed += 1
        finally:
            self.consumer.close()
            self.db.close()
            logger.info("Analytics service stopped.")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Kafka Power Demand Analytics Service")
    parser.add_argument('--threshold', type=float, default=300.0, help="MAE alert threshold")
    parser.add_argument('--max-messages', type=int, default=None, help="Maximum events to analyze before exiting")
    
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
        
    service = PowerDemandAnalyticsService(max_messages=args.max_messages, error_threshold=args.threshold)
    service.run()
