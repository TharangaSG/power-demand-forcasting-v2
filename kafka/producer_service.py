#!/usr/bin/env python3
"""
Power Demand Event Generator Service
Streams hourly power demand and temperature events to a Kafka topic.
"""

import sys
import os
import time
import argparse
from datetime import datetime, timedelta
import pandas as pd

# Add parent directory to path so we can import utils and src
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import get_kafka_config
from utils.kafka_utils import NativeKafkaProducer, setup_ml_topics, check_kafka_connection
from src.component.data_info import fetch_demand_values_from_data_warehouse
from src.logger import get_logger

logger = get_logger('kafka_producer')

class PowerDemandEventGenerator:
    """Generates and streams power demand events to Kafka from historical records or simulations."""
    
    def __init__(self, mode: str = 'streaming', rate: float = 1.0, duration: int = None):
        self.mode = mode
        self.rate = rate  # Seconds between events
        self.duration = duration  # Total run duration in seconds
        self.producer = NativeKafkaProducer()
        
        k_config = get_kafka_config()
        self.topic = k_config.get('topics', {}).get('power_demand_events', 'power-demand-events')
        
    def get_data(self) -> pd.DataFrame:
        """Fetch historical power demand data to stream."""
        logger.info("Fetching raw electricity demand and weather data to stream...")
        try:
            # Fetch last 30 days of data to stream
            to_date = datetime.utcnow()
            from_date = to_date - timedelta(days=30)
            df = fetch_demand_values_from_data_warehouse(from_date, to_date)
            
            if df.empty:
                logger.warning("Fetched data is empty, using simulation fallback.")
                return self._generate_simulated_data()
                
            logger.info(f"Successfully loaded {len(df)} records for streaming.")
            return df
        except Exception as e:
            logger.error(f"Error fetching real data: {e}. Falling back to simulation.")
            return self._generate_simulated_data()
            
    def _generate_simulated_data(self) -> pd.DataFrame:
        """Generates a realistic mock dataset if EIA API fails or credentials are missing."""
        logger.info("Generating simulated NYIS power demand data...")
        dates = pd.date_range(
            start=datetime.utcnow() - timedelta(days=30),
            end=datetime.utcnow(),
            freq='h',
            tz='UTC'
        )
        
        records = []
        # Simulate for 3 sub_region_codes (NYIS sub-zones)
        for code in [0, 1, 2]:
            base_demand = 1200.0 + (code * 300)
            for d in dates:
                # Add daily seasonality, weekly pattern, and random noise
                hour_factor = 1.0 + 0.3 * np.sin(2 * np.pi * d.hour / 24.0 - np.pi / 2)
                day_factor = 0.95 if d.dayofweek in [5, 6] else 1.05
                temp = 20.0 + 10.0 * np.sin(2 * np.pi * d.hour / 24.0) + (code * 2.0)
                demand = base_demand * hour_factor * day_factor + np.random.normal(0, 50)
                
                records.append({
                    'date': d,
                    'sub_region_code': code,
                    'demand': max(100.0, float(demand)),
                    'temperature_2m': float(temp)
                })
        import numpy as np
        return pd.DataFrame(records).sort_values(by='date')
        
    def run(self, max_events: int = None):
        """Start streaming events to Kafka."""
        df = self.get_data()
        logger.info(f"Starting event generator in [{self.mode}] mode.")
        
        events_sent = 0
        start_time = time.time()
        
        for idx, row in df.iterrows():
            if max_events and events_sent >= max_events:
                break
            if self.duration and (time.time() - start_time) >= self.duration:
                break
                
            event_payload = {
                'date': row['date'].isoformat() if isinstance(row['date'], (datetime, pd.Timestamp)) else str(row['date']),
                'sub_region_code': int(row['sub_region_code']),
                'demand': float(row['demand']),
                'temperature_2m': float(row['temperature_2m'])
            }
            
            key = f"region_{event_payload['sub_region_code']}"
            success = self.producer.send_message(self.topic, event_payload, key=key)
            
            if success:
                logger.info(f"Sent event #{events_sent+1}: Region={event_payload['sub_region_code']} Demand={event_payload['demand']:.2f}")
                events_sent += 1
            else:
                logger.error("Failed to send message to Kafka.")
                
            if self.mode == 'streaming':
                time.sleep(self.rate)
                
        self.producer.flush()
        logger.info(f"Stream finished. Total events sent: {events_sent}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Kafka Power Demand Event Generator")
    parser.add_argument('--mode', type=str, default='batch', choices=['streaming', 'batch'], help="Streaming (real-time delays) or Batch mode")
    parser.add_argument('--rate', type=float, default=0.1, help="Delay in seconds between events in streaming mode")
    parser.add_argument('--duration', type=int, default=None, help="Total run duration in seconds")
    parser.add_argument('--max-events', type=int, default=100, help="Maximum events to send")
    
    args = parser.parse_args()
    
    # Wait for Kafka if necessary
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
        logger.critical("Could not connect to Kafka. Exiting producer service.")
        sys.exit(1)
        
    setup_ml_topics()
    
    generator = PowerDemandEventGenerator(mode=args.mode, rate=args.rate, duration=args.duration)
    generator.run(max_events=args.max_events)
