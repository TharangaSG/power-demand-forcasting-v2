import json
import logging
import os
import time
import subprocess
from typing import Dict, List, Any, Optional
from confluent_kafka import Producer, Consumer, KafkaException
from confluent_kafka.admin import AdminClient, NewTopic
from datetime import datetime
import pandas as pd

from utils.config import get_kafka_config

logger = logging.getLogger(__name__)

class NativeKafkaConfig:
    def __init__(self):
        self.kafka_config = get_kafka_config()
        self.bootstrap_servers = self.kafka_config.get('bootstrap_servers', 'localhost:9092')
        
    def get_producer_config(self) -> Dict[str, Any]:
        prod_conf = self.kafka_config.get('producer', {})
        return {
            'bootstrap.servers': self.bootstrap_servers,
            'acks': str(prod_conf.get('acks', 'all')),
            'retries': prod_conf.get('retries', 3),
            'compression.type': prod_conf.get('compression_type', 'gzip')
        }
        
    def get_consumer_config(self, group_id: str) -> Dict[str, Any]:
        cons_conf = self.kafka_config.get('consumer', {})
        return {
            'bootstrap.servers': self.bootstrap_servers,
            'group.id': group_id,
            'auto.offset.reset': cons_conf.get('auto_offset_reset', 'earliest'),
            'enable.auto.commit': cons_conf.get('enable_auto_commit', True),
            'session.timeout.ms': 30000,
            'max.poll.interval.ms': 300000
        }

def check_kafka_connection(bootstrap_servers: Optional[str] = None) -> bool:
    if bootstrap_servers is None:
        bootstrap_servers = os.environ.get('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092')
    try:
        admin_client = AdminClient({'bootstrap.servers': bootstrap_servers})
        # Try retrieving metadata to test connection
        admin_client.list_topics(timeout=3)
        return True
    except Exception as e:
        logger.error(f"Cannot connect to Kafka broker at {bootstrap_servers}: {e}")
        return False

def create_topic(topic_name: str, partitions: int = 1, replication_factor: int = 1) -> bool:
    try:
        bootstrap_servers = os.environ.get('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092')
        admin_client = AdminClient({'bootstrap.servers': bootstrap_servers})
        
        topic_list = [NewTopic(
            topic=topic_name,
            num_partitions=partitions,
            replication_factor=replication_factor
        )]
        
        fs = admin_client.create_topics(topic_list)
        for topic, f in fs.items():
            try:
                f.result()
                logger.info(f"Topic '{topic}' created successfully")
                return True
            except Exception as e:
                if "TopicExistsException" in str(e) or "already exists" in str(e).lower():
                    logger.info(f"Topic '{topic}' already exists")
                    return True
                else:
                    logger.error(f"Failed to create topic '{topic}': {e}")
                    return False
    except Exception as e:
        logger.error(f"Error creating topic '{topic_name}': {e}")
        return False

def list_topics() -> List[str]:
    try:
        bootstrap_servers = os.environ.get('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092')
        admin_client = AdminClient({'bootstrap.servers': bootstrap_servers})
        metadata = admin_client.list_topics(timeout=5)
        return list(metadata.topics.keys())
    except Exception as e:
        logger.error(f"Error listing topics: {e}")
        return []

def setup_ml_topics() -> bool:
    """Setup required Kafka topics for power demand forecasting."""
    try:
        logger.info("Setting up power demand forecasting Kafka topics...")
        if not check_kafka_connection():
            logger.error("Kafka broker is not accessible. Cannot create topics.")
            return False
            
        k_config = get_kafka_config()
        topics = k_config.get('topics', {})
        
        success = True
        for name, topic_name in topics.items():
            if not create_topic(topic_name, partitions=1, replication_factor=1):
                success = False
        return success
    except Exception as e:
        logger.error(f"Error in setup_ml_topics: {e}")
        return False

class NativeKafkaProducer:
    def __init__(self):
        self.config = NativeKafkaConfig()
        self.producer = None
        self._connect()
        
    def _connect(self):
        try:
            self.producer = Producer(self.config.get_producer_config())
            logger.info("NativeKafkaProducer connected successfully")
        except Exception as e:
            logger.error(f"Failed to initialize NativeKafkaProducer: {e}")
            raise
            
    def send_message(self, topic: str, message: Dict[str, Any], key: Optional[str] = None) -> bool:
        try:
            enriched_message = {
                'timestamp': datetime.utcnow().isoformat(),
                'data': message
            }
            message_json = json.dumps(enriched_message, default=str)
            self.producer.produce(
                topic=topic,
                key=key,
                value=message_json,
                callback=self._delivery_callback
            )
            self.producer.poll(0)
            return True
        except Exception as e:
            logger.error(f"Failed to produce message: {e}")
            return False
            
    def _delivery_callback(self, err, msg):
        if err is not None:
            logger.error(f"Kafka message delivery failed: {err}")
        else:
            logger.debug(f"Message delivered to {msg.topic()} [{msg.partition()}] at offset {msg.offset()}")
            
    def flush(self):
        if self.producer:
            self.producer.flush()
            
    def close(self):
        self.flush()

class NativeKafkaConsumer:
    def __init__(self, group_id: str, topics: List[str]):
        self.config = NativeKafkaConfig()
        self.group_id = group_id
        self.topics = topics
        self.consumer = None
        self._connect()
        
    def _connect(self):
        try:
            self.consumer = Consumer(self.config.get_consumer_config(self.group_id))
            self.consumer.subscribe(self.topics)
            logger.info(f"NativeKafkaConsumer subscribed to: {self.topics}")
        except Exception as e:
            logger.error(f"Failed to initialize NativeKafkaConsumer: {e}")
            raise
            
    def consume_batch(self, max_messages: int = 10, timeout: float = 1.0) -> List[Dict[str, Any]]:
        messages = []
        count = 0
        start_time = time.time()
        
        while count < max_messages and (time.time() - start_time) < timeout:
            msg = self.consumer.poll(timeout=0.1)
            if msg is None:
                continue
            if msg.error():
                logger.error(f"Consumer error: {msg.error()}")
                continue
                
            try:
                msg_val = json.loads(msg.value().decode('utf-8'))
                data = msg_val.get('data', {})
                data['_kafka_metadata'] = {
                    'topic': msg.topic(),
                    'partition': msg.partition(),
                    'offset': msg.offset(),
                    'timestamp': msg_val.get('timestamp')
                }
                messages.append(data)
                count += 1
            except Exception as e:
                logger.warning(f"Error parsing consumed message: {e}")
                continue
                
        return messages
        
    def close(self):
        if self.consumer:
            self.consumer.close()
            logger.info("NativeKafkaConsumer closed")
