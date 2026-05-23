import os
import yaml
import logging
import re
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

CONFIG_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'config.yaml')

def _substitute_env_vars(config: Any) -> Any:
    """
    Recursively substitute environment variables in config.
    Supports ${VAR_NAME} syntax.
    """
    if isinstance(config, dict):
        return {key: _substitute_env_vars(value) for key, value in config.items()}
    elif isinstance(config, list):
        return [_substitute_env_vars(item) for item in config]
    elif isinstance(config, str):
        # Find all ${VAR_NAME} patterns
        def replacer(match):
            var_name = match.group(1)
            return os.environ.get(var_name, match.group(0))
        return re.sub(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}', replacer, config)
    else:
        return config

def load_config() -> Dict[str, Any]:
    try:
        with open(CONFIG_FILE, 'r') as f:
            config = yaml.safe_load(f)
        # Substitute environment variables
        config = _substitute_env_vars(config)
        return config
    except Exception as e:
        logger.error(f'Error loading configuration: {e}')
        return {}

def get_config() -> Dict[str, Any]:
    return load_config()

def get_data_paths() -> Dict[str, Any]:
    config = load_config()
    return config.get('data_paths', {})

def get_columns() -> Dict[str, Any]:
    config = load_config()
    return config.get('columns', {})

def get_training_config() -> Dict[str, Any]:
    config = load_config()
    return config.get('training', {})

def get_mlflow_config() -> Dict[str, Any]:
    """Get MLflow configuration with S3 or local URI fallback."""
    config = load_config()
    mlflow_config = config.get('mlflow', {})
    
    tracking_uri, env = get_mlflow_tracking_uri()
    artifact_root = os.getenv('MLFLOW_DEFAULT_ARTIFACT_ROOT')
    
    if not artifact_root:
        s3_bucket = os.getenv('S3_BUCKET') or config.get('aws', {}).get('s3_bucket')
        if s3_bucket and not s3_bucket.startswith('${'):
            artifact_root = f"s3://{s3_bucket}/mlflow-artifacts"
            logger.info(f"Defaulting MLflow artifact root to S3: {artifact_root}")
            
    return {
        'tracking_uri': tracking_uri,
        'artifact_root': artifact_root,
        'experiment_name': mlflow_config.get('experiment_name', 'Power Demand Forecasting'),
        'model_registry_name': mlflow_config.get('model_registry_name', 'power_demand_model'),
        'artifact_path': mlflow_config.get('artifact_path', 'model'),
        'run_name_prefix': mlflow_config.get('run_name_prefix', 'power_demand_run'),
        'tags': mlflow_config.get('tags', {}),
        'autolog': mlflow_config.get('autolog', True)
    }

def get_mlflow_tracking_uri() -> tuple:
    """Get MLflow tracking URI based on environment."""
    env_tracking_uri = os.environ.get('MLFLOW_TRACKING_URI')
    if env_tracking_uri:
        return env_tracking_uri, 'ENV'
        
    config = load_config()
    mlflow_config = config.get('mlflow', {})
    containerized = os.environ.get('CONTAINERIZED', 'false').lower() == 'true'
    
    if containerized:
        tracking_uri = mlflow_config.get('docker_tracking_uri', 'http://mlflow-tracking:5001')
        env = 'Docker'
    else:
        tracking_uri = mlflow_config.get('local_tracking_uri', 'http://localhost:5001')
        env = 'Local'
        
    return tracking_uri, env

def get_kafka_config() -> Dict[str, Any]:
    config = load_config()
    kafka_config = config.get('kafka', {})
    bootstrap_servers = os.environ.get('KAFKA_BOOTSTRAP_SERVERS', 'localhost:9092')
    return {
        'bootstrap_servers': bootstrap_servers,
        'topics': kafka_config.get('topics', {}),
        'consumer': kafka_config.get('consumer', {}),
        'producer': kafka_config.get('producer', {})
    }

def get_db_config() -> Dict[str, Any]:
    config = load_config()
    return config.get('db', {})

def get_validation_config() -> Dict[str, Any]:
    config = load_config()
    return config.get('validation', {})

def get_model_validation_config() -> Dict[str, Any]:
    config = load_config()
    return config.get('model_validation', {})

def get_aws_config() -> Dict[str, Any]:
    config = load_config()
    aws_config = config.get('aws', {})
    return {
        'region': aws_config.get('region', os.getenv('AWS_DEFAULT_REGION', 'us-east-1')),
        's3_bucket': aws_config.get('s3_bucket', os.getenv('S3_BUCKET')),
        'force_s3_io': aws_config.get('force_s3_io', False)
    }

def use_s3() -> bool:
    aws_config = get_aws_config()
    s3_bucket = aws_config.get('s3_bucket')
    if not s3_bucket or s3_bucket.startswith('${') or not s3_bucket.strip():
        return False
    return aws_config.get('force_s3_io', False) or os.getenv('USE_S3', 'false').lower() in ('true', '1', 'yes')
