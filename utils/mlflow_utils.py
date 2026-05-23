import os
import logging
import mlflow
import mlflow.sklearn
import mlflow.lightgbm
from typing import Dict, Any, Optional, Union
from datetime import datetime
import pandas as pd
import numpy as np
from pathlib import Path

from utils.config import get_mlflow_config

logger = logging.getLogger(__name__)

class MLflowTracker:
    """MLflow tracking utilities for experiment management and model versioning"""
    
    def __init__(self):
        self.config = get_mlflow_config()
        self.setup_mlflow()
        
    def setup_mlflow(self):
        """Initialize MLflow tracking with connection verification and fallback to local backend."""
        tracking_uri = self.config.get('tracking_uri', 'http://localhost:5001')
        artifact_root = self.config.get('artifact_root')
        experiment_name = self.config.get('experiment_name', 'Power Demand Forecasting')
        
        logger.info(f"🔗 Setting up MLflow tracking URI to: {tracking_uri}")
        
        try:
            mlflow.set_tracking_uri(tracking_uri)
            
            # Verify server is alive if it's an HTTP URI
            if tracking_uri.startswith('http'):
                import requests
                health_url = tracking_uri.rstrip('/') + '/health'
                # Check server status quickly (5s timeout)
                response = requests.get(health_url, timeout=5)
                if response.status_code != 200:
                    raise ConnectionError(f"MLflow health check returned status: {response.status_code}")
                logger.info(f"✅ MLflow server connection verified: {tracking_uri}")
        except Exception as e:
            logger.warning(f"⚠️ Failed to connect to MLflow server at {tracking_uri}: {e}")
            logger.info("🔄 Falling back to local file-based MLflow tracking (./mlruns)...")
            fallback_uri = 'file:./mlruns'
            mlflow.set_tracking_uri(fallback_uri)
            artifact_root = None  # Use local filesystem
            
        if artifact_root:
            os.environ['MLFLOW_DEFAULT_ARTIFACT_ROOT'] = artifact_root
            logger.info(f"MLflow artifact root set to: {artifact_root}")
            
        try:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                if artifact_root:
                    experiment_id = mlflow.create_experiment(
                        name=experiment_name,
                        artifact_location=artifact_root
                    )
                else:
                    experiment_id = mlflow.create_experiment(experiment_name)
                logger.info(f"Created new MLflow experiment: {experiment_name} (ID: {experiment_id})")
            else:
                experiment_id = experiment.experiment_id
                logger.info(f"Using existing MLflow experiment: {experiment_name} (ID: {experiment_id})")
                
            mlflow.set_experiment(experiment_name)
        except Exception as e:
            logger.error(f"Error setting up MLflow experiment: {e}")
            logger.warning("⚠️ Continuing without MLflow experiment tracking")
            
    def start_run(self, run_name: Optional[str] = None, tags: Optional[Dict[str, str]] = None) -> Optional[mlflow.ActiveRun]:
        """Start a new MLflow run with env info and tags."""
        try:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if run_name is None:
                run_name_prefix = self.config.get('run_name_prefix', 'power_demand_run')
                run_name = f"{run_name_prefix.replace('_', ' ')} | {timestamp}"
            else:
                run_name = f"{run_name.replace('_', ' ')} | {timestamp}"
                
            default_tags = self.config.get('tags', {})
            if tags:
                default_tags.update(tags)
                
            run = mlflow.start_run(run_name=run_name, tags=default_tags)
            logger.info(f"Started MLflow run: {run_name} (ID: {run.info.run_id})")
            return run
        except Exception as e:
            logger.warning(f"⚠️ Failed to start MLflow run: {e}")
            return None
            
    def log_data_pipeline_metrics(self, dataset_info: Dict[str, Any]):
        """Log data pipeline information (rows, windows, regions, etc.)"""
        try:
            if not mlflow.active_run():
                return
            
            # Log metrics
            mlflow.log_metrics({
                'dataset_rows': dataset_info.get('total_rows', 0),
                'train_rows': dataset_info.get('train_rows', 0),
                'test_rows': dataset_info.get('test_rows', 0),
                'num_regions': dataset_info.get('num_regions', 0)
            })
            
            # Log parameters
            mlflow.log_params({
                'step_size': dataset_info.get('step_size', 24),
                'n_features': dataset_info.get('n_features', 672),
                'cutoff_date': str(dataset_info.get('cutoff_date', ''))
            })
            logger.info("Logged data pipeline info to MLflow")
        except Exception as e:
            logger.warning(f"⚠️ Failed to log data pipeline metrics to MLflow: {e}")
            
    def log_training_metrics(self, model, training_metrics: Dict[str, Any], model_params: Dict[str, Any]):
        """Log regressor training metrics, parameters, and register model."""
        try:
            if not mlflow.active_run():
                return
                
            # Log parameters
            mlflow.log_params(model_params)
            
            # Log metrics
            mlflow.log_metrics(training_metrics)
            
            # Log and register model
            artifact_path = self.config.get('artifact_path', 'model')
            model_name = self.config.get('model_registry_name', 'power_demand_model')
            
            # Determine appropriate log_model flavor
            # We can log scikit-learn pipeline or standard sklearn models
            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path=artifact_path,
                registered_model_name=model_name
            )
            logger.info(f"Logged model and registered in MLflow registry under: {model_name}")
        except Exception as e:
            logger.error(f"Error logging training metrics: {e}")
            
    def load_model_from_registry(self, model_name: Optional[str] = None, 
                               version: Optional[Union[int, str]] = None, 
                               stage: Optional[str] = None):
        """Load model from MLflow Model Registry."""
        try:
            if model_name is None:
                model_name = self.config.get('model_registry_name', 'power_demand_model')
                
            if stage:
                model_uri = f"models:/{model_name}/{stage}"
            elif version:
                model_uri = f"models:/{model_name}/{version}"
            else:
                model_uri = f"models:/{model_name}/latest"
                
            model = mlflow.sklearn.load_model(model_uri)
            logger.info(f"Loaded model from MLflow registry: {model_uri}")
            return model
        except Exception as e:
            logger.error(f"Error loading model from MLflow registry: {e}")
            return None
            
    def get_latest_model_version(self, model_name: Optional[str] = None) -> Optional[str]:
        try:
            if model_name is None:
                model_name = self.config.get('model_registry_name', 'power_demand_model')
                
            client = mlflow.tracking.MlflowClient()
            latest_versions = client.get_latest_versions(model_name, stages=["None", "Staging", "Production"])
            if latest_versions:
                return latest_versions[0].version
            return None
        except Exception as e:
            logger.error(f"Error getting latest model version: {e}")
            return None
            
    def transition_model_stage(self, model_name: Optional[str] = None, 
                              version: Optional[str] = None, 
                              stage: str = "Production"):
        try:
            if model_name is None:
                model_name = self.config.get('model_registry_name', 'power_demand_model')
                
            if version is None:
                version = self.get_latest_model_version(model_name)
                
            if version:
                client = mlflow.tracking.MlflowClient()
                client.transition_model_version_stage(
                    name=model_name,
                    version=version,
                    stage=stage
                )
                logger.info(f"Transitioned model {model_name} version {version} to {stage}")
        except Exception as e:
            logger.error(f"Error transitioning model stage: {e}")
            
    def end_run(self):
        try:
            if mlflow.active_run():
                mlflow.end_run()
                logger.info("Ended MLflow run")
        except Exception as e:
            logger.warning(f"⚠️ Failed to end MLflow run: {e}")

def setup_mlflow_autolog():
    """Setup autologging for scikit-learn and lightgbm."""
    try:
        mlflow.sklearn.autolog()
        mlflow.lightgbm.autolog()
        logger.info("MLflow autologging enabled for scikit-learn and lightgbm")
    except Exception as e:
        logger.warning(f"Failed to enable autologging: {e}")
