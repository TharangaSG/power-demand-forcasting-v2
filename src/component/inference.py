from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.component.feature_group_config import TRANSFORMED_DATA_VIEW_METADATA, N_FEATURES
from src.component.feature_store_api import get_or_create_local_dataset_view
from src.component.model_registry_api import get_latest_model_from_registry
from src.logger import get_logger
from utils.processing_engine import resolve_processing_engine

logger = get_logger("component_inference")


def get_model_predictions(model, features: pd.DataFrame) -> pd.DataFrame:
    """Generate model predictions based on input features."""
    if features.empty:
        raise ValueError("Make sure your data pipeline is up and running before predicting.")

    predictions = model.predict(features)
    results = pd.DataFrame()
    results["sub_region_code"] = features["sub_region_code"].values
    results["predicted_demand"] = np.asarray(predictions).reshape(-1).round(0)
    return results


def _build_feature_frame(ts_data: pd.DataFrame, current_date: pd.Timestamp) -> pd.DataFrame:
    ts_data = ts_data.sort_values(by=["sub_region_code", "date"]).copy()

    counts = ts_data.groupby("sub_region_code").size()
    valid_regions = counts[counts >= N_FEATURES].index
    if len(valid_regions) == 0:
        logger.warning("No sub-regions have %s hours of history. Using bootstrap padding.", N_FEATURES)
        valid_regions = ts_data["sub_region_code"].unique()

    ts_data = ts_data[ts_data["sub_region_code"].isin(valid_regions)]
    location_ids = ts_data["sub_region_code"].unique()

    x = []
    temperature_values = []
    for location_id in location_ids:
        ts_data_i = ts_data.loc[ts_data.sub_region_code == location_id].sort_values(by=["date"])
        demands = ts_data_i["demand"].values[-N_FEATURES:]
        if len(demands) < N_FEATURES:
            demands = np.pad(demands, (N_FEATURES - len(demands), 0), mode="edge")
        x.append(demands)
        temperature_values.append(ts_data_i["temperature_2m"].iloc[-1] if not ts_data_i.empty else 20.0)

    features = pd.DataFrame(
        np.array(x, dtype=np.float32),
        columns=[f"demand_previous_{i+1}_hour" for i in reversed(range(N_FEATURES))],
    )
    features["temperature_2m"] = temperature_values
    features["date"] = current_date
    features["sub_region_code"] = location_ids
    return features.sort_values(by=["sub_region_code"]).reset_index(drop=True)


def load_batch_of_features_local(
    current_date: pd.Timestamp,
    processing_engine: str | None = None,
) -> pd.DataFrame:
    """Fetch batch features from local transformed data using pandas or PySpark when available."""
    current_date = pd.to_datetime(current_date, utc=True)
    fetch_data_to = current_date - timedelta(hours=1)
    fetch_data_from = current_date - timedelta(days=28)

    dataset_view = get_or_create_local_dataset_view(TRANSFORMED_DATA_VIEW_METADATA)
    ts_data = dataset_view.get_batch_data(
        start_time=fetch_data_from - timedelta(days=1),
        end_time=fetch_data_to + timedelta(days=1),
    )
    if ts_data.empty:
        return pd.DataFrame()

    ts_data["date"] = pd.to_datetime(ts_data["date"], utc=True)
    engine = resolve_processing_engine(processing_engine)

    if engine == "pyspark":
        try:
            from pyspark.sql import functions as F
            from utils.spark_session import get_or_create_spark_session, stop_spark_session

            spark = get_or_create_spark_session(app_name="PowerDemandInferenceFeatures")
            spark_df = spark.createDataFrame(ts_data)
            spark_df = (
                spark_df
                .filter((F.col("date") >= fetch_data_from) & (F.col("date") <= fetch_data_to))
                .orderBy("sub_region_code", "date")
            )
            ts_data = spark_df.toPandas()
            stop_spark_session(spark)
        except Exception as exc:
            logger.warning("PySpark feature preparation failed, falling back to pandas: %s", exc)
            ts_data = ts_data[ts_data["date"].between(fetch_data_from, fetch_data_to)]
    else:
        ts_data = ts_data[ts_data["date"].between(fetch_data_from, fetch_data_to)]

    if ts_data.empty:
        return pd.DataFrame()

    return _build_feature_frame(ts_data, current_date)


def load_model_for_inference(stage: str = "Production"):
    return get_latest_model_from_registry(model_name="power_demand_model", status=stage)


def load_predictions_local(from_date: datetime, to_date: datetime) -> pd.DataFrame:
    from src.component.feature_group_config import PREDICTIONS_DATA_VIEW_METADATA

    predictions_fv = get_or_create_local_dataset_view(PREDICTIONS_DATA_VIEW_METADATA)
    predictions = predictions_fv.get_batch_data(start_time=from_date, end_time=to_date)
    if predictions.empty:
        return predictions

    predictions["date"] = pd.to_datetime(predictions["date"], utc=True)
    from_date = pd.to_datetime(from_date, utc=True)
    to_date = pd.to_datetime(to_date, utc=True)
    predictions = predictions[predictions.date.between(from_date, to_date)]
    return predictions.sort_values(by=["date", "sub_region_code"]).reset_index(drop=True)


# Backward-compatible aliases.
load_batch_of_features_from_store = load_batch_of_features_local
load_model_from_registry = load_model_for_inference
load_predictions_from_store = load_predictions_local
