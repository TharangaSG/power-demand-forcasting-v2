from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import pandas as pd

from src.logger import get_logger
from src.paths import TRANSFORMED_DATA_DIR
from utils.db_manager import create_db_manager

logger = get_logger("local_data_access")


@dataclass
class FeatureGroupConfig:
    name: str
    version: int
    description: str
    primary_key: List[str]
    event_time: str
    online_enabled: Optional[bool] = False


@dataclass
class FeatureViewConfig:
    name: str
    version: int
    feature_group: FeatureGroupConfig


def _read_transformed_data() -> pd.DataFrame:
    input_file = TRANSFORMED_DATA_DIR / "electricity_demand.parquet"
    if not input_file.exists():
        return pd.DataFrame(columns=["date", "demand", "sub_region_code", "temperature_2m", "seconds"])
    df = pd.read_parquet(input_file)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], utc=True)
    return df


def _write_transformed_data(df: pd.DataFrame) -> None:
    output_file = TRANSFORMED_DATA_DIR / "electricity_demand.parquet"
    df = df.copy()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], utc=True)
    df.sort_values(by=["sub_region_code", "date"], inplace=True)
    df.to_parquet(output_file, index=False)


def _read_predictions_table() -> pd.DataFrame:
    db = create_db_manager()
    try:
        rows = db.fetchall(
            """
            SELECT predicted_at AS date, sub_region_code, predicted_demand, temperature_2m, model_version
            FROM power_demand_predictions
            ORDER BY predicted_at, sub_region_code
            """
        )
        if not rows:
            return pd.DataFrame(columns=["date", "sub_region_code", "predicted_demand", "temperature_2m", "model_version"])
        df = pd.DataFrame([dict(row) for row in rows])
        df["date"] = pd.to_datetime(df["date"], utc=True)
        return df
    finally:
        db.close()


class LocalDataset:
    def __init__(self, metadata: FeatureGroupConfig):
        self.metadata = metadata

    def get_batch_data(self, start_time=None, end_time=None) -> pd.DataFrame:
        if "prediction" in self.metadata.name:
            df = _read_predictions_table()
        else:
            df = _read_transformed_data()

        if df.empty or self.metadata.event_time not in df.columns:
            return df

        event_col = self.metadata.event_time
        if start_time is not None:
            df = df[df[event_col] >= pd.to_datetime(start_time, utc=True)]
        if end_time is not None:
            df = df[df[event_col] <= pd.to_datetime(end_time, utc=True)]
        return df.reset_index(drop=True)

    def insert(self, df: pd.DataFrame, write_options=None) -> None:
        if "prediction" in self.metadata.name:
            _insert_predictions(df)
            return

        existing = _read_transformed_data()
        merged = pd.concat([existing, df], ignore_index=True)
        merged.drop_duplicates(subset=self.metadata.primary_key, keep="last", inplace=True)
        _write_transformed_data(merged)
        logger.info("Updated local transformed parquet with %s rows.", len(df))


class LocalDatasetView:
    def __init__(self, metadata: FeatureViewConfig):
        self.metadata = metadata
        self.feature_group = LocalDataset(metadata.feature_group)

    def get_batch_data(self, start_time=None, end_time=None) -> pd.DataFrame:
        return self.feature_group.get_batch_data(start_time=start_time, end_time=end_time)


class LocalDataStore:
    def get_feature_group(self, name: str, version: Optional[int] = None) -> LocalDataset:
        metadata = FeatureGroupConfig(
            name=name,
            version=version or 1,
            description=f"Local dataset for {name}",
            primary_key=["sub_region_code", "date"],
            event_time="date",
        )
        return LocalDataset(metadata)

    def get_or_create_feature_group(self, **kwargs) -> LocalDataset:
        metadata = FeatureGroupConfig(**kwargs)
        return LocalDataset(metadata)

    def get_feature_view(self, name: str, version: Optional[int] = None) -> LocalDatasetView:
        metadata = FeatureViewConfig(
            name=name,
            version=version or 1,
            feature_group=FeatureGroupConfig(
                name=name,
                version=version or 1,
                description=f"Local dataset view backing dataset for {name}",
                primary_key=["sub_region_code", "date"],
                event_time="date",
            ),
        )
        return LocalDatasetView(metadata)

    def create_feature_view(self, name: str, version: int, query=None) -> LocalDatasetView:
        logger.info("Local dataset view '%s' v%s is available without remote registration.", name, version)
        return self.get_feature_view(name=name, version=version)


def _insert_predictions(df: pd.DataFrame) -> None:
    db = create_db_manager()
    try:
        for _, row in df.iterrows():
            prediction_time = row.get("date", row.get("predicted_at"))
            db.execute(
                """
                INSERT INTO power_demand_predictions
                (predicted_at, sub_region_code, predicted_demand, actual_demand, temperature_2m, model_version, error)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    pd.to_datetime(prediction_time, utc=True).isoformat() if prediction_time is not None else None,
                    int(row["sub_region_code"]),
                    float(row["predicted_demand"]),
                    float(row["actual_demand"]) if pd.notna(row.get("actual_demand")) else None,
                    float(row["temperature_2m"]) if pd.notna(row.get("temperature_2m")) else None,
                    str(row.get("model_version", "local")),
                    float(row["error"]) if pd.notna(row.get("error")) else None,
                ),
            )
    finally:
        db.close()


def get_local_data_store() -> LocalDataStore:
    return LocalDataStore()


def get_local_dataset(name: str, version: Optional[int] = 1) -> LocalDataset:
    return get_local_data_store().get_feature_group(name=name, version=version)


def get_or_create_local_dataset(feature_group_metadata: FeatureGroupConfig) -> LocalDataset:
    return LocalDataset(feature_group_metadata)


def get_or_create_local_dataset_view(feature_view_metadata: FeatureViewConfig) -> LocalDatasetView:
    return LocalDatasetView(feature_view_metadata)


# Backward-compatible aliases.
LocalFeatureGroup = LocalDataset
LocalFeatureView = LocalDatasetView
LocalFeatureStore = LocalDataStore
get_feature_store = get_local_data_store
get_feature_group = get_local_dataset
get_or_create_feature_group = get_or_create_local_dataset
get_or_create_feature_view = get_or_create_local_dataset_view
