from __future__ import annotations

from datetime import datetime

import pandas as pd

from src.component.data_info import load_full_data
from src.component.feature_group_config import TRANSFORMED_DATASET_METADATA
from src.component.feature_store_api import get_or_create_local_dataset
from src.logger import get_logger

logger = get_logger("backfill_local_dataset")


def get_historical_demand_values() -> pd.DataFrame:
    now = datetime.now()
    start = datetime(2023, 1, 1)
    end = datetime(now.year, now.month, now.day)
    logger.info("Loading historical demand values from %s to %s", start, end)
    return load_full_data(start, end)


def run():
    electricity_demand_data = get_historical_demand_values()
    if electricity_demand_data.empty:
        logger.warning("No historical demand values available for backfill.")
        return

    electricity_demand_data['date'] = pd.to_datetime(electricity_demand_data['date'], utc=True)
    electricity_demand_data['seconds'] = electricity_demand_data['date'].astype('int64') // 10**6

    feature_group = get_or_create_local_dataset(TRANSFORMED_DATASET_METADATA)
    logger.info("Backfilling local transformed storage...")
    feature_group.insert(electricity_demand_data)


if __name__ == '__main__':
    run()
