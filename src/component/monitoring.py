from __future__ import annotations

from datetime import datetime, timedelta, timezone
from argparse import ArgumentParser

import pandas as pd

from src.component.feature_store_api import get_or_create_local_dataset
from src.component.feature_group_config import TRANSFORMED_DATASET_METADATA, PREDICTIONS_DATASET_METADATA
from src.logger import get_logger

logger = get_logger("monitoring")


def load_predictions_and_actual_values_local(from_date: datetime, to_date: datetime) -> pd.DataFrame:
    from_date = from_date.astimezone(timezone.utc)
    to_date = to_date.astimezone(timezone.utc)

    predictions_fg = get_or_create_local_dataset(PREDICTIONS_DATASET_METADATA)
    actuals_fg = get_or_create_local_dataset(TRANSFORMED_DATASET_METADATA)

    predictions = predictions_fg.get_batch_data(start_time=from_date, end_time=to_date)
    actuals = actuals_fg.get_batch_data(
        start_time=from_date - timedelta(days=1),
        end_time=to_date + timedelta(days=1),
    )

    if predictions.empty or actuals.empty:
        return pd.DataFrame()

    actuals = actuals[["sub_region_code", "date", "demand"]].copy()
    monitoring_df = predictions.merge(
        actuals,
        on=["sub_region_code", "date"],
        how="left",
        suffixes=("", "_actual"),
    )
    monitoring_df.rename(columns={"demand": "actual_demand"}, inplace=True)
    return monitoring_df.sort_values(by=["date", "sub_region_code"]).reset_index(drop=True)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--from_date', type=lambda s: datetime.strptime(s, '%Y-%m-%d %H:%M:%S'))
    parser.add_argument('--to_date', type=lambda s: datetime.strptime(s, '%Y-%m-%d %H:%M:%S'))
    args = parser.parse_args()
    print(load_predictions_and_actual_values_local(args.from_date, args.to_date).head())


load_predictions_and_actual_values_from_store = load_predictions_and_actual_values_local
