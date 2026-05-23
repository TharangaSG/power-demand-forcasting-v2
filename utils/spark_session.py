from __future__ import annotations

from typing import Optional

from src.logger import get_logger

logger = get_logger("spark_session")


def get_or_create_spark_session(app_name: str = "PowerDemandForecasting", master: str = "local[*]"):
    try:
        from pyspark.sql import SparkSession
    except ImportError as exc:
        raise RuntimeError("PySpark is not installed in this environment.") from exc

    builder = (
        SparkSession.builder
        .appName(app_name)
        .master(master)
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.execution.arrow.pyspark.fallback.enabled", "true")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.parquet.compression.codec", "snappy")
    )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    logger.info("SparkSession ready: %s", app_name)
    return spark


def stop_spark_session(spark: Optional[object]) -> None:
    if spark is None:
        return
    try:
        spark.stop()
        logger.info("SparkSession stopped.")
    except Exception as exc:
        logger.warning("Failed to stop SparkSession cleanly: %s", exc)
