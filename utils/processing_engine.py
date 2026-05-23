from __future__ import annotations

from src.logger import get_logger

logger = get_logger("processing_engine")


def is_pyspark_available() -> bool:
    try:
        import pyspark  # noqa: F401
        return True
    except ImportError:
        return False


def resolve_processing_engine(preferred: str | None = None) -> str:
    """Choose the processing engine, preferring PySpark only when available."""
    requested = (preferred or "auto").strip().lower()

    if requested == "pyspark":
        if is_pyspark_available():
            return "pyspark"
        logger.warning("PySpark requested but not installed. Falling back to pandas.")
        return "pandas"

    if requested in {"auto", "default"}:
        if is_pyspark_available():
            logger.info("PySpark detected. Using PySpark for data processing.")
            return "pyspark"
        logger.info("PySpark not available. Using pandas for data processing.")
        return "pandas"

    if requested != "pandas":
        logger.warning("Unknown processing engine '%s'. Falling back to pandas.", requested)

    return "pandas"
