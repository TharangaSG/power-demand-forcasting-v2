from pathlib import Path

PARENT_DIR = Path(__file__).parent.resolve().parent
DATA_DIR = PARENT_DIR / 'data'
RAW_DATA_electricity_DIR = DATA_DIR / 'raw' / 'electricity_raw_data'
RAW_DATA_weather_DIR = DATA_DIR / 'raw' / 'weather_raw_data'
TRANSFORMED_DATA_DIR = DATA_DIR / 'transformed'
DATA_CACHE_DIR = DATA_DIR / 'cache'

MODELS_DIR = PARENT_DIR / 'models'
Encoder_DIR = PARENT_DIR / 'encoder'
ARTIFACTS_DIR = PARENT_DIR / 'artifacts'
REPORTS_DIR = PARENT_DIR / 'reports'
LOGS_DIR = PARENT_DIR / 'logs'

# Ensure directories exist safely
for directory in [
    DATA_DIR, 
    RAW_DATA_electricity_DIR, 
    RAW_DATA_weather_DIR, 
    TRANSFORMED_DATA_DIR, 
    MODELS_DIR, 
    Encoder_DIR, 
    DATA_CACHE_DIR,
    ARTIFACTS_DIR,
    REPORTS_DIR,
    LOGS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)