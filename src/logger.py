import os
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Parent of parent is project root, and logs_dir is under project root
PROJECT_ROOT = Path(__file__).parent.resolve().parent
LOG_DIR = PROJECT_ROOT / 'logs'
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE_PATH = LOG_DIR / 'pipeline.log'

def get_logger(name: str = 'dataflow') -> logging.Logger:
    """
    Returns a configured production-ready logger.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Avoid duplicating handlers if logger is already configured
    if not logger.handlers:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s'
        )
        
        # Console Handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # Rotating File Handler (10MB max size, 5 backup files)
        try:
            file_handler = RotatingFileHandler(
                LOG_FILE_PATH, maxBytes=10 * 1024 * 1024, backupCount=5
            )
            file_handler.setLevel(logging.INFO)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except Exception as e:
            # Fallback if file handler fails (e.g. read-only filesystem)
            print(f"Warning: Could not configure file logging handler: {e}")
            
    return logger