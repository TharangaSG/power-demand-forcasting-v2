#!/usr/bin/env python3
"""
Database Manager with RDS → SQLite Fallback for Power Demand Predictions
Provides unified interface for both production (RDS PostgreSQL) and local development (SQLite)
"""

import os
import logging
import sqlite3
import psycopg2
from typing import Optional, Any, Tuple
from pathlib import Path

logger = logging.getLogger(__name__)

class DatabaseManager:
    """
    Unified database manager with automatic RDS -> SQLite fallback
    """
    
    def __init__(
        self,
        rds_host: Optional[str] = None,
        rds_port: int = 5432,
        rds_database: Optional[str] = None,
        rds_user: Optional[str] = None,
        rds_password: Optional[str] = None,
        sqlite_path: Optional[str] = None,
        force_sqlite: bool = False,
        use_sqlite_fallback: bool = True
    ):
        self.rds_host = rds_host
        self.rds_port = rds_port
        self.rds_database = rds_database
        self.rds_user = rds_user
        self.rds_password = rds_password
        self.force_sqlite = force_sqlite
        self.use_sqlite_fallback = use_sqlite_fallback
        
        if sqlite_path is None:
            # Under target project root, create data/local.db
            project_root = Path(__file__).parent.parent
            sqlite_dir = project_root / "data"
            sqlite_dir.mkdir(exist_ok=True)
            self.sqlite_path = str(sqlite_dir / "local.db")
        else:
            self.sqlite_path = sqlite_path
            
        self.conn = None
        self.db_type = None  # 'rds' or 'sqlite'
        self._connect()
        
    def _connect(self):
        """Establish database connection with automatic fallback"""
        if self.force_sqlite:
            logger.info("🔧 Force SQLite mode enabled")
            self._connect_sqlite()
            return
            
        # Try RDS first
        if all([self.rds_host, self.rds_database, self.rds_user, self.rds_password]) and not self.rds_host.startswith('${'):
            try:
                logger.info(f"🔄 Attempting RDS connection: {self.rds_host}:{self.rds_port}/{self.rds_database}")
                self.conn = psycopg2.connect(
                    host=self.rds_host,
                    port=self.rds_port,
                    database=self.rds_database,
                    user=self.rds_user,
                    password=self.rds_password,
                    connect_timeout=5
                )
                self.conn.autocommit = True
                self.db_type = 'rds'
                logger.info(f"✅ Connected to RDS: {self.rds_host}/{self.rds_database}")
                self._create_tables()
                return
            except Exception as e:
                logger.error(f"❌ RDS connection failed: {str(e)}")
                if not self.use_sqlite_fallback:
                    logger.warning("🚫 SQLite fallback is DISABLED. Gracefully degraded (no DB actions).")
                    self.conn = None
                    self.db_type = 'none'
                    return
                logger.warning("🔄 Falling back to SQLite for local development...")
        else:
            logger.info("ℹ️ RDS credentials not fully configured or are placeholders.")
            if not self.use_sqlite_fallback:
                self.conn = None
                self.db_type = 'none'
                return
            logger.info("🔄 Using SQLite for local development...")
            
        self._connect_sqlite()
        
    def _connect_sqlite(self):
        try:
            logger.info(f"📂 Connecting to SQLite: {self.sqlite_path}")
            self.conn = sqlite3.connect(
                self.sqlite_path,
                check_same_thread=False,
                timeout=10.0
            )
            self.conn.row_factory = sqlite3.Row
            self.db_type = 'sqlite'
            logger.info(f"✅ Connected to SQLite: {self.sqlite_path}")
            self._create_tables()
        except Exception as e:
            logger.error(f"❌ SQLite connection failed: {str(e)}")
            raise
            
    def _create_tables(self):
        """Create database tables based on database type"""
        logger.info(f"🔧 Creating tables for database type: {self.db_type} (if not exist)...")
        cursor = self.conn.cursor()
        
        if self.db_type == 'sqlite':
            # SQLite specific schema
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS power_demand_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    predicted_at TIMESTAMP NOT NULL,
                    sub_region_code INTEGER NOT NULL,
                    predicted_demand REAL NOT NULL,
                    actual_demand REAL,
                    temperature_2m REAL,
                    model_version TEXT,
                    error REAL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS prediction_metrics_hourly (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    hour_timestamp TIMESTAMP NOT NULL UNIQUE,
                    total_predictions INTEGER,
                    avg_error_mae REAL,
                    high_error_count INTEGER
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS high_error_alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    detected_at TIMESTAMP NOT NULL,
                    sub_region_code INTEGER NOT NULL,
                    prediction_error REAL NOT NULL,
                    threshold REAL NOT NULL
                )
            """)
        else:
            # PostgreSQL specific schema
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS power_demand_predictions (
                    id SERIAL PRIMARY KEY,
                    predicted_at TIMESTAMP NOT NULL,
                    sub_region_code INTEGER NOT NULL,
                    predicted_demand REAL NOT NULL,
                    actual_demand REAL,
                    temperature_2m REAL,
                    model_version TEXT,
                    error REAL
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS prediction_metrics_hourly (
                    id SERIAL PRIMARY KEY,
                    hour_timestamp TIMESTAMP NOT NULL UNIQUE,
                    total_predictions INTEGER,
                    avg_error_mae REAL,
                    high_error_count INTEGER
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS high_error_alerts (
                    id SERIAL PRIMARY KEY,
                    detected_at TIMESTAMP NOT NULL,
                    sub_region_code INTEGER NOT NULL,
                    prediction_error REAL NOT NULL,
                    threshold REAL NOT NULL
                )
            """)
            
        if self.db_type == 'sqlite':
            self.conn.commit()
        logger.info("✅ Database tables initialized successfully")
        
    def execute(self, query: str, params: Optional[Tuple] = None) -> Any:
        if self.db_type == 'none' or self.conn is None:
            return None
        try:
            cursor = self.conn.cursor()
            # Convert %s placeholders to ? placeholders for SQLite
            if self.db_type == 'sqlite':
                query = query.replace('%s', '?')
                
            if params:
                cursor.execute(query, params)
            else:
                cursor.execute(query)
                
            if self.db_type == 'sqlite':
                self.conn.commit()
            return cursor
        except Exception as e:
            logger.error(f"❌ Query execution failed: {str(e)}")
            raise
            
    def fetchone(self, query: str, params: Optional[Tuple] = None) -> Optional[Any]:
        cursor = self.execute(query, params)
        if cursor is None:
            return None
        return cursor.fetchone()
        
    def fetchall(self, query: str, params: Optional[Tuple] = None) -> list:
        cursor = self.execute(query, params)
        if cursor is None:
            return []
        return cursor.fetchall()
        
    def is_connected(self) -> bool:
        try:
            if self.conn is None:
                return False
            if self.db_type == 'rds':
                return not self.conn.closed
            else:
                cursor = self.conn.cursor()
                cursor.execute("SELECT 1")
                return True
        except Exception:
            return False
            
    def reconnect(self):
        logger.warning("Reconnecting to database...")
        if self.conn:
            try:
                self.conn.close()
            except Exception:
                pass
        self._connect()
        
    def ensure_connection(self):
        if not self.is_connected():
            self.reconnect()
            
    def close(self):
        if self.conn:
            try:
                self.conn.close()
                logger.info(f"✅ {self.db_type.upper()} connection closed")
            except Exception as e:
                logger.error(f"Error closing connection: {e}")
                
    def get_db_type(self) -> str:
        return self.db_type
        
    def __enter__(self):
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

def create_db_manager() -> DatabaseManager:
    """Helper factory using configuration."""
    from utils.config import get_db_config
    db_config = get_db_config()
    rds_conf = db_config.get('rds', {})
    
    return DatabaseManager(
        rds_host=rds_conf.get('host'),
        rds_port=int(rds_conf.get('port', 5432)),
        rds_database=rds_conf.get('database'),
        rds_user=rds_conf.get('username'),
        rds_password=rds_conf.get('password'),
        sqlite_path=db_config.get('sqlite_path'),
        use_sqlite_fallback=db_config.get('use_sqlite_fallback', True)
    )
