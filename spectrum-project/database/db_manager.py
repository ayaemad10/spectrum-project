"""database/db_manager.py - SQLite connection management."""
import sqlite3
import os

DB_PATH = os.getenv("DATABASE_PATH", "spectrum.db")

def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn

def close_connection(conn):
    try: conn.close()
    except Exception: pass

def check_database_health():
    try:
        conn = get_connection()
        count = conn.execute("SELECT COUNT(*) FROM signals").fetchone()[0]
        size = os.path.getsize(DB_PATH) if os.path.exists(DB_PATH) else 0
        conn.close()
        return {"status": "healthy", "path": DB_PATH,
                "size_mb": round(size/(1024*1024), 3), "signal_count": count}
    except Exception as e:
        return {"status": "error", "error": str(e)}

def init_database():
    from database.models import create_all_tables
    create_all_tables()
    from database.crud import initialize_default_settings
    initialize_default_settings()
