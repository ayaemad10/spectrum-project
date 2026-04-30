"""
database/crud.py
----------------
Complete CRUD operations for all tables.
"""

import sqlite3
from datetime import datetime
from typing import Optional, List

DB_PATH = "spectrum.db"


def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def save_prediction(label, confidence, frequency=None, snr=None,
                    source="SDR", inference_time_ms=None, model_version="v2.0"):
    conn = _conn()
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO signals (timestamp, label, confidence, frequency, snr, source, inference_time_ms, model_version) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(), label, confidence, frequency, snr, source, inference_time_ms, model_version),
        )
        conn.commit()
        return cur.lastrowid
    except Exception as e:
        conn.rollback()
        return -1
    finally:
        conn.close()


def get_signals(limit=100, offset=0, label=None):
    conn = _conn()
    try:
        if label:
            rows = conn.execute(
                "SELECT * FROM signals WHERE label = ? ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                (label, limit, offset)).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM signals ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                (limit, offset)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_statistics():
    conn = _conn()
    try:
        total = conn.execute("SELECT COUNT(*) FROM signals").fetchone()[0]
        label_rows = conn.execute("SELECT label, COUNT(*) FROM signals GROUP BY label").fetchall()
        label_counts = {r[0]: r[1] for r in label_rows}
        alert_count = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
        threshold_row = conn.execute("SELECT value FROM settings WHERE key = 'alert_threshold'").fetchone()
        threshold = float(threshold_row[0]) if threshold_row else 0.75
        report_count = conn.execute("SELECT COUNT(*) FROM reports").fetchone()[0]
        return {"total_signals": total, "label_counts": label_counts,
                "alert_count": alert_count, "alert_threshold": threshold, "report_count": report_count}
    finally:
        conn.close()


def save_alert(signal_id, alert_type, location):
    try:
        from database.encrypted_fields import encrypt
        loc_enc = encrypt(location)
    except Exception:
        loc_enc = location
    conn = _conn()
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO alerts (signal_id, timestamp, alert_type, status, location) VALUES (?, ?, ?, ?, ?)",
            (signal_id, datetime.now().isoformat(), alert_type, "sent", loc_enc))
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_alerts_db(limit=100):
    try:
        from database.encrypted_fields import decrypt
    except Exception:
        decrypt = lambda x: x
    conn = _conn()
    try:
        rows = conn.execute(
            "SELECT a.*, s.label, s.confidence FROM alerts a JOIN signals s ON a.signal_id = s.id ORDER BY a.timestamp DESC LIMIT ?",
            (limit,)).fetchall()
        results = []
        for r in rows:
            d = dict(r)
            try:
                d["location"] = decrypt(d["location"])
            except Exception:
                pass
            results.append(d)
        return results
    finally:
        conn.close()


def save_report(signal_id, content, generated_by="SpectrumAgent"):
    try:
        from database.encrypted_fields import encrypt
        content_enc = encrypt(content)
    except Exception:
        content_enc = content
    conn = _conn()
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO reports (signal_id, timestamp, content, generated_by) VALUES (?, ?, ?, ?)",
            (signal_id, datetime.now().isoformat(), content_enc, generated_by))
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_report_by_signal(signal_id):
    try:
        from database.encrypted_fields import decrypt
    except Exception:
        decrypt = lambda x: x
    conn = _conn()
    try:
        row = conn.execute(
            "SELECT * FROM reports WHERE signal_id = ? ORDER BY timestamp DESC LIMIT 1",
            (signal_id,)).fetchone()
        if not row:
            return None
        d = dict(row)
        try:
            d["content"] = decrypt(d["content"])
        except Exception:
            pass
        return d
    finally:
        conn.close()


def save_chat_message(session_id, user_query, agent_response):
    conn = _conn()
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO chat_history (session_id, user_query, agent_response, timestamp) VALUES (?, ?, ?, ?)",
            (session_id, user_query, agent_response, datetime.now().isoformat()))
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def get_alert_threshold():
    conn = _conn()
    try:
        row = conn.execute("SELECT value FROM settings WHERE key = 'alert_threshold'").fetchone()
        return float(row[0]) if row else 0.75
    finally:
        conn.close()


def initialize_default_settings():
    defaults = [
        ("gain", "40", "SDR gain dB"),
        ("sample_rate", "2.4e6", "Sample rate Hz"),
        ("center_frequency", "433.0", "Center freq MHz"),
        ("fft_size", "1024", "FFT window size"),
        ("alert_threshold", "0.75", "Min confidence for alert"),
        ("model_version", "v2.0", "AI model version"),
        ("scan_interval", "5", "Seconds between scans"),
    ]
    conn = _conn()
    try:
        for key, value, desc in defaults:
            conn.execute(
                "INSERT OR IGNORE INTO settings (key, value, description, updated_at) VALUES (?, ?, ?, ?)",
                (key, value, desc, datetime.now().isoformat()))
        conn.commit()
    finally:
        conn.close()
