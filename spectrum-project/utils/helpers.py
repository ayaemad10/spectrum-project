"""utils/helpers.py - General utility functions."""
import json
import hashlib
from datetime import datetime


def now_iso() -> str:
    return datetime.now().isoformat()


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def safe_json(obj) -> str:
    """Serialize obj to JSON safely, converting non-serializable types."""
    def default(o):
        if hasattr(o, "isoformat"):
            return o.isoformat()
        return str(o)
    return json.dumps(obj, default=default)


def clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def label_to_emoji(label: str) -> str:
    return {"Normal": "✅", "Jamming": "🔴", "Drone": "🚁"}.get(label, "❓")


def confidence_to_level(conf: float) -> str:
    if conf >= 0.95:
        return "Very High"
    elif conf >= 0.85:
        return "High"
    elif conf >= 0.70:
        return "Medium"
    else:
        return "Low"
