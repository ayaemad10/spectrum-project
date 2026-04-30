"""security/key_manager.py - Manage and rotate encryption keys."""
import os
import json
from pathlib import Path
from cryptography.fernet import Fernet
from utils.logger import get_logger

logger = get_logger("security.key_manager")

KEY_FILE = Path("data/security/keys.json")


def get_or_create_key(key_name: str = "primary") -> bytes:
    """Load or generate a Fernet key by name."""
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    keys = {}
    if KEY_FILE.exists():
        with open(KEY_FILE) as f:
            keys = json.load(f)
    if key_name not in keys:
        keys[key_name] = Fernet.generate_key().decode()
        with open(KEY_FILE, "w") as f:
            json.dump(keys, f)
        logger.info(f"Generated new key: {key_name}")
    return keys[key_name].encode()
