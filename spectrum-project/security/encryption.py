"""security/encryption.py - Fernet encryption utilities."""
import os
import base64
from cryptography.fernet import Fernet
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

_RAW = os.getenv("ENCRYPTION_KEY", "spectrum-itc-egypt-2024-secure")
_SALT = b"spectrum-salt-2024-itc"

def _make_key():
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=_SALT, iterations=100_000)
    return base64.urlsafe_b64encode(kdf.derive(_RAW.encode()))

_CIPHER = Fernet(_make_key())

def encrypt(value: str) -> str:
    return _CIPHER.encrypt(value.encode()).decode() if value else value

def decrypt(value: str) -> str:
    try:
        return _CIPHER.decrypt(value.encode()).decode() if value else value
    except Exception:
        return value
