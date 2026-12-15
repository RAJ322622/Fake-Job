
import json
import hashlib
import hmac
import os
import re
from pathlib import Path

# Store users.json in the main project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
USERS_FILE = PROJECT_ROOT / "users.json"


def load_users():
    """Load registered users from users.json."""
    if not USERS_FILE.exists():
        USERS_FILE.write_text("{}", encoding="utf-8")

    try:
        with USERS_FILE.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_users(users):
    """Save accounts safely using an atomic file replacement."""
    temp_file = USERS_FILE.with_suffix(".tmp")

    with temp_file.open("w", encoding="utf-8") as file:
        json.dump(users, file, indent=4, ensure_ascii=False)

    os.replace(temp_file, USERS_FILE)


def hash_password(password, salt=None):
    """Hash a password using PBKDF2-HMAC-SHA256."""
    salt = salt or os.urandom(16).hex()
    password_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        300_000
    ).hex()

    return salt, password_hash


def create_account(name, email, password):
    """Register a new Gmail account."""
    name = name.strip()
    email = email.strip().lower()

    if not name:
        return False, "Please enter your full name."

    if not re.fullmatch(r"[A-Za-z0-9._%+-]+@gmail\.com", email):
        return False, "Please enter a valid Gmail address ending in @gmail.com."

    if len(password) < 8:
        return False, "Password must contain at least 8 characters."

    users = load_users()

    if email in users:
        return False, "This Gmail address is already registered. Please log in."

    salt, password_hash = hash_password(password)

    users[email] = {
        "name": name,
        "email": email,
        "salt": salt,
        "password_hash": password_hash
    }

    save_users(users)
    return True, "Account created successfully. Please log in."


def verify_login(email, password):
    """Verify login credentials against users.json."""
    email = email.strip().lower()
    users = load_users()

    account = users.get(email)

    if not account:
        return False, None

    salt = account.get("salt", "")
    stored_hash = account.get("password_hash", "")

    if not salt or not stored_hash:
        return False, None

    _, entered_hash = hash_password(password, salt)

    if hmac.compare_digest(entered_hash, stored_hash):
        return True, account.get("name", "User")

    return False, None
