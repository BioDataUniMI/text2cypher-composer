"""The user's Neo4j connection, used by every Neo4j widget whose fields are left empty."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from .benchmark import app_home

FIELDS = ("uri", "username", "password", "database")

# A password the user chose not to store: it lasts until the app is closed.
_session: Dict[str, str] = {}


def _path() -> Path:
    return app_home() / "connection.json"


def _stored() -> Dict[str, str]:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
        return {k: v for k, v in data.items() if k in FIELDS and isinstance(v, str) and v}
    except (OSError, ValueError, AttributeError):
        return {}


def load() -> Dict[str, str]:
    stored = _stored()
    return {**stored, **_session} if stored else {}


def _same_uri(a: str, b: str) -> bool:
    return a.strip().rstrip("/") == b.strip().rstrip("/")


def save(values: Dict[str, Optional[str]], remember: bool) -> None:
    """Store the connection. A `None` password keeps the saved one, if it's for the same server and user."""
    new = {k: (values.get(k) or "") if k == "password" else (values.get(k) or "").strip() for k in FIELDS}
    if not new["uri"]:
        raise ValueError("Enter the database's address.")
    old = load()
    if values.get("password") is None and _same_uri(old.get("uri", ""), new["uri"]) and old.get("username", "") == new["username"]:
        new["password"] = old.get("password", "")
    password = "" if remember else new.pop("password")
    _session.clear()
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.unlink(missing_ok=True)
    # readable by its owner only from the moment it exists
    with os.fdopen(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        json.dump(new, f, indent=2)
    partial.replace(path)
    if password:
        _session["password"] = password


def forget() -> None:
    _session.clear()
    _path().unlink(missing_ok=True)


def describe() -> Dict[str, Any]:
    """What the interface may know: everything but the password."""
    saved = load()
    return {
        **{k: saved.get(k, "") for k in FIELDS if k != "password"},
        "has_password": "password" in saved,
        "remember": "password" not in _session,
    }


def fill(params: Dict[str, Any]) -> Dict[str, Any]:
    """A widget's settings, with the saved connection in place of the empty ones.

    Nothing is taken from it if the widget has another address: a pipeline received from
    someone else must not be able to send the saved password to their server.
    """
    saved = load()
    own = {k: v for k, v in params.items() if v not in (None, "")}
    if not saved or not _same_uri(str(own.get("uri", saved["uri"])), saved["uri"]):
        return params
    if own.get("username", saved.get("username")) != saved.get("username"):
        saved.pop("password", None)  # it's another user's
    return {**params, **saved, **own}
