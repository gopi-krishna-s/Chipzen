"""Lazy Firebase Admin SDK client initialization with safe offline fallback."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any


def is_firebase_configured() -> bool:
    """Return True when Firebase Admin credentials are configured in the environment."""
    cred_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if cred_path and Path(cred_path).is_file():
        return True
    # Also allow Application Default Credentials when FIREBASE_USE_ADC=1
    return os.environ.get("FIREBASE_USE_ADC", "").strip() == "1"


@lru_cache(maxsize=1)
def get_firestore_client() -> Any | None:
    """Initialize and return a Firestore Admin client, or ``None`` if offline/unconfigured.

    Never raises when ``firebase-admin`` is not installed or credentials are absent,
    so the hackathon demo always falls back cleanly to local CSV/JSON storage.
    """
    if not is_firebase_configured():
        return None

    try:
        import firebase_admin  # type: ignore
        from firebase_admin import credentials, firestore  # type: ignore
    except ImportError:
        return None

    if not firebase_admin._apps:
        cred_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
        project_id = os.environ.get("FIREBASE_PROJECT_ID", "").strip() or None
        options = {"projectId": project_id} if project_id else None

        if cred_path and Path(cred_path).is_file():
            cred = credentials.Certificate(cred_path)
            firebase_admin.initialize_app(cred, options=options)
        else:
            firebase_admin.initialize_app(options=options)

    return firestore.client()
