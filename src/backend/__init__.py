"""Structured backend layer for ChipGuard AI (Firebase Firestore + local fallback)."""

from .firebase_client import get_firestore_client, is_firebase_configured
from .repository import (
    BackendRepository,
    FirestoreRepository,
    LocalFallbackRepository,
    get_repository,
)
from .service import ChipGuardBackendService

__all__ = [
    "BackendRepository",
    "ChipGuardBackendService",
    "FirestoreRepository",
    "LocalFallbackRepository",
    "get_firestore_client",
    "get_repository",
    "is_firebase_configured",
]
