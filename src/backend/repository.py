"""Repository abstraction supporting Cloud Firestore and local JSON fallback."""

from __future__ import annotations

import json
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from .. import config
from .firebase_client import get_firestore_client
from .schemas import ALERT_STATUSES, utc_now_iso

LOCAL_STORE_DIR = config.DATA_DIR / "store"


class BackendRepository(ABC):
    """Contract for persisting ChipGuard AI fleet snapshots, predictions, sims, and alerts."""

    mode: str = "abstract"

    @abstractmethod
    def upsert_chip_snapshot(self, chip_id: str, data: dict[str, Any]) -> None: ...

    @abstractmethod
    def list_chip_snapshots(self) -> list[dict[str, Any]]: ...

    @abstractmethod
    def save_prediction(self, record: dict[str, Any]) -> str: ...

    @abstractmethod
    def save_what_if(self, record: dict[str, Any]) -> str: ...

    @abstractmethod
    def list_what_if(self, limit: int = 20) -> list[dict[str, Any]]: ...

    @abstractmethod
    def upsert_alert(self, alert_id: str, record: dict[str, Any]) -> None: ...

    @abstractmethod
    def list_alerts(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]: ...

    @abstractmethod
    def update_alert_status(self, alert_id: str, status: str) -> None: ...

    @abstractmethod
    def save_model_report(self, report_id: str, data: dict[str, Any]) -> None: ...

    @abstractmethod
    def save_remediation(self, record: dict[str, Any]) -> str: ...

    @abstractmethod
    def list_remediations(self, limit: int = 50) -> list[dict[str, Any]]: ...


class LocalFallbackRepository(BackendRepository):
    """Lightweight JSON-file store used automatically when Firebase is not configured."""

    mode = "local_fallback"

    def __init__(self, store_dir: Path = LOCAL_STORE_DIR) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)

    def _read_collection(self, name: str) -> dict[str, dict[str, Any]]:
        path = self.store_dir / f"{name}.json"
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_collection(self, name: str, payload: dict[str, dict[str, Any]]) -> None:
        path = self.store_dir / f"{name}.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def upsert_chip_snapshot(self, chip_id: str, data: dict[str, Any]) -> None:
        items = self._read_collection("chips")
        items[chip_id] = dict(data)
        self._write_collection("chips", items)

    def list_chip_snapshots(self) -> list[dict[str, Any]]:
        items = self._read_collection("chips")
        return [items[k] for k in sorted(items)]

    def save_prediction(self, record: dict[str, Any]) -> str:
        doc_id = f"pred-{uuid.uuid4().hex[:10]}"
        items = self._read_collection("predictions")
        items[doc_id] = {"id": doc_id, **record}
        self._write_collection("predictions", items)
        return doc_id

    def save_what_if(self, record: dict[str, Any]) -> str:
        doc_id = f"sim-{uuid.uuid4().hex[:10]}"
        items = self._read_collection("what_if_simulations")
        items[doc_id] = {"id": doc_id, **record}
        self._write_collection("what_if_simulations", items)
        return doc_id

    def list_what_if(self, limit: int = 20) -> list[dict[str, Any]]:
        items = list(self._read_collection("what_if_simulations").values())
        items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return items[:limit]

    def upsert_alert(self, alert_id: str, record: dict[str, Any]) -> None:
        items = self._read_collection("alerts")
        items[alert_id] = {"id": alert_id, **record}
        self._write_collection("alerts", items)

    def list_alerts(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        items = list(self._read_collection("alerts").values())
        if status is not None:
            items = [a for a in items if a.get("status") == status]
        items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return items[:limit]

    def update_alert_status(self, alert_id: str, status: str) -> None:
        if status not in ALERT_STATUSES:
            raise ValueError(f"Invalid alert status: {status}")
        items = self._read_collection("alerts")
        if alert_id not in items:
            raise KeyError(f"Unknown alert_id: {alert_id}")
        items[alert_id]["status"] = status
        items[alert_id]["updated_at"] = utc_now_iso()
        self._write_collection("alerts", items)

    def save_model_report(self, report_id: str, data: dict[str, Any]) -> None:
        items = self._read_collection("model_reports")
        items[report_id] = dict(data)
        self._write_collection("model_reports", items)

    def save_remediation(self, record: dict[str, Any]) -> str:
        doc_id = f"rem-{uuid.uuid4().hex[:10]}"
        items = self._read_collection("remediations")
        items[doc_id] = {"id": doc_id, **record}
        self._write_collection("remediations", items)
        return doc_id

    def list_remediations(self, limit: int = 50) -> list[dict[str, Any]]:
        items = list(self._read_collection("remediations").values())
        items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return items[:limit]


class FirestoreRepository(BackendRepository):
    """Cloud Firestore repository powered by the Firebase Admin SDK."""

    mode = "firebase_firestore"

    def __init__(self, db: Any) -> None:
        self.db = db

    def upsert_chip_snapshot(self, chip_id: str, data: dict[str, Any]) -> None:
        self.db.collection("chips").document(chip_id).set(data, merge=True)

    def list_chip_snapshots(self) -> list[dict[str, Any]]:
        docs = self.db.collection("chips").order_by("chip_id").stream()
        return [d.to_dict() for d in docs]

    def save_prediction(self, record: dict[str, Any]) -> str:
        ref = self.db.collection("predictions").document()
        ref.set(record)
        return ref.id

    def save_what_if(self, record: dict[str, Any]) -> str:
        ref = self.db.collection("what_if_simulations").document()
        ref.set(record)
        return ref.id

    def list_what_if(self, limit: int = 20) -> list[dict[str, Any]]:
        docs = (
            self.db.collection("what_if_simulations")
            .order_by("created_at", direction="DESCENDING")
            .limit(limit)
            .stream()
        )
        return [{"id": d.id, **d.to_dict()} for d in docs]

    def upsert_alert(self, alert_id: str, record: dict[str, Any]) -> None:
        self.db.collection("alerts").document(alert_id).set(record, merge=True)

    def list_alerts(self, status: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        query = self.db.collection("alerts")
        if status is not None:
            query = query.where("status", "==", status)
        docs = query.limit(limit).stream()
        return [{"id": d.id, **d.to_dict()} for d in docs]

    def update_alert_status(self, alert_id: str, status: str) -> None:
        if status not in ALERT_STATUSES:
            raise ValueError(f"Invalid alert status: {status}")
        self.db.collection("alerts").document(alert_id).update(
            {"status": status, "updated_at": utc_now_iso()}
        )

    def save_model_report(self, report_id: str, data: dict[str, Any]) -> None:
        self.db.collection("model_reports").document(report_id).set(data, merge=True)

    def save_remediation(self, record: dict[str, Any]) -> str:
        ref = self.db.collection("remediations").document()
        ref.set(record)
        return ref.id

    def list_remediations(self, limit: int = 50) -> list[dict[str, Any]]:
        docs = (
            self.db.collection("remediations")
            .order_by("created_at", direction="DESCENDING")
            .limit(limit)
            .stream()
        )
        return [{"id": d.id, **d.to_dict()} for d in docs]


def get_repository(prefer_firebase: bool = True) -> BackendRepository:
    """Return ``FirestoreRepository`` when Firebase credentials are live, else local fallback."""
    if prefer_firebase:
        db = get_firestore_client()
        if db is not None:
            return FirestoreRepository(db)
    return LocalFallbackRepository()
