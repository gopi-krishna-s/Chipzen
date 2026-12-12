"""CLI script to sync ChipGuard AI fleet snapshots, alerts & metrics to Firestore.

Usage:
    # Dry run (always works offline, validates all docs):
    python -m src.backend.sync_to_firestore --dry-run

    # Live Firestore sync (requires GOOGLE_APPLICATION_CREDENTIALS):
    export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
    export FIREBASE_PROJECT_ID=your-project-id
    python -m src.backend.sync_to_firestore
"""

from __future__ import annotations

import argparse
import json

from .repository import LocalFallbackRepository, get_repository
from .service import ChipGuardBackendService


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync ChipGuard AI data to Firestore or local store.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Force local JSON fallback store even if Firebase credentials are present.",
    )
    args = parser.parse_args()

    repo = LocalFallbackRepository() if args.dry_run else get_repository(prefer_firebase=True)
    service = ChipGuardBackendService(repository=repo)
    summary = service.sync_fleet_and_alerts()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
