"""SQLite inspection history, dispositions and before/after comparisons.

Implementation pending.
"""
"""Persistent SQLite history for completed image inspections."""

import json
import sqlite3
from datetime import datetime, timezone
from uuid import uuid4

from config import OUTPUT_DIR


HISTORY_DB = OUTPUT_DIR / "history" / "inspections.sqlite3"


def initialize_history():
    HISTORY_DB.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(HISTORY_DB, timeout=10) as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS inspections (
                inspection_id TEXT PRIMARY KEY,
                saved_at_utc TEXT NOT NULL,
                profile_id TEXT NOT NULL,
                profile_name TEXT NOT NULL,
                model_key TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                elapsed_seconds REAL NOT NULL,
                profile_json TEXT NOT NULL,
                result_json TEXT NOT NULL
            )
        """)
        connection.execute("""
            CREATE INDEX IF NOT EXISTS inspections_saved_at
            ON inspections(saved_at_utc DESC)
        """)


def save_inspection(result, profile, elapsed_seconds):
    """Save one completed analysis and return its unique history ID."""
    initialize_history()

    inspection_id = uuid4().hex
    saved_at = datetime.now(timezone.utc).isoformat()

    # Serialize before insertion so invalid data cannot create a partial row.
    profile_json = json.dumps(profile, ensure_ascii=False, allow_nan=False)
    result_json = json.dumps(result, ensure_ascii=False, allow_nan=False)

    filename = str(result.get("original_filename") or "Unknown")

    with sqlite3.connect(HISTORY_DB, timeout=10) as connection:
        connection.execute(
            """
            INSERT INTO inspections (
                inspection_id,
                saved_at_utc,
                profile_id,
                profile_name,
                model_key,
                original_filename,
                elapsed_seconds,
                profile_json,
                result_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                inspection_id,
                saved_at,
                profile["profile_id"],
                profile["display_name"],
                profile["model_key"],
                filename,
                float(elapsed_seconds),
                profile_json,
                result_json,
            ),
        )

    return inspection_id


def list_inspections(limit=100):
    """Return recent inspection summaries, newest first."""
    initialize_history()

    if not isinstance(limit, int) or not 1 <= limit <= 1000:
        raise ValueError("limit must be an integer between 1 and 1000.")

    with sqlite3.connect(HISTORY_DB, timeout=10) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT inspection_id, saved_at_utc, profile_name,
                   original_filename, elapsed_seconds
            FROM inspections
            ORDER BY saved_at_utc DESC, inspection_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [dict(row) for row in rows]


def get_inspection(inspection_id):
    """Read a saved inspection without running a model."""
    initialize_history()

    with sqlite3.connect(HISTORY_DB, timeout=10) as connection:
        connection.row_factory = sqlite3.Row
        row = connection.execute(
            """
            SELECT *
            FROM inspections
            WHERE inspection_id = ?
            """,
            (inspection_id,),
        ).fetchone()

    if row is None:
        raise ValueError("Inspection was not found.")

    inspection = dict(row)
    inspection["profile"] = json.loads(inspection.pop("profile_json"))
    inspection["result"] = json.loads(inspection.pop("result_json"))
    return inspection