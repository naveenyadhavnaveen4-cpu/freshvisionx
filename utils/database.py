"""
FreshVision AI - SQLite Database Layer
Stores local inspection history and provides dashboard summary metrics.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import config


class DatabaseError(RuntimeError):
    """Raised when a database operation fails."""


def _get_db_path() -> Path:
    return Path(config.DATABASE_PATH)


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with row access by column name."""
    db_path = _get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        conn.rollback()
        raise DatabaseError(f"Database operation failed: {exc}") from exc
    finally:
        conn.close()


def init_db() -> None:
    """Create the inspections table and indexes if they do not exist."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                inspection_id TEXT UNIQUE NOT NULL,
                image_filename TEXT NOT NULL,
                original_filename TEXT,
                stored_image_path TEXT NOT NULL,
                gradcam_heatmap_path TEXT,
                gradcam_overlay_path TEXT,
                predicted_label TEXT NOT NULL,
                produce_category TEXT NOT NULL,
                freshness_result TEXT NOT NULL,
                confidence REAL NOT NULL,
                explanation TEXT,
                top_predictions_json TEXT,
                gradcam_layer TEXT,
                model_version TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_inspections_created_at ON inspections(created_at DESC)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_inspections_freshness ON inspections(freshness_result)"
        )


def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    record = dict(row)
    top_json = record.get("top_predictions_json")
    if top_json:
        try:
            record["top_predictions"] = json.loads(top_json)
        except json.JSONDecodeError:
            record["top_predictions"] = []
    else:
        record["top_predictions"] = []
    return record


def save_inspection(
    *,
    inspection_id: str,
    image_filename: str,
    original_filename: str,
    stored_image_path: str,
    predicted_label: str,
    produce_category: str,
    freshness_result: str,
    confidence: float,
    explanation: str = "",
    top_predictions: list[dict[str, Any]] | None = None,
    gradcam_heatmap_path: str | None = None,
    gradcam_overlay_path: str | None = None,
    gradcam_layer: str | None = None,
    model_version: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Persist a new inspection record and return it."""
    init_db()
    timestamp = created_at or datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    top_json = json.dumps(top_predictions or [])

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO inspections (
                inspection_id, image_filename, original_filename, stored_image_path,
                gradcam_heatmap_path, gradcam_overlay_path, predicted_label,
                produce_category, freshness_result, confidence, explanation,
                top_predictions_json, gradcam_layer, model_version, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                inspection_id,
                image_filename,
                original_filename,
                stored_image_path,
                gradcam_heatmap_path,
                gradcam_overlay_path,
                predicted_label,
                produce_category,
                freshness_result,
                round(float(confidence), 4),
                explanation,
                top_json,
                gradcam_layer,
                model_version or config.APP_VERSION,
                timestamp,
            ),
        )
        row = conn.execute(
            "SELECT * FROM inspections WHERE inspection_id = ?", (inspection_id,)
        ).fetchone()

    result = _row_to_dict(row)
    assert result is not None
    return result


def get_inspection_by_id(inspection_id: str) -> dict[str, Any] | None:
    """Fetch a single inspection by its public inspection ID."""
    init_db()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM inspections WHERE inspection_id = ?", (inspection_id,)
        ).fetchone()
    return _row_to_dict(row)


def list_inspections(
    *,
    search: str = "",
    freshness: str = "",
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """List inspection records ordered newest-first with optional filtering."""
    init_db()
    clauses: list[str] = []
    params: list[Any] = []

    if freshness and freshness.lower() in {"fresh", "rotten"}:
        clauses.append("LOWER(freshness_result) = ?")
        params.append(freshness.lower())

    if search.strip():
        like = f"%{search.strip()}%"
        clauses.append(
            "(inspection_id LIKE ? OR produce_category LIKE ? OR image_filename LIKE ? OR original_filename LIKE ?)"
        )
        params.extend([like, like, like, like])

    query = "SELECT * FROM inspections"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY id DESC"

    if limit is not None and limit > 0:
        query += " LIMIT ?"
        params.append(int(limit))

    with get_connection() as conn:
        rows = conn.execute(query, params).fetchall()

    return [r for row in rows if (r := _row_to_dict(row)) is not None]


def delete_inspection(inspection_id: str) -> dict[str, Any] | None:
    """Delete an inspection record and return its previous data (or None)."""
    init_db()
    existing = get_inspection_by_id(inspection_id)
    if existing is None:
        return None
    with get_connection() as conn:
        conn.execute("DELETE FROM inspections WHERE inspection_id = ?", (inspection_id,))
    return existing


def get_dashboard_stats() -> dict[str, Any]:
    """Compute real aggregate KPIs directly from stored SQLite inspections."""
    init_db()
    with get_connection() as conn:
        totals = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN LOWER(freshness_result) = 'fresh' THEN 1 ELSE 0 END) AS fresh_count,
                SUM(CASE WHEN LOWER(freshness_result) = 'rotten' THEN 1 ELSE 0 END) AS rotten_count,
                AVG(confidence) AS avg_confidence
            FROM inspections
            """
        ).fetchone()

        by_produce_rows = conn.execute(
            """
            SELECT
                produce_category,
                COUNT(*) AS total,
                SUM(CASE WHEN LOWER(freshness_result) = 'fresh' THEN 1 ELSE 0 END) AS fresh_count,
                SUM(CASE WHEN LOWER(freshness_result) = 'rotten' THEN 1 ELSE 0 END) AS rotten_count
            FROM inspections
            GROUP BY produce_category
            ORDER BY total DESC
            LIMIT 8
            """
        ).fetchall()

    total = int(totals["total"] or 0)
    fresh_count = int(totals["fresh_count"] or 0)
    rotten_count = int(totals["rotten_count"] or 0)
    avg_confidence = float(totals["avg_confidence"] or 0.0) * 100.0

    return {
        "total_inspections": total,
        "fresh_count": fresh_count,
        "rotten_count": rotten_count,
        "fresh_rate": round((fresh_count / total) * 100.0, 1) if total > 0 else 0.0,
        "avg_confidence": round(avg_confidence, 1) if total > 0 else 0.0,
        "by_produce": [dict(row) for row in by_produce_rows],
    }
