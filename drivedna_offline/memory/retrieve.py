"""Read detached profile snapshots from an already-open SQLite connection."""

from __future__ import annotations

import json
import sqlite3


PROFILE_QUERY = """
SELECT v.*, (v.version = d.current_version) AS is_current
FROM profile_versions AS v
JOIN drivers AS d ON d.dataset_id = v.dataset_id AND d.driver_id = v.driver_id
"""


def decode_record(row: sqlite3.Row, *, include_profile: bool = True) -> dict:
    record = {key: row[key] for key in (
        "dataset_id", "driver_id", "version", "content_hash", "profile_schema_version",
        "algorithm_version", "generated_at_utc", "saved_at_utc", "sample_count", "valid_seconds",
    )}
    record.update(
        context=json.loads(row["context_json"]),
        source_sessions=json.loads(row["source_sessions_json"]),
        source_kinds=json.loads(row["source_kinds_json"]),
        is_current=bool(row["is_current"]),
        display_scope="offline_only",
    )
    if include_profile:
        record["profile"] = json.loads(row["profile_json"])
        record["analysis"] = json.loads(row["analysis_json"])
    return record


def get_version(connection: sqlite3.Connection, dataset_id: str, driver_id: str, version: int) -> dict | None:
    row = connection.execute(
        PROFILE_QUERY + " WHERE v.dataset_id=? AND v.driver_id=? AND v.version=?",
        (dataset_id, driver_id, version),
    ).fetchone()
    return decode_record(row) if row is not None else None


def get_current(connection: sqlite3.Connection, dataset_id: str, driver_id: str) -> dict | None:
    row = connection.execute(
        PROFILE_QUERY + " WHERE v.dataset_id=? AND v.driver_id=? AND v.version=d.current_version",
        (dataset_id, driver_id),
    ).fetchone()
    return decode_record(row) if row is not None else None


def list_versions(connection: sqlite3.Connection, dataset_id: str, driver_id: str) -> list[dict]:
    rows = connection.execute(
        PROFILE_QUERY + " WHERE v.dataset_id=? AND v.driver_id=? ORDER BY v.version DESC",
        (dataset_id, driver_id),
    ).fetchall()
    return [decode_record(row, include_profile=False) for row in rows]


def list_users(connection: sqlite3.Connection) -> list[dict]:
    rows = connection.execute("""
        SELECT d.dataset_id, d.driver_id, d.current_version, d.updated_at_utc,
               v.sample_count, v.valid_seconds, v.source_kinds_json,
               (SELECT COUNT(*) FROM profile_versions AS h
                WHERE h.dataset_id=d.dataset_id AND h.driver_id=d.driver_id) AS version_count
        FROM drivers AS d
        JOIN profile_versions AS v
          ON v.dataset_id=d.dataset_id AND v.driver_id=d.driver_id AND v.version=d.current_version
        ORDER BY d.dataset_id, d.driver_id
    """).fetchall()
    return [{
        "dataset_id": row["dataset_id"], "driver_id": row["driver_id"],
        "current_version": row["current_version"], "version_count": row["version_count"],
        "sample_count": row["sample_count"], "valid_seconds": row["valid_seconds"],
        "source_kinds": json.loads(row["source_kinds_json"]),
        "updated_at_utc": row["updated_at_utc"],
    } for row in rows]
