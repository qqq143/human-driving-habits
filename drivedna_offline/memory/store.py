"""Transactional SQLite persistence and offline current-version selection."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3

from . import retrieve
from .schema import (
    DATABASE_SCHEMA_VERSION, SCHEMA_STATEMENTS, MemoryStoreError, ProfileNotFoundError,
    SaveResult, get_database_path, nonempty_text, positive_version, prepare_snapshot, utc_now,
)


class ProfileStore:
    """Store immutable snapshots keyed by (data source, anonymous driver).

    Each instance owns one connection and should be closed or used as a context
    manager. Use separate instances for separate threads. Current version means
    the selected offline display version, not a validated driving policy.
    """

    def __init__(self, path: str | Path | None = None):
        self.path = get_database_path(path)
        self._connection: sqlite3.Connection | None = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._connection = sqlite3.connect(self.path, timeout=10, isolation_level=None)
            self._connection.row_factory = sqlite3.Row
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._connection.execute("PRAGMA busy_timeout = 10000")
            self._initialize()
            self._connection.execute("PRAGMA journal_mode = WAL")
        except (OSError, sqlite3.Error, MemoryStoreError) as exc:
            self.close()
            if isinstance(exc, MemoryStoreError):
                raise
            raise MemoryStoreError(f"无法打开画像数据库 {self.path}：{exc}") from exc

    def _conn(self) -> sqlite3.Connection:
        if self._connection is None:
            raise MemoryStoreError("画像数据库已经关闭，请重新打开。")
        return self._connection

    def _initialize(self) -> None:
        with self._transaction() as connection:
            schema_version = connection.execute("PRAGMA user_version").fetchone()[0]
            if schema_version not in (0, DATABASE_SCHEMA_VERSION):
                raise MemoryStoreError(
                    f"不支持数据库结构版本 {schema_version}；本程序支持 {DATABASE_SCHEMA_VERSION}。"
                )
            if schema_version == 0:
                tables = connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
                if tables:
                    raise MemoryStoreError("该 SQLite 文件不是可识别的画像数据库；请配置新的数据库路径。")
            for statement in SCHEMA_STATEMENTS:
                connection.execute(statement)
            connection.execute(f"PRAGMA user_version = {DATABASE_SCHEMA_VERSION}")

    @contextmanager
    def _transaction(self):
        connection = self._conn()
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.commit()
        except Exception as exc:
            if connection.in_transaction:
                connection.rollback()
            if isinstance(exc, sqlite3.Error):
                raise MemoryStoreError(f"画像数据库事务失败，已回滚：{exc}") from exc
            raise

    def __enter__(self):
        self._conn()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    @staticmethod
    def _identity(dataset_id: str, driver_id: str) -> tuple[str, str]:
        return nonempty_text(dataset_id, "dataset_id"), nonempty_text(driver_id, "driver_id")

    def save_profile(self, profile: dict, *, analysis: dict, profile_schema_version: str = "1.0", select_current: bool = True) -> SaveResult:
        """Save an immutable version; candidates can preserve the offline pointer.

        This option never modifies feedback activation or scheduled trip versions.
        """
        if not isinstance(select_current, bool):
            raise ValueError("select_current must be boolean")
        snapshot = prepare_snapshot(profile, analysis, profile_schema_version)
        identity = (snapshot["dataset_id"], snapshot["driver_id"])
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT version FROM profile_versions WHERE dataset_id=? AND driver_id=? AND content_hash=?",
                (*identity, snapshot["content_hash"]),
            ).fetchone()
            if existing is not None:
                # An idempotent save never undoes a deliberate version rollback.
                record = retrieve.get_version(connection, *identity, existing["version"])
                return SaveResult(record=record, created=False)
            saved_at = utc_now()
            connection.execute(
                "INSERT INTO drivers(dataset_id,driver_id,current_version,created_at_utc,updated_at_utc) "
                "VALUES(?,?,NULL,?,?) ON CONFLICT(dataset_id,driver_id) DO NOTHING",
                (*identity, saved_at, saved_at),
            )
            version = connection.execute(
                "SELECT COALESCE(MAX(version),0)+1 FROM profile_versions WHERE dataset_id=? AND driver_id=?",
                identity,
            ).fetchone()[0]
            snapshot.update(version=version, saved_at_utc=saved_at)
            connection.execute("""
                INSERT INTO profile_versions(
                    dataset_id,driver_id,version,content_hash,profile_schema_version,algorithm_version,
                    generated_at_utc,saved_at_utc,sample_count,valid_seconds,profile_json,analysis_json,
                    context_json,source_sessions_json,source_kinds_json
                ) VALUES (
                    :dataset_id,:driver_id,:version,:content_hash,:profile_schema_version,:algorithm_version,
                    :generated_at_utc,:saved_at_utc,:sample_count,:valid_seconds,:profile_json,:analysis_json,
                    :context_json,:source_sessions_json,:source_kinds_json
                )
            """, snapshot)
            if select_current:
                connection.execute(
                    "UPDATE drivers SET current_version=?,updated_at_utc=? WHERE dataset_id=? AND driver_id=?",
                    (version, saved_at, *identity),
                )
            record = retrieve.get_version(connection, *identity, version)
        return SaveResult(record=record, created=True)

    def _read(self, operation, *args):
        try:
            return operation(self._conn(), *args)
        except (sqlite3.Error, ValueError, KeyError) as exc:
            raise MemoryStoreError(f"无法读取画像数据库：{exc}") from exc

    def list_users(self) -> list[dict]:
        return self._read(retrieve.list_users)

    def get_current(self, dataset_id: str, driver_id: str) -> dict | None:
        return self._read(retrieve.get_current, *self._identity(dataset_id, driver_id))

    def get_version(self, dataset_id: str, driver_id: str, version: int) -> dict | None:
        return self._read(retrieve.get_version, *self._identity(dataset_id, driver_id), positive_version(version))

    def list_versions(self, dataset_id: str, driver_id: str) -> list[dict]:
        return self._read(retrieve.list_versions, *self._identity(dataset_id, driver_id))

    def set_current(self, dataset_id: str, driver_id: str, version: int) -> dict:
        identity = self._identity(dataset_id, driver_id)
        positive_version(version)
        with self._transaction() as connection:
            record = retrieve.get_version(connection, *identity, version)
            if record is None:
                raise ProfileNotFoundError(f"未找到 {dataset_id} / {driver_id} 的 v{version} 画像。")
            connection.execute(
                "UPDATE drivers SET current_version=?,updated_at_utc=? WHERE dataset_id=? AND driver_id=?",
                (version, utc_now(), *identity),
            )
            record["is_current"] = True
        return record
