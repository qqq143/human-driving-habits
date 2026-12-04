"""SQLite schema and validation for immutable offline profile snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from math import isclose, isfinite
import os
from pathlib import Path
from typing import Any

from drivedna_offline.data.schema import DataValidationError


DATABASE_SCHEMA_VERSION = 1
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "data" / "runtime" / "profiles.sqlite3"


class MemoryStoreError(RuntimeError):
    """A database cannot be opened, read or updated consistently."""


class ProfileNotFoundError(MemoryStoreError):
    """The requested user's profile version does not exist."""


@dataclass(frozen=True)
class SaveResult:
    record: dict[str, Any]
    created: bool


def get_database_path(path: str | Path | None = None) -> Path:
    """Resolve explicit path, environment override, or the project runtime path."""
    selected = path if path is not None else os.environ.get("DRIVEDNA_DB_PATH", DEFAULT_DATABASE_PATH)
    if not isinstance(selected, (str, Path)) or not str(selected).strip():
        raise DataValidationError("数据库路径不能为空。")
    candidate = Path(selected).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def nonempty_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise DataValidationError(f"{field} 必须是非空且无首尾空白的字符串。")
    return value


def positive_version(version: Any) -> int:
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise DataValidationError("画像版本号必须是正整数。")
    return version


def _count(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DataValidationError(f"{field} 必须是非负整数。")
    return value


def _seconds(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
        raise DataValidationError(f"{field} 必须是有限非负数。")
    return float(value)


def canonical_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise DataValidationError(f"画像必须是标准 JSON，不能含 NaN、Infinity 或不可序列化值：{exc}") from exc


def _timestamp(value: Any) -> str:
    nonempty_text(value, "analysis.generated_at_utc")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise DataValidationError("analysis.generated_at_utc 必须是带时区的 ISO 8601 时间。") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise DataValidationError("analysis.generated_at_utc 必须包含时区。")
    return parsed.astimezone(timezone.utc).isoformat()


def prepare_snapshot(profile: dict, analysis: dict, profile_schema_version: str) -> dict[str, Any]:
    """Validate and detach the existing profile shape before beginning a write."""
    if not isinstance(profile, dict) or not isinstance(analysis, dict):
        raise DataValidationError("profile 和 analysis 必须是对象。")
    schema_version = nonempty_text(profile_schema_version, "profile_schema_version")
    dataset_id = nonempty_text(profile.get("dataset_id"), "dataset_id")
    driver_id = nonempty_text(profile.get("driver_id"), "driver_id")
    algorithm_version = nonempty_text(analysis.get("algorithm_version"), "analysis.algorithm_version")
    generated_at = _timestamp(analysis.get("generated_at_utc"))
    nonempty_text(profile.get("status"), "profile.status")
    for field in ("context", "observed_statistics", "evidence"):
        if not isinstance(profile.get(field), dict):
            raise DataValidationError(f"画像缺少对象字段 {field}。")
    evidence = profile["evidence"]
    sample_count = _count(evidence.get("sample_count"), "evidence.sample_count")
    valid_seconds = _seconds(evidence.get("valid_seconds"), "evidence.valid_seconds")
    speed = profile["observed_statistics"].get("speed_mps")
    if not isinstance(speed, dict) or _count(speed.get("n"), "speed_mps.n") != sample_count:
        raise DataValidationError("speed_mps.n 必须与 evidence.sample_count 一致。")
    sources = evidence.get("sources")
    sessions = profile.get("sessions")
    if not isinstance(sources, list) or not sources or not isinstance(sessions, list) or not sessions:
        raise DataValidationError("画像必须保留非空来源行程 sources 和 sessions。")
    session_ids: list[str] = []
    for session in sessions:
        if not isinstance(session, dict):
            raise DataValidationError("sessions 条目必须是对象。")
        session_ids.append(nonempty_text(session.get("session_id"), "session_id"))
    if len(set(session_ids)) != len(session_ids):
        raise DataValidationError("画像含重复来源行程。")
    source_session_ids: list[str] = []
    kinds: set[str] = set()
    for source in sources:
        if not isinstance(source, dict):
            raise DataValidationError("sources 条目必须是对象。")
        if source.get("dataset_id") != dataset_id or source.get("driver_id") != driver_id:
            raise DataValidationError("来源的 dataset_id/driver_id 与画像身份不一致。")
        source_session_ids.append(nonempty_text(source.get("session_id"), "source.session_id"))
        nonempty_text(source.get("dataset_revision"), "source.dataset_revision")
        nonempty_text(source.get("source_ref"), "source.source_ref")
        digest = source.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise DataValidationError("来源必须保留 64 位小写 SHA-256。")
        kind = source.get("source_kind")
        if kind not in {"real", "synthetic_fixture"}:
            raise DataValidationError("来源 source_kind 必须是 real 或 synthetic_fixture。")
        kinds.add(kind)
    if len(source_session_ids) != len(set(source_session_ids)) or set(source_session_ids) != set(session_ids):
        raise DataValidationError("sources 与 sessions 的行程身份必须一一对应。")
    declared_kinds = evidence.get("source_kinds")
    if not isinstance(declared_kinds, list) or any(not isinstance(kind, str) for kind in declared_kinds) or set(declared_kinds) != kinds:
        raise DataValidationError("evidence.source_kinds 与实际来源不一致。")
    synthetic = "synthetic_fixture" in kinds
    if evidence.get("contains_synthetic_fixture") is not synthetic:
        raise DataValidationError("合成夹具标记与实际来源不一致。")

    # The per-session evidence is also displayed after restart. Validate it
    # against the aggregate provenance before making either snapshot immutable.
    sources_by_session = {source["session_id"]: source for source in sources}
    total_samples = 0
    total_seconds = 0.0
    valid_sessions = 0
    for session in sessions:
        session_id = session["session_id"]
        nonempty_text(session.get("status"), "session.status")
        for field in ("context", "observed_statistics", "evidence"):
            if not isinstance(session.get(field), dict):
                raise DataValidationError(f"行程 {session_id} 缺少对象字段 {field}。")
        detail = session["evidence"]
        nested_sources = detail.get("sources")
        expected_source = sources_by_session[session_id]
        if not isinstance(nested_sources, list) or len(nested_sources) != 1 or canonical_json(nested_sources[0]) != canonical_json(expected_source):
            raise DataValidationError(f"行程 {session_id} 的嵌套来源与画像来源不一致。")
        expected_kind = expected_source["source_kind"]
        if detail.get("source_kinds") != [expected_kind] or detail.get("contains_synthetic_fixture") is not (expected_kind == "synthetic_fixture"):
            raise DataValidationError(f"行程 {session_id} 的合成数据标记与来源不一致。")
        session_samples = _count(detail.get("sample_count"), "session.evidence.sample_count")
        session_seconds = _seconds(detail.get("valid_seconds"), "session.evidence.valid_seconds")
        session_speed = session["observed_statistics"].get("speed_mps")
        if not isinstance(session_speed, dict) or _count(session_speed.get("n"), "session.speed_mps.n") != session_samples:
            raise DataValidationError(f"行程 {session_id} 的样本量与速度统计不一致。")
        if not isclose(_seconds(session_speed.get("valid_seconds"), "session.speed_mps.valid_seconds"), session_seconds, rel_tol=1e-9, abs_tol=1e-9):
            raise DataValidationError(f"行程 {session_id} 的有效时长与速度统计不一致。")
        if _count(detail.get("input_sessions"), "session.evidence.input_sessions") != 1 or _count(detail.get("valid_sessions"), "session.evidence.valid_sessions") != int(session_samples > 0):
            raise DataValidationError(f"行程 {session_id} 的有效行程数不一致。")
        total_samples += session_samples
        total_seconds += session_seconds
        valid_sessions += int(session_samples > 0)
    if total_samples != sample_count or not isclose(total_seconds, valid_seconds, rel_tol=1e-9, abs_tol=1e-9):
        raise DataValidationError("汇总样本量或有效时长与各来源行程之和不一致。")
    if _count(evidence.get("input_sessions"), "evidence.input_sessions") != len(sessions) or _count(evidence.get("valid_sessions"), "evidence.valid_sessions") != valid_sessions:
        raise DataValidationError("汇总有效行程数与来源行程不一致。")
    if _count(speed.get("session_count"), "speed_mps.session_count") != valid_sessions or not isclose(_seconds(speed.get("valid_seconds"), "speed_mps.valid_seconds"), valid_seconds, rel_tol=1e-9, abs_tol=1e-9):
        raise DataValidationError("汇总速度统计与行程证据不一致。")

    profile_json = canonical_json(profile)
    analysis_json = canonical_json(analysis)
    stable_analysis = {key: value for key, value in analysis.items() if key != "generated_at_utc"}
    fingerprint = canonical_json({
        "profile": profile,
        "analysis": stable_analysis,
        "profile_schema_version": schema_version,
    })
    try:
        content_hash = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()
    except UnicodeError as exc:
        raise DataValidationError("画像文本必须能编码为 UTF-8。") from exc
    return {
        "dataset_id": dataset_id, "driver_id": driver_id,
        "profile_schema_version": schema_version, "algorithm_version": algorithm_version,
        "generated_at_utc": generated_at, "sample_count": sample_count,
        "valid_seconds": valid_seconds, "content_hash": content_hash,
        "profile_json": profile_json, "analysis_json": analysis_json,
        "context_json": canonical_json(profile["context"]),
        "source_sessions_json": canonical_json(session_ids),
        "source_kinds_json": canonical_json(sorted(kinds)),
    }


SCHEMA_STATEMENTS = (
    """CREATE TABLE IF NOT EXISTS drivers (
        dataset_id TEXT NOT NULL,
        driver_id TEXT NOT NULL,
        current_version INTEGER,
        created_at_utc TEXT NOT NULL,
        updated_at_utc TEXT NOT NULL,
        PRIMARY KEY (dataset_id, driver_id),
        FOREIGN KEY (dataset_id, driver_id, current_version)
            REFERENCES profile_versions(dataset_id, driver_id, version)
    )""",
    """CREATE TABLE IF NOT EXISTS profile_versions (
        dataset_id TEXT NOT NULL,
        driver_id TEXT NOT NULL,
        version INTEGER NOT NULL CHECK (version >= 1),
        content_hash TEXT NOT NULL,
        profile_schema_version TEXT NOT NULL,
        algorithm_version TEXT NOT NULL,
        generated_at_utc TEXT NOT NULL,
        saved_at_utc TEXT NOT NULL,
        sample_count INTEGER NOT NULL CHECK (sample_count >= 0),
        valid_seconds REAL NOT NULL CHECK (valid_seconds >= 0),
        profile_json TEXT NOT NULL CHECK (json_valid(profile_json)),
        analysis_json TEXT NOT NULL CHECK (json_valid(analysis_json)),
        context_json TEXT NOT NULL CHECK (json_valid(context_json)),
        source_sessions_json TEXT NOT NULL CHECK (json_valid(source_sessions_json)),
        source_kinds_json TEXT NOT NULL CHECK (json_valid(source_kinds_json)),
        PRIMARY KEY (dataset_id, driver_id, version),
        UNIQUE (dataset_id, driver_id, content_hash),
        FOREIGN KEY (dataset_id, driver_id) REFERENCES drivers(dataset_id, driver_id)
    )""",
    """CREATE TRIGGER IF NOT EXISTS immutable_profile_update
        BEFORE UPDATE ON profile_versions BEGIN
            SELECT RAISE(ABORT, 'Historical profile versions are immutable');
        END""",
    """CREATE TRIGGER IF NOT EXISTS immutable_profile_delete
        BEFORE DELETE ON profile_versions BEGIN
            SELECT RAISE(ABORT, 'Historical profile versions are immutable');
        END""",
)
