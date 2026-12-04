"""Aggregate observed driving values; these are not learned driving preferences."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from drivedna_offline.data.schema import DataValidationError, LoadedDrive


METRICS = {
    "speed_mps": "m/s",
    "acceleration_mps2": "m/s^2",
    "deceleration_mps2": "m/s^2",
    "jerk_abs_mps3": "m/s^3",
    "headway_s": "s",
    "stopped_lead_distance_m": "m",
}
MIN_SAMPLES = 30
MIN_DRIVER_SESSIONS = 2
ALGORITHM_VERSION = "offline-statistics-v1"


def _finite_values(frame: pd.DataFrame, column: str) -> pd.Series:
    values = pd.to_numeric(
        frame.get(column, pd.Series(np.nan, index=frame.index)), errors="coerce"
    ).astype(float)
    return values.where(np.isfinite(values) & frame["valid_for_profile"].fillna(False))


def _supported_seconds(frame: pd.DataFrame, valid: pd.Series) -> float:
    """Sum only intervals with two valid endpoints in the same continuous segment."""
    segments = pd.to_numeric(frame["segment_id"], errors="coerce").astype("Float64")
    same_segment = segments.notna() & segments.eq(
        segments.shift()
    ).fillna(False)
    dt = pd.to_numeric(frame["dt_s"], errors="coerce").astype(float)
    supported = (
        valid & valid.shift(fill_value=False) & same_segment & np.isfinite(dt) & (dt > 0)
    )
    return float(dt.where(supported, 0).sum())


def _statistics(drives: list[LoadedDrive]) -> dict[str, dict[str, Any]]:
    result = {}
    for column, unit in METRICS.items():
        values_by_session = [_finite_values(drive.frame, column) for drive in drives]
        finite = [series.dropna().to_numpy(dtype=float) for series in values_by_session]
        values = np.concatenate(finite) if finite else np.array([], dtype=float)
        n = len(values)
        seconds = sum(
            _supported_seconds(drive.frame, series.notna())
            for drive, series in zip(drives, values_by_session)
        )
        result[column] = {
            "unit": unit,
            "n": int(n),
            "valid_seconds": float(seconds),
            "session_count": int(sum(bool(len(array)) for array in finite)),
            "p10": float(np.quantile(values, 0.1)) if n else None,
            "p50": float(np.quantile(values, 0.5)) if n else None,
            "p90": float(np.quantile(values, 0.9)) if n else None,
            "mean": float(np.sum(values / n)) if n else None,
            "min": float(np.min(values)) if n else None,
            "max": float(np.max(values)) if n else None,
            "sample_status": "no_samples" if n == 0 else (
                "insufficient_data" if n < MIN_SAMPLES else "descriptive_samples"
            ),
        }
    return result


def _status(statistics: dict, *, aggregated: bool) -> str:
    speed = statistics["speed_mps"]
    if speed["n"] == 0:
        return "no_valid_human_samples"
    if speed["n"] < MIN_SAMPLES or (
        aggregated and speed["session_count"] < MIN_DRIVER_SESSIONS
    ):
        return "insufficient_data"
    return "descriptive_candidate"


def _evidence(drives: list[LoadedDrive], statistics: dict) -> dict:
    sources = []
    for drive in drives:
        metadata = drive.metadata
        segments = []
        valid_frame = drive.frame.loc[drive.frame["valid_for_profile"].fillna(False)]
        for segment_id, segment in valid_frame.groupby("segment_id", sort=False):
            segments.append({
                "segment_id": int(segment_id),
                "start_source_row": int(segment["source_row"].iloc[0]),
                "end_source_row": int(segment["source_row"].iloc[-1]),
                "start_time_s": float(segment["t_rel_s"].iloc[0]),
                "end_time_s": float(segment["t_rel_s"].iloc[-1]),
                "sample_count": int(len(segment)),
            })
        sources.append({
            "dataset_id": metadata["dataset_id"],
            "dataset_revision": metadata.get("dataset_revision", "unverified"),
            "driver_id": metadata["driver_id"],
            "session_id": metadata["session_id"],
            "vehicle_id": metadata.get("vehicle_id", "unknown"),
            "source_ref": metadata.get("source_ref"),
            "sha256": metadata.get("sha256"),
            "source_kind": metadata.get("source_kind", "real"),
            "missing_fields": list(metadata.get("missing_fields", drive.report.get("missing_fields", []))),
            "quality_report": drive.report,
            "segments": segments,
            "input_units": {
                "speed": metadata.get("speed_unit"),
                "time": metadata.get("time_unit"),
                "distance": metadata.get("distance_unit"),
            },
            "analysis_config": {
                "gap_threshold_s": metadata.get("gap_threshold_s"),
                "min_headway_speed_mps": metadata.get("min_headway_speed_mps"),
            },
        })
    speed = statistics["speed_mps"]
    source_kinds = sorted({source["source_kind"] for source in sources})
    return {
        "input_sessions": len(drives),
        "valid_sessions": speed["session_count"],
        "sample_count": speed["n"],
        "valid_seconds": speed["valid_seconds"],
        "source_kinds": source_kinds,
        "contains_synthetic_fixture": "synthetic_fixture" in source_kinds,
        "missing_fields": sorted({field for source in sources for field in source["missing_fields"]}),
        "sources": sources,
        "uncertainty": "Descriptive sample statistics only; correlated frames are not independent evidence. No confidence interval or style inference is claimed.",
    }


def estimate_profiles(drives: list[LoadedDrive]) -> dict[str, Any]:
    """Build per-dataset driver and per-session profiles from extracted records.

    Quantiles are recomputed from all eligible samples, not averaged from trips.
    Duplicate identity tuples and duplicate source bytes are rejected so an import
    cannot silently count the same evidence twice. Driver IDs are namespaced by
    dataset ID; anonymous IDs from different datasets are never joined.
    """
    groups: dict[tuple[str, str], list[LoadedDrive]] = defaultdict(list)
    identities: set[tuple[str, str, str]] = set()
    source_hashes: set[tuple[str, str]] = set()
    for drive in drives:
        metadata = drive.metadata
        for key in ("dataset_id", "driver_id", "session_id"):
            if not isinstance(metadata.get(key), str) or not metadata[key].strip():
                raise DataValidationError(f"Profile metadata requires {key}")
        missing = set(METRICS).difference(drive.frame.columns)
        if missing:
            raise DataValidationError("Run extract_features before estimate_profiles")
        identity = (metadata["dataset_id"], metadata["driver_id"], metadata["session_id"])
        if identity in identities:
            raise DataValidationError(f"Duplicate session identity: {identity}")
        identities.add(identity)
        digest = metadata.get("sha256")
        if digest:
            source_key = (metadata["dataset_id"], digest)
            if source_key in source_hashes:
                raise DataValidationError("Duplicate CSV content in the same dataset; evidence would be counted twice")
            source_hashes.add(source_key)
        groups[identity[:2]].append(drive)

    profiles = []
    for (dataset_id, driver_id), driver_drives in sorted(groups.items()):
        # Independent trips have no implied chronological order. Keep their
        # aggregation and evidence ordering deterministic so re-importing the
        # same trips cannot create new versions from list/float-order changes.
        # Individual samples within each trip remain in their original order.
        driver_drives = sorted(driver_drives, key=lambda drive: drive.metadata["session_id"])
        statistics = _statistics(driver_drives)
        sessions = []
        for drive in driver_drives:
            session_statistics = _statistics([drive])
            sessions.append({
                "session_id": drive.metadata["session_id"],
                "vehicle_id": drive.metadata.get("vehicle_id", "unknown"),
                "status": _status(session_statistics, aggregated=False),
                "context": {"road_type": "unknown", "weather": "unknown", "maneuver": "mixed_or_unknown"},
                "observed_statistics": session_statistics,
                "evidence": _evidence([drive], session_statistics),
            })
        profiles.append({
            "dataset_id": dataset_id,
            "driver_id": driver_id,
            "status": _status(statistics, aggregated=True),
            "context": {"road_type": "unknown", "weather": "unknown", "maneuver": "mixed_or_unknown"},
            "explicit_preferences": {},
            "observed_statistics": statistics,
            "evidence": _evidence(driver_drives, statistics),
            "sessions": sessions,
        })

    return {
        "schema_version": "1.0",
        "analysis": {
            "algorithm_version": ALGORITHM_VERSION,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "offline_descriptive_statistics",
            "human_filter": "is_human == 1 and valid time/speed",
            "derivatives": "backward finite differences within valid continuous human segments; no smoothing",
            "weighting": "equal weight per valid sample; irregular sampling is not time weighted",
            "valid_seconds": "sum of intervals whose two endpoints both support the metric in one continuous segment",
            "headway_condition": "valid lead, finite positive distance, speed strictly above per-source threshold",
            "sufficiency_thresholds": {
                "minimum_samples": MIN_SAMPLES,
                "minimum_driver_sessions": MIN_DRIVER_SESSIONS,
                "meaning": "Engineering display thresholds only; not statistical confidence or real-data acceptance",
            },
            "limitations": [
                "No control parameters, driving style labels or explicit passenger preferences are inferred.",
                "Unknown road/weather context and differing vehicles are not controlled for.",
                "Acceleration and deceleration describe observed values including abrupt events; normal and emergency events are not classified.",
                "Synthetic fixtures validate software behavior only, not real driver characteristics.",
            ],
        },
        "drivers": profiles,
    }
