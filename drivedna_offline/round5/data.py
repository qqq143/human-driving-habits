"""Source acceptance and whole-trip separation; never infers driver identity."""
from pathlib import Path

import numpy as np
import pandas as pd

from drivedna_offline.data.adapters.drivedna import load_index, config_from_index, load_drive
from drivedna_offline.data.schema import DataValidationError, LoadedDrive
from drivedna_offline.evaluation.splits import validate_sources
from drivedna_offline.features.extract import extract_features
from drivedna_offline.profiles.estimate import estimate_profiles
from .common import ROOT, digest, file_digest, require_inside, seal


def discover(protocol, root=None):
    root = require_inside(root or ROOT / protocol["data_root"])
    index_path = root / "index.csv"
    index = load_index(index_path)
    subset = index[(index.car_model == protocol["source_vehicle"]) & (index.driver == protocol["driver_id"])]
    entries, missing = [], []
    for _, row in subset.sort_values("drive").iterrows():
        # Current local layout and historical layouts; identity comes from index.
        relative = Path("Dataset") / row.car_model / row.driver / (row.drive + ".csv")
        typo = Path("Dataest") / row.car_model / row.driver / row.drive.replace("drive_", "driver_", 1) / (row.drive + ".csv")
        candidates = [root / relative, root / row["relative_csv_path"], root / typo,
                      root / "Dataest" / row.car_model / row.driver / (row.drive + ".csv")]
        existing = [require_inside(p, root) for p in candidates if p.is_file()]
        if len(existing) > 1:
            raise DataValidationError("Ambiguous duplicate locations for " + row.drive)
        if not existing:
            missing.append({"session_id": row.drive, "expected_path": str(root / relative), "checked_paths": [str(p) for p in candidates]})
            continue
        path = existing[0]
        entries.append({"index_row": {k: None if pd.isna(v) else v for k, v in row.items()},
                        "session_id": row.drive, "driver_id": row.driver, "vehicle_id": row.car_model,
                        "expected_path": str(root / relative), "actual_path": str(path),
                        "layout_override": path != (root / relative).resolve(),
                        "sha256": file_digest(path), "bytes": path.stat().st_size,
                        "source_kind": protocol["source_kind"], "csv_schema": row.csv_schema})
    return {"index_path": str(index_path), "index_sha256": file_digest(index_path), "index_total_rows": len(index),
            "scope": {"vehicle": protocol["source_vehicle"], "driver": protocol["driver_id"]},
            "subset_index_rows": len(subset), "found_files": len(entries), "missing_files": missing,
            "other_index_rows_out_of_scope": len(index) - len(subset), "entries": entries,
            "upstream_download_commit": "unknown", "confirmed_format_version": sorted(set(subset.csv_schema)),
            "local_content_version": digest([(e["session_id"], e["sha256"]) for e in entries]),
            "unit_basis": protocol["unit_basis"]}


def load_entry(entry, protocol):
    if file_digest(entry["actual_path"]) != entry["sha256"]:
        raise DataValidationError("Original file changed: " + entry["session_id"])
    units = {k: protocol["input_units"][k] for k in ("speed_unit", "time_unit", "distance_unit")}
    cfg = config_from_index(entry["index_row"], dataset_id=protocol["dataset_id"],
        dataset_revision=protocol["dataset_revision"], source_kind=protocol["source_kind"],
        gap_threshold_s=protocol["quality"]["gap_threshold_s"], max_speed_mps=protocol["quality"]["max_speed_mps"], **units)
    drive = load_drive(entry["actual_path"], cfg)
    drive.metadata.update(original_session_id=entry["session_id"], original_source_sha256=entry["sha256"],
        road_type="unknown", location="unknown", weather="unknown", maneuver="unknown", context_source="unknown",
        upstream_download_commit="unknown", index_sha256=protocol.get("index_sha256"), aEgo_unit=protocol["input_units"]["aEgo"])
    return drive


def quality_report(drive, entry, protocol):
    frame, report = drive.frame, dict(drive.report)
    raw = frame[drive.metadata["raw_columns"]]
    fields = {}
    for col in raw:
        numeric = pd.to_numeric(raw[col], errors="coerce")
        count = int((~np.isfinite(numeric)).sum())
        fields[col] = {"missing_or_nonfinite": count, "fraction": count / len(frame)}
    time = frame.t_rel_s
    positive_dt = time.diff().where(time.diff() > 0).dropna()
    median_dt = float(positive_dt.median()) if len(positive_dt) else None
    expected_hz = float(entry["index_row"]["csv_hz"])
    duration = float(time.max() - time.min()) if time.notna().any() else None
    reasons = []
    for field in ("time_s", "vEgo", "is_human"):
        if field not in raw:
            reasons.append("missing_required_" + field)
    if len(frame) != int(entry["index_row"]["csv_rows"]) or len(raw.columns) != int(entry["index_row"]["csv_cols"]):
        reasons.append("index_shape_mismatch")
    if median_dt is None or not np.isclose(median_dt, 1.0 / expected_hz, rtol=0, atol=1e-6):
        reasons.append("clock_rate_or_time_unit_mismatch")
    if duration is None or abs(duration - float(entry["index_row"]["csv_s"])) > 1.0:
        reasons.append("index_duration_mismatch")
    if report["valid_seconds"] < protocol["quality"]["minimum_human_seconds"] or report["valid_rows"] < protocol["quality"]["minimum_human_samples"]:
        reasons.append("insufficient_human_evidence")
    if frame.speed_mps.gt(protocol["quality"]["max_speed_mps"]).any():
        reasons.append("speed_range_or_unit_requires_review")
    conflicts = pd.Series(False, index=frame.index)
    for flag in ("cs_enabled", "cruiseState_enabled"):
        if flag in frame:
            conflicts |= frame.control_source.eq("human") & pd.to_numeric(frame[flag], errors="coerce").eq(1)
    if conflicts.any():
        reasons.append("human_mask_conflicts_with_automation")
    featured = extract_features(drive)
    report.update(session_id=entry["session_id"], vehicle_id=entry["vehicle_id"], driver_id=entry["driver_id"],
        raw_sha256=entry["sha256"], status="qualified" if not reasons else "not_qualified", rejection_reasons=reasons,
        field_quality=fields, duplicate_raw_rows=int(raw.duplicated().sum()), duplicate_time_rows=int(time.dropna().duplicated().sum()),
        reversed_time_edges=int(time.diff().lt(0).sum()), median_dt_s=median_dt, expected_hz=expected_hz,
        negative_speed_excluded_rows=int(frame.speed_mps.lt(0).sum()),
        negative_speed_policy="Excluded without interpreting as reverse or unit conversion; breaks continuity, never clipped to zero",
        automation_conflicts=int(conflicts.sum()), clock_duration_s=duration,
        feature_valid_rows=featured.report["feature_valid_rows"],
        source_aEgo={"unit": protocol["input_units"]["aEgo"], "role": "diagnostic source channel; derivatives use speed", "available": "aEgo" in raw},
        context={"road_type": "unknown", "location": "unknown", "weather": "unknown", "maneuver": "unknown"},
        units=drive.metadata["units"], conversions=drive.metadata["conversions"],
        cleaning="No deletion, reordering, resampling or imputation; validity masks and segment boundaries are retained")
    return report


def fixed_split(drives, assignments):
    records = validate_sources(drives)
    assigned = [x for side in ("train", "validation", "test") for x in assignments.get(side, [])]
    if len(assigned) != len(set(assigned)):
        raise DataValidationError("A trip overlaps across split roles")
    if [len(assignments.get(s, [])) for s in ("train", "validation", "test")] != [2, 1, 1]:
        raise DataValidationError("Round five requires exactly 2/1/1 complete trips")
    actual = {d.metadata["session_id"] for d in drives}
    if set(assigned) != actual:
        raise DataValidationError("Assignments do not match the available complete trips")
    origins = {}
    for drive in drives:
        key = (drive.metadata["dataset_id"], drive.metadata["driver_id"], drive.metadata.get("original_session_id", drive.metadata["session_id"]))
        side = next(s for s in assignments if drive.metadata["session_id"] in assignments[s])
        if key in origins and origins[key] != side:
            raise DataValidationError("Original trip fragments overlap split roles")
        origins[key] = side
    return seal({"assignments": assignments, "sources": records,
                 "selection_rule": "Predeclared complete actual trip IDs; no behavior-based selection",
                 "checks": ["whole_original_trip", "file_sha256", "normalized_content", "source_path", "parent_identity", "overlapping_time_within_origin", "identical_dynamic_five_row_blocks"],
                 "test_policy": "Quality and provenance only before freeze; no test behavior statistics for fitting or mapping"})


def regular_profile(drives, protocol):
    """Reuse estimator on fixed regular-magnitude masks, preserving raw derivatives."""
    featured = []
    for drive in drives:
        d = extract_features(drive)
        frame = d.frame.copy()
        frame["acceleration_mps2"] = frame.acceleration_mps2.where(frame.acceleration_mps2 <= protocol["mapping"]["regular_accel_max_mps2"])
        frame["deceleration_mps2"] = frame.deceleration_mps2.where(frame.deceleration_mps2 <= protocol["mapping"]["regular_decel_max_mps2"])
        featured.append(LoadedDrive(frame, d.report, d.metadata))
    return estimate_profiles(featured)
