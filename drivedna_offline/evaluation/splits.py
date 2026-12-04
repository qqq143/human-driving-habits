"""Whole-original-trip partitions, duplicate checks and replayable manifests."""

from collections import defaultdict
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from drivedna_offline.data.schema import DataValidationError
from .schema import (CONTEXT_FIELDS, FEATURE_CONFIG_FIELDS, EVALUATION_VERSION,
                     EvaluationConfig, context_of, digest, file_key, trip_key)


def source_record(drive) -> dict:
    m, frame = drive.metadata, drive.frame
    # Include the normalized input and segmentation, not derived features or wall time.
    columns = sorted(set(m["raw_columns"]) | {
        "source_row", "t_rel_s", "speed_mps", "control_source", "valid_for_profile",
        "segment_id", "dt_s", "lead_valid", "lead_distance_m",
    })
    content = frame[columns].to_csv(index=False, float_format="%.17g").encode("utf-8")
    times = frame.loc[np.isfinite(frame["t_rel_s"]), "t_rel_s"]
    return {
        "file_key": list(file_key(drive)), "trip_key": list(trip_key(drive)),
        "source_ref": m["source_ref"], "sha256": m["sha256"],
        "normalized_sha256": sha256(content).hexdigest(),
        "dataset_revision": m["dataset_revision"], "source_kind": m["source_kind"],
        "vehicle_id": m["vehicle_id"], "context": context_of(drive),
        "context_source": m.get("context_source", "unknown"),
        "original_source_sha256": m.get("original_source_sha256"),
        "time_start_s": float(times.min()) if len(times) else None,
        "time_end_s": float(times.max()) if len(times) else None,
        "raw_columns": sorted(m["raw_columns"]),
        "units": {field: m[field] for field in ("speed_unit", "time_unit", "distance_unit")},
        "feature_config": {field: m[field] for field in FEATURE_CONFIG_FIELDS},
    }


def validate_sources(drives) -> list[dict]:
    if not drives:
        raise DataValidationError("没有可划分的行程。")
    records = []
    file_keys, file_hashes, normalized_hashes, source_paths, parent_ids = set(), set(), set(), set(), {}
    intervals = defaultdict(list)
    windows = {}
    for drive in sorted(drives, key=file_key):
        m = drive.metadata
        for field in ("dataset_id", "driver_id", "session_id", "sha256", "source_ref"):
            if not isinstance(m.get(field), str) or not m[field].strip():
                raise DataValidationError(f"缺少可追溯的 {field}。")
        original_id = m.get("original_session_id", m["session_id"])
        if not isinstance(original_id, str) or not original_id.strip():
            raise DataValidationError("原始行程身份不能为空。")
        record = source_record(drive)
        key, origin = file_key(drive), trip_key(drive)
        if key in file_keys:
            raise DataValidationError("重复行程文件身份；不能把同一文件当作独立行程。")
        if record["sha256"] in file_hashes or record["normalized_sha256"] in normalized_hashes or record["source_ref"] in source_paths:
            raise DataValidationError("重复文件或重复来源路径，拒绝重复证据。")
        file_keys.add(key)
        file_hashes.add(record["sha256"])
        normalized_hashes.add(record["normalized_sha256"])
        source_paths.add(record["source_ref"])
        parent = record["original_source_sha256"]
        for provenance_hash in (record["sha256"], parent):
            if not provenance_hash:
                continue
            if provenance_hash in parent_ids and parent_ids[provenance_hash] != origin:
                raise DataValidationError("同一原始文件被标成不同原始行程，可能导致重叠泄漏。")
            parent_ids[provenance_hash] = origin
        for previous in intervals[origin]:
            if record["vehicle_id"] != previous["vehicle_id"] or record["context"] != previous["context"]:
                raise DataValidationError("同一原始行程的片段车辆或场景标注冲突。")
            if record["time_start_s"] is None or previous["time_start_s"] is None:
                raise DataValidationError("片段时钟缺失，无法证明片段不重叠。")
            if max(record["time_start_s"], previous["time_start_s"]) <= min(record["time_end_s"], previous["time_end_s"]):
                raise DataValidationError("同一原始行程的片段时间重叠。")
        intervals[origin].append(record)
        # A five-row exact signal block is conservative evidence of a copied
        # fragment, even if the caller relabelled its trip/driver/file name.
        raw = drive.frame[sorted(m["raw_columns"])]
        row_hashes = pd.util.hash_pandas_object(raw, index=False).to_numpy().tobytes()
        # pandas hashes each row into eight bytes; column names bind the schema.
        schema = tuple(raw.columns)
        speed = drive.frame["speed_mps"]
        rolling = speed.rolling(5, min_periods=2)
        dynamic = (rolling.max() > rolling.min()).to_numpy()[4:]
        for start in np.flatnonzero(dynamic):
            block = (schema, row_hashes[start * 8:(start + 5) * 8])
            previous = windows.get(block)
            if previous is not None and previous != key:
                raise DataValidationError("检测到跨文件重叠信号片段（连续 5 行完全相同）；请核对原始行程。")
            windows[block] = key
        records.append(record)
    # Convert units before comparison, but use identical validity thresholds.
    if len({digest(record["feature_config"]) for record in records}) != 1:
        raise DataValidationError("所有实验行程必须使用相同的有效样本与特征阈值。")
    return records


def inventory(drives, config: EvaluationConfig | None = None) -> dict:
    config = config or EvaluationConfig()
    records = validate_sources(drives)
    users = defaultdict(list)
    for drive in sorted(drives, key=file_key):
        users[file_key(drive)[:2]].append(drive)
    summaries = []
    for (dataset_id, driver_id), items in sorted(users.items()):
        trips = defaultdict(list)
        for drive in items:
            trips[trip_key(drive)].append(drive)
        trip_rows = []
        for key, fragments in sorted(trips.items()):
            fields = sorted({field for item in fragments for field in item.metadata["raw_columns"]})
            trip_rows.append({
                "trip_key": list(key), "original_session_id": key[2],
                "source_files": len(fragments),
                "vehicle_id": fragments[0].metadata["vehicle_id"],
                "context": context_of(fragments[0]),
                "valid_samples": sum(item.report["valid_rows"] for item in fragments),
                "valid_human_seconds": float(sum(item.report["valid_seconds"] for item in fragments)),
                "available_fields": fields,
                "missing_fields": sorted({field for item in fragments for field in item.report["missing_fields"]}),
                "missing_value_counts": {field: sum(int(item.frame[field].isna().sum()) if field in item.frame else len(item.frame) for item in fragments) for field in fields},
            })
        valid_trips = sum(row["valid_samples"] > 0 for row in trip_rows)
        summaries.append({
            "dataset_id": dataset_id, "driver_id": driver_id,
            "independent_trips": len(trips), "trips_with_human_samples": valid_trips,
            "vehicles": sorted({item.metadata["vehicle_id"] for item in items}),
            "valid_human_seconds": float(sum(item.report["valid_seconds"] for item in items)),
            "available_fields": sorted({field for row in trip_rows for field in row["available_fields"]}),
            "can_split": len(trips) > config.holdout_trips,
            "cross_trip_candidate": valid_trips > config.holdout_trips,
            "reason": "eligible_subject_to_split_metric_and_condition_coverage" if valid_trips > config.holdout_trips else "insufficient_independent_human_trips",
            "source_kinds": sorted({item.metadata["source_kind"] for item in items}),
            "trips": trip_rows,
        })
    return {"users": summaries, "sources": records,
            "real_data_conclusion": "pending_validation",
            "note": "Counts describe supplied explicit trip identities; independent recording provenance still requires verification."}


def make_split(drives, config: EvaluationConfig | None = None, assignments: dict | None = None) -> dict:
    config = config or EvaluationConfig()
    sources = validate_sources(drives)
    groups = defaultdict(set)
    for drive in drives:
        groups[file_key(drive)[:2]].add(trip_key(drive))
    if assignments is None:
        assignments = {}
        for _, trips in sorted(groups.items()):
            ordered = sorted(trips)
            if len(ordered) <= config.holdout_trips:
                assignments.update({key: "excluded" for key in ordered})
            else:
                assignments.update({key: "train" for key in ordered[:-config.holdout_trips]})
                assignments.update({key: "holdout" for key in ordered[-config.holdout_trips:]})
    all_keys = {trip_key(drive) for drive in drives}
    if set(assignments) != all_keys or not set(assignments.values()) <= {"train", "holdout", "excluded"}:
        raise DataValidationError("划分必须且只能为每个原始行程指定 train/holdout/excluded。")
    for user, trips in groups.items():
        sides = {assignments[key] for key in trips}
        if sides != {"excluded"} and not {"train", "holdout"} <= sides:
            raise DataValidationError(f"参与用户 {user} 必须同时有建模和留出行程。")
    manifest = {
        "schema_version": "1.0", "evaluation_version": EVALUATION_VERSION,
        "config": config.to_dict(), "sources": sources,
        "assignments": [{"trip_key": list(key), "side": assignments[key]} for key in sorted(assignments)],
        "selection_rule": "explicit assignments or last lexical original trip IDs; IDs are not calendar dates",
        "leakage_checks": ["whole_original_trip", "duplicate_sha256_normalized_content_and_path", "parent_source_identity",
                           "same_origin_time_ranges", "exact_five_row_blocks", "identical_feature_rules"],
    }
    manifest["split_id"] = digest(manifest)
    return manifest


def validate_split(drives, manifest: dict) -> tuple[EvaluationConfig, dict]:
    if not isinstance(manifest, dict):
        raise DataValidationError("划分清单必须为 JSON 对象。")
    try:
        config = EvaluationConfig(**manifest["config"])
        assignments = {}
        for entry in manifest["assignments"]:
            key = tuple(entry["trip_key"])
            if key in assignments:
                raise DataValidationError("同一原始行程重复划分或同时出现在两侧。")
            assignments[key] = entry["side"]
        expected = make_split(drives, config, assignments)
        if expected != manifest:
            raise DataValidationError("划分清单与当前文件、单位、配置或摘要不一致，拒绝复用。")
        return config, assignments
    except (KeyError, TypeError) as exc:
        raise DataValidationError(f"无效的划分清单：{exc}") from exc


def read_split(path):
    try:
        with open(path, encoding="utf-8-sig") as stream:
            return json.load(stream)
    except (OSError, ValueError) as exc:
        raise DataValidationError(f"无法读取划分清单：{exc}") from exc
