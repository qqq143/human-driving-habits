"""DriveDNA-Sample CSV adapter, with no network access or identity guessing."""

from __future__ import annotations

import csv
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
import re
from typing import Any, BinaryIO, Mapping

import numpy as np
import pandas as pd

from ..schema import DataValidationError, ImportConfig, LoadedDrive


SOURCE_DOCUMENTATION = "https://huggingface.co/datasets/HenryYHW/DriveDNA-Sample"
OPTIONAL_FIELDS = (
    "is_human", "aEgo", "leadOne_status", "leadOne_dRel", "leadOne_vRel",
    "yawRate", "actual_curvature", "steeringAngleDeg",
)
NORMALIZED_FIELDS = {
    "source_row", "t_rel_s", "video_time_s", "speed_mps", "raw_speed", "control_source",
    "valid_for_profile", "segment_id", "dt_s", "quality_flags", "lead_valid",
    "lead_distance_m", "lead_rel_speed_mps",
    "accel_mps2", "jerk_mps3", "acceleration_mps2", "deceleration_mps2",
    "jerk_abs_mps3", "headway_s", "following_valid", "stopped_lead_distance_m",
}


def _read_csv(source: str | Path | bytes | BinaryIO, source_name: str | None = None) -> tuple[pd.DataFrame, bytes, str]:
    try:
        if isinstance(source, (str, Path)):
            path = Path(source)
            contents = path.read_bytes()
            ref = source_name or str(path.resolve())
        elif isinstance(source, bytes):
            contents = source
            ref = source_name or "in_memory.csv"
        else:
            # UploadedFile and BytesIO provide getvalue without changing a cursor.
            if hasattr(source, "getvalue"):
                contents = source.getvalue()
            else:
                contents = source.read()
            if isinstance(contents, str):
                contents = contents.encode("utf-8")
            ref = source_name or str(getattr(source, "name", "in_memory.csv"))
        decoded = contents.decode("utf-8-sig")
        reader = csv.reader(StringIO(decoded), strict=True)
        header = next((row for row in reader if row), None)
        if not header:
            raise DataValidationError("CSV 为空或缺少表头。")
        if any(not item or item != item.strip() for item in header):
            raise DataValidationError("CSV 列名不能为空或带首尾空白。")
        if len(header) != len(set(header)):
            raise DataValidationError("CSV 含重复列名，无法确定信号来源。")
        # Reject ragged lines instead of silently shifting columns or accepting
        # pandas' implicit index inference for an extra cell.
        source_rows = []
        previous_line = reader.line_num
        for row in reader:
            row_number = previous_line + 1
            previous_line = reader.line_num
            if not row:
                continue
            if len(row) != len(header):
                raise DataValidationError(f"CSV 第 {row_number} 条记录的字段数与表头不同。")
            source_rows.append(row_number)
        frame = pd.read_csv(
            BytesIO(contents), encoding="utf-8-sig", on_bad_lines="error",
            dtype={field: "string" for field in (
                "driver", "drive", "car_model", "csv_schema", "original_drive",
                "original_source_sha256", "road_type", "weather", "maneuver", "context_source",
            )},
        )
        if frame.empty:
            raise DataValidationError("CSV 没有数据行。")
        if len(source_rows) != len(frame):
            raise DataValidationError("CSV 含歧义空白记录；无法可靠对应原始行号。")
        frame.attrs["source_rows"] = source_rows
        return frame, contents, ref
    except DataValidationError:
        raise
    except (OSError, UnicodeError, csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError, TypeError, AttributeError) as exc:
        raise DataValidationError(f"无法读取 UTF-8 CSV：{exc}") from exc


def _number(frame: pd.DataFrame, field: str) -> pd.Series:
    if field not in frame:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    values = pd.to_numeric(frame[field], errors="coerce").astype(float)
    return values.where(np.isfinite(values))


def _binary(frame: pd.DataFrame, field: str, allow_bool_strings: bool = False) -> pd.Series:
    if field not in frame:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    values = frame[field]
    if allow_bool_strings:
        values = values.astype(str).str.lower().replace({"true": "1", "false": "0"})
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    return numeric.where(numeric.isin([0.0, 1.0]))


def load_drive(
    source: str | Path | bytes | BinaryIO,
    config: ImportConfig,
    source_name: str | None = None,
) -> LoadedDrive:
    """Read a complete or legacy drive, preserving source order and every row.

    Acceleration is deliberately not calculated here. ``dt_s`` exists only
    between adjacent valid human samples in the same uninterrupted segment.
    """
    if not isinstance(config, ImportConfig):
        raise DataValidationError("config 必须是经过校验的 ImportConfig。")
    frame, contents, source_ref = _read_csv(source, source_name)
    collisions = sorted(NORMALIZED_FIELDS.intersection(frame.columns))
    if collisions:
        raise DataValidationError(f"原始 CSV 与规范/派生字段重名：{collisions}；请使用原始 DriveDNA 列名。")
    schema = config.csv_schema
    if schema == "auto":
        schema = "drivedna_v1" if "time_s" in frame else "legacy_gnss_removed"
    time_field = "time_s" if schema == "drivedna_v1" else "t"
    required_missing = [field for field in (time_field, "vEgo") if field not in frame]
    if required_missing:
        raise DataValidationError(f"缺少必要字段 {required_missing}；支持 time_s/vEgo 或旧格式 t/vEgo。")
    missing_fields = [field for field in OPTIONAL_FIELDS if field not in frame]
    raw_columns = frame.columns.tolist()
    frame = frame.copy()
    count = len(frame)
    speed_factor = 1.0 if config.speed_unit == "m/s" else 1 / 3.6
    time_factor = 1.0 if config.time_unit == "s" else 0.001
    distance_factor = 1.0 if config.distance_unit == "m" else 0.01
    frame["source_row"] = frame.attrs["source_rows"]
    frame["t_rel_s"] = _number(frame, time_field) * time_factor
    frame["video_time_s"] = frame["t_rel_s"]
    frame["speed_mps"] = _number(frame, "vEgo") * speed_factor
    frame["raw_speed"] = frame["vEgo"]

    human_mask = _binary(frame, "is_human")
    frame["control_source"] = np.select(
        [human_mask.eq(1), human_mask.eq(0)], ["human", "automated"], default="unknown",
    )
    time = frame["t_rel_s"]
    finite_nonnegative = time.notna() & time.ge(0)
    # A rollback cannot make its later, still-out-of-order points acceptable.
    # Recovery begins only above the previous high-water mark, in a new segment.
    previous_max = time.where(finite_nonnegative).cummax().ffill().shift(1)
    nonmonotonic = finite_nonnegative & previous_max.notna() & time.le(previous_max)
    valid_time = finite_nonnegative & ~nonmonotonic
    speed = frame["speed_mps"]
    valid_speed = speed.notna() & speed.between(0, config.max_speed_mps)
    valid = valid_time & valid_speed & human_mask.eq(1)
    frame["valid_for_profile"] = valid

    raw_dt = time.diff()
    # Decimal CSV clocks may produce dt=0.5000000000000001 at a 0.5 s
    # boundary. Match the feature extractor's absolute round-off tolerance.
    gap = raw_dt.gt(config.gap_threshold_s + 1e-9)
    control_switch = frame["control_source"].ne(frame["control_source"].shift(1))
    control_switch.iloc[0] = False
    continuation = valid & valid.shift(1, fill_value=False) & raw_dt.gt(0) & ~gap
    starts = valid & ~continuation
    frame["segment_id"] = starts.cumsum().where(valid).astype("Int64")
    frame["dt_s"] = raw_dt.where(continuation)

    lead_status = _binary(frame, "leadOne_status", allow_bool_strings=True)
    frame["lead_valid"] = lead_status.map({1.0: True, 0.0: False}).astype("boolean")
    distance = _number(frame, "leadOne_dRel") * distance_factor
    frame["lead_distance_m"] = distance.where(distance.ge(0))
    frame["lead_rel_speed_mps"] = _number(frame, "leadOne_vRel") * speed_factor
    flags: list[list[str]] = [[] for _ in range(count)]

    def mark(mask: pd.Series, label: str) -> None:
        for position in np.flatnonzero(mask.to_numpy(dtype=bool)):
            flags[position].append(label)

    mark(~finite_nonnegative, "invalid_time")
    mark(nonmonotonic, "nonmonotonic_time")
    mark(speed.isna(), "missing_or_invalid_speed")
    mark(speed.notna() & ~valid_speed, "speed_out_of_range_check_units")
    mark(human_mask.eq(0), "automated_control")
    mark(human_mask.isna(), "unknown_control")
    mark(gap, "time_gap")
    mark(control_switch, "control_switch")
    mark(lead_status.isna(), "unknown_lead_validity")
    mark(distance.isna() | distance.lt(0), "missing_or_invalid_lead_distance")
    frame["quality_flags"] = [";".join(row_flags) for row_flags in flags]

    warnings: list[str] = []
    if missing_fields:
        warnings.append("缺失可选字段：" + ", ".join(missing_fields))
    if "is_human" in missing_fields:
        warnings.append("缺少 is_human，控制来源全部为 unknown；不生成可用的人工驾驶统计。")
    if schema == "legacy_gnss_removed":
        warnings.append("旧格式仅用于读取与曲线检查，不能据此证明人工驾驶身份。")
    if config.dataset_revision == "unverified":
        warnings.append("数据版本尚未核实；真实数据验收需固定来源版本。")
    if int((~valid_speed).sum()):
        warnings.append("存在无效或超范围速度；请核对单位与传感器数据。")
    if int((~valid_time).sum()):
        warnings.append("存在无效、重复或逆序时间；保留原始行，不排序或压缩时间轴。")
    if gap.any():
        warnings.append("时间缺口已断开片段；缺口两侧不计算导数。")
    if not valid.any():
        warnings.append("没有可用于画像的有效人工驾驶采样。")

    flag_counts: dict[str, int] = {}
    for row_flags in flags:
        for flag in row_flags:
            flag_counts[flag] = flag_counts.get(flag, 0) + 1
    report = {
        "total_rows": count,
        "human_rows": int(human_mask.eq(1).sum()),
        "automated_rows": int(human_mask.eq(0).sum()),
        "unknown_rows": int(human_mask.isna().sum()),
        "valid_rows": int(valid.sum()),
        "excluded_rows": int((~valid).sum()),
        "segment_count": int(starts.sum()),
        "valid_seconds": float(frame["dt_s"].sum()),
        "invalid_time_rows": int((~valid_time).sum()),
        "invalid_speed_rows": int((~valid_speed).sum()),
        "time_gap_count": int(gap.sum()),
        "control_switch_count": int(control_switch.sum()),
        "missing_fields": missing_fields,
        "missing_value_counts": {field: int(frame[field].isna().sum()) for field in raw_columns},
        "quality_flag_counts": flag_counts,
        "warnings": warnings,
    }
    metadata = {
        **asdict(config),
        "csv_schema": schema,
        "source_ref": source_ref,
        "sha256": sha256(contents).hexdigest(),
        "missing_fields": missing_fields,
        "raw_columns": raw_columns,
        "source_documentation": SOURCE_DOCUMENTATION,
        "field_mapping": {
            "t_rel_s": time_field, "video_time_s": time_field, "speed_mps": "vEgo",
            "control_source": "is_human", "lead_valid": "leadOne_status",
            "lead_distance_m": "leadOne_dRel", "lead_rel_speed_mps": "leadOne_vRel",
        },
        "units": {"t_rel_s": "s", "video_time_s": "s", "speed_mps": "m/s", "lead_distance_m": "m", "lead_rel_speed_mps": "m/s"},
        "conversions": {"speed_multiplier": speed_factor, "time_multiplier": time_factor, "distance_multiplier": distance_factor},
        "control_rule": "numeric is_human == 1: human; == 0: automated; otherwise unknown",
        "lead_relative_speed_convention": "source leadOne_vRel preserved (lead speed minus ego speed); verify against source revision at real-data acceptance",
        "time_policy": "source order and clock retained; invalid rows, control changes and gaps break derivatives",
    }
    return LoadedDrive(frame=frame, report=report, metadata=metadata)


def _safe_component(value: Any, field: str) -> str:
    if pd.isna(value):
        raise DataValidationError(f"index.csv 的 {field} 不能缺失。")
    value = str(value)
    # Windows-safe components also prevent escaping the dataset root on POSIX.
    if (
        not value or value != value.strip() or value in {".", ".."}
        or re.search(r'[<>:"/\\|?*\x00-\x1f]', value)
        or value.endswith((".", " "))
        or re.fullmatch(r"(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?", value)
    ):
        raise DataValidationError(f"index.csv 的 {field} 包含不安全路径组件：{value!r}。")
    return value


def load_index(source: str | Path | bytes | BinaryIO) -> pd.DataFrame:
    """Validate DriveDNA's index and construct paths only from explicit IDs."""
    index, _, _ = _read_csv(source)
    required = ["car_model", "driver", "drive", "csv_schema"]
    missing = [field for field in required if field not in index]
    if missing:
        raise DataValidationError(f"index.csv 缺少必要字段：{missing}。")
    for field in ("car_model", "driver", "drive"):
        index[field] = [_safe_component(value, field) for value in index[field]]
    if not index["csv_schema"].isin(["drivedna_v1", "legacy_gnss_removed"]).all():
        raise DataValidationError("index.csv 含不支持或缺失的 csv_schema。")
    if index.duplicated(["driver", "drive"]).any():
        raise DataValidationError("index.csv 存在重复的 driver/drive 行程身份。")
    index["relative_csv_path"] = [
        f"Dataset/{row.car_model}/{row.driver}/{row.drive}/{row.drive}.csv"
        for row in index.itertuples(index=False)
    ]
    return index


def config_from_index(row: Mapping[str, Any] | pd.Series, **overrides: Any) -> ImportConfig:
    """Convert a validated index row to explicit metadata for the adapter."""
    missing = [field for field in ("driver", "drive", "car_model", "csv_schema") if field not in row]
    if missing:
        raise DataValidationError(f"index.csv 行缺少必要字段：{missing}。")
    for field in ("driver", "drive", "car_model"):
        _safe_component(row[field], field)
    if row["csv_schema"] not in {"drivedna_v1", "legacy_gnss_removed"}:
        raise DataValidationError("index.csv 行的 csv_schema 无效。")
    identity = {
        "driver_id": str(row["driver"]), "session_id": str(row["drive"]),
        "vehicle_id": str(row["car_model"]), "csv_schema": str(row["csv_schema"]),
    }
    conflicting = [key for key in identity if key in overrides and overrides[key] != identity[key]]
    if conflicting:
        raise DataValidationError(f"不能用导入选项覆盖 index.csv 的身份/格式：{conflicting}。")
    return ImportConfig(**{**identity, **overrides})


def load_index_drives(index_path: str | Path, **overrides: Any) -> list[LoadedDrive]:
    """Load all drives beside a local index; paths must remain below its root."""
    index_path = Path(index_path).resolve()
    root = index_path.parent
    index = load_index(index_path)
    drives: list[LoadedDrive] = []
    for _, row in index.iterrows():
        candidates = [(root / "Dataset" / row.car_model / row.driver / (row.drive + ".csv")).resolve(),
                      (root / row["relative_csv_path"]).resolve()]
        if any(not p.is_relative_to(root) for p in candidates):
            raise DataValidationError("index.csv 的数据路径越过了数据集目录。")
        existing = [p for p in candidates if p.is_file()]
        if len(existing) > 1:
            raise DataValidationError("同一索引行程存在多个路径，请先核对重复文件。")
        path = existing[0] if existing else candidates[0]
        loaded = load_drive(path, config_from_index(row, **overrides))
        loaded.metadata["index_source_ref"] = str(index_path)
        # These values are metadata only; do not replace the recorded clock.
        for field in ("video_s", "csv_s", "csv_hz"):
            if field in row:
                number = pd.to_numeric(row[field], errors="coerce")
                loaded.metadata[field] = float(number) if pd.notna(number) and np.isfinite(number) else None
        if loaded.metadata.get("video_s") is not None:
            beyond = int(loaded.frame["video_time_s"].gt(loaded.metadata["video_s"]).sum())
            loaded.report["rows_beyond_video"] = beyond
            if beyond:
                loaded.report["warnings"].append(f"有 {beyond} 行信号晚于 index.csv 的视频结束时间。")
        drives.append(loaded)
    return drives
