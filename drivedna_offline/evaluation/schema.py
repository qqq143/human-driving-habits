"""Fixed evaluation protocol, provenance and deterministic serialization."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path

import pandas as pd

from drivedna_offline.data.adapters.drivedna import load_index, load_index_drives
from drivedna_offline.data.schema import DataValidationError
from drivedna_offline.memory.schema import canonical_json
from drivedna_offline.pipeline import PROJECT_ROOT

EVALUATION_VERSION = "cross-trip-v1"
DEMO_INDEX = PROJECT_ROOT / "fixtures/evaluation_sample/index.csv"
CONTEXT_FIELDS = ("road_type", "weather", "maneuver")
FEATURE_CONFIG_FIELDS = ("gap_threshold_s", "max_speed_mps", "min_headway_speed_mps")


@dataclass(frozen=True)
class EvaluationConfig:
    """Engineering rules fixed before holdout evaluation, never fitted to it."""

    holdout_trips: int = 1
    min_metric_samples: int = 5
    regular_accel_max_mps2: float = 3.0
    regular_decel_max_mps2: float = 3.0
    matching: str = "vehicle_context"

    def __post_init__(self):
        for field in ("holdout_trips", "min_metric_samples"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise DataValidationError(f"{field} 必须为正整数。")
        for field in ("regular_accel_max_mps2", "regular_decel_max_mps2"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                raise DataValidationError(f"{field} 必须为有限正数。")
        if self.matching not in {"vehicle_context", "pooled"}:
            raise DataValidationError("matching 必须为 vehicle_context 或 pooled。")

    def to_dict(self):
        return asdict(self)


def digest(value) -> str:
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_key(drive) -> tuple[str, str, str]:
    m = drive.metadata
    return m["dataset_id"], m["driver_id"], m["session_id"]


def trip_key(drive) -> tuple[str, str, str]:
    m = drive.metadata
    return m["dataset_id"], m["driver_id"], m.get("original_session_id", m["session_id"])


def context_of(drive) -> dict:
    return {field: drive.metadata.get(field, "unknown") for field in CONTEXT_FIELDS}


def cohort_of(drive, config: EvaluationConfig) -> tuple:
    # A source namespace is always retained, even in exploratory pooled mode.
    if config.matching == "pooled":
        return (drive.metadata["dataset_id"], "pooled")
    return (drive.metadata["dataset_id"], drive.metadata["vehicle_id"], *context_of(drive).values())


def load_evaluation_index(path: str | Path, **options):
    """Use the existing reader; optional index annotations are explicit metadata."""
    index = load_index(path)
    drives = load_index_drives(path, **options)
    for drive, (_, row) in zip(drives, index.iterrows(), strict=True):
        for field in (*CONTEXT_FIELDS, "context_source", "original_drive", "original_source_sha256"):
            if field in row and pd.notna(row[field]) and str(row[field]).strip():
                drive.metadata["original_session_id" if field == "original_drive" else field] = str(row[field]).strip()
        # An annotation without an identified source is not a verified scenario.
        if not drive.metadata.get("context_source"):
            for field in CONTEXT_FIELDS:
                drive.metadata[field] = "unknown"
        drive.metadata.setdefault("original_session_id", drive.metadata["session_id"])
    return drives


def load_evaluation_demo():
    return load_evaluation_index(
        DEMO_INDEX, dataset_id="synthetic-evaluation-fixture",
        dataset_revision="evaluation-fixture-v1", source_kind="synthetic_fixture",
    )
