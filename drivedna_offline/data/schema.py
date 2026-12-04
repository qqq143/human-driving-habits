"""Validated import configuration and normalized drive containers."""

from dataclasses import dataclass
from math import isfinite
from typing import Any

import pandas as pd


class DataValidationError(ValueError):
    """An input cannot be interpreted without guessing its meaning."""


@dataclass(frozen=True)
class ImportConfig:
    """Explicit identity, provenance and units for one independent drive.

    Unit options describe the values in the input CSV. They are declarations,
    not automatically inferred labels. Plausibility checks cannot detect every
    incorrectly declared unit.
    """

    dataset_id: str = "DriveDNA-Sample"
    dataset_revision: str = "unverified"
    driver_id: str = ""
    session_id: str = ""
    vehicle_id: str = "unknown"
    source_kind: str = "real"
    csv_schema: str = "auto"
    speed_unit: str = "m/s"
    time_unit: str = "s"
    distance_unit: str = "m"
    gap_threshold_s: float = 0.5
    max_speed_mps: float = 90.0
    min_headway_speed_mps: float = 1.0

    def __post_init__(self) -> None:
        for name in ("dataset_id", "dataset_revision", "driver_id", "session_id", "vehicle_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise DataValidationError(f"{name} 必须显式填写；不能从车辆或文件名推测驾驶员身份。")
            if value != value.strip():
                raise DataValidationError(f"{name} 不能包含首尾空白。")
        choices = {
            "source_kind": {"real", "synthetic_fixture"},
            "csv_schema": {"auto", "drivedna_v1", "legacy_gnss_removed"},
            "speed_unit": {"m/s", "km/h"},
            "time_unit": {"s", "ms"},
            "distance_unit": {"m", "cm"},
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise DataValidationError(f"不支持的 {name}={getattr(self, name)!r}；可选 {sorted(allowed)}。")
        for name in ("gap_threshold_s", "max_speed_mps", "min_headway_speed_mps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
                raise DataValidationError(f"{name} 必须为有限正数。")
        if self.min_headway_speed_mps >= self.max_speed_mps:
            raise DataValidationError("min_headway_speed_mps 必须小于 max_speed_mps。")


@dataclass
class LoadedDrive:
    """All source rows, normalized columns, and JSON-compatible provenance."""

    frame: pd.DataFrame
    report: dict[str, Any]
    metadata: dict[str, Any]
