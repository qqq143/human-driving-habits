"""Compute interpretable features without bridging invalid samples or segments."""

from __future__ import annotations

import numpy as np
import pandas as pd

from drivedna_offline.data.schema import DataValidationError, LoadedDrive


def extract_features(drive: LoadedDrive) -> LoadedDrive:
    """Return a copy with backwards finite differences and valid lead headway.

    ``aEgo`` remains the source channel, when present. ``accel_mps2`` is always
    computed from speed so all records share the same documented definition.
    No smoothing, resampling or interpolation is performed.
    """
    frame = drive.frame.copy()
    required = {"t_rel_s", "speed_mps", "valid_for_profile", "segment_id", "dt_s"}
    missing = required.difference(frame.columns)
    if missing:
        raise DataValidationError(f"Feature input is missing columns: {sorted(missing)}")

    speed = pd.to_numeric(frame["speed_mps"], errors="coerce").astype(float)
    time = pd.to_numeric(frame["t_rel_s"], errors="coerce").astype(float)
    valid = frame["valid_for_profile"].fillna(False).astype(bool)
    valid &= np.isfinite(speed) & np.isfinite(time)
    dt = pd.to_numeric(frame["dt_s"], errors="coerce").astype(float)
    actual_dt = time.diff()
    segments = pd.to_numeric(frame["segment_id"], errors="coerce").astype("Float64")
    same_segment = segments.notna() & segments.eq(
        segments.shift()
    ).fillna(False)
    gap_threshold = float(drive.metadata.get("gap_threshold_s", 0.5))
    if not np.isfinite(gap_threshold) or gap_threshold <= 0:
        raise DataValidationError("gap_threshold_s must be finite and positive")
    contiguous = (
        valid
        & valid.shift(fill_value=False)
        & same_segment
        & np.isfinite(dt)
        & (dt > 0)
        & (actual_dt > 0)
        & (actual_dt <= gap_threshold + 1e-9)
        & np.isclose(dt, actual_dt, rtol=1e-9, atol=1e-9)
    )

    # Ignore any provided derivative or dt across a boundary defensively.
    safe_dt = actual_dt.where(contiguous)
    frame["dt_s"] = safe_dt
    frame["accel_mps2"] = (speed.diff() / safe_dt).where(contiguous)
    frame["jerk_mps3"] = (frame["accel_mps2"].diff() / safe_dt).where(contiguous)
    frame["acceleration_mps2"] = frame["accel_mps2"].where(frame["accel_mps2"] > 0)
    frame["deceleration_mps2"] = (-frame["accel_mps2"]).where(frame["accel_mps2"] < 0)
    frame["jerk_abs_mps3"] = frame["jerk_mps3"].abs()

    threshold = float(drive.metadata.get("min_headway_speed_mps", 1.0))
    if not np.isfinite(threshold) or threshold < 0:
        raise DataValidationError("min_headway_speed_mps must be finite and nonnegative")
    lead_valid = frame.get("lead_valid", pd.Series(False, index=frame.index))
    lead_valid = lead_valid.eq(True).fillna(False)  # noqa: E712 - nullable values
    distance = pd.to_numeric(
        frame.get("lead_distance_m", pd.Series(np.nan, index=frame.index)),
        errors="coerce",
    ).astype(float)
    finite_positive_distance = np.isfinite(distance) & (distance > 0)
    following = valid & lead_valid & finite_positive_distance & (speed > threshold)
    frame["headway_s"] = (distance / speed.where(speed > threshold)).where(following)
    frame["following_valid"] = following
    frame["stopped_lead_distance_m"] = distance.where(
        valid & lead_valid & finite_positive_distance & (speed == 0)
    )

    # An extreme finite input may overflow a difference. Such values are missing,
    # never Infinity in an exported profile.
    derived = [
        "accel_mps2", "jerk_mps3", "acceleration_mps2", "deceleration_mps2",
        "jerk_abs_mps3", "headway_s", "stopped_lead_distance_m",
    ]
    frame[derived] = frame[derived].replace([np.inf, -np.inf], np.nan)
    report = dict(drive.report)
    report["feature_valid_rows"] = {
        name: int(frame[name].notna().sum()) for name in derived
    }
    metadata = dict(drive.metadata)
    metadata["feature_method"] = {
        "acceleration": "backward_difference_of_speed",
        "jerk": "backward_difference_of_derived_acceleration",
        "smoothing": "none",
        "headway": "positive_valid_lead_distance / speed; speed > configured threshold",
        "min_headway_speed_mps": threshold,
    }
    return LoadedDrive(frame=frame, report=report, metadata=metadata)
