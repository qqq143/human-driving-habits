"""Causal local linear regression; raw signals and old labels are never replaced."""
from collections import deque
import math
import numpy as np


def causal_derivatives(times, speeds, segments, valid, *, window_seconds=.5,
                       minimum_span_seconds=.3, gap_seconds=.5):
    """Use ONLY the supplied history; reset at every invalid row/boundary.

    This is a diagnostic/feature estimate, not a correction of measured truth.
    Prediction callers must supply only their own five-second input window.
    """
    if not (0 < minimum_span_seconds <= window_seconds and gap_seconds > 0):
        raise ValueError("Invalid causal estimation window")
    n = len(times)
    if any(len(x) != n for x in (speeds, segments, valid)):
        raise ValueError("Unaligned input signals")
    a, j = np.full(n, np.nan), np.full(n, np.nan)
    history = deque()
    previous = None
    repeated = edges = resets = 0
    for i, (t, v, segment, usable) in enumerate(zip(times, speeds, segments, valid)):
        okay = bool(usable) and math.isfinite(t) and math.isfinite(v) and v >= 0 and segment is not None
        continuous = (okay and previous is not None and segment == previous[2]
                      and 0 < t-previous[0] <= gap_seconds+1e-9)
        if not continuous:
            history.clear()
            resets += 1
        if not okay:
            previous = None
            continue
        if continuous:
            edges += 1
            repeated += abs(v-previous[1]) <= 1e-8
        history.append((t, v))
        while history and t-history[0][0] > window_seconds+1e-9:
            history.popleft()
        if len(history) >= 3 and t-history[0][0] >= minimum_span_seconds-1e-9:
            # Center in local time to avoid cancellation on epoch timestamps.
            x = np.array([h[0]-t for h in history])
            y = np.array([h[1] for h in history])
            x -= x.mean()
            denominator = float(x @ x)
            if denominator > 1e-12:
                a[i] = float(x @ (y-y.mean()) / denominator)
                if continuous and i and np.isfinite(a[i-1]):
                    j[i] = (a[i]-a[i-1])/(t-previous[0])
        previous = (t, v, segment)
    return a, j, {"valid_edges": edges, "repeated_speed_edges": int(repeated),
                  "repeated_speed_fraction": repeated/edges if edges else None,
                  "resets": resets, "future_samples_used": 0,
                  "interpretation": "update-cadence diagnostic, not proof of sensor error"}


def extract_records(drive, assignment, config):
    """Deterministic time anchors inside accepted human segments; no test read."""
    from drivedna_offline.features.extract import extract_features
    if assignment["role"] not in ("train", "validation"):
        raise ValueError("Test role cannot construct personal driving samples")
    if drive.metadata["driver_id"] != assignment["driver_id"] or drive.metadata["dataset_id"] != assignment["dataset_id"]:
        raise ValueError("Explicit identity mismatch")
    featured = extract_features(drive)
    f = featured.frame
    t, v = f.t_rel_s.to_numpy(float), f.speed_mps.to_numpy(float)
    segments = f.segment_id.astype(object).where(f.segment_id.notna(), None).to_numpy()
    valid = f.valid_for_profile.fillna(False).to_numpy(bool)
    settings = config["signal"]
    a, j, diagnostic = causal_derivatives(t, v, segments, valid,
        **{k: settings[k] for k in ("window_seconds", "minimum_span_seconds", "gap_seconds")})
    raw_a, raw_j = f.accel_mps2.to_numpy(float), f.jerk_mps3.to_numpy(float)
    records = []
    last_time, last_segment = None, None
    for i in range(len(f)):
        if not valid[i] or not np.isfinite(a[i]):
            continue
        if segments[i] == last_segment and last_time is not None and t[i]-last_time < settings["anchor_seconds"]-1e-9:
            continue
        last_time, last_segment = t[i], segments[i]
        acceleration = float(a[i])
        action = "acceleration" if acceleration >= config["habit"]["min_abs_acceleration_mps2"] else "deceleration" if acceleration <= -config["habit"]["min_abs_acceleration_mps2"] else "steady"
        records.append({"dataset_id": assignment["dataset_id"], "driver_id": assignment["driver_id"],
            "trip_key": assignment["trip_key"], "sha256": assignment["sha256"], "role": assignment["role"],
            "time_s": float(t[i]), "segment_id": int(segments[i]), "speed_mps": float(v[i]),
            "action": action, "acceleration_mps2": acceleration,
            "raw_acceleration_mps2": float(raw_a[i]) if np.isfinite(raw_a[i]) else None,
            "raw_jerk_mps3": float(raw_j[i]) if np.isfinite(raw_j[i]) else None,
            "estimated_jerk_mps3": float(j[i]) if np.isfinite(j[i]) else None,
            "headway_s": float(f.headway_s.iloc[i]) if np.isfinite(f.headway_s.iloc[i]) else None,
            "road_type": "unknown"})
    return records, {**diagnostic, "trip_key": assignment["trip_key"], "role": assignment["role"],
        "source_vehicle": assignment.get("vehicle_id"), "samples": len(records),
        "valid_human_seconds": drive.report["valid_seconds"], "source_sha256": assignment["sha256"],
        "missing_fields": drive.report.get("missing_fields", [])}
