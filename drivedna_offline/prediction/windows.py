"""Causal exact-timestamp windows, preserving source segments and whole trips."""
from dataclasses import dataclass
from collections import Counter

import numpy as np
import pandas as pd

from drivedna_offline.features.extract import extract_features
from .common import digest


def feature_names(config):
    step = config["sample_step_seconds"]
    count = round(config["history_seconds"] / step)
    return ([f"speed_mps@{-i * step:.1f}s" for i in range(count, -1, -1)] +
            [f"accel_mps2@{-i * step:.1f}s" for i in range(count - 1, -1, -1)])


def categorize(history, config):
    count = round(config["strata"]["lookback_seconds"] / config["sample_step_seconds"])
    tail = history[-count-1:]
    if np.max(tail) <= config["strata"]["stopped_max_mps"]:
        return "stopped"
    change = (tail[-1] - tail[0]) / (count * config["sample_step_seconds"])
    limit = config["strata"]["near_constant_abs_acceleration_mps2"]
    return "accelerating" if change > limit else "decelerating" if change < -limit else "near_constant"


@dataclass
class Samples:
    X: np.ndarray
    y: np.ndarray
    history: np.ndarray
    metadata: pd.DataFrame
    diagnostics: list


def build_samples(drives, config, role):
    """Only X enters estimators; source IDs, strata and targets are separate.

    51 speed points cover [-5,0]. 50 accelerations use differences supported
    entirely by those points; no hidden t-5.1 input or first-row imputation.
    """
    step, stride = config["sample_step_seconds"], config["anchor_stride_seconds"]
    past, future = round(config["history_seconds"] / step), round(config["future_seconds"] / step)
    offsets = np.arange(-past, future + 1) * step
    tolerance = config["timestamp_tolerance_seconds"]
    xs, ys, histories, records, diagnostics = [], [], [], [], []
    identities = set()
    for drive in drives:
        meta = drive.metadata
        identity = (meta["dataset_id"], meta["driver_id"], meta["session_id"])
        if identity in identities:
            raise ValueError("Duplicate trip in sample construction")
        identities.add(identity)
        frame = extract_features(drive).frame
        origin_times = frame.loc[np.isfinite(frame.t_rel_s), "t_rel_s"]
        if origin_times.empty:
            diagnostics.append({"trip_id": meta["session_id"], "accepted": 0, "rejected": {"no_clock": len(frame)}})
            continue
        origin = float(origin_times.iloc[0])
        counts = Counter()
        accepted = 0
        # Grouping never concatenates different source segments or sorts the clock.
        for segment_id, segment in frame.loc[frame.valid_for_profile].groupby("segment_id", sort=False):
            t = segment.t_rel_s.to_numpy(float)
            v = segment.speed_mps.to_numpy(float)
            a = segment.accel_mps2.to_numpy(float)
            source_rows = segment.source_row.to_numpy(int)
            for i, anchor in enumerate(t):
                tick = (anchor - origin) / stride
                if abs(tick - round(tick)) * stride > tolerance:
                    continue
                if i < past or i + future >= len(t):
                    counts["insufficient_segment_history_or_future"] += 1
                    continue
                actual = t[i-past:i+future+1]
                if not np.all(np.abs(actual - (anchor + offsets)) <= tolerance):
                    counts["timestamp_grid_mismatch"] += 1
                    continue
                rows = source_rows[i-past:i+future+1]
                if not np.all(np.diff(rows) == 1):
                    counts["nonconsecutive_source_rows"] += 1
                    continue
                history = v[i-past:i+1]
                acceleration = a[i-past+1:i+1]
                targets = v[i+1:i+future+1]
                features = np.concatenate([history, acceleration])
                if not np.isfinite(features).all() or not np.isfinite(targets).all():
                    counts["invalid_signal"] += 1
                    continue
                sample_id = digest([*identity, meta["sha256"], int(segment_id), int(source_rows[i]), float(anchor)])[:32]
                records.append({"sample_id": sample_id, "role": role, "dataset_id": meta["dataset_id"],
                    "driver_id": meta["driver_id"], "trip_id": meta["session_id"], "vehicle_id": meta["vehicle_id"],
                    "source_ref": meta["source_ref"], "source_sha256": meta["sha256"], "segment_id": int(segment_id),
                    "input_start_s": float(actual[0]), "anchor_s": float(anchor), "label_end_s": float(actual[-1]),
                    "input_first_source_row": int(rows[0]), "anchor_source_row": int(source_rows[i]),
                    "label_last_source_row": int(rows[-1]), "stratum": categorize(history, config)})
                xs.append(features); ys.append(targets); histories.append(history)
                accepted += 1
        diagnostics.append({"trip_id": meta["session_id"], "accepted": accepted, "rejected": dict(counts),
                            "source_kind": meta["source_kind"], "valid_human_seconds": drive.report["valid_seconds"]})
    return Samples(np.asarray(xs, dtype=np.float64).reshape(-1, past*2+1),
                   np.asarray(ys, dtype=np.float64).reshape(-1, future),
                   np.asarray(histories, dtype=np.float64).reshape(-1, past+1), pd.DataFrame(records), diagnostics)
