"""Paired-run comparability and same-definition descriptive summaries."""
import math
import numpy as np
import pandas as pd

from drivedna_offline.data.schema import LoadedDrive
from drivedna_offline.features.extract import extract_features
from drivedna_offline.profiles.estimate import _statistics

COMPARISON_METRICS = {
    "acceleration_mps2": "p50", "deceleration_mps2": "p50", "jerk_abs_mps3": "p90",
}


def simulation_statistics(rows, protocol, simulation_dt):
    dt = protocol["evaluation"]["simulation_comparison_dt_s"]
    stride = round(dt / simulation_dt)
    if stride < 1 or not math.isclose(stride * simulation_dt, dt):
        raise ValueError("Comparison sampling interval must be an integer multiple; no learned resampling")
    chosen = rows[::stride]
    frame = pd.DataFrame({"t_rel_s": [r["elapsed_s"] for r in chosen], "speed_mps": [r["speed_mps"] for r in chosen]}, dtype=float)
    frame["valid_for_profile"] = np.isfinite(frame.speed_mps) & frame.speed_mps.ge(0)
    delta = frame.t_rel_s.diff()
    boundary = pd.Series([True] + [
        b["frame"] - a["frame"] != stride or not math.isclose(b["elapsed_s"] - a["elapsed_s"], dt, abs_tol=1e-6)
        for a, b in zip(chosen, chosen[1:])], dtype=bool) if chosen else pd.Series(dtype=bool)
    boundary |= ~frame.valid_for_profile | ~frame.valid_for_profile.shift(fill_value=False)
    frame["segment_id"] = boundary.cumsum().where(frame.valid_for_profile).astype("Int64")
    frame["dt_s"] = delta.where(~boundary)
    drive = LoadedDrive(frame, {}, {"gap_threshold_s": protocol["quality"]["gap_threshold_s"],
                                   "min_headway_speed_mps": 1.0, "source_kind": "carla_simulation"})
    featured = extract_features(drive)
    featured.frame["acceleration_mps2"] = featured.frame.acceleration_mps2.where(featured.frame.acceleration_mps2 <= protocol["mapping"]["regular_accel_max_mps2"])
    featured.frame["deceleration_mps2"] = featured.frame.deceleration_mps2.where(featured.frame.deceleration_mps2 <= protocol["mapping"]["regular_decel_max_mps2"])
    return {"statistics": _statistics([featured]), "source_kind": "carla_simulation",
            "sampling_interval_s": dt, "selected_samples": len(chosen),
            "sampling_rule": "Every fixed-stride source frame; no interpolation; break at missing frame/invalid speed", "human_driver_claim": False}


def pair_conditions(default, personal):
    fields = ("map", "vehicle", "seed", "route_id", "config", "software", "shared_safety", "study_context")
    mismatches = [field for field in fields if default.get(field) != personal.get(field)]
    initial_keys = ("x_m", "y_m", "z_m", "yaw_deg", "vx_mps", "vy_mps", "vz_mps", "speed_mps")
    initial = {}
    for key in initial_keys:
        a, b = default.get("initial_state", {}).get(key), personal.get("initial_state", {}).get(key)
        initial[key] = None if a is None or b is None else abs(a - b)
        if a is None or b is None or not math.isclose(a, b, abs_tol=1e-6, rel_tol=0):
            mismatches.append("initial_state." + key)
    if not default.get("initial_state") or not personal.get("initial_state"):
        mismatches.append("initial_state_unobserved")
    return {"comparable_simulation_conditions": not mismatches, "mismatches": mismatches,
            "initial_state_absolute_differences": initial, "initial_state_tolerance": 1e-6,
            "absolute_clock_and_actor_ids_expected_to_differ": True}


def compare_pair(default, personal, test_statistics, protocol):
    conditions = pair_conditions(default["report"], personal["report"])
    differences = []
    for metric, statistic in COMPARISON_METRICS.items():
        a, b = default["comparison"]["statistics"][metric], personal["comparison"]["statistics"][metric]
        test = test_statistics[metric]
        av, bv, tv = a[statistic], b[statistic], test[statistic]
        difference = None if av is None or bv is None else bv - av
        default_error = None if av is None or tv is None else abs(av - tv)
        personal_error = None if bv is None or tv is None else abs(bv - tv)
        supported = min(a["n"], b["n"], test["n"]) >= protocol["mapping"]["min_samples"]
        direction = "insufficient_samples" if not supported or default_error is None or personal_error is None else (
            "closer" if personal_error < default_error - 1e-6 else "farther" if personal_error > default_error + 1e-6 else "unchanged")
        differences.append({"metric": metric, "statistic": statistic, "unit": a["unit"],
            "default": av, "personalized": bv, "independent_test": tv,
            "default_n": a["n"], "personalized_n": b["n"], "test_n": test["n"],
            "default_valid_seconds": a["valid_seconds"], "personalized_valid_seconds": b["valid_seconds"], "test_valid_seconds": test["valid_seconds"],
            "personalized_minus_default": difference,
            "behavior_changed": conditions["comparable_simulation_conditions"] and difference is not None and abs(difference) > protocol["evaluation"]["behavior_change_absolute_tolerance"],
            "exploratory_default_absolute_error": default_error, "exploratory_personalized_absolute_error": personal_error,
            "exploratory_direction": direction,
            "real_test_comparability": "not_established", "real_test_conclusion": "pending_validation",
            "reason": "Model X versus Model 3; original road/maneuver/weather unknown. Matching sample interval alone cannot establish comparable conditions."})
    return {"pair_id": default["report"]["pair_id"], "scenario": default["report"]["scenario"],
            "repeat": default["report"]["repeat"], **conditions, "metrics": differences,
            "default_status": default["report"]["status"], "personalized_status": personal["report"]["status"],
            "default_run_id": default["report"]["run_id"], "personalized_run_id": personal["report"]["run_id"]}
