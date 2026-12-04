"""Unit-specific conditional style comparisons and stricter development gates."""
from collections import defaultdict, Counter
import numpy as np
from scipy.stats import wasserstein_distance
from .habits import identity, predict_profile


def trip_equal_weights(rows):
    trips = sorted({r["trip_key"] for r in rows})
    counts = Counter(r["trip_key"] for r in rows)
    return np.array([1/(len(trips)*counts[r["trip_key"]]) for r in rows])


def compare_styles(model, train, validation):
    training_trips = {r["trip_key"] for r in train}
    training_hashes = {r["sha256"] for r in train}
    if any(r["role"] != "train" for r in train) or any(r["role"] != "validation" or r["trip_key"] in training_trips or r["sha256"] in training_hashes for r in validation):
        raise ValueError("Overlapping or invalid evaluation roles")
    cells = defaultdict(list)
    knots = model["settings"]["speed_knots_mps"]
    for r in validation:
        band = int(np.searchsorted(knots, r["speed_mps"], side="right")-1)
        if 0 <= band < len(knots)-1 and r["action"] in ("acceleration", "deceleration") and abs(r["acceleration_mps2"]) <= model["settings"]["max_abs_acceleration_mps2"]:
            cells[(identity(r), r["trip_key"], r["action"], band)].append(r)
    result = []
    for (user, trip, action, band), group in sorted(cells.items()):
        errors = defaultdict(list)
        fallbacks = Counter()
        other_users = sorted({identity(r) for r in train}-{user})
        for row in group:
            for label, owner, population in [("personal", user, False), ("uniform", user, True)]+[("wrong_user:"+u, u, False) for u in other_users]:
                dataset_id, driver_id = owner.rsplit("/", 1)
                estimate = predict_profile(model, dataset_id, driver_id, action, row["speed_mps"], population=population)
                if estimate["reason"] not in ("personal", "population_requested"):
                    fallbacks[label+":"+estimate["reason"]] += 1
                if label.startswith("wrong_user:") and estimate["reason"] != "personal":
                    continue
                if estimate["values_mps2"] is not None:
                    errors[label].append(abs(abs(row["acceleration_mps2"])-estimate["values_mps2"][1]))
        cell = {"user": user, "trip_key": trip, "action": action, "speed_band_mps": [knots[band], knots[band+1]],
            "samples": len(group), "road_type": "unknown", "unit": "m/s^2",
            "quantile_median_mae": {k: float(np.mean(v)) for k, v in errors.items()},
            "scored_samples": {k: len(v) for k, v in errors.items()}, "fallback_counts": dict(fallbacks), "distributions": {}}
        for field, unit in (("acceleration_mps2", "m/s^2"), ("raw_jerk_mps3", "m/s^3"), ("headway_s", "s")):
            reference = [r for r in train if identity(r) == user and r["action"] == action
                and knots[band] <= r["speed_mps"] < knots[band+1] and r.get(field) is not None
                and abs(r["acceleration_mps2"]) <= model["settings"]["max_abs_acceleration_mps2"]]
            observed = [r[field] for r in group if r.get(field) is not None]
            cell["distributions"][field] = {"unit": unit, "train_samples": len(reference), "validation_samples": len(observed),
                "wasserstein": float(wasserstein_distance([r[field] for r in reference], observed, u_weights=trip_equal_weights(reference))) if reference and observed else None,
                "missing_reason": None if reference and observed else "no_valid_matched_samples"}
        result.append(cell)
    return {"cells": result, "validation_trips": sorted({r["trip_key"] for r in validation}),
        "test_evaluated": False, "smoothing_replaces_truth": False, "control_enabled": False,
        "limitation": "speed/action proxy matching; unknown road conditions; wrong-user result is diagnostic only; raw jerk retained",
        "summary_weighting": "report each trip/condition; no frame-count weighted overall style claim",
        "reaction_timing": {"status": "not_executed", "reason": "missing comparable brake-trigger/stop-line/traffic-state timestamps"}}


def strict_forecast_gate(metrics, settings):
    """Audit existing predictions, never refit or alter a historical verdict."""
    keys = ["experiment", "scope", "group", "stratum", "horizon"]
    original = metrics[metrics.method.eq("previous_residual")].copy()
    candidate = metrics[metrics.method.eq("pooled_residual")].copy()
    if original.duplicated(keys).any() or candidate.duplicated(keys).any():
        raise ValueError("Duplicate forecast comparison keys")
    before, after = original.set_index(keys).sort_index(), candidate.set_index(keys).sort_index()
    if not before.index.equals(after.index) or not np.array_equal(before.sample_windows, after.sample_windows):
        raise ValueError("Forecast comparisons require identical samples")
    checks, insufficient = [], []
    for key in before.index:
        b, a = before.loc[key], after.loc[key]
        cohort, scope, group, stratum, horizon = key
        if scope not in ("driver_equal", "driver", "trip"):
            continue
        if min(b.sample_windows, a.sample_windows) < settings["minimum_samples"]:
            insufficient.append(list(key))
            continue
        threshold = b.rmse_mps*(1+settings["maximum_regression_fraction"])
        if key == ("original_validation", "driver_equal", "all", "all", "sequence"):
            threshold = b.rmse_mps*(1-settings["minimum_original_gain_fraction"])
        checks.append({"cohort": cohort, "scope": scope, "group": group, "stratum": stratum, "horizon": horizon,
            "samples": int(a.sample_windows), "before_rmse_mps": float(b.rmse_mps), "after_rmse_mps": float(a.rmse_mps),
            "limit_rmse_mps": float(threshold), "passed": bool(a.rmse_mps <= threshold)})
    cohorts = {c["cohort"] for c in checks}
    complete = {"original_validation", "added_validation"} <= cohorts
    return {"status": "passed" if checks and complete and all(c["passed"] for c in checks) else "failed",
        "checks": checks, "insufficient_cells": insufficient, "both_cohorts_present": complete,
        "selection_scope": "retrospective stricter audit only; no new training or test use", "historical_verdict_overwritten": False}


def training_group_folds(assignments, n_splits=3):
    """GroupKFold equivalent with full trips; permanent non-train roles rejected."""
    if not assignments or any(a["role"] != "train" for a in assignments):
        raise ValueError("Inner folds may only use permanently assigned training trips")
    keys = [a["trip_key"] for a in assignments]
    if len(keys) != len(set(keys)) or len(keys) < n_splits or n_splits < 2:
        raise ValueError("Duplicate/insufficient complete trips")
    groups = [sorted(keys)[i::n_splits] for i in range(n_splits)]
    return [{"fit": sorted(set(keys)-set(g)), "held": g} for g in groups]
