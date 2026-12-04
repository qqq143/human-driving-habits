"""Conditional observed habits with train-only evidence and explicit fallbacks.

One independent trip contributes one median per vehicle/speed/action condition.
The prior is equal across drivers, and equal across trips within each driver.
The model never produces throttle/brake, modifies preferences or activates policy.
"""
from collections import defaultdict
import math

import numpy as np

from drivedna_offline.prediction.common import seal


MANEUVERS = ("regular_acceleration_proxy", "regular_deceleration_proxy")
CONTEXT_FIELDS = ("dataset_id", "vehicle_id", "maneuver", "speed_band_mps")


def context_key(row):
    return (row["dataset_id"], row["vehicle_id"], row["maneuver"], tuple(row["speed_band_mps"]))


def validate_events(events, assignments, *, source_kind="real_driving"):
    """Refuse role mixing, duplicate files/events, overlap and unsupported units."""
    trips = {r["trip_key"]: r for r in assignments}
    if len(trips) != len(assignments) or len({r["sha256"] for r in assignments}) != len(trips):
        raise ValueError("Duplicate trip or file across frozen roles")
    if any(r["role"] not in ("train", "validation", "test") for r in assignments):
        raise ValueError("Unknown frozen role")
    grouped = defaultdict(list)
    for e in events:
        origin = trips.get(e["trip_key"])
        if origin is None or e["role"] not in ("train", "validation"):
            raise ValueError("Only frozen development events are allowed; test is locked")
        for key in ("dataset_id", "driver_id", "vehicle_id", "session_id", "sha256", "role"):
            if e[key] != origin[key]:
                raise ValueError("Event identity, source or role differs from frozen assignment")
        if e["unit"] != "m/s^2" or e["source_kind"] != source_kind or e["maneuver"] not in MANEUVERS:
            raise ValueError("Unsupported event source, unit or maneuver")
        numeric = ("magnitude_p50_mps2", "duration_s", "start_s", "end_s", "start_row", "end_row", "samples")
        if any(not isinstance(e[k], (float, int)) or not math.isfinite(e[k]) for k in numeric):
            raise ValueError("Invalid finite event values")
        band = e["speed_band_mps"]
        if len(band) != 2 or not all(math.isfinite(v) for v in band) or not 0 <= band[0] < band[1]:
            raise ValueError("Invalid speed band")
        if not (0 < e["magnitude_p50_mps2"] <= 3 and 0 < e["duration_s"] <= e["end_s"]-e["start_s"]+1e-6
                and 0 <= e["start_row"] <= e["end_row"] and e["samples"] == e["end_row"]-e["start_row"]+1):
            raise ValueError("Invalid event bounds or magnitude")
        grouped[e["trip_key"]].append(e)
    for rows in grouped.values():
        if len({r["event_index"] for r in rows}) != len(rows):
            raise ValueError("Duplicate event")
        ordered = sorted(rows, key=lambda x: x["start_row"])
        for a, b in zip(ordered, ordered[1:]):
            if b["start_row"] <= a["end_row"] or b["start_s"] < a["end_s"]-1e-6:
                raise ValueError("Overlapping events in original trip")


def summarize_trips(events, minimum_events):
    grouped = defaultdict(list)
    for e in events:
        grouped[(e["trip_key"], context_key(e))].append(e)
    result = []
    for _, rows in sorted(grouped.items()):
        first = rows[0]
        result.append({**{k: first[k] for k in CONTEXT_FIELDS},
            "driver_id": first["driver_id"], "trip_key": first["trip_key"], "role": first["role"],
            "sha256": first["sha256"], "event_count": len(rows),
            "support_seconds": float(sum(r["duration_s"] for r in rows)),
            "observed_mps2": float(np.median([r["magnitude_p50_mps2"] for r in rows])),
            "qualified": len(rows) >= minimum_events})
    return result


def fit(events, rules, prior_strength):
    """All learned numbers, including stability decisions, come from train only."""
    if not events or any(e["role"] != "train" for e in events):
        raise ValueError("Habit fit requires train only")
    if len({e["source_kind"] for e in events}) != 1 or any(not math.isfinite(e["magnitude_p50_mps2"]) for e in events):
        raise ValueError("Invalid or mixed training sources")
    if not math.isfinite(prior_strength) or prior_strength < 0:
        raise ValueError("Invalid prior strength")
    stats = summarize_trips(events, rules["minimum_events_per_trip"])
    by_context = defaultdict(list)
    for row in stats:
        if row["qualified"]:
            by_context[context_key(row)].append(row)
    cells = []
    for _, rows in sorted(by_context.items()):
        users = defaultdict(list)
        for row in rows:
            users[row["driver_id"]].append(row)
        user_means = {u: float(np.mean([r["observed_mps2"] for r in group])) for u, group in users.items()}
        population = float(np.mean(list(user_means.values())))
        personal = {}
        for user, group in sorted(users.items()):
            values = [r["observed_mps2"] for r in group]
            observed = user_means[user]
            spread = (max(values)-min(values))/max(observed, .1)
            checks = {"independent_trips": len(group) >= rules["minimum_personal_trips"],
                "support_seconds": sum(r["support_seconds"] for r in group) >= rules["minimum_personal_seconds"],
                "trip_stability": spread <= rules["maximum_relative_trip_range"]}
            eligible = all(checks.values())
            weight = len(group)/(len(group)+prior_strength) if eligible else 0.
            personal[user] = {"observed_train_mps2": observed,
                "estimate_mps2": weight*observed+(1-weight)*population,
                "personal_weight": weight, "eligible": eligible, "checks": checks,
                "fallback_reasons": [k for k, v in checks.items() if not v],
                "trip_range_mps2": [min(values), max(values)], "relative_trip_range": spread,
                "range_is_confidence_interval": False, "support": group}
        cells.append({**{k: rows[0][k] for k in CONTEXT_FIELDS},
            "population_mps2": population, "population_drivers": len(users),
            "population_trips": len(rows), "population_support_trips": sorted(r["trip_key"] for r in rows),
            "personal": personal})
    return seal({"schema": "conditional-habit-v1", "unit": "m/s^2", "source_role": "train",
        "source_kind": events[0]["source_kind"],
        "prior_strength": float(prior_strength), "rules": dict(rules), "cells": cells,
        "training_trip_keys": sorted({e["trip_key"] for e in events}),
        "source_sha256": sorted({e["sha256"] for e in events}), "training_summary": stats,
        "control_eligible": False, "road_type": "unknown", "region_id": None,
        "curve_preference": "not_enabled", "headway": "not_enabled",
        "explicit_feedback_used": False})


def predict(model, request, *, population_only=False):
    """One condition-specific statistic, with missingness and scope retained."""
    if model["schema"] != "conditional-habit-v1" or model["source_role"] != "train" or model["control_eligible"]:
        raise ValueError("Unsupported or non-development habit model")
    cell = next((c for c in model["cells"] if context_key(c) == context_key(request)), None)
    base = {"value_mps2": None, "personal_weight": 0., "reason": "unsupported_vehicle_or_context",
            "personal_eligible": False, "population_drivers": 0, "personal_trips": 0,
            "observed_train_mps2": None, "trip_range_mps2": None, "control_eligible": False}
    if cell is None:
        return base
    p = cell["personal"].get(request["driver_id"])
    base.update(value_mps2=cell["population_mps2"], population_drivers=cell["population_drivers"], reason="same_vehicle_population")
    if p:
        base.update(observed_train_mps2=p["observed_train_mps2"], trip_range_mps2=p["trip_range_mps2"],
                    personal_trips=len(p["support"]), personal_eligible=p["eligible"])
        if not population_only:
            base.update(value_mps2=p["estimate_mps2"], personal_weight=p["personal_weight"],
                reason="personal_estimate" if p["eligible"] else "fallback_"+"_".join(p["fallback_reasons"]))
    elif not population_only:
        base["reason"] = "unknown_user_same_vehicle_population"
    return base


def evaluate(model, validation, *, population_only=False):
    if any(e["role"] != "validation" or e["trip_key"] in model["training_trip_keys"] or e["sha256"] in model["source_sha256"] for e in validation):
        raise ValueError("Evaluation requires disjoint validation trips and files")
    rows = summarize_trips(validation, model["rules"]["minimum_events_per_trip"])
    for row in rows:
        output = predict(model, row, population_only=population_only)
        row["prediction"] = output
        row["absolute_error_mps2"] = (abs(row["observed_mps2"]-output["value_mps2"])
            if row["qualified"] and output["value_mps2"] is not None else None)
        row["exclusion_reason"] = ("insufficient_validation_events" if not row["qualified"] else
            "unsupported_training_context" if output["value_mps2"] is None else None)
    users = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["absolute_error_mps2"] is not None:
            users[row["dataset_id"]+"/"+row["driver_id"]][row["trip_key"]].append(row["absolute_error_mps2"])
    per_trip = {trip: float(np.mean(errors)) for trips in users.values() for trip, errors in trips.items()}
    per_user = {user: float(np.mean([per_trip[trip] for trip in trips])) for user, trips in sorted(users.items())}
    return {"mae_mps2": float(np.mean(list(per_user.values()))) if users else None,
        "per_user_mae_mps2": per_user, "per_trip_mae_mps2": per_trip,
        "scored_cells": sum(r["absolute_error_mps2"] is not None for r in rows),
        "all_cells": len(rows), "independent_trips": len(per_trip), "users": len(users), "rows": rows}


def choose(results, rules):
    """Bounded validation selection; keep negative results and every subgroup."""
    names = ["same_vehicle_population", "personal_unshrunk"]
    reference = min(names, key=lambda n: (results[n]["mae_mps2"] if results[n]["mae_mps2"] is not None else math.inf, n))
    baseline = results[reference]
    signatures = [{(r["trip_key"], context_key(r)) for r in s["rows"] if r["absolute_error_mps2"] is not None} for s in results.values()]
    if any(s != signatures[0] for s in signatures):
        raise ValueError("Models must be evaluated on identical cells")
    trials = []
    for name, result in results.items():
        if name in names:
            continue
        b, c = baseline["mae_mps2"], result["mae_mps2"]
        checks = {"coverage": b is not None and c is not None and b >= rules["near_zero_mae_mps2"],
            "overall_improvement": b is not None and c is not None and c <= b*(1-rules["minimum_relative_mae_gain"]),
            "each_user": bool(baseline["per_user_mae_mps2"]) and all(result["per_user_mae_mps2"][u] <=
                v+rules["maximum_user_mae_regression"]*max(v, rules["near_zero_mae_mps2"])
                for u, v in baseline["per_user_mae_mps2"].items())}
        trials.append({"model": name, "checks": checks, "eligible": all(checks.values()), "mae_mps2": c})
    eligible = [x for x in trials if x["eligible"]]
    selected = min(eligible, key=lambda x: (x["mae_mps2"], x["model"]))["model"] if eligible else None
    return {"reference": reference, "selected": selected, "trials": trials,
        "development_status": "passed" if selected else "not_passed", "independent_confirmation": "not_executed",
        "control_eligible": False}
