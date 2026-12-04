"""Trip-balanced, vehicle-independent conditional quantile curves."""
from collections import Counter
import numpy as np
from scipy.optimize import linprog
from scipy import sparse


def identity(row):
    return row["dataset_id"]+"/"+row["driver_id"]


def basis(speed, knots):
    """Degree-one B-spline (hat) basis, fixed knots and no learned scaling."""
    x = np.asarray(speed, float)
    result = np.zeros((len(x), len(knots)))
    for i, k in enumerate(knots):
        if i:
            mask = (x >= knots[i-1]) & (x <= k)
            result[mask, i] = (x[mask]-knots[i-1])/(k-knots[i-1])
        if i+1 < len(knots):
            mask = (x >= k) & (x <= knots[i+1])
            result[mask, i] = (knots[i+1]-x[mask])/(knots[i+1]-k)
    return result


def fit_curve(rows, settings):
    if not rows or any(r["role"] != "train" for r in rows):
        raise ValueError("Quantile fit requires training-only observations")
    selected = []
    for trip in sorted({r["trip_key"] for r in rows}):
        group = [r for r in rows if r["trip_key"] == trip]
        indices = np.linspace(0, len(group)-1, min(len(group), settings["max_fit_samples_per_trip"]), dtype=int)
        selected.extend(group[i] for i in indices)
    n = len(selected)
    trips = Counter(r["trip_key"] for r in selected)
    user_trips = Counter(identity(next(r for r in selected if r["trip_key"] == k)) for k in trips)
    weights = np.array([1/(trips[r["trip_key"]]*user_trips[identity(r)]*len(user_trips)) for r in selected])
    knots = settings["speed_knots_mps"]
    X = basis([r["speed_mps"] for r in selected], knots)
    y = np.abs([r["acceleration_mps2"] for r in selected])
    p = X.shape[1]
    # Joint LP fits ordered quantiles, so no post-fit sorting/clipping can hide crossing.
    q = len(settings["quantiles"])
    blocks, objectives = [], []
    for quantile in settings["quantiles"]:
        blocks.append(sparse.hstack((sparse.csr_matrix(X), sparse.eye(n), -sparse.eye(n))))
        objectives.extend(np.r_[np.zeros(p), quantile*weights, (1-quantile)*weights])
    width = p+2*n
    order = sparse.lil_matrix(((q-1)*p, q*width))
    for k in range(q-1):
        for j in range(p):
            order[k*p+j, k*width+j] = 1
            order[k*p+j, (k+1)*width+j] = -1
    bounds = ([(0, settings["max_abs_acceleration_mps2"])]*p+[(0, None)]*(2*n))*q
    result = linprog(np.asarray(objectives), A_eq=sparse.block_diag(blocks), b_eq=np.tile(y, q),
                     A_ub=order.tocsr(), b_ub=np.zeros(order.shape[0]), bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError("Quantile solver failed: "+result.message)
    coefficients = [result.x[k*width:k*width+p].tolist() for k in range(q)]
    support = []
    for lo, hi in zip(knots, knots[1:]):
        group = [r for r in rows if lo <= r["speed_mps"] < hi]
        support.append({"samples": len(group), "trips": len({r["trip_key"] for r in group})})
    return {"knots_mps": knots, "quantiles": settings["quantiles"], "coefficients": coefficients,
        "samples": len(rows), "fit_samples": n, "trips": sorted(trips), "users": sorted(user_trips),
        "source_hashes": sorted({r["sha256"] for r in rows}),
        "speed_support_mps": [min(r["speed_mps"] for r in rows), max(r["speed_mps"] for r in rows)],
        "weighting": "equal users, equal trips per user, equal retained anchors per trip",
        "conditional_support": support, "range_is_confidence_interval": False}


def fit_profiles(rows, settings):
    if any(r["role"] != "train" for r in rows):
        raise ValueError("Only train role may estimate habits")
    profiles = {"schema": "conditional-quantiles-v2", "control_eligible": False, "models": {},
        "training_trips": sorted({r["trip_key"] for r in rows}),
        "source_hashes": sorted({r["sha256"] for r in rows}), "settings": settings,
        "context": ["dataset_id/driver_id", "action", "speed_mps"], "vehicle_policy": "provenance_only"}
    for user in ["population"]+sorted({identity(r) for r in rows}):
        profiles["models"][user] = {}
        for action in ("acceleration", "deceleration"):
            candidates = [r for r in rows if (user == "population" or identity(r) == user)
                and r["action"] == action and abs(r["acceleration_mps2"]) <= settings["max_abs_acceleration_mps2"]]
            enough = len(candidates) >= settings["min_samples"] and len({r["trip_key"] for r in candidates}) >= settings["min_trips"]
            profiles["models"][user][action] = (fit_curve(candidates, settings) if enough else
                {"unavailable": "insufficient_independent_training_trips_or_samples", "samples": len(candidates),
                 "trips": sorted({r["trip_key"] for r in candidates})})
    return profiles


def predict_profile(model, dataset_id, driver_id, action, speed_mps, *, population=False):
    if not dataset_id or not driver_id or not np.isfinite(speed_mps) or speed_mps < 0:
        raise ValueError("Explicit identity and valid speed are required")
    user = dataset_id+"/"+driver_id
    personal = model["models"].get(user, {}).get(action, {})
    chosen = model["models"]["population"].get(action, {}) if population else personal
    reason = "population_requested" if population else "personal"
    band = int(np.searchsorted(model["settings"]["speed_knots_mps"], speed_mps, side="right")-1)
    def supported(curve):
        cells = curve.get("conditional_support", [])
        return (0 <= band < len(cells) and cells[band]["trips"] >= model["settings"]["min_trips"]
                and cells[band]["samples"] >= model["settings"]["min_samples"])
    if "coefficients" not in chosen or not supported(chosen):
        chosen = model["models"]["population"].get(action, {})
        reason = "fallback_population_insufficient_personal_evidence"
    if "coefficients" not in chosen or not supported(chosen) or not chosen["speed_support_mps"][0] <= speed_mps <= chosen["speed_support_mps"][1]:
        return {"values_mps2": None, "reason": "unsupported_action_or_speed", "control_eligible": False}
    values = np.asarray(chosen["coefficients"]) @ basis([speed_mps], chosen["knots_mps"])[0]
    return {"values_mps2": values.tolist(), "reason": reason, "control_eligible": False,
            "samples": chosen["samples"], "trips": len(chosen["trips"]), "identity": user}
