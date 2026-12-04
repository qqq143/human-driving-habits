"""Explicit-identity proposals; observation models and feedback stay separate.

No database write or policy activation occurs here. Existing SQLite/feedback
transactional lifecycle remains the only place for enable/rollback operations.
"""
from copy import deepcopy
import math
from .habits import predict_profile


def propose_parameters(model, dataset_id, driver_id, speed_mps, defaults, bounds, *, preference=None):
    if not dataset_id or not driver_id:
        raise ValueError("A user must be explicitly selected; never choose the first eligible row")
    original = deepcopy(defaults)
    adopted, evidence = deepcopy(defaults), []
    for action, parameter in (("acceleration", "acceleration_mps2"), ("deceleration", "deceleration_mps2")):
        result = predict_profile(model, dataset_id, driver_id, action, speed_mps)
        request = None if result["values_mps2"] is None else result["values_mps2"][1]
        lo, hi = bounds[parameter]
        if not (0 < lo <= hi) or not lo <= defaults[parameter] <= hi:
            raise ValueError("Invalid common engineering bounds")
        # A population fallback is not mislabeled as an individual's observation.
        personal = result["reason"] == "personal" and request is not None
        value = min(hi, max(lo, request)) if personal else defaults[parameter]
        evidence.append({"parameter": parameter, "unit": "m/s^2", "observed_quantiles": result["values_mps2"],
            "original": defaults[parameter], "requested": request, "adopted": value,
            "limitation": "clamped_to_shared_bounds" if personal and value != request else None,
            "fallback_reason": None if personal else result["reason"], "evidence": result})
        adopted[parameter] = value
    preference_record = None
    if preference is not None:
        if (preference.get("dataset_id"), preference.get("driver_id")) != (dataset_id, driver_id):
            raise ValueError("Feedback belongs to another user")
        if preference.get("validation_status") != "passed_actual_carla" or not preference.get("experiment_id"):
            raise ValueError("Preference requires actual CARLA evidence through the existing version lifecycle")
        preference_record = deepcopy(preference)
        # This is a frozen next-episode proposal, never a hot mutation of a run.
        for key, value in preference.get("overrides", {}).items():
            if key not in ("acceleration_mps2", "deceleration_mps2", "jerk_mps3") or key not in bounds:
                raise ValueError("Feedback cannot weaken emergency/route constraints or invent turn evidence")
            if not math.isfinite(value):
                raise ValueError("Invalid preference")
            lo, hi = bounds[key]
            adopted[key] = min(hi, max(lo, value))
    if adopted.get("emergency_deceleration_mps2") != original.get("emergency_deceleration_mps2"):
        raise AssertionError("Emergency constraint changed")
    return {"schema": "personal-parameter-proposal-v2", "dataset_id": dataset_id, "driver_id": driver_id,
        "targets": adopted, "observation_evidence": evidence, "preference_override": preference_record,
        "control_eligible": False, "candidate_status": "pending_complete_control_validation",
        "long_term_switch": "next_experiment_boundary_only", "following_enabled": False, "personal_turn_enabled": False,
        "training_trips": model["training_trips"], "source_hashes": model["source_hashes"]}
