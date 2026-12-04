"""Evidence-to-target mapping. Receives training and validation summaries only."""
import math

from .common import seal

SPECIFICATIONS = (
    ("acceleration_ramp_mps2", "acceleration_mps2", "p50", "acceleration_bounds_mps2"),
    ("stop_deceleration_mps2", "deceleration_mps2", "p50", "deceleration_bounds_mps2"),
    ("reference_jerk_limit_mps3", "jerk_abs_mps3", "p90", "jerk_bounds_mps3"),
)


def build_mapping(training, validation, protocol, baseline):
    rules, decisions, targets = protocol["mapping"], [], {}
    for parameter, metric, statistic, bounds_key in SPECIFICATIONS:
        train, valid = training.get(metric, {}), validation.get(metric, {})
        raw = train.get(statistic)
        fallback = baseline["controller"].get(parameter) if parameter != "reference_jerk_limit_mps3" else rules["fallback_jerk_mps3"]
        reason, validated = None, None
        if raw is None or not isinstance(raw, (float, int)) or not math.isfinite(raw) or raw <= 0:
            reason = "missing_or_nonpositive_training_statistic"
        elif train.get("n", 0) < rules["min_samples"] or train.get("session_count", 0) < rules["min_training_trips"]:
            reason = "insufficient_training_samples_or_trips"
        elif valid.get("n", 0) < rules["min_samples"] or valid.get(statistic) is None:
            reason = "validation_evidence_missing"
        else:
            validated = abs(valid[statistic] - raw) / raw
            if validated > rules["validation_relative_tolerance"]:
                reason = "validation_statistic_outside_predeclared_relative_tolerance"
        bounds = rules[bounds_key]
        target = fallback if reason else min(bounds[1], max(bounds[0], raw))
        targets[parameter] = target
        decisions.append({"parameter": parameter, "metric": metric, "statistic": statistic,
            "unit": train.get("unit"), "training_statistic": raw, "training_samples": train.get("n", 0),
            "training_seconds": train.get("valid_seconds", 0), "training_trips": train.get("session_count", 0),
            "validation_statistic": valid.get(statistic), "validation_samples": valid.get("n", 0),
            "validation_relative_difference": validated, "validation_tolerance": rules["validation_relative_tolerance"],
            "conversion": "SI statistic maps to reference-plan target; no actuator values copied",
            "bounds": bounds, "clipped": reason is None and target != raw,
            "target": target, "default": fallback, "enabled": reason is None, "fallback_reason": reason})
    return seal({"targets": targets, "decisions": decisions,
        "cornering": {"enabled": False, "reason": rules["cornering_reason"]},
        "following": {"enabled": False, "reason": rules["following_reason"]},
        "scope": "longitudinal reference planning only; common official PID and emergency constraints",
        "uses_test_statistics": False, "validation_action": "Accept train-only target or revert that field to baseline; no continuous fit"})
