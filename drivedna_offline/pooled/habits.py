"""Reuse observed-profile statistics with pooled vehicles and separate identities."""
from drivedna_offline.evaluation.compare_profiles import (
    METRICS, freeze_training_profiles, _summarize, _metric_comparison)
from drivedna_offline.evaluation.schema import EvaluationConfig, cohort_of, file_key


def freeze(drives, assignments, config):
    permitted = {r["trip_key"] for r in assignments if r["role"] == "train"}
    if not drives or any("/".join(file_key(d)) not in permitted for d in drives):
        raise ValueError("Only training trips may build habit profiles")
    return freeze_training_profiles(drives, config)


def compare(validation, frozen, config, original_keys):
    personal = {(tuple(p["cohort"]), p["dataset_id"], p["driver_id"]): p for p in frozen["personal"]}
    unified = {tuple(p["cohort"]): p for p in frozen["unified"]}
    results = []
    for drive in sorted(validation, key=file_key):
        key, cohort = file_key(drive), cohort_of(drive, config)
        actual = _summarize([drive], config)
        model = personal.get((cohort, *key[:2]))
        for name in METRICS:
            result = _metric_comparison(name, actual[name], model, unified.get(cohort), config)
            results.append({"trip_key": "/".join(key), "driver_id": key[1],
                "cohort": "original_validation" if "/".join(key) in original_keys else "added_validation",
                "scene": "unknown", "profile_version": model["profile_version"] if model else None,
                "missing_fields": drive.report["missing_fields"], **result})
    return results


def configuration(protocol):
    return EvaluationConfig(matching="pooled", min_metric_samples=30,
        regular_accel_max_mps2=protocol["mapping"]["regular_accel_max_mps2"],
        regular_decel_max_mps2=protocol["mapping"]["regular_decel_max_mps2"])
