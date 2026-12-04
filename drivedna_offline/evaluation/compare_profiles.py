"""Freeze training-only models, then score independent held-out trips."""

from collections import defaultdict
from copy import deepcopy
import math

from drivedna_offline.data.schema import LoadedDrive
from drivedna_offline.features.extract import extract_features
from drivedna_offline.profiles.estimate import ALGORITHM_VERSION, estimate_profiles
from .schema import EVALUATION_VERSION, EvaluationConfig, cohort_of, digest, file_key, trip_key
from .splits import inventory, make_split, source_record, validate_split

# One comparable scalar per metric; never add quantities with different units.
METRICS = {
    "speed_mps": {"unit": "m/s", "statistic": "p50", "label": "速度中位数"},
    "headway_s": {"unit": "s", "statistic": "p50", "label": "有效跟车间隔中位数"},
    "acceleration_mps2": {"unit": "m/s²", "statistic": "p50", "label": "常规范围加速中位数（阈值代理）"},
    "deceleration_mps2": {"unit": "m/s²", "statistic": "p50", "label": "常规范围减速中位数（阈值代理）"},
    "jerk_abs_mps3": {"unit": "m/s³", "statistic": "p90", "label": "绝对 jerk 的 P90"},
}


def _featured(drive, config):
    result = extract_features(drive)
    frame = result.frame.copy()
    # This is a fixed numeric proxy, not a learned emergency-event classifier.
    frame["acceleration_mps2"] = frame["acceleration_mps2"].where(frame["acceleration_mps2"] <= config.regular_accel_max_mps2)
    frame["deceleration_mps2"] = frame["deceleration_mps2"].where(frame["deceleration_mps2"] <= config.regular_decel_max_mps2)
    return LoadedDrive(frame, result.report, result.metadata)


def _summarize(drives, config):
    """Reuse the existing estimator; count original trips separately from files."""
    ordered = sorted(drives, key=file_key)
    featured = [_featured(drive, config) for drive in ordered]
    profile = estimate_profiles(featured)["drivers"][0]
    statistics = {}
    for metric in METRICS:
        stat = deepcopy(profile["observed_statistics"][metric])
        stat["source_file_count"] = stat.pop("session_count")
        stat["independent_trip_count"] = len({trip_key(item) for item in featured
                                              if item.frame[metric].where(item.frame["valid_for_profile"]).notna().any()})
        statistics[metric] = stat
    return statistics


def freeze_training_profiles(training_drives, config: EvaluationConfig) -> dict:
    """This interface receives training drives only; it never loads SQLite profiles."""
    buckets = defaultdict(list)
    for drive in sorted(training_drives, key=file_key):
        buckets[(cohort_of(drive, config), file_key(drive)[:2])].append(drive)
    personal = []
    for (cohort, user), drives in sorted(buckets.items()):
        model = {
            "kind": "personal", "dataset_id": user[0], "driver_id": user[1],
            "cohort": list(cohort), "algorithm_version": ALGORITHM_VERSION,
            "evaluation_version": EVALUATION_VERSION, "profile_schema_version": "evaluation-profile-1.0",
            "config": config.to_dict(), "observed_statistics": _summarize(drives, config),
            "training_trips": [list(key) for key in sorted({trip_key(drive) for drive in drives})],
            "sources": [source_record(drive) for drive in sorted(drives, key=file_key)],
            "missing_fields": sorted({field for drive in drives for field in drive.report["missing_fields"]}),
        }
        model["profile_version"] = digest(model)
        personal.append(model)
    unified = []
    cohorts = sorted({tuple(model["cohort"]) for model in personal})
    for cohort in cohorts:
        models = [model for model in personal if tuple(model["cohort"]) == cohort]
        metrics = {}
        for metric, specification in METRICS.items():
            contributing = [model for model in models if model["observed_statistics"][metric]["n"] >= config.min_metric_samples]
            values = [model["observed_statistics"][metric][specification["statistic"]] for model in contributing]
            metrics[metric] = {
                "value": math.fsum(values) / len(values) if values else None,
                "unit": specification["unit"], "statistic": specification["statistic"],
                "contributing_users": [[model["dataset_id"], model["driver_id"]] for model in contributing],
                "user_count": len(contributing),
                "n": sum(model["observed_statistics"][metric]["n"] for model in contributing),
                "valid_seconds": math.fsum(model["observed_statistics"][metric]["valid_seconds"] for model in contributing),
                "independent_trip_count": sum(model["observed_statistics"][metric]["independent_trip_count"] for model in contributing),
            }
        model = {
            "kind": "unified", "cohort": list(cohort), "observed_statistics": metrics,
            "weighting": "equal weight per participating driver's training statistic, not per frame",
            "personal_training_versions": [model["profile_version"] for model in models],
            "missing_fields": sorted({field for model in models for field in model["missing_fields"]}),
        }
        model["profile_version"] = digest(model)
        unified.append(model)
    bundle = {
        "evaluation_version": EVALUATION_VERSION, "algorithm_version": ALGORITHM_VERSION,
        "config": config.to_dict(), "personal": personal, "unified": unified,
        "uses_current_sqlite_profiles": False,
    }
    bundle["frozen_version"] = digest(bundle)
    return bundle


def _metric_comparison(metric, actual, personal, baseline, config):
    specification = METRICS[metric]
    pstat = personal["observed_statistics"][metric] if personal else None
    bstat = baseline["observed_statistics"][metric] if baseline else None
    pvalue = pstat[specification["statistic"]] if pstat else None
    bvalue = bstat["value"] if bstat else None
    observed = actual[specification["statistic"]]
    reasons = []
    if actual["n"] == 0:
        reasons.append("no_valid_holdout_samples")
    elif actual["n"] < config.min_metric_samples:
        reasons.append("insufficient_holdout_samples")
    if pstat is None:
        reasons.append("no_matching_personal_training_condition")
    elif pstat["n"] < config.min_metric_samples:
        reasons.append("insufficient_personal_training_samples")
    if bstat is None:
        reasons.append("no_matching_unified_training_condition")
    elif bstat["user_count"] < 2:
        reasons.append("fewer_than_two_baseline_users")
    # Even when raw estimates can be displayed, insufficient evidence yields no verdict.
    usable = not reasons and all(value is not None for value in (pvalue, bvalue, observed))
    pdelta = pvalue - observed if usable else None
    bdelta = bvalue - observed if usable else None
    perror = abs(pdelta) if usable else None
    berror = abs(bdelta) if usable else None
    gain = berror - perror if usable else None
    outcome = "not_evaluable"
    if usable:
        outcome = "tied" if math.isclose(perror, berror, rel_tol=1e-9, abs_tol=1e-9) else ("improved" if gain > 0 else "degraded")
    return {
        "metric": metric, **specification,
        "personal_value": pvalue, "unified_value": bvalue, "holdout_value": observed,
        "personal_signed_error": pdelta, "unified_signed_error": bdelta,
        "personal_absolute_error": perror, "unified_absolute_error": berror,
        "absolute_error_gain": gain, "outcome": outcome, "reasons": reasons,
        "personal_evidence": pstat, "unified_evidence": bstat, "holdout_evidence": actual,
    }


def evaluate(drives, config: EvaluationConfig | None = None, *, split_manifest: dict | None = None) -> dict:
    """Partition, freeze from training only, then inspect holdout feature values."""
    if split_manifest is None:
        split_manifest = make_split(drives, config or EvaluationConfig())
    manifest_config, assignments = validate_split(drives, split_manifest)
    if config is not None and config != manifest_config:
        from drivedna_offline.data.schema import DataValidationError
        raise DataValidationError("评估配置与冻结划分清单不一致。")
    config = manifest_config
    train = [drive for drive in drives if assignments[trip_key(drive)] == "train"]
    # Freeze before calculating any holdout target statistics.
    frozen = freeze_training_profiles(train, config)
    personal = {(tuple(model["cohort"]), model["dataset_id"], model["driver_id"]): model for model in frozen["personal"]}
    baselines = {tuple(model["cohort"]): model for model in frozen["unified"]}
    holdouts = defaultdict(list)
    for drive in sorted(drives, key=file_key):
        if assignments[trip_key(drive)] == "holdout":
            holdouts[trip_key(drive)].append(drive)
    results = []
    for key, items in sorted(holdouts.items()):
        cohort = cohort_of(items[0], config)
        model = personal.get((cohort, *key[:2]))
        baseline = baselines.get(cohort)
        actual = _summarize(items, config)
        limitations = []
        if config.matching == "pooled":
            limitations.append("exploratory_pooled_vehicles_and_contexts_not_matched")
        elif "unknown" in cohort[1:]:
            limitations.append("unknown_vehicle_or_context_similarity_unverified")
        if model is None or baseline is None:
            limitations.append("holdout_condition_not_covered_by_training")
        results.append({
            "dataset_id": key[0], "driver_id": key[1], "original_session_id": key[2],
            "cohort": list(cohort), "vehicle_id": items[0].metadata["vehicle_id"],
            "context": {field: items[0].metadata.get(field, "unknown") for field in ("road_type", "weather", "maneuver")},
            "personal_profile_version": model["profile_version"] if model else None,
            "unified_profile_version": baseline["profile_version"] if baseline else None,
            "holdout_sources": [source_record(item) for item in items],
            "missing_fields": sorted({field for item in items for field in item.report["missing_fields"]}),
            "limitations": limitations,
            "metrics": [_metric_comparison(metric, actual[metric], model, baseline, config) for metric in METRICS],
        })
    user_summaries = []
    for user in sorted({(row["dataset_id"], row["driver_id"]) for row in results}):
        trips = [row for row in results if (row["dataset_id"], row["driver_id"]) == user]
        summaries = []
        for name in METRICS:
            valid = [metric for trip in trips for metric in trip["metrics"] if metric["metric"] == name and metric["outcome"] != "not_evaluable"]
            summaries.append({
                "metric": name, "unit": METRICS[name]["unit"], "evaluated_trips": len(valid),
                "personal_trip_macro_mae": math.fsum(m["personal_absolute_error"] for m in valid) / len(valid) if valid else None,
                "unified_trip_macro_mae": math.fsum(m["unified_absolute_error"] for m in valid) / len(valid) if valid else None,
                "improved_trips": sum(m["outcome"] == "improved" for m in valid),
                "degraded_trips": sum(m["outcome"] == "degraded" for m in valid),
                "tied_trips": sum(m["outcome"] == "tied" for m in valid),
            })
        user_summaries.append({"dataset_id": user[0], "driver_id": user[1], "metrics": summaries})
    report = {
        "schema_version": "1.0", "evaluation_version": EVALUATION_VERSION,
        "algorithm_version": ALGORITHM_VERSION, "config": config.to_dict(),
        "split_manifest": split_manifest, "frozen_profiles": frozen,
        "inventory": inventory(drives, config), "trip_results": results, "user_results": user_summaries,
        "status": "evaluated" if results else "insufficient_independent_trips",
        "contains_synthetic_fixture": any(d.metadata["source_kind"] == "synthetic_fixture" for d in drives),
        "real_data_conclusion": "pending_validation",
        "limitations": [
            "Synthetic fixtures verify software only; real-driver benefits remain unverified.",
            "Whole-trip partition uses explicit original IDs; ID order is not chronological order.",
            "Duplicate checks cover identical files, known-origin overlap and matching dynamic five-row blocks; altered or re-timed copies need source audit.",
            "Regular acceleration/deceleration use predeclared magnitude bounds, not verified normal/emergency event labels.",
            "No holdout fitting, normalization, threshold search or parameter tuning is performed.",
            "Unified estimates equally average participating users' training statistics in each fixed condition cohort.",
            "Sample thresholds are engineering reporting rules; correlated frames are not independent evidence.",
            "No cross-unit composite score, statistical significance, passenger preference or driving safety claim is made.",
        ],
    }
    report["run_id"] = digest(report)
    return report
