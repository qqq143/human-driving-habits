"""Cross-trip protocol checks; every input in this module is synthetic."""

from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from drivedna_offline.data.adapters.drivedna import load_drive, load_index
from drivedna_offline.data.schema import DataValidationError, ImportConfig
from drivedna_offline.evaluation.cli import main
from drivedna_offline.evaluation.compare_profiles import evaluate, freeze_training_profiles, _featured
from drivedna_offline.evaluation.report import export_report
from drivedna_offline.evaluation.schema import EvaluationConfig, file_key, trip_key, load_evaluation_demo
from drivedna_offline.evaluation.splits import inventory, make_split, validate_sources, validate_split
from drivedna_offline.pipeline import json_text, load_demo


@pytest.fixture
def drives():
    return load_evaluation_demo()


def reload_drive(drive, *, rows=None, drop=(), session=None, mutate=None):
    raw = drive.frame[drive.metadata["raw_columns"]].copy()
    if rows is not None:
        raw = raw.iloc[rows].copy()
    raw = raw.drop(columns=list(drop))
    if mutate:
        mutate(raw)
    values = {key: drive.metadata[key] for key in ImportConfig.__dataclass_fields__}
    values["session_id"] = session or values["session_id"]
    loaded = load_drive(BytesIO(raw.to_csv(index=False).encode()), ImportConfig(**values),
                        source_name=f"test/{values['driver_id']}/{values['session_id']}.csv")
    for key in ("original_session_id", "context_source", "road_type", "weather", "maneuver"):
        loaded.metadata[key] = drive.metadata[key]
    return loaded


def metric(report, driver, name):
    trip = next(t for t in report["trip_results"] if t["driver_id"] == driver)
    return next(m for m in trip["metrics"] if m["metric"] == name)


def test_inventory_preserves_independent_counts_and_missing_fields(drives):
    users = inventory(drives)["users"]
    assert [u["independent_trips"] for u in users] == [3, 3, 1]
    assert [u["cross_trip_candidate"] for u in users] == [True, True, False]
    assert users[0]["valid_human_seconds"] == pytest.approx(49.5)
    assert "leadOne_status" in users[2]["trips"][0]["missing_fields"]
    assert "leadOne_status" not in users[2]["available_fields"]
    original = inventory(load_demo())["users"]
    assert [u["independent_trips"] for u in original] == [2, 1]


def test_deterministic_reports_replay_and_input_order(drives):
    first = evaluate(drives)
    replay = evaluate(list(reversed(drives)), split_manifest=json.loads(json_text(first["split_manifest"])))
    assert first == replay == evaluate(drives)
    assert "NaN" not in json_text(first) and "Infinity" not in json_text(first)
    assert first["real_data_conclusion"] == "pending_validation"


def test_partition_excludes_single_trip_and_baseline_is_shared(drives):
    report = evaluate(drives)
    assignments = report["split_manifest"]["assignments"]
    assert [a["side"] for a in assignments] == ["train", "train", "holdout", "train", "train", "holdout", "excluded"]
    assert len(report["frozen_profiles"]["personal"]) == 2
    assert len(report["frozen_profiles"]["unified"]) == 1
    assert len({row["unified_profile_version"] for row in report["trip_results"]}) == 1
    assert not report["frozen_profiles"]["uses_current_sqlite_profiles"]


def test_reports_improvement_degradation_and_ties_honestly(drives):
    report = evaluate(drives)
    assert metric(report, "eval_driver_a", "headway_s")["outcome"] == "degraded"
    assert metric(report, "eval_driver_b", "headway_s")["outcome"] == "improved"
    assert metric(report, "eval_driver_a", "jerk_abs_mps3")["outcome"] == "tied"
    assert metric(report, "eval_driver_a", "headway_s")["absolute_error_gain"] < 0
    assert len(report["user_results"]) == 2


def test_holdout_values_cannot_change_frozen_models(drives):
    first = evaluate(drives)
    # Regenerate a hypothetical unseen trip with very different valid speed/headway.
    drives[2] = reload_drive(drives[2], mutate=lambda f: f.__setitem__("vEgo", f["vEgo"] * 1.5))
    second = evaluate(drives)
    assert first["frozen_profiles"] == second["frozen_profiles"]
    assert first["trip_results"] != second["trip_results"]
    with pytest.raises(DataValidationError, match="不一致"):
        evaluate(drives, split_manifest=first["split_manifest"])


def test_freeze_receives_only_training_files(drives):
    with patch("drivedna_offline.evaluation.compare_profiles.freeze_training_profiles", wraps=freeze_training_profiles) as spy:
        evaluate(drives)
    training = spy.call_args.args[0]
    assert len(training) == 4
    assert {trip_key(d)[2] for d in training} == {"trip_001", "trip_002"}
    assert {file_key(d)[1] for d in training} == {"eval_driver_a", "eval_driver_b"}


@pytest.mark.parametrize("mode", ["same_file", "renamed", "reencoded"])
def test_duplicate_files_are_rejected(drives, mode):
    duplicate = deepcopy(drives[0])
    if mode != "same_file":
        duplicate.metadata.update(session_id="copied", original_session_id="copied", source_ref="copied.csv")
    if mode == "reencoded":
        duplicate.metadata["sha256"] = "0" * 64
    with pytest.raises(DataValidationError, match="重复"):
        validate_sources([*drives, duplicate])


def test_original_trip_fragments_never_split_between_sides(drives):
    first = reload_drive(drives[0], rows=slice(0, 90), session="part_001")
    second = reload_drive(drives[0], rows=slice(90, None), session="part_999")
    split = make_split([first, second, *drives[1:]])
    _, assignments = validate_split([first, second, *drives[1:]], split)
    assert assignments[trip_key(first)] == assignments[trip_key(second)] == "train"
    assert len(split["assignments"]) == 7
    contradictory = deepcopy(split)
    contradictory["assignments"].append({"trip_key": list(trip_key(first)), "side": "holdout"})
    with pytest.raises(DataValidationError, match="两侧"):
        validate_split([first, second, *drives[1:]], contradictory)


def test_overlapping_time_fragments_are_rejected(drives):
    first = reload_drive(drives[0], rows=slice(0, 90), session="part_a")
    second = reload_drive(drives[0], rows=slice(89, None), session="part_b")
    with pytest.raises(DataValidationError, match="时间重叠"):
        make_split([first, second, *drives[1:]])


def test_renamed_partial_copy_detected_by_dynamic_signal_blocks(drives):
    copied = reload_drive(drives[0], rows=slice(10, 40), session="unrelated")
    copied.metadata["original_session_id"] = "unrelated"
    with pytest.raises(DataValidationError, match="重叠信号"):
        make_split([*drives, copied])


def test_parent_source_hash_prevents_false_independent_trip_labels(drives):
    first = reload_drive(drives[0], rows=slice(0, 40), session="part_a")
    second = reload_drive(drives[0], rows=slice(100, None), session="part_b")
    second.metadata["original_session_id"] = "false_independent_trip"
    for d in (first, second):
        d.metadata["original_source_sha256"] = drives[0].metadata["sha256"]
    with pytest.raises(DataValidationError, match="原始文件"):
        make_split([first, second, *drives[1:]])


@pytest.mark.parametrize("field", ["gap_threshold_s", "max_speed_mps", "min_headway_speed_mps"])
def test_feature_rules_must_be_same_for_both_groups(drives, field):
    drives[2].metadata[field] *= 2
    with pytest.raises(DataValidationError, match="相同"):
        evaluate(drives)


@pytest.mark.parametrize("case", ["missing_fields", "no_valid_lead", "no_human", "insufficient"])
def test_insufficient_or_missing_holdout_has_no_following_verdict(drives, case):
    if case == "missing_fields":
        drives[2] = reload_drive(drives[2], drop=("leadOne_status", "leadOne_dRel", "leadOne_vRel"))
    elif case == "no_valid_lead":
        drives[2] = reload_drive(drives[2], mutate=lambda f: f.__setitem__("leadOne_status", 0))
    elif case == "no_human":
        drives[2] = reload_drive(drives[2], mutate=lambda f: f.__setitem__("is_human", 0))
    else:
        drives[2] = reload_drive(drives[2], rows=slice(0, 3))
    report = evaluate(drives)
    result = metric(report, "eval_driver_a", "headway_s")
    assert result["outcome"] == "not_evaluable"
    assert result["personal_absolute_error"] is None and result["absolute_error_gain"] is None
    assert result["reasons"]
    if case != "insufficient":
        assert result["holdout_value"] is None and result["holdout_evidence"]["n"] == 0
    if case == "missing_fields":
        assert "leadOne_status" in report["trip_results"][0]["missing_fields"]
        assert metric(report, "eval_driver_a", "speed_mps")["outcome"] == "improved"


def test_missing_training_lead_does_not_create_baseline_evidence(drives):
    for i in (0, 1):
        drives[i] = reload_drive(drives[i], drop=("leadOne_status", "leadOne_dRel", "leadOne_vRel"))
    report = evaluate(drives)
    result = metric(report, "eval_driver_a", "headway_s")
    assert result["personal_value"] is None
    assert result["outcome"] == "not_evaluable"
    assert "fewer_than_two_baseline_users" in result["reasons"]


def test_condition_mismatch_is_not_silently_pooled(drives):
    drives[2].metadata["road_type"] = "different_road"
    strict = evaluate(drives)
    result = metric(strict, "eval_driver_a", "speed_mps")
    assert result["outcome"] == "not_evaluable" and result["personal_value"] is None
    pooled = evaluate(drives, EvaluationConfig(matching="pooled"))
    assert metric(pooled, "eval_driver_a", "speed_mps")["outcome"] == "improved"
    assert "exploratory_pooled" in pooled["trip_results"][0]["limitations"][0]


def test_unknown_scenario_is_reported_as_unverified(drives):
    for d in drives:
        d.metadata["road_type"] = "unknown"
    assert "unknown_vehicle_or_context_similarity_unverified" in evaluate(drives)["trip_results"][0]["limitations"]


def test_baseline_is_equal_weight_per_user_not_per_frame(drives):
    drives[0] = reload_drive(drives[0], rows=slice(0, 40))
    report = evaluate(drives)
    models = report["frozen_profiles"]["personal"]
    medians = [m["observed_statistics"]["speed_mps"]["p50"] for m in models]
    counts = [m["observed_statistics"]["speed_mps"]["n"] for m in models]
    actual = report["frozen_profiles"]["unified"][0]["observed_statistics"]["speed_mps"]["value"]
    assert actual == pytest.approx(sum(medians) / 2)
    assert actual != pytest.approx(np.average(medians, weights=counts))


def test_fixed_regular_range_changes_only_evaluation_statistics(drives):
    original = drives[0].frame.copy(deep=True)
    limited = _featured(drives[0], EvaluationConfig(regular_accel_max_mps2=0.2))
    full = _featured(drives[0], EvaluationConfig())
    assert limited.frame["acceleration_mps2"].max() <= 0.2
    assert full.frame["acceleration_mps2"].count() > limited.frame["acceleration_mps2"].count()
    pd.testing.assert_frame_equal(drives[0].frame, original)
    # Gaps, invalid rows and automation switches still split derivatives.
    for i in (50, 60, 95, 96, 120):
        assert pd.isna(limited.frame.loc[i, "accel_mps2"])


def test_new_source_same_driver_is_isolated(drives):
    for d in drives[3:6]:
        d.metadata["dataset_id"] = "other_source"
        d.metadata["driver_id"] = "eval_driver_a"
    report = evaluate(drives)
    assert len(report["frozen_profiles"]["personal"]) == 2
    assert len(report["frozen_profiles"]["unified"]) == 2
    assert all(m["outcome"] == "not_evaluable" for t in report["trip_results"] for m in t["metrics"])


@pytest.mark.parametrize("config", [{"holdout_trips": 0}, {"min_metric_samples": True},
                                  {"regular_accel_max_mps2": float("nan")}, {"matching": "auto"}])
def test_invalid_configuration_rejected(config):
    with pytest.raises(DataValidationError):
        EvaluationConfig(**config)


def test_cannot_change_configuration_when_replaying(drives):
    split = make_split(drives)
    with pytest.raises(DataValidationError, match="不一致"):
        evaluate(drives, EvaluationConfig(min_metric_samples=6), split_manifest=split)


def test_explicit_whole_trip_assignment_is_replayable(drives):
    assignments = {trip_key(d): ("excluded" if d.metadata["driver_id"] == "eval_driver_c" else
                                "holdout" if d.metadata["session_id"] == "trip_001" else "train") for d in drives}
    split = make_split(drives, assignments=assignments)
    report = evaluate(drives, split_manifest=split)
    assert {t["original_session_id"] for t in report["trip_results"]} == {"trip_001"}


def test_original_metadata_identity_preserves_leading_zeros():
    index = load_index(BytesIO(b"car_model,driver,drive,csv_schema,original_drive\ncar,001,002,drivedna_v1,0001\n"))
    assert index.iloc[0]["original_drive"] == "0001"


def test_export_idempotent_complete_and_tamper_resistant(drives, tmp_path):
    report = evaluate(drives)
    paths = export_report(report, tmp_path)
    assert len(paths) == 7
    assert all(Path(path).exists() for path in paths.values())
    assert json.loads(Path(paths["report.json"]).read_text(encoding="utf-8")) == report
    assert export_report(report, tmp_path) == paths
    Path(paths["config.json"]).write_text("tampered", encoding="utf-8")
    with pytest.raises(DataValidationError, match="内容不一致"):
        export_report(report, tmp_path)
    report["run_id"] = "../../invalid"
    with pytest.raises(DataValidationError, match="实验 ID"):
        export_report(report, tmp_path)


def test_cli_export_and_replay_same_result(tmp_path, capsys):
    assert main(["--demo", "--output", str(tmp_path)]) == 0
    reports = list(tmp_path.glob("*/report.json"))
    assert len(reports) == 1
    assert main(["--demo", "--output", str(tmp_path), "--split-manifest", str(reports[0].with_name("split_manifest.json"))]) == 0
    assert len(list(tmp_path.glob("*/report.json"))) == 1
    assert "待验证" in capsys.readouterr().out
    assert main(["--demo", "--output", str(tmp_path), "--holdout-trips", "0"]) == 2
