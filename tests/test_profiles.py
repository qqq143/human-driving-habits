"""Profile grouping, evidence accounting and strict JSON regressions."""

import json
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from drivedna_offline.data.schema import DataValidationError, LoadedDrive
from drivedna_offline.features import extract_features
from drivedna_offline.profiles import estimate_profiles
from drivedna_offline.profiles.estimate import ALGORITHM_VERSION


def drive(speed, *, driver="test_driver", session="trip_1", dataset="test_dataset", **metadata):
    n = len(speed)
    frame = pd.DataFrame({
        "source_row": np.arange(n) + 2,
        "t_rel_s": np.arange(n) * 0.1,
        "speed_mps": speed,
        "valid_for_profile": [True] * n,
        "segment_id": [1] * n,
        "dt_s": [np.nan] + [0.1] * (n - 1),
        "lead_valid": [True] * n,
        "lead_distance_m": [20] * n,
    })
    return extract_features(LoadedDrive(frame=frame, report={"missing_fields": ["yawRate"]}, metadata={
        "dataset_id": dataset,
        "dataset_revision": "fixture-v1",
        "driver_id": driver,
        "session_id": session,
        "vehicle_id": "fixture_vehicle",
        "source_kind": "synthetic_fixture",
        "source_ref": f"fixture://{dataset}/{driver}/{session}",
        "sha256": f"test-digest-{dataset}-{driver}-{session}",
        "gap_threshold_s": 0.5,
        "min_headway_speed_mps": 1,
        **metadata,
    }))


def test_aggregate_quantiles_recomputed_from_samples_and_trips_are_kept():
    report = estimate_profiles([drive([10, 10, 10], session="a"), drive([30], session="b")])
    profile = report["drivers"][0]
    speed = profile["observed_statistics"]["speed_mps"]
    assert speed["p50"] == 10  # Average of trip medians would incorrectly be 20.
    assert speed["mean"] == 15
    assert speed["n"] == 4
    assert speed["session_count"] == 2
    assert speed["valid_seconds"] == pytest.approx(0.2)
    assert len(profile["sessions"]) == 2


def test_driver_and_dataset_namespaces_do_not_mix():
    report = estimate_profiles([
        drive([10, 11], driver="a", dataset="one"),
        drive([20, 21], driver="b", dataset="one"),
        drive([30, 31], driver="a", dataset="two"),
    ])
    assert len(report["drivers"]) == 3
    assert [p["observed_statistics"]["speed_mps"]["p50"] for p in report["drivers"]] == [10.5, 20.5, 30.5]


def test_missing_statistic_serializes_as_null_with_evidence():
    item = drive([10, 10, 10])
    item.frame["headway_s"] = np.nan
    profile = estimate_profiles([item])["drivers"][0]
    stat = profile["observed_statistics"]["headway_s"]
    assert stat["n"] == 0
    assert stat["p50"] is None
    assert stat["valid_seconds"] == 0
    encoded = json.dumps(profile, allow_nan=False)
    assert '"p50": null' in encoded
    evidence = profile["evidence"]
    assert evidence["contains_synthetic_fixture"] is True
    assert evidence["missing_fields"] == ["yawRate"]
    source = evidence["sources"][0]
    assert source["sha256"].startswith("test-digest")
    assert source["segments"][0]["start_source_row"] == 2
    assert source["segments"][0]["end_source_row"] == 4


def test_no_human_samples_yields_explicit_status():
    item = drive([10, 11, 12])
    item.frame["valid_for_profile"] = False
    item.frame["segment_id"] = pd.NA
    report = estimate_profiles([item])
    profile = report["drivers"][0]
    assert profile["status"] == "no_valid_human_samples"
    assert profile["observed_statistics"]["speed_mps"]["n"] == 0
    json.dumps(report, allow_nan=False)


def test_following_duration_excludes_invalid_lead_endpoints():
    item = drive([10] * 5)
    item.frame["headway_s"] = [2, np.nan, 2, 2, 2]
    stat = estimate_profiles([item])["drivers"][0]["observed_statistics"]["headway_s"]
    assert stat["n"] == 4
    assert stat["valid_seconds"] == pytest.approx(0.2)


def test_gap_is_not_counted_as_valid_duration():
    item = drive([10] * 4)
    item.frame["t_rel_s"] = [0, 0.1, 10, 10.1]
    item.frame["segment_id"] = [1, 1, 2, 2]
    item.frame["dt_s"] = [np.nan, 0.1, np.nan, 0.1]
    profile = estimate_profiles([item])["drivers"][0]
    assert profile["evidence"]["valid_seconds"] == pytest.approx(0.2)
    assert len(profile["evidence"]["sources"][0]["segments"]) == 2


def test_duplicate_session_is_rejected():
    with pytest.raises(DataValidationError, match="Duplicate session"):
        estimate_profiles([drive([10, 11]), drive([20, 21])])


def test_duplicate_csv_bytes_under_new_session_are_rejected():
    with pytest.raises(DataValidationError, match="Duplicate CSV content"):
        estimate_profiles([
            drive([10, 11], session="a", sha256="same"),
            drive([10, 11], session="b", sha256="same"),
        ])


def test_display_sufficiency_requires_two_trips_without_style_labels():
    one_trip = estimate_profiles([drive([10] * 30)])["drivers"][0]
    assert one_trip["status"] == "insufficient_data"
    two_trips = estimate_profiles([drive([10] * 30, session="a"), drive([20] * 30, session="b")])["drivers"][0]
    assert two_trips["status"] == "descriptive_candidate"
    assert two_trips["explicit_preferences"] == {}


def test_empty_batch_has_valid_json_shape():
    report = estimate_profiles([])
    assert report["drivers"] == []
    json.dumps(report, allow_nan=False)


def test_reimporting_same_sessions_in_different_order_is_stable():
    from drivedna_offline.pipeline import analyze_drives, load_demo

    drives = load_demo()
    first = analyze_drives(drives).profiles
    reordered = analyze_drives(list(reversed(drives))).profiles
    for report in (first, reordered):
        assert report["analysis"]["algorithm_version"] == ALGORITHM_VERSION
        generated = datetime.fromisoformat(report["analysis"].pop("generated_at_utc"))
        assert generated.utcoffset() == timedelta(0)
    # Exact equality includes floating-point means and nested source/session
    # arrays, all of which participate in persistence content fingerprints.
    assert first == reordered
    assert [s["session_id"] for s in first["drivers"][0]["sessions"]] == [
        "fixture_drive_001", "fixture_drive_002",
    ]
