"""Hand-checkable feature expectations, independent of CSV parsing."""

import numpy as np
import pandas as pd
import pytest

from drivedna_offline.data.schema import LoadedDrive
from drivedna_offline.features import extract_features


def make_drive(speed, *, times=None, segments=None, valid=None, distance=None, lead=None, **metadata):
    size = len(speed)
    times = times if times is not None else np.arange(size) * 0.1
    segments = segments if segments is not None else [1] * size
    valid = valid if valid is not None else [True] * size
    frame = pd.DataFrame({
        "source_row": np.arange(size) + 2,
        "t_rel_s": times,
        "speed_mps": speed,
        "valid_for_profile": valid,
        "segment_id": pd.array(segments, dtype="Int64"),
        "lead_valid": lead if lead is not None else [True] * size,
        "lead_distance_m": distance if distance is not None else [20.0] * size,
    })
    frame["dt_s"] = frame["t_rel_s"].diff().where(
        frame["segment_id"].eq(frame["segment_id"].shift()).fillna(False)
        & frame["valid_for_profile"]
        & frame["valid_for_profile"].shift(fill_value=False)
    )
    return LoadedDrive(frame=frame, report={}, metadata={
        "dataset_id": "synthetic_test",
        "driver_id": "test_driver",
        "session_id": "trip_1",
        "source_kind": "synthetic_fixture",
        "gap_threshold_s": 0.5,
        "min_headway_speed_mps": 1.0,
        **metadata,
    })


def test_hand_calculated_derivatives_and_signs():
    result = extract_features(make_drive([10, 10.1, 10.3, 10.2])).frame
    assert result["accel_mps2"].to_numpy() == pytest.approx([np.nan, 1, 2, -1], nan_ok=True)
    assert result["jerk_mps3"].to_numpy() == pytest.approx([np.nan, np.nan, 10, -30], nan_ok=True)
    assert result["acceleration_mps2"].dropna().tolist() == pytest.approx([1, 2])
    assert result["deceleration_mps2"].dropna().tolist() == pytest.approx([1])


def test_segment_boundary_requires_new_two_and_three_point_histories():
    result = extract_features(make_drive(
        [10, 10.1, 10.3, 80, 20, 20.1, 20.3],
        segments=[1, 1, 1, None, 2, 2, 2],
        valid=[True, True, True, False, True, True, True],
    )).frame
    assert result.loc[[3, 4], "accel_mps2"].isna().all()
    assert result.loc[[3, 4, 5], "jerk_mps3"].isna().all()
    assert result.loc[6, "jerk_mps3"] == pytest.approx(10)


def test_defensive_time_gap_guard_even_if_segment_id_is_bad():
    result = extract_features(make_drive([10, 11, 20, 21], times=[0, 0.1, 10, 10.1])).frame
    assert np.isnan(result.loc[2, "accel_mps2"])
    assert result.loc[[2, 3], "jerk_mps3"].isna().all()


def test_irregular_intervals_use_actual_timestamps():
    result = extract_features(make_drive([10, 10.1, 10.5], times=[10, 10.1, 10.3])).frame
    assert result["accel_mps2"].dropna().tolist() == pytest.approx([1, 2])
    assert result.loc[2, "jerk_mps3"] == pytest.approx(5)


def test_headway_requires_human_valid_lead_positive_distance_and_speed_threshold():
    result = extract_features(make_drive(
        [10, 0, 1, 10, 10, 10, 10, 10],
        distance=[20, 5, 20, 20, -1, 20, np.inf, 20],
        lead=[True, True, True, False, True, pd.NA, True, True],
        valid=[True, True, True, True, True, True, True, False],
    )).frame
    assert result["headway_s"].notna().tolist() == [True, False, False, False, False, False, False, False]
    assert result.loc[0, "headway_s"] == pytest.approx(2)
    assert result.loc[1, "stopped_lead_distance_m"] == pytest.approx(5)


def test_missing_lead_channels_do_not_create_following_samples():
    drive = make_drive([10, 11, 12])
    drive.frame.drop(columns=["lead_valid", "lead_distance_m"], inplace=True)
    result = extract_features(drive).frame
    assert result["headway_s"].isna().all()
    assert not result["following_valid"].any()


def test_source_acceleration_is_retained_and_input_is_not_mutated():
    drive = make_drive([10, 10.1, 10.2])
    drive.frame["aEgo"] = [99, 99, 99]
    result = extract_features(drive)
    assert result.frame["aEgo"].tolist() == [99, 99, 99]
    assert result.frame["accel_mps2"].dropna().tolist() == pytest.approx([1, 1])
    assert "accel_mps2" not in drive.frame


def test_empty_record_is_supported():
    result = extract_features(make_drive([]))
    assert result.frame.empty
    assert result.report["feature_valid_rows"]["headway_s"] == 0
