"""Boundary-focused tests using explicit, synthetic in-memory CSV inputs."""

from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest

from drivedna_offline.data.adapters.drivedna import (
    config_from_index,
    load_drive,
    load_index,
    load_index_drives,
)
from drivedna_offline.data.schema import DataValidationError, ImportConfig


def config(**kwargs):
    return ImportConfig(**{
        "driver_id": "fixture_driver", "session_id": "fixture_trip",
        "source_kind": "synthetic_fixture", "dataset_revision": "fixture-v1", **kwargs,
    })


def csv_bytes(**columns):
    return BytesIO(pd.DataFrame(columns).to_csv(index=False).encode("utf-8"))


def test_time_gap_retains_clock_and_breaks_interval():
    drive = load_drive(csv_bytes(time_s=[12.0, 12.1, 14.0, 14.1], vEgo=[10, 11, 20, 21], is_human=[1] * 4), config())
    assert drive.frame.t_rel_s.tolist() == [12.0, 12.1, 14.0, 14.1]
    assert drive.frame.video_time_s.tolist() == drive.frame.t_rel_s.tolist()
    assert drive.frame.segment_id.tolist() == [1, 1, 2, 2]
    assert np.isnan(drive.frame.dt_s.iloc[2])
    assert drive.report["valid_seconds"] == pytest.approx(0.2)
    assert drive.report["time_gap_count"] == 1


def test_control_switches_and_unknown_never_bridge_human_samples():
    drive = load_drive(csv_bytes(time_s=np.arange(7) / 10, vEgo=[10] * 7, is_human=[1, 1, 0, 1, 2, 1, 1]), config())
    assert drive.frame.control_source.tolist() == ["human", "human", "automated", "human", "unknown", "human", "human"]
    assert drive.frame.valid_for_profile.tolist() == [True, True, False, True, False, True, True]
    assert drive.frame.loc[[0, 2, 3, 4, 5], "dt_s"].isna().all()
    assert drive.report["segment_count"] == 3
    assert drive.report["valid_seconds"] == pytest.approx(0.2)


def test_missing_speed_sample_breaks_even_a_small_time_gap():
    drive = load_drive(csv_bytes(time_s=[0, 0.1, 0.2, 0.3], vEgo=[10, None, 12, 13], is_human=[1] * 4), config())
    assert drive.frame.valid_for_profile.tolist() == [True, False, True, True]
    assert drive.frame.dt_s.iloc[:3].isna().all()
    assert drive.report["valid_seconds"] == pytest.approx(0.1)
    assert drive.report["invalid_speed_rows"] == 1


def test_explicit_units_convert_all_supported_signals():
    drive = load_drive(csv_bytes(
        time_s=[5000, 5100, 5200], vEgo=[36, 72, 108], is_human=[1] * 3,
        leadOne_status=[1, 0, 1], leadOne_dRel=[2000, 3000, 4000], leadOne_vRel=[3.6, -7.2, 0],
    ), config(speed_unit="km/h", time_unit="ms", distance_unit="cm"))
    assert drive.frame.speed_mps.tolist() == pytest.approx([10, 20, 30])
    assert drive.frame.raw_speed.tolist() == [36, 72, 108]
    assert drive.frame.t_rel_s.tolist() == pytest.approx([5, 5.1, 5.2])
    assert drive.frame.lead_distance_m.tolist() == pytest.approx([20, 30, 40])
    assert drive.frame.lead_rel_speed_mps.tolist() == pytest.approx([1, -2, 0])
    assert drive.metadata["speed_unit"] == "km/h"
    assert drive.metadata["units"]["speed_mps"] == "m/s"


@pytest.mark.parametrize("overrides", [
    {"speed_unit": "mph"}, {"time_unit": "minutes"}, {"distance_unit": "ft"},
    {"gap_threshold_s": 0}, {"gap_threshold_s": float("nan")},
    {"max_speed_mps": float("inf")}, {"min_headway_speed_mps": -1},
    {"driver_id": ""}, {"session_id": ""}, {"source_kind": "guessed"},
])
def test_invalid_config_is_rejected(overrides):
    with pytest.raises(DataValidationError):
        config(**overrides)


def test_implausible_speed_is_excluded_and_reported_not_clipped():
    drive = load_drive(csv_bytes(time_s=[0, 0.1, 0.2], vEgo=[10, 120, -2], is_human=[1] * 3), config())
    assert drive.frame.speed_mps.tolist() == [10, 120, -2]
    assert drive.frame.valid_for_profile.tolist() == [True, False, False]
    assert drive.report["invalid_speed_rows"] == 2
    assert "speed_out_of_range_check_units" in drive.frame.quality_flags.iloc[1]


@pytest.mark.parametrize("columns", [{"time_s": [0]}, {"vEgo": [10]}, {"other": [1]}])
def test_required_fields_are_not_guessed(columns):
    with pytest.raises(DataValidationError, match="必要字段"):
        load_drive(csv_bytes(**columns), config())


def test_legacy_without_human_mask_is_visible_but_has_no_profile_samples():
    drive = load_drive(csv_bytes(t=[0, 0.05, 0.1], vEgo=[10, 11, 12], yaw_ned=[0, 0, 0]), config())
    assert drive.metadata["csv_schema"] == "legacy_gnss_removed"
    assert drive.report["valid_rows"] == 0
    assert drive.report["unknown_rows"] == 3
    assert drive.frame.speed_mps.tolist() == [10, 11, 12]
    assert drive.frame.segment_id.isna().all()
    assert "is_human" in drive.report["missing_fields"]
    assert drive.frame.lead_valid.isna().all()


def test_missing_lead_channels_are_null_and_do_not_remove_speed_evidence():
    drive = load_drive(csv_bytes(time_s=[0, 0.1], vEgo=[10, 10], is_human=[1, 1]), config())
    assert drive.report["valid_rows"] == 2
    assert drive.frame.lead_distance_m.isna().all()
    assert "leadOne_dRel" in drive.metadata["missing_fields"]
    json.dumps(drive.report, allow_nan=False)
    json.dumps(drive.metadata, allow_nan=False)


def test_duplicate_rollback_and_invalid_time_do_not_reorder_or_bridge():
    times = [0, 0.1, 0.1, 0.05, 0.08, 0.2, None, 0.3, 0.4, -1]
    drive = load_drive(csv_bytes(time_s=times, vEgo=[10] * len(times), is_human=[1] * len(times)), config())
    assert drive.frame.source_row.tolist() == list(range(2, len(times) + 2))
    assert drive.frame.valid_for_profile.tolist() == [True, True, False, False, False, True, False, True, True, False]
    assert drive.frame.loc[[2, 3, 4, 5, 6, 7, 9], "dt_s"].isna().all()
    assert drive.report["invalid_time_rows"] == 5
    assert drive.report["valid_seconds"] == pytest.approx(0.2)


def test_lead_boolean_encoding_and_invalid_distances():
    drive = load_drive(csv_bytes(time_s=[0, 0.1, 0.2, 0.3], vEgo=[10] * 4, is_human=[1] * 4,
        leadOne_status=["True", "False", "garbage", "1"], leadOne_dRel=[20, -1, float("inf"), 30]), config())
    assert drive.frame.lead_valid.iloc[0] == True
    assert drive.frame.lead_valid.iloc[1] == False
    assert pd.isna(drive.frame.lead_valid.iloc[2])
    assert drive.frame.lead_valid.iloc[3] == True
    assert drive.frame.lead_distance_m.iloc[1:3].isna().all()


@pytest.mark.parametrize("content", [
    b"", b"time_s,vEgo\n", b"time_s,vEgo,vEgo\n0,1,2\n",
    b"time_s,vEgo\n0,1,2\n", b"time_s,vEgo\n0\n",
    b"time_s,vEgo,source_row\n0,1,99\n",
])
def test_empty_malformed_or_ambiguous_csv_rejected(content):
    with pytest.raises(DataValidationError):
        load_drive(content, config())


def test_blank_lines_preserve_actual_csv_source_line_numbers():
    drive = load_drive(b"time_s,vEgo,is_human\n0,10,1\n\n0.1,11,1\n", config())
    assert drive.frame.source_row.tolist() == [2, 4]


def test_hash_and_source_ref_are_reproducible():
    content = b"time_s,vEgo,is_human\n0,10,1\n0.1,11,1\n"
    one = load_drive(content, config(), source_name="fixture.csv")
    two = load_drive(content, config(), source_name="renamed.csv")
    assert one.metadata["sha256"] == two.metadata["sha256"]
    assert one.metadata["source_ref"] == "fixture.csv"
    assert one.metadata["source_kind"] == "synthetic_fixture"


@pytest.mark.parametrize("relative", ["Dataset/FIXTURE_CAR/fixture_a/trip_a.csv", "Dataset/FIXTURE_CAR/fixture_a/trip_a/trip_a.csv"])
def test_index_resolves_explicit_metadata_and_csv_path(tmp_path, relative):
    index_path = tmp_path / "index.csv"
    index_path.write_text("car_model,driver,drive,csv_schema,video_s\nFIXTURE_CAR,fixture_a,trip_a,drivedna_v1,0.05\n", encoding="utf-8")
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_text("time_s,vEgo,is_human\n0,10,1\n0.1,11,1\n", encoding="utf-8")
    index = load_index(index_path)
    assert index.relative_csv_path.iloc[0] == "Dataset/FIXTURE_CAR/fixture_a/trip_a/trip_a.csv"
    parsed = config_from_index(index.iloc[0], source_kind="synthetic_fixture")
    assert parsed.driver_id == "fixture_a"
    assert parsed.vehicle_id == "FIXTURE_CAR"
    drives = load_index_drives(index_path, source_kind="synthetic_fixture")
    assert len(drives) == 1
    assert drives[0].metadata["session_id"] == "trip_a"
    assert drives[0].report["rows_beyond_video"] == 1


@pytest.mark.parametrize("driver", ["../escape", "..", "C:escape", "CON", "driver/other", "driver\\other"])
def test_index_cannot_escape_root(driver):
    content = pd.DataFrame([{"car_model": "car", "driver": driver, "drive": "trip", "csv_schema": "drivedna_v1"}]).to_csv(index=False).encode()
    with pytest.raises(DataValidationError, match="不安全"):
        load_index(content)


def test_duplicate_trip_id_and_identity_override_are_rejected():
    content = b"car_model,driver,drive,csv_schema\ncar,a,b,drivedna_v1\ncar2,a,b,drivedna_v1\n"
    with pytest.raises(DataValidationError, match="重复"):
        load_index(content)
    with pytest.raises(DataValidationError, match="覆盖"):
        config_from_index({"car_model": "car", "driver": "a", "drive": "b", "csv_schema": "drivedna_v1"}, driver_id="pretend")


def test_index_preserves_leading_zero_identity():
    index = load_index(b"car_model,driver,drive,csv_schema\ncar,001,002,drivedna_v1\n")
    assert index.driver.iloc[0] == "001"
    assert index.drive.iloc[0] == "002"


@pytest.mark.parametrize("reserved", [
    "accel_mps2", "jerk_mps3", "acceleration_mps2", "deceleration_mps2",
    "jerk_abs_mps3", "headway_s", "following_valid", "stopped_lead_distance_m",
])
def test_raw_columns_cannot_be_silently_overwritten_by_feature_columns(reserved):
    source = csv_bytes(time_s=[0, 0.1], vEgo=[10, 11], is_human=[1, 1], **{reserved: [777, 777]})
    with pytest.raises(DataValidationError, match="派生字段重名"):
        load_drive(source, config())


def test_gap_threshold_decimal_roundoff_does_not_break_a_continuous_segment():
    drive = load_drive(csv_bytes(
        time_s=[0.6, 1.1, 1.6], vEgo=[10, 11, 12], is_human=[1, 1, 1],
    ), config(gap_threshold_s=0.5))
    assert drive.frame.segment_id.tolist() == [1, 1, 1]
    assert drive.frame.dt_s.iloc[1:].tolist() == pytest.approx([0.5, 0.5])
    assert drive.report["time_gap_count"] == 0
    assert drive.report["valid_seconds"] == pytest.approx(1.0)


def test_gap_strictly_above_threshold_and_tolerance_still_breaks_segment():
    drive = load_drive(csv_bytes(
        time_s=[0.6, 1.1, 1.60000001], vEgo=[10, 11, 12], is_human=[1, 1, 1],
    ), config(gap_threshold_s=0.5))
    assert drive.frame.segment_id.tolist() == [1, 1, 2]
    assert np.isnan(drive.frame.dt_s.iloc[2])
    assert drive.report["time_gap_count"] == 1
    assert drive.report["valid_seconds"] == pytest.approx(0.5)
