"""Synthetic unit fixtures only; never evidence of real training or CARLA success."""
from copy import deepcopy
import hashlib

import pytest

from drivedna_offline.development.habit import choose, evaluate, fit, predict, validate_events
from drivedna_offline.prediction.common import load_sealed, read_json, write_json


@pytest.fixture
def rules():
    return read_json("configs/habit_model.json")


def trip(user, name, magnitude, role="train", vehicle="car_a", dataset="synthetic_dataset"):
    key = "/".join((dataset, user, name))
    identity = {"dataset_id": dataset, "driver_id": user, "vehicle_id": vehicle,
        "session_id": name, "trip_key": key, "sha256": hashlib.sha256(key.encode()).hexdigest(), "role": role}
    events = [{**identity, "source_kind": "synthetic_fixture", "unit": "m/s^2",
        "maneuver": "regular_acceleration_proxy", "speed_band_mps": [0, 5],
        "event_index": i, "start_row": i*100, "end_row": i*100+99, "samples": 100,
        "start_s": float(i*10), "end_s": float((i+1)*10), "duration_s": 10.,
        "magnitude_p50_mps2": magnitude, "segment_id": 1} for i in range(3)]
    return identity, events


def training():
    rows = [trip("slow", "t1", .4), trip("slow", "t2", .6),
            trip("fast", "t3", 1.4), trip("fast", "t4", 1.6)]
    return [r for r, _ in rows], [e for _, es in rows for e in es]


def test_trip_equal_and_driver_equal_prior(rules):
    _, events = training()
    model = fit(events, rules, 2.)
    p = predict(model, events[0])
    assert p["observed_train_mps2"] == pytest.approx(.5)
    assert p["value_mps2"] == pytest.approx(.75)
    assert p["personal_weight"] == .5
    assert p["trip_range_mps2"] == [.4, .6]
    assert model["source_kind"] == "synthetic_fixture"
    # Extra events within one trip do not make that trip or driver more important.
    model2 = fit(events + deepcopy(events[:3])*20, rules, 2.)
    assert model2["cells"][0]["population_mps2"] == model["cells"][0]["population_mps2"]


def test_fitting_refuses_validation_and_test(rules):
    _, events = training()
    for role in ("validation", "test"):
        bad = deepcopy(events)
        bad[-1]["role"] = role
        with pytest.raises(ValueError, match="train only"):
            fit(bad, rules, 1.)


def test_validation_changes_do_not_change_model(rules):
    _, events = training()
    _, val = trip("slow", "v1", .5, "validation")
    model = fit(events, rules, 1.)
    before = deepcopy(model)
    evaluate(model, val)
    for e in val:
        e["magnitude_p50_mps2"] = 2.5
    evaluate(model, val)
    assert model == before
    assert fit(list(reversed(events)), rules, 1.) == before


def test_new_user_vehicle_and_namespace_isolation(rules):
    _, events = training()
    model = fit(events, rules, 1.)
    query = dict(events[0], driver_id="unknown")
    assert predict(model, query)["reason"] == "unknown_user_same_vehicle_population"
    assert predict(model, query)["value_mps2"] == 1.
    assert predict(model, dict(query, vehicle_id="car_b"))["value_mps2"] is None
    assert predict(model, dict(query, dataset_id="another_dataset"))["value_mps2"] is None
    assert predict(model, dict(query, speed_band_mps=[5, 15]))["value_mps2"] is None


def test_sparse_and_unstable_habits_fallback(rules):
    _, one = trip("sparse", "t1", .5)
    _, low = trip("unstable", "t2", .2)
    _, high = trip("unstable", "t3", 1.8)
    model = fit(one+low+high, rules, 1.)
    sparse, unstable = predict(model, one[0]), predict(model, low[0])
    assert sparse["personal_weight"] == unstable["personal_weight"] == 0.
    assert "independent_trips" in sparse["reason"]
    assert "trip_stability" in unstable["reason"]
    assert unstable["observed_train_mps2"] == 1.
    assert not unstable["control_eligible"]


def test_model_reload_and_corruption(rules, tmp_path):
    _, events = training()
    model = fit(events, rules, 1.)
    path = tmp_path/"synthetic_model.json"
    write_json(path, model)
    restored = load_sealed(path)
    assert [predict(model, e) for e in events] == [predict(restored, e) for e in events]
    model["cells"][0]["population_mps2"] = 99.
    write_json(path, model)
    with pytest.raises(ValueError):
        load_sealed(path)


def test_overlapping_trips_or_files_refused(rules):
    assignments, events = training()
    validate_events(events, assignments, source_kind="synthetic_fixture")
    with pytest.raises(ValueError, match="Duplicate trip"):
        validate_events(events, assignments+[assignments[0]], source_kind="synthetic_fixture")
    other = dict(assignments[1], sha256=assignments[0]["sha256"])
    with pytest.raises(ValueError, match="Duplicate trip"):
        validate_events(events, [assignments[0], other], source_kind="synthetic_fixture")
    model = fit(events, rules, 1.)
    val = [dict(e, role="validation") for e in events]
    with pytest.raises(ValueError, match="disjoint"):
        evaluate(model, val)


@pytest.mark.parametrize("change,error", [
    ({"role": "test"}, "test is locked"),
    ({"unit": "km/h/s"}, "unit"),
    ({"driver_id": "another"}, "identity"),
    ({"vehicle_id": "another"}, "identity"),
    ({"magnitude_p50_mps2": float("nan")}, "finite"),
    ({"duration_s": -1}, "bounds"),
])
def test_source_and_unit_checks(change, error):
    assignments, events = training()
    events[0].update(change)
    with pytest.raises(ValueError, match=error):
        validate_events(events, assignments, source_kind="synthetic_fixture")


def test_duplicate_and_overlap_events_refused():
    assignments, events = training()
    with pytest.raises(ValueError, match="Duplicate event"):
        validate_events(events+[events[0]], assignments, source_kind="synthetic_fixture")
    events[1].update(start_s=9., end_s=19.)
    with pytest.raises(ValueError, match="Overlapping"):
        validate_events(events, assignments, source_kind="synthetic_fixture")


def test_equal_scoring_cells_missingness_and_per_trip_counts(rules):
    _, events = training()
    _, val = trip("slow", "v1", .5, "validation")
    _, absent = trip("fast", "v2", .5, "validation", vehicle="unsupported")
    model = fit(events, rules, 1.)
    result = evaluate(model, val+absent)
    assert result["independent_trips"] == 1
    assert result["scored_cells"] == 1 and result["all_cells"] == 2
    missing = next(r for r in result["rows"] if r["vehicle_id"] == "unsupported")
    assert missing["absolute_error_mps2"] is None
    assert missing["exclusion_reason"] == "unsupported_training_context"


def test_validation_selection_keeps_negative_result_and_detects_sample_mismatch(rules):
    _, events = training()
    _, val = trip("slow", "v1", .5, "validation")
    original = fit(events, rules, 0.)
    candidate = fit(events, rules, 1.)
    results = {"same_vehicle_population": evaluate(original, val, population_only=True),
        "personal_unshrunk": evaluate(original, val), "candidate": evaluate(candidate, val)}
    decision = choose(results, rules)
    assert decision["selected"] is None
    assert decision["development_status"] == "not_passed"
    results["candidate"]["rows"][0]["absolute_error_mps2"] = None
    with pytest.raises(ValueError, match="identical"):
        choose(results, rules)
