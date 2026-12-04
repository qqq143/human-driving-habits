"""Synthetic fixtures for the round 16 causal branches, selection and archive binding."""
from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from round16 import partition
from round16_archive import load_snapshot
from round16_scoring import choose_components
from drivedna_offline.personal_driving.coast_response import (
    Response16, coast_samples, fit_coast, fit_wait, release_cells, waiting_age,
)
from drivedna_offline.simulation.common import write_json


def test_coast_inputs_precede_target_and_keep_direction_as_diagnostic():
    d = pd.DataFrame(dict(
        frame=[10, 11, 12, 13], speed_mps=[0., .003, .005, .07],
        acceleration_mps2=[0., .06, .04, 1.3], actual_throttle=[0.] * 4,
        actual_brake=[0.] * 4, actual_gear=[1] * 4,
        forward_speed_mps=[0., -.003, .005, .07],
    ))
    rows = coast_samples([("simulated-fixture", d)], .05)
    assert [(r["frame"], r["v"], r["a"], r["target"]) for r in rows] == [
        (12, .003, .06, .005), (13, .005, .04, .07)]
    assert rows[0]["forward_entry"] < 0 < rows[0]["forward_next"]
    future = d.copy()
    future.loc[2, ["acceleration_mps2", "speed_mps"]] = [9., .4]
    after = coast_samples([("simulated-fixture", future)], .05)[0]
    assert (after["v"], after["a"], after["target"]) == (.003, .06, .4)


def test_learned_coast_preserves_raw_does_not_extrapolate_or_clip():
    rows = [dict(run=run, v=.01, a=0., target=.008) for run in ["a", "b"] for _ in range(3)]
    settings = dict(neighbors=3, radius_training_quantile=.95)
    fitted = fit_coast(rows, settings)

    class Previous:
        narx = {"dt": .05}
        base = None
        def step(self, v, a, t, b, pt, pb, mode, gear, clock, enforce):
            return dict(mode="creep", rule="narx", outside="v" if a==9 else "",
                        reason="nonphysical_rollout", raw=-.003, speed=-.003, acceleration=(-.003-v)/.05)

    model = Response16(Previous(), dict(coast=fitted, threshold=.05), ["coast"])
    def step(v=.01, a=0., t=0., gear=1):
        return model.step(v, a, t, 0., 0., 0., "creep", gear, [0., 0.])

    p = step()
    assert (p["raw"], p["round15_speed"], p["rule"]) == (-.003, -.003, "learned_coast_magnitude")
    assert p["speed"] == pytest.approx(.008)
    assert p["acceleration"] == pytest.approx((.008-.01)/.05)
    for args in (dict(v=.02), dict(a=9.), dict(t=.1), dict(gear=0)):
        assert step(**args)["speed"] == -.003
    with pytest.raises(ValueError, match="independent"):
        fit_coast(rows[:3], settings)
    with pytest.raises(ValueError, match="finite"):
        fit_coast([dict(rows[0], target=float("nan")), *rows[1:]], settings)


def test_release_support_uses_observed_static_same_gear_training_and_preserves_fit():
    old = {"1": dict(speed_range=[0., .001], acceleration_range=[-.01, .02], next_speed_mps=.0001)}
    base = dict(gear=1, full=True, entry=.0005, throttle=0., brake=0., next_speed=.0001)
    records = [dict(base, run="a", prior_a=-.04), dict(base, run="b", prior_a=.03)]
    for change in [dict(gear=0), dict(full=False), dict(throttle=.1), dict(entry=.03)]:
        records.append({**base, **change, "run":"c", "prior_a":-5.})
    old_cell = old["1"]
    cell = release_cells(old, records)["1"]
    assert cell["acceleration_range"] == [-.04, .03]
    assert cell["matched_range_runs"] == ["a", "b"]
    assert cell["matched_range_samples"] == 2
    assert cell["speed_range"] == old_cell["speed_range"]
    assert cell["next_speed_mps"] == old_cell["next_speed_mps"]
    assert old_cell["acceleration_range"] == [-.01, .02]
    assert release_cells(old, records[:1]) == old
    assert release_cells(old, [dict(records[0], next_speed=.06), records[1]]) == old


def test_neutral_onset_uses_supported_exposure_and_positive_observed_ages():
    events = [dict(run=r, x=[t,e], age=round(2+2/t+e/t))
              for r,t in [("a", .2), ("b", .4)] for e in (0., 2.)]
    fit = fit_wait(events)
    assert fit["runs"] == ["a", "b"]
    for r in events:
        assert waiting_age(fit, *r["x"]) == r["age"]
    assert waiting_age(fit, .1, 0.) is None
    assert waiting_age(fit, .2, 3.) is None
    with pytest.raises(ValueError, match="independent"):
        fit_wait(events[:2])
    with pytest.raises(ValueError, match="rank"):
        fit_wait([dict(r, x=[.2, 0.]) for r in events])
    with pytest.raises(ValueError, match="age"):
        fit_wait([dict(events[0], age=0), *events[1:]])


def test_opened_roles_cannot_reenter_training_or_confirmation():
    old = [dict(id="old_test", role="validation", steps_sha256="sha1")]
    new = [dict(id="fresh", role="validation", steps_sha256="sha2")]
    roles = partition(old, new)
    assert [(r["id"],r["role"]) for r in roles] == [("old_test","development"), ("fresh","validation")]
    with pytest.raises(ValueError, match="Duplicate"):
        partition(old, [dict(new[0], steps_sha256="sha1")])
    with pytest.raises(ValueError, match="leaked"):
        partition([dict(old[0], role="train", historical_role="validation")], new)


def test_coast_rejected_if_recursive_failures_increase_or_complete_restarts_regress():
    keep = ("restart_ontime","restart_ontime_complete","stop_ontime","stop_ontime_complete",
            "genuine_coast_correct","partial_complete","moving_controls_complete","hold_complete",
            "release_false","moving_false","hold_false","static_coast_false","full_false")
    base = {**dict.fromkeys(keep,1), "negative":4,"completed":6,"neutral_n":3,"neutral_rmse":.41,"full_complete":1}
    inputs = dict(round15=base, release=dict(base, full_complete=2), waiting=dict(base, neutral_rmse=.32),
                  coast=dict(base, negative=3, completed=8, restart_ontime_complete=0))
    studies = {k:dict(admitted_train=True) for k in ["coast","waiting"]}
    selected, test = choose_components(inputs, studies)
    assert selected == ["release","waiting"]
    assert not test("coast", dict(base, negative=5, completed=8))
    assert test("coast", dict(base, negative=3, completed=8))


def test_snapshot_rejects_development_and_modified_weights(tmp_path):
    write_json(tmp_path/"freeze.json", dict(schema="round16-development-v1", status="development_complete"))
    with pytest.raises(ValueError, match="sealed"):
        load_snapshot(tmp_path)
    (tmp_path/"response.json").write_text("{}", encoding="utf8")
    write_json(tmp_path/"freeze.json", dict(schema="round16-dynamics-v1",status="frozen",
                                           code={}, files={"response.json":"incorrect-sha256"}))
    with pytest.raises(ValueError):
        load_snapshot(tmp_path)

