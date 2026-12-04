"""Synthetic unit fixtures for the two round 15 transitions and sealed comparisons."""
from pathlib import Path
import sys

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from round15 import capture_roles, isolated, load_frozen
from round15_evidence import migration
from drivedna_offline.personal_driving.low_speed.collect_round15 import timing_groups
from drivedna_offline.personal_driving.low_speed_transitions import TransitionResponse, fit_full_release
from drivedna_offline.simulation.common import file_digest, read_json, write_json


class Dynamics:
    narx = {"dt": .05}

    def step(self, v, a, t, b, pt, pb, previous, enforce_support=True):
        return dict(mode="launch", rule="narx", outside="", reason="", raw=v+.04, speed=v+.04, acceleration=.8)


class Previous:
    narx = Dynamics.narx
    base = Dynamics()

    def step(self, v, a, t, b, pt, pb, previous, gear, clock, enforce_support=True):
        if t:
            return dict(mode="launch", rule="powered_launch", outside="", reason="", raw=v+.04,
                        speed=v-.01, acceleration=-.2)
        return dict(mode="creep", rule="narx", outside="negative_brake_change" if abs(pb-1.)<1e-6 else "",
                    reason="outside_full_feature_support" if abs(pb-1.)<1e-6 else "nonphysical_rollout",
                    raw=-.003, speed=-.003, acceleration=(-.003-v)/.05)


def observations():
    return [dict(run="a", gear=1, full=True, entry=1e-6, prior_a=-2e-6, next_speed=1e-7),
            dict(run="b", gear=1, full=True, entry=2e-6, prior_a=3e-6, next_speed=2e-7),
            dict(run="a", gear=0, full=True, entry=0., prior_a=0., next_speed=0.),
            dict(run="c", gear=1, full=False, entry=.02, prior_a=1., next_speed=.12)]


def test_release_fit_requires_whole_run_support_and_keeps_partial_coast_separate():
    rows = observations()
    cells = fit_full_release(rows, 1.8e-6, .05, 2)
    assert set(cells) == {"1"}
    assert cells["1"]["runs"] == ["a", "b"]
    assert cells["1"]["speed_range"] == [0., 2e-6]
    assert cells["1"]["acceleration_range"] == [-2e-6, 3e-6]
    assert cells["1"]["next_speed_mps"] == pytest.approx(1.5e-7)
    rows[0]["next_speed"] = .08
    assert fit_full_release(rows, 1.8e-6, .05, 2) == {}


def test_full_release_retains_raw_and_only_accepts_observed_quiescent_phase():
    model = TransitionResponse(Previous(), fit_full_release(observations(), 1.8e-6, .05, 2))
    def step(v=1e-6, a=0., gear=1, pb=1., previous="hold", t=0., b=0.):
        return model.step(v, a, t, b, 0., pb, previous, gear, [0, 0, 0])
    p = step()
    assert (p["rule"], p["reason"], p["raw"], p["primary_speed"]) == ("stationary_full_release", "", -.003, -.003)
    assert p["acceleration"] == pytest.approx((p["speed"]-1e-6)/.05)
    for kwargs in [dict(v=.03),dict(a=.01),dict(gear=0),dict(pb=.2),dict(previous="creep"),dict(t=.22),dict(b=.1)]:
        assert step(**kwargs)["rule"] != "stationary_full_release"
    assert step(pb=.2)["speed"] < 0


def test_handoff_after_motion_preserves_rest_response_and_uses_chosen_velocity_history():
    m = TransitionResponse(Previous(), motion_threshold=.05)
    def step(v):
        return m.step(v, 0., .24, 0., .24, 0., "launch", 1, [2, 0, 0])
    assert step(.05)["rule"] == "powered_launch"
    moving = step(.051)
    assert moving["rule"] == "moving_launch_handoff"
    assert moving["primary_speed"] == pytest.approx(.041)
    assert moving["speed"] == pytest.approx(.091)
    assert moving["acceleration"] == pytest.approx((moving["speed"]-.051)/.05)


def test_migration_preserves_starts_and_counts_later_domain_failures():
    def row(model, start, reason, step):
        return dict(model=model, run="r", horizon=1, start=start, end=start+20, reason=reason,
                    first_failure_step=step, target_frame=start+(step or 20), mode="creep", rule="narx", outside="", speed=.1)
    old = [row("old", i, reason, k) for i, (reason,k) in enumerate([
        ("",None), ("nonphysical_rollout",1), ("",None), ("nonphysical_rollout",1), ("nonphysical_rollout",3)])]
    new = [row("new", i, reason, k) for i, (reason,k) in enumerate([
        ("",None), ("",None), ("outside_full_feature_support",1), ("outside_full_feature_support",3), ("outside_full_feature_support",2)])]
    d = migration(pd.DataFrame(old+new), "old", "new")
    assert d.transition.tolist() == ["both_completed","newly_completed","newly_failed","both_failed","both_failed"]
    assert d.later_domain_after_negative.tolist() == [False,False,False,True,False]
    for corrupt in [old+new[:-1], old+new+[new[0]]]:
        with pytest.raises(ValueError):
            migration(pd.DataFrame(corrupt), "old", "new")


def test_confirmation_plans_separate_roles_and_change_real_pedal_timing():
    cfg = read_json(ROOT/"configs/round15_identification.json")
    profiles = dict(timing_groups(cfg))
    assert len(profiles) == 2
    schedules = [p["schedule"] for p in profiles.values()]
    assert schedules[0] != schedules[1]
    assert len({r["id"] for r in cfg["plans"]}) == len({r["seed"] for r in cfg["plans"]}) == 6
    assert {r["role"] for r in cfg["plans"]} == {"validation"}
    for other in (dict(id="a",steps_sha256="y",role="validation"),dict(id="b",steps_sha256="x",role="validation"),
                  dict(id="b",steps_sha256="y",role="train",historical_role="validation")):
        with pytest.raises(ValueError):
            isolated([dict(id="a",steps_sha256="x",role="train"),other])


def test_zero_frame_capture_cannot_supply_confirmation_roles(tmp_path):
    write_json(tmp_path/"manifest.json", dict(schema="round15-timing-capture-v1", status="not_executed",
                                             actual_runs=0, source_kind="carla_simulation"))
    with pytest.raises(ValueError, match="Incomplete"):
        capture_roles(tmp_path, {}, {})


def test_modified_snapshot_is_rejected_before_constructing_models(tmp_path):
    weights = tmp_path/"full_release_response.json"
    write_json(weights, {"1": {"next_speed_mps": 0.000001}})
    write_json(tmp_path/"freeze.json", dict(schema="round15-dynamics-v1", status="frozen",
                                            code={}, files={weights.name: file_digest(weights)}))
    write_json(weights, {"1": {"next_speed_mps": .15}})
    with pytest.raises(ValueError, match="Digest mismatch"):
        load_frozen(tmp_path)

