"""Engineering fixtures; no simulated controller result is a CARLA pass."""
from types import SimpleNamespace

import pytest

from drivedna_offline.development.control_study import ActuationLimiter, installed_candidate
from drivedna_offline.simulation.personalization import apply_emergency_override


def test_actuator_rise_release_and_exclusivity():
    model = ActuationLimiter(.3, .6, .05)
    assert model.step(.6, 0) == pytest.approx((.015, 0))
    assert model.step(.6, 0) == pytest.approx((.03, 0))
    assert model.step(0, .5) == pytest.approx((0, .03))
    assert model.step(0, .01) == pytest.approx((0, .01))
    assert model.step(.6, 0) == pytest.approx((.015, 0))


def test_emergency_and_outer_runner_override_take_priority():
    model = ActuationLimiter(.001, .001, .05)
    assert model.step(.6, 0, emergency=True) == (0, 1)
    control = SimpleNamespace(throttle=.3, brake=0.)
    control.throttle, control.brake = model.step(control.throttle, control.brake)
    apply_emergency_override(control, "insufficient_stopping_distance")
    assert (control.throttle, control.brake) == (0, 1)


def test_bad_control_and_settings_are_rejected():
    with pytest.raises(ValueError):
        ActuationLimiter(0, .6, .05)
    model = ActuationLimiter(.3, .6, .05)
    with pytest.raises(ValueError):
        model.step(float("nan"), 0)


def test_controller_binding_restored_after_failure(monkeypatch):
    from drivedna_offline.simulation import runner
    original = runner.load_controller
    with pytest.raises(RuntimeError):
        with installed_candidate({"throttle_rise_per_second": .3, "brake_rise_per_second": .6}):
            assert runner.load_controller is not original
            raise RuntimeError("synthetic failure")
    assert runner.load_controller is original


def test_failed_development_cannot_start_confirmation(monkeypatch, tmp_path):
    from drivedna_offline.development import control_study as study
    from drivedna_offline.simulation import runner
    context = {"synthetic_fixture": True}
    geometry = {"config_hash": study.digest(context)}
    geometry["geometry_hash"] = study.digest(geometry)
    config = {"protocol": "actuator-slew-development-v1", "candidate_budget": 1,
              "context_config": "synthetic_context.json", "geometry": "synthetic_geometry.json"}
    values = {"config.json": config, "synthetic_context.json": context, "synthetic_geometry.json": geometry,
              "control_evaluation.json": {"status": "failed"}}
    monkeypatch.setattr(study, "read_json", lambda p: values[p.name])
    monkeypatch.setattr(runner, "connect", lambda *_: pytest.fail("Failed gate must not connect to CARLA"))
    with pytest.raises(ValueError, match="did not pass"):
        study.run("confirmation", tmp_path, tmp_path/"config.json")
