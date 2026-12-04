"""Synthetic engineering fixtures only; never counted as real CARLA validation."""
from copy import deepcopy
import json
import numpy as np
import pandas as pd
import pytest

from drivedna_offline.simulation.common import ROOT, read_json
from drivedna_offline.personal_driving.signals import causal_derivatives
from drivedna_offline.personal_driving.habits import fit_profiles, predict_profile, identity
from drivedna_offline.personal_driving.dynamics import fit_plant, telemetry_diagnostics
from drivedna_offline.personal_driving.control import AppliedOutputTracker, ConstrainedMPC
from drivedna_offline.personal_driving.behavior import idm_acceleration, fit_idm, fit_maxent_choice
from drivedna_offline.personal_driving.evaluation import compare_styles, training_group_folds, strict_forecast_gate


@pytest.fixture
def config():
    return read_json(ROOT/"configs/personal_driving.json")


def test_causal_estimator_linear_signal_and_future_mutation():
    t = np.arange(101)/10
    v = 3+t*.5
    a, j, _ = causal_derivatives(t, v, [1]*len(t), [True]*len(t))
    assert np.allclose(a[3:], .5)
    assert np.allclose(j[4:], 0, atol=1e-10)
    changed = v.copy(); changed[51:] = 30
    new_a, new_j, _ = causal_derivatives(t, changed, [1]*len(t), [True]*len(t))
    np.testing.assert_allclose(new_a[:51], a[:51], equal_nan=True)
    np.testing.assert_allclose(new_j[:51], j[:51], equal_nan=True)


@pytest.mark.parametrize("boundary", ["segment", "invalid", "gap", "reverse", "duplicate", "nan"])
def test_derivatives_reset_on_every_boundary(boundary):
    t = np.arange(20)/10; v = 2+t
    segments, valid = [1]*20, [True]*20
    if boundary == "segment": segments[10:] = [2]*10
    if boundary == "invalid": valid[10] = False
    if boundary == "gap": t[10:] += 2
    if boundary == "reverse": t[10:] -= 2
    if boundary == "duplicate": t[10] = t[9]
    if boundary == "nan": v[10] = np.nan
    a, j, _ = causal_derivatives(t, v, segments, valid)
    assert np.isnan(a[10]) and np.isnan(j[10])
    assert np.isnan(a[11])


def records(user="a", namespace="source", role="train", count=40, offset=.0):
    return [{"dataset_id": namespace, "driver_id": user, "trip_key": namespace+"/"+user+"/"+role+str(i%2),
        "sha256": namespace+user+role+str(i%2), "role": role, "speed_mps": 1+i/count*2,
        "action": "acceleration", "acceleration_mps2": .5+offset+i/count*.1,
        "raw_jerk_mps3": .2, "headway_s": None, "vehicle_id": "any"} for i in range(count)]


def test_conditional_fit_identity_vehicle_invariance_and_reload(config):
    settings = dict(config["habit"], min_samples=10)
    rows = records()+records("b", offset=.5)+records(namespace="other", offset=.8)
    model = fit_profiles(rows, settings)
    renamed = deepcopy(rows)
    for r in renamed: r["vehicle_id"] = "changed"
    same = fit_profiles(renamed, settings)
    assert same == model
    a = predict_profile(model, "source", "a", "acceleration", 2.)
    b = predict_profile(model, "other", "a", "acceleration", 2.)
    assert b["values_mps2"][1]-a["values_mps2"][1] > .5
    assert predict_profile(json.loads(json.dumps(model)), "source", "a", "acceleration", 2.) == a
    assert np.diff(a["values_mps2"]).min() >= -1e-8
    assert not a["control_eligible"]


def test_training_only_and_unsupported_conditions(config):
    settings = dict(config["habit"], min_samples=10)
    with pytest.raises(ValueError, match="train"):
        fit_profiles(records(role="test"), settings)
    model = fit_profiles(records(), settings)
    assert predict_profile(model, "source", "a", "acceleration", 80.)["values_mps2"] is None
    assert predict_profile(model, "source", "a", "deceleration", 2.)["values_mps2"] is None
    with pytest.raises(ValueError):
        predict_profile(model, "", "a", "acceleration", 2.)


def test_trip_duplication_does_not_change_trip_weight(config):
    settings = dict(config["habit"], min_samples=10, max_fit_samples_per_trip=1000)
    rows = records()
    a = fit_profiles(rows, settings)
    duplicated = rows+[r for r in rows if r["trip_key"].endswith("0")]*3
    b = fit_profiles(duplicated, settings)
    np.testing.assert_allclose(predict_profile(a, "source", "a", "acceleration", 2.)["values_mps2"],
                               predict_profile(b, "source", "a", "acceleration", 2.)["values_mps2"], atol=1e-6)


def test_style_overlap_and_missing_following(config):
    train = records(); model = fit_profiles(train, dict(config["habit"], min_samples=10))
    with pytest.raises(ValueError, match="Overlapping"):
        compare_styles(model, train, [dict(r, role="validation") for r in train])
    result = compare_styles(model, train, records(role="validation"))
    assert result["cells"]
    assert all(c["distributions"]["headway_s"]["wasserstein"] is None for c in result["cells"])
    assert compare_styles(model, train, records(role="validation")) == result


def test_inner_folds_never_reassign_test_or_split_trip():
    rows = [{"role": "train", "trip_key": str(i)} for i in range(6)]
    folds = training_group_folds(rows)
    assert all(not set(f["fit"]) & set(f["held"]) for f in folds)
    assert sorted(k for f in folds for k in f["held"]) == [str(i) for i in range(6)]
    with pytest.raises(ValueError): training_group_folds(rows+[dict(rows[0], role="test")])


def test_actuator_release_symmetric_emergency_and_bumpless():
    limiter = AppliedOutputTracker(.05, rate=.6)
    limiter.transfer(0, -.3)
    t, b = limiter.step(20)
    assert t == 0 and b >= .27-1e-9
    assert limiter.step(-100, emergency=True) == (0., 1.)
    limiter.transfer(2, .2)
    assert limiter.step(2)[0] == pytest.approx(.2)
    for _ in range(1000): limiter.step(100)
    assert abs(limiter.integral) <= 1
    limiter.track(-1)
    assert limiter.applied == -1


def synthetic_plant():
    return {"schema": "delayed-arx-v2", "coefficients": [.5, 2., 3., .02, 0.], "delay_steps": 0, "dt": .05}


def test_mpc_feasible_solution_and_predicted_constraints(config):
    settings = dict(config["mpc"], horizon=8, max_solve_seconds=5.)
    mpc = ConstrainedMPC(synthetic_plant(), settings)
    output = mpc.step(1., 0., 100., [2.]*8)
    assert output["status"] == "solved", output
    assert abs(output["predicted_jerk_mps3"]) <= settings["jerk_mps3"]+1e-4
    assert output["throttle"]*output["brake"] == 0
    mpc.track_applied(output["throttle"], output["brake"])
    assert mpc.applied == output["throttle"]-output["brake"]


@pytest.mark.parametrize("kind", ["cap", "emergency", "distance", "invalid"])
def test_mpc_hard_conflicts_are_logged_not_silently_clipped(config, kind):
    mpc = ConstrainedMPC(synthetic_plant(), config["mpc"])
    speed, distance, caps = 3., 100., [4.]*config["mpc"]["horizon"]
    if kind == "cap": caps = [1.]*len(caps)
    if kind == "distance": distance = .1
    if kind == "invalid": speed = np.nan
    output = mpc.step(speed, 0., distance, caps, emergency=kind == "emergency")
    assert output["status"] == "fallback" and output["reason"]
    assert output["brake"] == 1 and output["throttle"] == 0
    assert output["predicted_speed_mps"] is None


def test_mpc_delay_and_state_feedback(config):
    plant = dict(synthetic_plant(), delay_steps=2)
    mpc = ConstrainedMPC(plant, config["mpc"])
    mpc.track_applied(.2, 0); mpc.track_applied(.3, 0)
    _, _, a, _ = mpc.rollout([.6, .6, .6], 1., 0.)
    assert a[0] == pytest.approx(2*.2-.02)
    other = mpc.rollout([.6, .6, .6], 3., 1.)[2]
    assert not np.allclose(a, other)
    with pytest.raises(ValueError): mpc.track_applied(.3, .2)


def test_unvalidated_low_speed_model_must_not_be_extrapolated(config):
    plant = dict(synthetic_plant(), validated_speed_range_mps=[.5, 5.])
    result = ConstrainedMPC(plant, config["mpc"]).step(0., 0., 100., [4.]*config["mpc"]["horizon"])
    assert result["reason"] == "outside_identified_speed_domain"


def test_proposal_has_explicit_user_bounded_values_and_no_activation(config):
    from drivedna_offline.personal_driving.candidates import propose_parameters
    model=fit_profiles(records(), dict(config["habit"], min_samples=10))
    bounds={"acceleration_mps2": [.6,1.5], "deceleration_mps2": [.8,2.], "jerk_mps3": [.8,2.]}
    result=propose_parameters(model,"source","a",2.,config["mpc"],bounds)
    assert result["targets"]["acceleration_mps2"] >= .6
    assert result["targets"]["emergency_deceleration_mps2"] == config["mpc"]["emergency_deceleration_mps2"]
    assert not result["control_eligible"] and result["preference_override"] is None
    with pytest.raises(ValueError): propose_parameters(model,"source","",2.,config["mpc"],bounds)
    with pytest.raises(ValueError):
        propose_parameters(model,"source","a",2.,config["mpc"],bounds,preference={"dataset_id":"source","driver_id":"b"})
    with pytest.raises(ValueError):
        propose_parameters(model,"source","a",2.,config["mpc"],bounds,preference={"dataset_id":"source","driver_id":"a","validation_status":"pending"})


def test_hold_hysteresis(config):
    mpc = ConstrainedMPC(synthetic_plant(), config["mpc"])
    caps = [1.]*config["mpc"]["horizon"]
    assert mpc.step(.01, 0, .5, caps)["status"] == "holding"
    assert mpc.step(.1, 0, .5, caps)["status"] == "holding"
    mpc.step(.2, 0, .5, caps)
    assert not mpc.holding


def test_idm_sign_and_missing_evidence():
    p = [30, 1.5, 2, 1, 1.5]
    assert idm_acceleration(10, 15, 3, p) < idm_acceleration(10, 15, -3, p)
    with pytest.raises(ValueError): idm_acceleration(10, 0, 0, p)
    assert fit_idm([])["status"] == "not_executed"
    assert fit_idm(records())["status"] == "not_executed"
    with pytest.raises(ValueError): fit_idm(records(role="validation"))


def test_idm_map_reports_approximation_and_keeps_control_disabled():
    rows=records(count=120)
    for i,r in enumerate(rows):
        v=3.+i/20.;gap=15.+i%15;relative=(i%5-2)*.1
        r.update(leader_id="synthetic_leader",lead_valid=True,leader_continuous=True,relative_speed_unit="m/s",
            relative_speed_sign="leader_minus_ego",source_kind="synthetic_fixture",speed_mps=v,
            lead_distance_m=gap,lead_rel_speed_mps=relative,
            acceleration_mps2=float(idm_acceleration(v,gap,-relative,[30,1.5,2,1,1.5])))
    result=fit_idm(rows)
    assert result["status"] == "fitted" and not result["control_eligible"]
    np.testing.assert_allclose(result["parameters"],[30,1.5,2,1,1.5],atol=1e-5)
    assert not result["temporal_correlation_modelled"]


def test_maxent_finite_choice_recovery_and_feedback_rejection():
    episodes = [{"role": "train", "dataset_id": "s", "driver_id": "a", "trip_key": str(i%2),
        "context_verified": True, "dynamics_verified": True, "source_kind": "synthetic_fixture",
        "cost_features": [[0.], [2.]], "demonstrated_index": 0} for i in range(20)]
    result = fit_maxent_choice(episodes, ["jerk_cost"], regularization=.01)
    assert result["status"] == "fitted" and result["weights"][0] > 0
    assert not result["control_eligible"]
    assert fit_maxent_choice([dict(e, source_kind="operator_feedback") for e in episodes], ["x"])["status"] == "not_executed"
    with pytest.raises(ValueError): fit_maxent_choice([dict(episodes[0], role="test")], ["x"])


def test_forecast_gates_check_added_cohort_and_horizon_regression(config):
    rows = []
    for cohort in ("original_validation", "added_validation"):
        for horizon in ("sequence", "1s", "2s", "3s"):
            for method in ("previous_residual", "pooled_residual"):
                value = 1. if method == "previous_residual" else .9
                if cohort == "added_validation" and horizon == "3s" and method == "pooled_residual": value = 1.2
                rows.append(dict(experiment=cohort, scope="driver_equal", group="all", stratum="all", horizon=horizon,
                    method=method, sample_windows=200, rmse_mps=value))
    result = strict_forecast_gate(pd.DataFrame(rows), config["forecast_gate"])
    assert result["status"] == "failed"
    assert any(not r["passed"] and r["cohort"] == "added_validation" for r in result["checks"])
    rows[0]["sample_windows"] = 1
    with pytest.raises(ValueError): strict_forecast_gate(pd.DataFrame(rows), config["forecast_gate"])


def test_plant_overlap_rejected(config):
    with pytest.raises(ValueError, match="Overlapping"):
        fit_plant([("a", None)], [("a", None)], config["identification"])


def test_arx_recovers_known_delay_without_using_validation_for_selection(config):
    def generate(seed):
        rng=np.random.default_rng(seed);n=500;dt=.05
        u=rng.uniform(-.15,.15,n);throttle=np.maximum(u,0);brake=np.maximum(-u,0)
        v=np.full(n,10.);a=np.zeros(n)
        for i in range(2,n-1):
            a[i+1]=.4*a[i]+3*throttle[i-1]-4*brake[i-1]-.02*v[i]+.2
            v[i+1]=v[i]+dt*a[i+1]
        return pd.DataFrame(dict(frame=np.arange(n),simulation_time_s=np.arange(n)*dt,speed_mps=v,
            acceleration_mps2=a,throttle=throttle,brake=brake))
    train=[("train_a",generate(1)),("train_b",generate(2))]
    validation=[("val_a",generate(3)),("val_b",generate(4))]
    model=fit_plant(train,validation,config["identification"])
    assert model["delay_steps"] == 2
    np.testing.assert_allclose(model["coefficients"],[.4,3,4,.02,.2],atol=.015)
    contaminated=[(name,frame.assign(acceleration_mps2=frame.acceleration_mps2+2)) for name,frame in validation]
    bad=fit_plant(train,contaminated,config["identification"])
    assert bad["delay_steps"] == model["delay_steps"]
    np.testing.assert_allclose(bad["coefficients"],model["coefficients"])
    assert not bad["complete_episode_control_accepted"]


def test_telemetry_projection_not_world_x_and_no_gap_bridging():
    n=10; t=np.arange(n)*.05; speed=1+t
    d=pd.DataFrame(dict(frame=np.arange(n), simulation_time_s=t, vx_mps=np.zeros(n), vy_mps=speed, vz_mps=np.zeros(n),
        sim_ax_mps2=np.zeros(n), sim_ay_mps2=np.ones(n), sim_az_mps2=np.zeros(n), x_m=np.zeros(n), y_m=t+.5*t*t,
        z_m=np.zeros(n), throttle=np.ones(n)*.1, brake=np.zeros(n)))
    result=telemetry_diagnostics(d)
    assert result["residual_rmse_mps2"] < 1e-10
    d.loc[5:, "frame"] += 1
    assert telemetry_diagnostics(d)["time_or_frame_gaps"] == 1


def test_runtime_rejects_before_connect_and_keeps_attempt(monkeypatch, tmp_path):
    from drivedna_offline.personal_driving import runtime
    monkeypatch.setattr(runtime, "ROOT", tmp_path)
    monkeypatch.setattr(runtime, "require_plant", lambda *_: (_ for _ in ()).throw(ValueError("plant gate failed")))
    monkeypatch.setattr(runtime.runner, "connect", lambda *_: pytest.fail("Must not connect before gate"))
    result=runtime.execute(tmp_path/"source")
    assert result["status"] == "not_executed" and result["actual_runs"] == 0
    assert list(tmp_path.glob("reports/personal_driving_carla/*/attempt.json"))


def test_runtime_connection_failure_preserves_logs(monkeypatch, tmp_path, config):
    from drivedna_offline.personal_driving import runtime
    from drivedna_offline.simulation.common import load_config
    baseline=load_config()
    monkeypatch.setattr(runtime.runner, "connect", lambda *_: (_ for _ in ()).throw(TimeoutError("fixture no server")))
    suite={"config": baseline, "routes": {"straight": None}}
    r=runtime.run_one(suite, {"scenario": "straight", "run_id": "fixture"}, tmp_path/"run", synthetic_plant(), config)
    assert r["status"] == "not_executed" and r["cleanup"]["success"]
    assert (tmp_path/"run/steps.csv").exists() and (tmp_path/"run/report.json").exists()
    assert r["metrics"]["collision_event_count"] is None


def test_runtime_interruption_closes_resources_and_retains_partial_run(monkeypatch, tmp_path, config):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from drivedna_offline.personal_driving import runtime
    from drivedna_offline.simulation.common import load_config
    baseline=load_config(); baseline["sensor_drain_seconds"]=.001
    route={"scenario":"straight", "goal_station_m":20., "points":[{"x":0.,"y":0.,"road_id":1,"lane_id":1,"s":0}, {"x":20.,"y":0.,"road_id":1,"lane_id":1,"s":20}]}
    session=Mock(); world=Mock(); session.initialize.return_value=world
    session.track.side_effect=lambda a:a
    session.close.return_value={"success":True,"remaining_actor_ids":[]}
    ticks=iter(range(100,110))
    def tick():
        frame=next(ticks)
        return SimpleNamespace(frame=frame,timestamp=SimpleNamespace(elapsed_seconds=frame*.05))
    session.tick.side_effect=tick
    control=SimpleNamespace(throttle=.1,brake=0.,steer=0.)
    vehicle=SimpleNamespace(id=1,get_control=lambda:control)
    client=Mock(); client.apply_batch_sync.return_value=[SimpleNamespace(error="")]
    carla=SimpleNamespace(Transform=lambda:None,command=SimpleNamespace(ApplyVehicleControl=lambda *args:None))
    monkeypatch.setattr(runtime,"WorldSession",lambda *_:session)
    monkeypatch.setattr(runtime.runner,"connect",lambda *_:(client,carla,{}))
    monkeypatch.setattr(runtime.runner,"software_provenance",lambda _: {})
    monkeypatch.setattr(runtime.runner,"_spawn_vehicle",lambda *_:vehicle)
    monkeypatch.setattr(runtime.runner,"load_controller",lambda _:lambda *a,**k:SimpleNamespace(run_step=lambda *_:deepcopy(control)))
    def observation(snap,vehicle,route,stations,initial,control,desired,frame):
        elapsed=snap.timestamp.elapsed_seconds-initial
        return dict(frame=snap.frame,simulation_time_s=snap.timestamp.elapsed_seconds,elapsed_s=elapsed,speed_mps=1.,
            route_station_m=elapsed,lateral_error_m=0.,distance_to_route_m=0.,goal_distance_m=20.-elapsed,
            throttle=control.throttle,brake=control.brake,steer=0.)
    monkeypatch.setattr(runtime.runner,"observation",observation)
    monkeypatch.setattr(runtime.ConstrainedMPC,"step",lambda *_a,**_k:dict(status="solved",throttle=.1,brake=0.,reason=None,comfort_override=False,predicted_speed_mps=1.))
    suite={"config":baseline,"routes":{"straight":route},"software":{},"map":"fixture","vehicle":"fixture","source_kind":"synthetic_fixture"}
    result=runtime.run_one(suite,{"scenario":"straight","run_id":"fixture"},tmp_path/"run",synthetic_plant(),config,interrupt_after_steps=2)
    assert result["status"] == "failed" and result["end_reason"] == "interrupted"
    assert result["metrics"]["sample_count"] == 3 and result["source_kind"] == "synthetic_fixture"
    session.close.assert_called_once()
    assert len(pd.read_csv(tmp_path/"run/steps.csv")) == 3


def test_real_archive_page_is_read_only_and_running_archive_is_handled(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    from drivedna_offline.personal_driving import pipeline, runtime, report
    monkeypatch.setattr(pipeline,"run",lambda *_a,**_k:pytest.fail("Page must not fit"))
    monkeypatch.setattr(runtime,"execute",lambda *_a,**_k:pytest.fail("Page must not simulate"))
    app=AppTest.from_string("from drivedna_offline.personal_driving.page import render_personal_driving\nrender_personal_driving()",default_timeout=20).run()
    assert not app.exception and not app.error
    assert not app.button
    if any(s.key == "personal_driving_user" for s in app.selectbox):
        for option in app.selectbox(key="personal_driving_user").options:
            app.selectbox(key="personal_driving_user").select(option).run()
            assert not app.exception and not app.error
    monkeypatch.setattr(report,"ROOT",tmp_path)
    directory=tmp_path/"reports/personal_driving/running";directory.mkdir(parents=True)
    (directory/"manifest.json").write_text(json.dumps({"status":"running"}),encoding="utf-8")
    with pytest.raises(ValueError,match="仍在运行"):
        report.load_report(directory)
