"""Synthetic unit/fault fixtures; these tests do not count as CARLA real runs."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from drivedna_offline.simulation.common import DEFAULT_CONFIG, load_config, read_json, write_json
from drivedna_offline.simulation.geometry import point_at_station, project_route, route_stations, target_speed
from drivedna_offline.simulation.logging import RunLog, read_steps
from drivedna_offline.simulation.metrics import calculate_metrics, repeat_summary
from drivedna_offline.simulation.report import load_run, render_suite
from drivedna_offline.simulation.runner import run_one
from drivedna_offline.simulation.session import TickLease, WorldSession, settings_record


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def route():
    return {"scenario": "straight", "goal_station_m": 2.0, "length_m": 2.0,
            "points": [{"x": 0.0, "y": 0.0, "z": 0.0}, {"x": 2.0, "y": 0.0, "z": 0.0}]}


def sample(frame=100, t=0.0, speed=0.0, station=0.0):
    return {"frame": frame, "command_frame": frame, "simulation_time_s": t + 15,
            "elapsed_s": t, "x_m": station, "y_m": 0.0, "z_m": 0.0,
            "speed_mps": speed, "route_station_m": station, "lateral_error_m": 0.0,
            "distance_to_route_m": 0.0, "goal_distance_m": abs(2.0 - station),
            "target_speed_mps": speed, "throttle": 0.1, "brake": 0.0, "steer": 0.0}


def test_project_finite_segment_distance_and_signed_error(route):
    p = project_route(1.0, 0.3, route["points"])
    assert p["station_m"] == 1.0
    assert p["lateral_error_m"] == pytest.approx(0.3)
    assert project_route(1, -0.4, route["points"])["lateral_error_m"] == pytest.approx(-0.4)
    beyond = project_route(3, 0, route["points"])
    assert beyond["station_m"] == 2 and beyond["distance_to_route_m"] == 1
    assert point_at_station(route["points"], route_stations(route["points"]), 1.0)["x"] == 1.0


def test_initial_derivatives_null_gaps_never_bridged_and_csv_roundtrip(tmp_path):
    log = RunLog(tmp_path, 0.05)
    first = log.append(sample())
    second = log.append(sample(101, 0.05, 0.1))
    third = log.append(sample(102, 0.1, 0.3))
    gap = log.append(sample(105, 0.25, 0.4))
    resumed = log.append(sample(106, 0.3, 0.5))
    log.close()
    assert first["acceleration_mps2"] is None and second["jerk_mps3"] is None
    assert second["acceleration_mps2"] == pytest.approx(2)
    assert third["jerk_mps3"] == pytest.approx(40)
    assert gap["quality"] == "frame_or_time_gap" and gap["acceleration_mps2"] is None
    assert resumed["jerk_mps3"] is None
    restored = read_steps(tmp_path / "steps.csv")
    assert restored[0]["jerk_mps3"] is None and restored[2]["jerk_mps3"] == pytest.approx(40)
    assert len(restored) == 5


def test_partial_run_is_flushed_and_nonfinite_input_rejected(tmp_path):
    log = RunLog(tmp_path, 0.05)
    log.append(sample())
    assert len(read_steps(tmp_path / "steps.csv")) == 1
    with pytest.raises(ValueError, match="Non-finite"):
        log.append(sample(101, 0.05, float("nan")))
    log.close()


def test_speed_schedule_predeclared_and_stops_by_position(config):
    assert target_speed(config, "stop", 0.5, 30) == 0
    assert target_speed(config, "straight", 2, 40) == pytest.approx(1.2)
    assert target_speed(config, "stop", 20, 1) < target_speed(config, "stop", 20, 10)
    assert target_speed(config, "stop", 20, 0) == 0
    assert target_speed(config, "stop", 20, -1) == 0


def test_metrics_use_predeclared_gates_and_keep_partial_run(tmp_path, config, route):
    log = RunLog(tmp_path, 0.05)
    log.append(sample())
    log.append(sample(101, 0.05, 1, 1))
    log.append(sample(102, 0.1, 1, 2))
    log.close()
    args = dict(rows=log.rows, collision_events=[], route=route, rules=config["scenarios"]["straight"], cleanup={"success": True})
    passed = calculate_metrics(**args, end_reason="completed")
    assert passed["status"] == "passed"
    assert passed["metrics"]["route_completion"] == 1
    assert passed["metrics"]["runtime_simulation_s"] == pytest.approx(0.1)
    failed = calculate_metrics(**args, end_reason="interrupted")
    assert failed["status"] == "failed" and failed["metrics"]["sample_count"] == 3
    collision = calculate_metrics(**dict(args, collision_events=[{"frame": 102}]), end_reason="completed")
    assert "collision_events" in collision["failed_checks"]
    cleanup = calculate_metrics(**dict(args, cleanup={"success": False}), end_reason="completed")
    assert "resources_cleaned" in cleanup["failed_checks"]
    assert calculate_metrics(**dict(args, rows=[]), end_reason="connection_failed")["status"] == "not_executed"


def test_stop_requires_position_speed_and_dwell(tmp_path, config, route):
    route["scenario"] = "stop"
    log = RunLog(tmp_path, 0.05)
    for i in range(22):
        log.append(sample(100 + i, i * 0.05, 0.0, 2.0))
    log.close()
    rules = config["scenarios"]["stop"]
    result = calculate_metrics(log.rows, [], route, rules, end_reason="completed", cleanup={"success": True})
    assert result["status"] == "passed" and result["metrics"]["stop_position_error_m"] == 0
    result = calculate_metrics(log.rows[:5], [], route, rules, end_reason="completed", cleanup={"success": True})
    assert "stop_hold" in result["failed_checks"]


def test_repeat_summary_keeps_failures_missing_and_variation():
    reports = [{"scenario": "straight", "status": status, "metrics": {"route_completion": value}}
               for status, value in (("passed", 1.0), ("failed", 0.5), ("not_executed", None))]
    s = repeat_summary(reports)[0]
    assert (s["passed"], s["failed"], s["not_executed"]) == (1, 1, 1)
    assert s["differences"]["route_completion"]["range"] == 0.5
    assert s["differences"]["route_completion"]["n"] == 2


def test_tick_lease_is_exclusive_and_released_after_exception(tmp_path):
    with pytest.raises(ValueError):
        with TickLease("local", 2000, tmp_path):
            with pytest.raises(RuntimeError, match="tick lease"):
                with TickLease("local", 2000, tmp_path):
                    pass
            raise ValueError("injected")
    with TickLease("local", 2000, tmp_path):
        pass


def fake_session(config):
    settings = SimpleNamespace(synchronous_mode=False, fixed_delta_seconds=None, no_rendering_mode=False,
                               substepping=True, max_substep_delta_time=0.01, max_substeps=10, deterministic_ragdolls=True)
    world = Mock()
    world.settings = settings
    world.frame = 100
    world.live = set()
    world.destroy_after = None
    world.get_settings.side_effect = lambda: deepcopy(world.settings)
    world.apply_settings.side_effect = lambda s: setattr(world, "settings", deepcopy(s))
    world.weather = SimpleNamespace(**dict(config["weather"], cloudiness=50.0))
    world.get_weather.side_effect = lambda: deepcopy(world.weather)
    world.set_weather.side_effect = lambda value: setattr(world, "weather", deepcopy(value))
    world.get_actors.return_value = []
    world.get_map.return_value = SimpleNamespace(name="test_map")
    def tick(*args):
        world.frame += 1
        if world.destroy_after is not None and world.frame >= world.destroy_after:
            world.live.clear()
        return world.frame
    world.tick.side_effect = tick
    world.get_snapshot.side_effect = lambda: SimpleNamespace(frame=world.frame, find=lambda i: object() if i in world.live else None)
    client = Mock()
    client.get_world.return_value = world
    client.reload_world.return_value = world
    def batch(ids, tick):
        world.destroy_after = world.frame + 2  # Delayed server confirmation regression.
        return [SimpleNamespace(error="") for _ in ids]
    client.apply_batch_sync.side_effect = batch
    carla = SimpleNamespace(command=SimpleNamespace(DestroyActor=lambda i: i))
    session = WorldSession(client, carla, config)
    return session, world, client


def test_cleanup_destroys_sensor_and_vehicle_waits_for_snapshot_restores_settings(config):
    session, world, client = fake_session(config)
    original = settings_record(world.settings)
    session.initialize("test_map")
    assert world.settings.synchronous_mode and world.settings.fixed_delta_seconds == 0.05
    sensor = SimpleNamespace(id=2, type_id="sensor.other.collision", stop=Mock())
    session.track(SimpleNamespace(id=1, type_id="vehicle.test"))
    session.track(sensor)
    world.live = {1, 2}
    cleanup = session.close()
    assert cleanup["success"] and cleanup["remaining_actor_ids"] == []
    assert cleanup["drain_ticks"] == 2
    sensor.stop.assert_called_once()
    assert settings_record(world.settings) == original
    client.reload_world.assert_called_once_with(False)


def test_cleanup_failure_does_not_skip_world_restore(config):
    session, world, client = fake_session(config)
    session.initialize("test_map")
    session.track(SimpleNamespace(id=1, type_id="vehicle.test"))
    client.apply_batch_sync.side_effect = RuntimeError("injected destroy error")
    result = session.close()
    assert not result["success"] and "injected destroy error" in result["errors"][0]
    assert not world.settings.synchronous_mode


def test_existing_tick_owner_and_unrelated_actors_are_not_taken_over(config):
    session, world, client = fake_session(config)
    world.settings.synchronous_mode = True
    with pytest.raises(RuntimeError, match="already synchronous"):
        session.initialize("test_map")
    client.reload_world.assert_not_called()
    session, world, client = fake_session(config)
    world.get_actors.return_value = [SimpleNamespace(id=9, type_id="vehicle.other")]
    with pytest.raises(RuntimeError, match="other actors"):
        session.initialize("test_map")
    client.reload_world.assert_not_called()


def test_other_client_tick_detected(config):
    session, world, _ = fake_session(config)
    session.initialize("test_map")
    world.frame += 2
    with pytest.raises(RuntimeError, match="Unexpected frame"):
        session.tick()
    session.close()


def test_connection_failure_writes_not_executed_and_null_counts(tmp_path, config):
    suite = {"suite_id": "synthetic_failure_suite", "config": config, "phase": "verification_fault", "routes": {}}
    plan = {"scenario": "straight", "repeat": 1, "run_id": "synthetic_failure"}
    result = run_one(suite, plan, tmp_path, connector=Mock(side_effect=RuntimeError("server unavailable")))
    assert result["status"] == "not_executed"
    assert result["metrics"]["runtime_simulation_s"] is None
    assert result["metrics"]["collision_event_count"] is None
    assert "server unavailable" in result["error"]
    assert (tmp_path / "events.jsonl").exists() and (tmp_path / "steps.csv").exists()
    assert read_json(tmp_path / "report.json") == result


def test_interruption_at_connection_is_preserved(tmp_path, config):
    suite = {"suite_id": "synthetic_interrupt", "config": config, "phase": "verification_fault", "routes": {}}
    result = run_one(suite, {"scenario": "stop", "repeat": 1, "run_id": "synthetic_interrupt"}, tmp_path,
                     connector=Mock(side_effect=KeyboardInterrupt("injected")))
    assert result["end_reason"] == "interrupted" and result["interrupted"]
    assert result["status"] == "not_executed"


def test_archive_tamper_is_rejected(tmp_path, config):
    suite = {"suite_id": "synthetic_tamper", "config": config, "phase": "verification_fault", "routes": {}}
    run_one(suite, {"scenario": "straight", "repeat": 1, "run_id": "synthetic_tamper"}, tmp_path,
            connector=Mock(side_effect=RuntimeError("test-only failure")))
    load_run(tmp_path / "report.json")
    (tmp_path / "steps.csv").write_text("corrupted", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_run(tmp_path / "report.json")


@pytest.mark.parametrize("value", [0.0, 0.2, float("nan")])
def test_invalid_physics_step_rejected(tmp_path, config, value):
    config["fixed_delta_seconds"] = value
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError):
        load_config(path)


def test_running_interruption_closes_resources_and_keeps_telemetry(tmp_path, config, route, monkeypatch):
    import drivedna_offline.simulation.runner as runner
    from drivedna_offline.simulation.common import digest
    for point in route["points"]:
        point.update(road_id=1, lane_id=-1, s=point["x"])
    route["route_id"] = digest(route)
    config["sensor_drain_seconds"] = 0.001
    suite = {"suite_id": "synthetic_partial_run", "source_kind": "synthetic_fixture", "config": config,
             "phase": "verification_fault", "routes": {"straight": route}, "software": {}, "map": "fake_map", "vehicle": "fake_vehicle"}
    control = SimpleNamespace(throttle=0.2, brake=0.0, steer=0.0)
    vehicle = SimpleNamespace(id=1, get_control=lambda: control)
    sensor = SimpleNamespace(id=2, listen=Mock())
    world = Mock()
    world.spawn_actor.return_value = sensor
    world.get_map.return_value.get_waypoint_xodr.return_value = object()
    session = Mock()
    session.initialization = {"synthetic_fixture": True}
    session.initialize.return_value = world
    session.track.side_effect = lambda actor: actor
    session.close.return_value = {"success": True, "remaining_actor_ids": []}
    ticks = iter(range(100, 200))
    session.tick.side_effect = lambda: SimpleNamespace(frame=(f := next(ticks)), timestamp=SimpleNamespace(elapsed_seconds=f * 0.05))
    client = Mock()
    client.apply_batch_sync.return_value = [SimpleNamespace(error="")]
    carla = SimpleNamespace(Transform=lambda: None, command=SimpleNamespace(ApplyVehicleControl=lambda *args: None))
    monkeypatch.setattr(runner, "software_provenance", lambda cfg: {})
    monkeypatch.setattr(runner, "load_controller", lambda cfg: lambda *args, **kwargs: SimpleNamespace(run_step=lambda *args: deepcopy(control)))
    monkeypatch.setattr(runner, "_spawn_vehicle", lambda *args: vehicle)
    monkeypatch.setattr(runner, "observation", lambda snap, veh, route, stations, start, ctl, desired, frame:
                        sample(snap.frame, snap.timestamp.elapsed_seconds - start, 1.0, snap.timestamp.elapsed_seconds - start))
    result = run_one(suite, {"scenario": "straight", "repeat": 1, "run_id": "synthetic_partial"}, tmp_path,
                     interrupt_after_steps=3, connector=lambda c: (client, carla, {}), session_factory=lambda *args: session)
    assert result["status"] == "failed" and result["end_reason"] == "interrupted"
    assert result["metrics"]["sample_count"] == 4 and result["source_kind"] == "synthetic_fixture"
    session.close.assert_called_once()
    assert len(read_steps(tmp_path / "steps.csv")) == 4


def test_offline_html_uses_archived_data_without_connecting(tmp_path, config, route, monkeypatch):
    suite_folder = tmp_path / "synthetic_suite"
    run_folder = suite_folder / "runs/synthetic_run"
    log = RunLog(run_folder, 0.05)
    log.append(sample())
    log.append(sample(101, 0.05, 1, 1))
    log.append(sample(102, 0.1, 1, 2))
    log.close()
    write_json(run_folder / "route.json", route)
    write_json(run_folder / "report.json", {"scenario": "straight", "repeat": 1, "status": "passed",
               "source_kind": "synthetic_fixture", "run_id": "synthetic_run", "end_reason": "synthetic_only", "metrics": {}})
    write_json(suite_folder / "suite.json", {"suite_id": "synthetic_suite", "source_kind": "synthetic_fixture", "phase": "development", "config": config,
               "plans": [{"scenario": "straight", "repeat": 1, "run_id": "synthetic_run"}]})
    write_json(suite_folder / "summary.json", {"status": "passed", "by_scenario": []})
    monkeypatch.setattr("drivedna_offline.simulation.runner.connect", Mock(side_effect=AssertionError("No connection from reporting")))
    html = render_suite(suite_folder).read_text(encoding="utf-8")
    assert "合成测试记录" in html and "<svg" in html
    assert "cdn" not in html and "<script" not in html
    assert (run_folder / "curves.svg").exists()
