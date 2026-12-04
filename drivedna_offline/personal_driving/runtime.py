"""Explicit Python 3.8 CARLA development entrypoint; never imported by the UI."""
import argparse
import json
import math
from pathlib import Path
import queue
import time
from uuid import uuid4

from drivedna_offline.simulation.common import ROOT, read_json, write_json, file_digest, load_config, utc_now
from drivedna_offline.simulation import runner
from drivedna_offline.simulation.session import TickLease, WorldSession
from drivedna_offline.simulation.logging import RunLog
from drivedna_offline.simulation.geometry import route_stations
from drivedna_offline.simulation.metrics import calculate_metrics
from .control import ConstrainedMPC
from .low_speed.state import state_decision


def require_plant(report_folder):
    """Reject stale/tampered candidates BEFORE connecting or creating actors."""
    folder = Path(report_folder).resolve()
    folder.relative_to((ROOT/"reports/personal_driving").resolve())
    manifest = read_json(folder/"manifest.json")
    for name, checksum in manifest["artifacts"].items():
        p = (ROOT/name).resolve(); p.relative_to(ROOT.resolve())
        if file_digest(p) != checksum:
            raise ValueError("Candidate artifact changed")
    for name, checksum in manifest["code"].items():
        if file_digest(ROOT/name) != checksum:
            raise ValueError("Candidate implementation changed; rerun offline preparation")
    config = manifest["config"]
    if file_digest(ROOT/config["frozen_route"]) != config["frozen_route_sha256"]:
        raise ValueError("Frozen route changed")
    plant = read_json(Path(manifest["model_folder"])/"plant.json")
    if manifest["status"] != "completed" or plant.get("status") != "passed" or not plant.get("development_model_accepted") or not all(plant.get("checks", {}).values()):
        raise ValueError("Plant identification gate not passed; new MPC driving remains not_executed")
    if not plant.get("low_speed_and_hold_validated") or not plant.get("complete_episode_control_accepted"):
        raise ValueError("Moving-only ARX does not validate startup/low-speed/hold dynamics; complete CARLA experiment not_executed")
    return plant, config, manifest


def run_one(suite, plan, folder, plant, candidate, interrupt_after_steps=None, *, controller_factory=None, preview_provider=None):
    """Reuse actor/session/log/geometry semantics; replace longitudinal control only."""
    folder.mkdir(parents=True, exist_ok=True)
    if (folder/"steps.csv").exists():
        raise ValueError("Telemetry exists; create a new experiment")
    log = RunLog(folder, suite["config"]["fixed_delta_seconds"])
    details = (folder/"mpc.jsonl").open("x", encoding="utf-8")
    session = None
    events = queue.Queue()
    collisions = []
    config = suite["config"]
    scenario, route = plan["scenario"], suite["routes"].get(plan["scenario"])
    result = {"run_id": plan["run_id"], "scenario": scenario, "source_kind": suite.get("source_kind", "carla_simulation"),
        "ground_truth": "合成测试夹具" if suite.get("source_kind") == "synthetic_fixture" else "使用仿真真值",
        "status": "not_executed", "end_reason": "preflight", "cleanup": {"success": True},
        "config": config, "candidate": candidate, "plant": plant, "route": route,
        "software": suite.get("software"), "seed": config["seed"], "vehicle": suite.get("vehicle"),
        "map": suite.get("map"), "profile_enabled": False, "control_kind": "universal_mpc_development"}
    write_json(folder/"report.json", result)
    start = time.monotonic()
    reason = "initialization_failed"
    fallbacks = 0
    try:
        if suite.get("preparation_error"):
            raise RuntimeError(suite["preparation_error"])
        client, carla, versions = runner.connect(config)
        result["versions"] = versions
        if runner.software_provenance(config) != suite["software"]:
            raise ValueError("Baseline sources changed")
        session = WorldSession(client, carla, config)
        world = session.initialize(suite["map"])
        vehicle = runner._spawn_vehicle(session, config, route, suite["vehicle"])
        sensor = session.track(world.spawn_actor(world.get_blueprint_library().find("sensor.other.collision"), carla.Transform(), attach_to=vehicle))
        sensor.listen(events.put)
        snapshot = session.tick()
        initial_time = snapshot.timestamp.elapsed_seconds
        stations = route_stations(route["points"])
        waypoints = [world.get_map().get_waypoint_xodr(p["road_id"], p["lane_id"], p["s"]) for p in route["points"]]
        if any(w is None for w in waypoints):
            raise ValueError("Unavailable frozen route")
        controller = runner.load_controller(config)(vehicle,
            args_lateral=dict(config["controller"]["lateral"], dt=config["fixed_delta_seconds"]),
            args_longitudinal=dict(config["controller"]["longitudinal"], dt=config["fixed_delta_seconds"]))
        mpc = controller_factory(plant,candidate["mpc"]) if controller_factory else ConstrainedMPC(plant,candidate["mpc"])
        row = log.append(runner.observation(snapshot, vehicle, route, stations, initial_time, vehicle.get_control(), 0., None))
        rules = config["scenarios"][scenario]
        reason = "simulation_timeout"
        held_since = None
        while row["elapsed_s"] < rules["timeout_seconds"]:
            if time.monotonic()-start > rules["wall_timeout_seconds"]:
                reason = "wall_timeout"; break
            if interrupt_after_steps is not None and len(log.rows) > interrupt_after_steps:
                raise KeyboardInterrupt("Requested interruption probe")
            remaining = route["goal_station_m"]-row["route_station_m"]
            emergency = not events.empty() or row["distance_to_route_m"] > 1.5
            speed = row["speed_mps"]
            a = row["acceleration_mps2"]
            cap = rules.get("cruise_speed_mps", rules.get("target_speed_mps", 4.))
            # All scenarios include a conservative final stop; curvature is map ground truth.
            cap = min(cap, 4. if scenario == "curve" else cap)
            decision = state_decision(speed, a, emergency=emergency, initial=len(log.rows)==1)
            if decision is None:
                caps = preview_provider(route,stations,row,cap) if preview_provider else [cap]*int(candidate["mpc"]["horizon"])
                decision = mpc.step(speed, a, remaining if scenario == "stop" else remaining+30.,
                    caps, emergency=emergency)
            decision.update(frame=row["frame"], actual_speed_mps=speed, actual_acceleration_mps2=a, remaining_m=remaining)
            details.write(json.dumps(decision, allow_nan=False)+"\n"); details.flush()
            if decision["status"] == "fallback":
                fallbacks += 1
            lookahead = config["controller"]["lookahead_base_m"]+config["controller"]["lookahead_speed_seconds"]*speed
            target = next((i for i, s in enumerate(stations) if s >= row["route_station_m"]+lookahead), len(waypoints)-1)
            # Official lateral tracking retained; official longitudinal output is not applied.
            control = controller.run_step(cap*3.6, waypoints[target])
            control.throttle, control.brake = decision["throttle"], decision["brake"]
            if emergency:
                control.throttle, control.brake = 0., 1.
            mpc.track_applied(control.throttle, control.brake)
            response = client.apply_batch_sync([carla.command.ApplyVehicleControl(vehicle.id, control)], False)[0]
            if response.error:
                raise RuntimeError(response.error)
            snapshot = session.tick()
            observed = runner.observation(snapshot, vehicle, route, stations, initial_time, control,
                decision["predicted_speed_mps"], snapshot.frame)
            observed.update(emergency_reason=decision["reason"] if decision["comfort_override"] else None)
            row = log.append(observed)
            if row["quality"] == "frame_or_time_gap":
                reason = "frame_or_time_gap"; break
            if not events.empty():
                reason = "collision"; break
            if decision["status"] == "fallback":
                reason = decision["reason"]; break
            if scenario == "stop":
                if row["speed_mps"] <= rules["stopped_speed_mps"] and row["goal_distance_m"] <= rules["max_stop_position_error_m"]:
                    held_since = row["elapsed_s"] if held_since is None else held_since
                    if row["elapsed_s"]-held_since >= rules["stop_hold_seconds"]:
                        reason = "completed"; break
                else:
                    held_since = None
            elif row["route_station_m"] >= route["goal_station_m"]-1. and row["goal_distance_m"] <= rules["max_endpoint_error_m"]:
                reason = "completed"; break
    except KeyboardInterrupt as exc:
        reason = "interrupted"; result["error"] = str(exc)
    except Exception as exc:
        reason = "runtime_error" if log.rows else "connection_or_initialization_failed"
        result["error"] = str(exc)
    finally:
        if session is not None:
            result["cleanup"] = session.close()
            time.sleep(config["sensor_drain_seconds"])
        while not events.empty():
            event = events.get_nowait()
            collisions.append({"frame": event.frame, "other_actor_id": event.other_actor.id})
        result.update(end_reason=reason, collision_events=collisions, fallback_count=fallbacks)
        result.update(calculate_metrics(log.rows, collisions, route, config["scenarios"][scenario], end_reason=reason, cleanup=result["cleanup"]))
        if not log.rows:
            result["metrics"]["collision_event_count"] = None
        if log.rows:
            jerk = [abs(r["jerk_mps3"]) for r in log.rows if r["jerk_mps3"] is not None]
            gate = candidate["carla_gate"]
            result["candidate_checks"] = {
                "jerk_p95": result["metrics"]["jerk_p95_abs_mps3"] is not None and result["metrics"]["jerk_p95_abs_mps3"] <= gate["max_jerk_p95_mps3"],
                "jerk_peak": bool(jerk) and max(jerk) <= gate["max_jerk_peak_mps3"],
                "lateral": result["metrics"]["lateral_max_abs_m"] is not None and result["metrics"]["lateral_max_abs_m"] <= gate["max_lateral_error_m"],
                "stop": scenario != "stop" or result["metrics"]["stop_position_error_m"] <= gate["max_stop_error_m"],
                "collision": len(collisions) <= gate["collision_count"]}
            if not all(result["candidate_checks"].values()):
                result["status"] = "failed"
        if fallbacks:
            result["status"] = "failed"
        write_json(folder/"report.json", result)
        log.close(); details.close()
    return result


def execute(report_folder, *, interrupt_after_steps=None):
    folder = ROOT/"reports/personal_driving_carla"/(utc_now().replace(":", "").replace("-", "")+"_"+uuid4().hex[:8])
    folder.mkdir(parents=True, exist_ok=False)
    record = {"status": "not_executed", "source_report": str(report_folder), "actual_runs": 0,
              "profile_enabled": False, "independent_confirmation": "not_executed"}
    try:
        plant, config, manifest = require_plant(report_folder)
        from drivedna_offline.simulation.cli import prepare_suite
        baseline = load_config()
        plans = [{"scenario": s, "repeat": i, "mode": "universal_mpc", "run_id": s+"_"+str(i)+"_"+uuid4().hex[:8]}
                 for s in ("straight", "stop", "curve") for i in range(1, config["carla_gate"]["repeats"]+1)]
        suite_folder, suite = prepare_suite(baseline, folder, ["straight", "stop", "curve"], config["carla_gate"]["repeats"], "mpc_development", plans=plans)
        record["suite_folder"] = str(suite_folder)
        record["source_manifest_sha256"] = file_digest(Path(report_folder)/"manifest.json")
        record["plans"] = plans
        results = []
        with TickLease(baseline["host"], baseline["port"]):
            for plan in plans:
                require_plant(report_folder)
                result = run_one(suite, plan, suite_folder/"runs"/plan["run_id"], plant, config, interrupt_after_steps)
                results.append(result)
                record["actual_runs"] += int(result.get("metrics", {}).get("sample_count", 0) > 0)
                if result["status"] != "passed":
                    break
        record.update(status=("passed" if len(results) == len(plans) and all(r["status"] == "passed" for r in results)
                      else "not_executed" if not record["actual_runs"] else "failed"),
                      results=results, unexecuted_run_ids=[p["run_id"] for p in plans[len(results):]])
    except (Exception, KeyboardInterrupt) as exc:
        record["reason"] = str(exc)
    write_json(folder/"attempt.json", record)
    print(folder, flush=True)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--interrupt-after-steps", type=int)
    args = p.parse_args()
    result = execute(args.run, interrupt_after_steps=args.interrupt_after_steps)
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
