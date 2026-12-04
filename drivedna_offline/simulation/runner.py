"""One-vehicle default baseline runtime, isolated from profile/SQLite modules."""

from copy import deepcopy
import importlib
from importlib.metadata import version
import math
from pathlib import Path
import queue
import random
import sys
import time
import traceback

from .common import ROOT, digest, file_digest, utc_now, write_json
from .geometry import point_at_station, project_route, route_stations
from .logging import RunLog
from .metrics import calculate_metrics
from .session import WorldSession
from .personalization import ReferencePlanner, emergency_reason, apply_emergency_override


def connect(config):
    carla = importlib.import_module("carla")
    client = carla.Client(config["host"], config["port"])
    client.set_timeout(config["rpc_timeout_seconds"])
    versions = {"client": client.get_client_version(), "server": client.get_server_version(),
                "package": version("carla"), "python": sys.version}
    if any(versions[k] != config["expected_carla_version"] for k in ("client", "server", "package")):
        raise RuntimeError("CARLA server/client/package version mismatch: " + str(versions))
    cache = ROOT / "outputs/simulation/cache"
    cache.mkdir(parents=True, exist_ok=True)
    if not client.set_files_base_folder(str(cache)):
        raise RuntimeError("Cannot set project-local CARLA cache")
    return client, carla, versions


def controller_files(config):
    root = Path(config["carla_root"])
    root = root if root.is_absolute() else ROOT / root
    return [root / "PythonAPI/carla/agents/navigation/controller.py",
            root / "PythonAPI/carla/agents/tools/misc.py"]


def load_controller(config):
    source = controller_files(config)[0]
    if not source.is_file():
        raise RuntimeError("Official controller missing: " + str(source))
    sys.path.insert(0, str(source.parents[2]))
    module = importlib.import_module("agents.navigation.controller")
    if Path(module.__file__).resolve() != source.resolve():
        raise RuntimeError("Imported agents controller does not belong to the selected CARLA package")
    return module.VehiclePIDController


def software_provenance(config):
    from drivedna_offline import __version__
    sources = list(Path(__file__).parent.glob("*.py")) + [ROOT / "configs/simulation_baseline.json"]
    return {"project_version": __version__, "python": sys.version, "numpy": version("numpy"), "carla_client": version("carla"),
            "official_sources": {str(p.resolve()): file_digest(p) for p in controller_files(config)},
            "project_sources": {str(p.relative_to(ROOT)): file_digest(p) for p in sorted(sources)}}


def observation(snapshot, vehicle, route, stations, initial_time, control, desired, command_frame):
    actor = snapshot.find(vehicle.id)
    if actor is None:
        raise RuntimeError("Vehicle is absent from the world snapshot")
    transform, velocity, acceleration = actor.get_transform(), actor.get_velocity(), actor.get_acceleration()
    location = transform.location
    projection = project_route(location.x, location.y, route["points"], stations)
    goal = point_at_station(route["points"], stations, route["goal_station_m"])
    return {"frame": snapshot.frame, "command_frame": command_frame,
            "simulation_time_s": snapshot.timestamp.elapsed_seconds,
            "elapsed_s": snapshot.timestamp.elapsed_seconds - initial_time,
            "x_m": location.x, "y_m": location.y, "z_m": location.z, "yaw_deg": transform.rotation.yaw,
            "vx_mps": velocity.x, "vy_mps": velocity.y, "vz_mps": velocity.z,
            "speed_mps": math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2),
            "sim_ax_mps2": acceleration.x, "sim_ay_mps2": acceleration.y, "sim_az_mps2": acceleration.z,
            "route_station_m": projection["station_m"], "lateral_error_m": projection["lateral_error_m"],
            "distance_to_route_m": projection["distance_to_route_m"],
            "goal_distance_m": math.hypot(location.x - goal["x"], location.y - goal["y"]),
            "target_speed_mps": desired, "throttle": control.throttle, "brake": control.brake, "steer": control.steer}


def _spawn_vehicle(session, config, route, vehicle_id):
    carla, world = session.carla, session.world
    blueprint = world.get_blueprint_library().find(vehicle_id)
    blueprint.set_attribute("role_name", "default_baseline_ego")
    if blueprint.has_attribute("color"):
        colors = blueprint.get_attribute("color").recommended_values
        if colors:
            blueprint.set_attribute("color", sorted(colors)[0])
    first = route["points"][0]
    transform = carla.Transform(carla.Location(x=first["x"], y=first["y"], z=first["z"] + 0.5),
                                carla.Rotation(yaw=first["yaw_deg"], pitch=first["pitch_deg"], roll=first["roll_deg"]))
    reply = session.client.apply_batch_sync([carla.command.SpawnActor(blueprint, transform)], False)[0]
    if reply.error:
        raise RuntimeError("Vehicle spawn failed: " + reply.error)
    session.pending_actor_ids.append(reply.actor_id)
    vehicle = world.get_actor(reply.actor_id)
    if vehicle is None:
        # Record the actor id for later manual recovery even if actor lookup fails.
        raise RuntimeError("Spawn returned id but actor lookup failed: " + str(reply.actor_id))
    session.track(vehicle)
    vehicle.apply_control(carla.VehicleControl(brake=1.0))
    for _ in range(math.ceil(config["settle_seconds"] / config["fixed_delta_seconds"])):
        session.tick()
    return vehicle


def run_one(suite, plan, folder, *, interrupt_after_steps=None, connector=connect, session_factory=WorldSession):
    """Persist every attempt, including preflight failure and KeyboardInterrupt."""
    config = deepcopy(suite["config"])
    scenario, run_id = plan["scenario"], plan["run_id"]
    mode = plan.get("mode", "default")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "steps.csv").exists():
        raise ValueError("Run already has telemetry; create a new suite instead of overwriting history")
    started = time.monotonic()
    result = {"schema_version": "1.0", "run_id": run_id, "suite_id": suite["suite_id"],
              "scenario": scenario, "repeat": plan["repeat"], "phase": suite["phase"],
              "status": "running", "source_kind": suite.get("source_kind", "carla_simulation"),
              "ground_truth": "使用仿真真值" if suite.get("source_kind", "carla_simulation") == "carla_simulation" else "合成测试夹具",
              "uses_personal_profile": mode in ("personalized", "after", "active"), "mode": mode,
              "pair_id": plan.get("pair_id"), "study_context": suite.get("study_context"),
              "personalization": suite.get("personalization") if mode == "personalized" else None,
              "shared_safety": suite.get("shared_safety"),
              "feedback_context": suite.get("feedback_context"),
              "feedback_policy": suite.get("feedback_controls", {}).get(mode),
              "created_at_utc": utc_now(), "config": config,
              "config_hash": digest(config), "seed": config["seed"], "software": suite.get("software"),
              "map": suite.get("map"), "vehicle": suite.get("vehicle"),
              "end_reason": "initializing", "collision_events": [], "metrics": {},
              "cleanup": {"success": True, "errors": [], "actor_ids": [], "remaining_actor_ids": []},
              "fault_injection": {"interrupt_after_steps": interrupt_after_steps}}
    write_json(folder / "report.json", result)
    log = RunLog(folder, config["fixed_delta_seconds"])
    session, route = None, suite.get("routes", {}).get(scenario)
    collision_queue = queue.Queue()
    collision_events = []
    measurement_start, measurement_end = None, None
    end_reason, interrupted = "initialization_failed", False
    sensor_attached = False
    try:
        log.event({"type": "run_started", "at": utc_now(), "run_id": run_id})
        if suite.get("preparation_error"):
            end_reason = "preparation_failed"
            raise RuntimeError(suite["preparation_error"])
        client, carla, versions = connector(config)
        result["versions"] = versions
        if software_provenance(config) != suite["software"]:
            raise RuntimeError("Software changed after suite was frozen; prepare a new suite")
        if route is None or route["route_id"] != digest({k: v for k, v in route.items() if k != "route_id"}):
            raise RuntimeError("Frozen route is absent or its hash does not match")
        result["route_id"] = route["route_id"]
        write_json(folder / "route.json", route)
        random.seed(config["seed"])
        import numpy as np
        np.random.seed(config["seed"])
        controller_class = load_controller(config)
        session = session_factory(client, carla, config)
        world = session.initialize(suite["map"])
        result["initialization"] = session.initialization
        vehicle = _spawn_vehicle(session, config, route, suite["vehicle"])
        result["ego_actor_id"] = vehicle.id
        sensor = session.track(world.spawn_actor(world.get_blueprint_library().find("sensor.other.collision"),
                                                 carla.Transform(), attach_to=vehicle))
        sensor.listen(collision_queue.put)
        sensor_attached = True
        snapshot = session.tick()
        measurement_start = snapshot.frame
        initial_time = snapshot.timestamp.elapsed_seconds
        stations = route_stations(route["points"])
        map_object = world.get_map()
        waypoints = [map_object.get_waypoint_xodr(p["road_id"], p["lane_id"], p["s"]) for p in route["points"]]
        if any(wp is None for wp in waypoints):
            raise RuntimeError("Frozen route cannot be resolved on the reloaded map")
        control_config = config["controller"]
        if suite.get("feedback_controls"):
            from drivedna_offline.feedback.policy import FeedbackPlanner
            policy = suite["feedback_controls"][mode]
            planner = FeedbackPlanner(config, scenario, policy["before"], policy["after"],
                                      policy["transition_seconds"], policy["effective_at_s"])
            log.event({"type": "preference_transition_started", "elapsed_s": 0.0,
                       "frame": snapshot.frame, "simulation_time_s": snapshot.timestamp.elapsed_seconds,
                       "policy": policy, "context": suite.get("feedback_context")})
        else:
            targets = suite["personalization"]["targets"] if mode == "personalized" else None
            planner = ReferencePlanner(config, scenario, targets)
        controller = controller_class(vehicle,
            args_lateral=dict(control_config["lateral"], dt=config["fixed_delta_seconds"]),
            args_longitudinal=dict(control_config["longitudinal"], dt=config["fixed_delta_seconds"]),
            max_throttle=control_config["max_throttle"], max_brake=control_config["max_brake"],
            max_steering=control_config["max_steering"])
        row = log.append(observation(snapshot, vehicle, route, stations, initial_time, vehicle.get_control(), 0.0, None))
        result["initial_state"] = dict(row)
        write_json(folder / "report.json", result)
        rules = config["scenarios"][scenario]
        stop_since = None
        end_reason = "simulation_timeout"
        while row["elapsed_s"] < rules["timeout_seconds"]:
            if time.monotonic() - started > rules["wall_timeout_seconds"]:
                end_reason = "wall_timeout"
                break
            if interrupt_after_steps is not None and len(log.rows) - 1 >= interrupt_after_steps:
                raise KeyboardInterrupt("Requested interruption probe")
            remaining = route["goal_station_m"] - row["route_station_m"]
            emergency = emergency_reason(row, scenario, remaining, suite["shared_safety"],
                                         collision=not collision_queue.empty()) if suite.get("shared_safety") else None
            previous_reference_acceleration = planner.acceleration
            desired = planner.step(row["elapsed_s"], remaining, emergency=bool(emergency))
            lookahead = control_config["lookahead_base_m"] + control_config["lookahead_speed_seconds"] * row["speed_mps"]
            target_s = min(stations[-1], row["route_station_m"] + lookahead)
            target_index = next((i for i, value in enumerate(stations) if value >= target_s), len(stations) - 1)
            control = controller.run_step(desired * 3.6, waypoints[target_index])
            if desired <= 0.01:
                control.throttle, control.brake = 0.0, 1.0
            apply_emergency_override(control, emergency)
            if emergency:
                log.event({"type": "emergency_override", "reason": emergency, "before_frame": row["frame"],
                           "elapsed_s": row["elapsed_s"], "mode": mode})
            reply = client.apply_batch_sync([carla.command.ApplyVehicleControl(vehicle.id, control)], False)[0]
            if reply.error:
                raise RuntimeError("Control application failed: " + reply.error)
            snapshot = session.tick()
            observed = observation(snapshot, vehicle, route, stations, initial_time, control, desired, snapshot.frame)
            observed.update(reference_acceleration_mps2=planner.acceleration,
                            reference_jerk_mps3=(planner.acceleration - previous_reference_acceleration) / config["fixed_delta_seconds"],
                            emergency_reason=emergency)
            if suite.get("feedback_controls"):
                observed.update(preference_blend=planner.alpha,
                                preference_acceleration_mps2=planner.parameters["acceleration_ramp_mps2"],
                                preference_deceleration_mps2=planner.parameters["stop_deceleration_mps2"],
                                preference_jerk_limit_mps3=planner.parameters["reference_jerk_limit_mps3"],
                                preference_cruise_mps=planner.parameters["cruise_speed_mps"])
            row = log.append(observed)
            measurement_end = snapshot.frame
            if row["quality"] == "frame_or_time_gap":
                end_reason = "frame_or_time_gap"
                break
            if not collision_queue.empty():
                end_reason = "collision"
                break
            if row["distance_to_route_m"] > 5.0:
                end_reason = "left_route_corridor"
                break
            if scenario == "stop":
                if row["speed_mps"] <= rules["stopped_speed_mps"] and row["goal_distance_m"] <= rules["max_stop_position_error_m"]:
                    stop_since = row["elapsed_s"] if stop_since is None else stop_since
                    if row["elapsed_s"] - stop_since + 1e-6 >= rules["stop_hold_seconds"]:
                        end_reason = "completed"
                        break
                else:
                    stop_since = None
            elif (row["route_station_m"] >= route["goal_station_m"] - 1.0
                  and row["goal_distance_m"] <= rules["max_endpoint_error_m"]):
                end_reason = "completed"
                break
    except KeyboardInterrupt as exc:
        interrupted, end_reason = True, "interrupted"
        result["error"] = str(exc) or "KeyboardInterrupt"
    except Exception as exc:
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()
        if log.rows:
            end_reason = "runtime_error"
        elif end_reason != "preparation_failed":
            end_reason = "connection_or_initialization_failed"
    finally:
        if session is not None:
            result["cleanup"] = session.close()
        if sensor_attached:
            time.sleep(config["sensor_drain_seconds"])
        while not collision_queue.empty():
            event = collision_queue.get_nowait()
            impulse = event.normal_impulse
            entry = {"type": "collision", "frame": event.frame, "simulation_time_s": event.timestamp,
                     "other_actor_id": event.other_actor.id, "other_actor_type": event.other_actor.type_id,
                     "normal_impulse_n_s": {"x": impulse.x, "y": impulse.y, "z": impulse.z},
                     "within_measurement": measurement_start is not None and event.frame >= measurement_start
                        and (measurement_end is None or event.frame <= measurement_end)}
            log.event(entry)
            if entry["within_measurement"]:
                collision_events.append(entry)
        result["end_reason"] = end_reason
        result["collision_events"] = collision_events
        result["collision_sensor_active"] = sensor_attached
        result["interrupted"] = interrupted
        result.update(calculate_metrics(log.rows, collision_events, route, config["scenarios"][scenario],
                                        end_reason=end_reason, cleanup=result["cleanup"]))
        if not sensor_attached:
            result["metrics"]["collision_event_count"] = None
        result["runtime_wall_seconds"] = time.monotonic() - started
        result["finished_at_utc"] = utc_now()
        log.event({"type": "run_finished", "end_reason": end_reason, "status": result["status"],
                   "cleanup": result["cleanup"], "at": result["finished_at_utc"]})
        if suite.get("feedback_controls"):
            log.event({"type": "episode_preferences_expired", "at": result["finished_at_utc"],
                       "elapsed_s": log.rows[-1]["elapsed_s"] if log.rows else None})
        log.close()
        result["artifact_sha256"] = {name: file_digest(folder / name) for name in ("steps.csv", "events.jsonl", "field_schema.json")}
        if (folder / "route.json").exists():
            result["artifact_sha256"]["route.json"] = file_digest(folder / "route.json")
        write_json(folder / "report.json", result)
    return result
