"""One synchronous tick owner, actual telemetry capability check and preassigned whole trips."""
import json
import math
from pathlib import Path
from time import perf_counter

from round19_archive import CAPTURE, ROOT, finish, link, protocol, receipt, table
from round18_archive import unique
from round18_models import load_snapshot
from collect_round17 import MeasuredSession
from drivedna_offline.personal_driving.low_speed import collect as fixed
from drivedna_offline.simulation.common import digest, file_digest, load_config, write_json

# Getter names describe physical measurements. Commanded gear, steer and static wheel
# physics are recorded separately; none measures wheel spin, contact or clutch slip.
GETTERS = {"wheel_angular_velocity": ("get_wheel_angular_velocity", "get_wheel_rotation_speed"),
           "wheel_contact": ("get_wheel_contact", "get_wheel_contact_state"),
           "engine_rpm": ("get_engine_rpm",), "clutch_engagement": ("get_clutch_engagement",)}


def session_type(sidecar):
    class SignalSession(MeasuredSession):
        vehicle = None
        recording = False

        def track(self, actor):
            result = super().track(actor)
            if actor.type_id.startswith("vehicle."):
                self.vehicle = actor
                self.getters = {key: next((name for name in names if callable(getattr(actor, name, None))), None)
                                for key, names in GETTERS.items()}
                self.initialization["native_signal_getters"] = self.getters
            elif actor.type_id == "sensor.other.collision":
                # The collector attaches this sensor after its spawn/settling ticks.
                self.recording = True
            return result

        def tick(self):
            snap = super().tick()
            if self.vehicle is None or not self.recording:
                return snap
            start = perf_counter()
            data = {}
            errors = {}
            for name, getter in self.getters.items():
                data[name] = None
                if getter is None:
                    continue
                try:
                    func = getattr(self.vehicle, getter)
                    if name.startswith("wheel_"):
                        positions = self.carla.VehicleWheelLocation
                        values = [func(getattr(positions, s)) for s in ("FL_Wheel", "FR_Wheel", "BL_Wheel", "BR_Wheel")]
                        if all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
                            data[name] = values
                    else:
                        val = func()
                        if isinstance(val, (float, int)) and math.isfinite(val):
                            data[name] = val
                except (RuntimeError, TypeError, AttributeError) as exc:
                    errors[name] = str(exc)
            sidecar.write(json.dumps(dict(frame=snap.frame, simulation_s=snap.timestamp.elapsed_seconds,
                acquisition_ms=(perf_counter()-start)*1000, values=data, errors=errors), allow_nan=False) + "\n")
            return snap
    return SignalSession


def independent_route(base, suite):
    from drivedna_offline.simulation import runner
    from drivedna_offline.simulation.scenarios import _straight, waypoint_record
    from drivedna_offline.simulation.geometry import route_stations
    client, _, _ = runner.connect(base)
    road_map = client.get_world().get_map()
    used = {p["road_id"] for p in suite["route"]["points"]}
    starts = [road_map.get_waypoint(t.location) for t in road_map.get_spawn_points()]
    for w in sorted((w for w in starts if w and not w.is_junction and w.road_id not in used),
                    key=lambda w: (w.road_id, w.lane_id, w.s)):
        way = _straight(w, base["route"]["spacing_m"], base["route"]["straight_length_m"])
        if way and not any(p.road_id in used for p in way):
            points = [waypoint_record(p) for p in way]
            length = route_stations(points)[-1]
            return dict(map=suite["map"], points=points, length_m=length, goal_station_m=length)
    return None


def validate_run(folder, plan, result, schedule, base, parent, cfg):
    init, clean = result["initialization"], result["cleanup"]
    b = init["vehicle_binding"]
    count = 1 + round(sum(d for _, d in schedule) / base["fixed_delta_seconds"])
    if (result["status"] != "passed" or result["collision_events"] or result["rows"] != count
            or b["type_id"] != cfg["vehicle"] or b["physics_sha256"] != cfg["physics_sha256"]
            or digest(b["intrinsic"]) != b["physics_sha256"] or not init["world_reloaded"]
            or not init["experiment_settings"]["synchronous_mode"] or not clean["success"]
            or clean["remaining_actor_ids"] or clean["restored_settings"] != init["original_settings"]):
        raise ValueError("Failed fixed-input run: %s %s" % (plan["id"], result.get("error",result["end_reason"])))
    import csv
    with (folder/"steps.csv").open(encoding="utf8", newline="") as f:
        steps = list(csv.DictReader(f))
    signals = [json.loads(s) for s in (folder/"signals.jsonl").read_text().splitlines()]
    dyn = [json.loads(s) for s in (folder/"dynamics.jsonl").read_text().splitlines()]
    start = int(steps[0]["frame"])
    frames = list(range(start, start+count))
    if frames != [int(s["frame"]) for s in steps] or any([r["frame"] for r in stream] != frames for stream in (signals,dyn)):
        raise ValueError("Unaligned signals or incomplete frames")
    for i, (s, d) in enumerate(zip(steps, dyn)):
        if i and (abs(float(s["throttle"])-d["actual_throttle"]) > 1e-6 or
                  abs(float(s["brake"])-d["actual_brake"]) > 1e-6 or int(s["command_frame"]) != d["frame"]):
            raise ValueError("Applied pedal not acknowledged at target snapshot")
    return dict(id=plan["id"], role=plan["role"], seed=plan["seed"], raw=str(folder.parent.parent.resolve()),
                rows=count, start_frame=start, end_frame=frames[-1], plan=plan, physics_sha256=b["physics_sha256"],
                steps_sha256=file_digest(folder/"steps.csv"), dynamics_sha256=file_digest(folder/"dynamics.jsonl"),
                signals_sha256=file_digest(folder/"signals.jsonl"), getters=init["native_signal_getters"],
                signal_valid_frames={k:sum(r["values"][k] is not None for r in signals) for k in GETTERS},
                actor_api=b["available_signals"], collision_count=0, restored=True)


def collect(out, frozen=None):
    c = protocol()
    parent, cfg, limits, _, _ = load_snapshot(ROOT/c["parent"])
    purpose = "confirmation" if frozen else "development"
    if frozen:
        f = receipt(frozen, "freeze", True)
        plans = f["confirmation_plan"]
        if plans != [p for p in c["plans"] if p["role"] == "confirmation"]:
            raise ValueError("Different confirmation plan")
    else:
        plans = [p for p in c["plans"] if p["role"] != "confirmation"]
    probe = dict(id="r19_probe_"+purpose, role="probe", seed=19090, timing_profile="probe",
                 launch_throttle=.23, normal_brake=.12)
    scheduled = [probe] + plans
    details = dict(purpose=purpose, parent=link(ROOT/c["parent"], "freeze.json"), plan=scheduled, roles=[],
                   probe=None, applied_mpc_cycles=0, freeze=link(frozen) if frozen else None)
    write_json(out/"registered.json", details)
    base = load_config(ROOT/limits["base_config"])
    base["fixed_delta_seconds"] = limits["model"]["dt"]
    old = fixed.WorldSession
    try:
        with fixed.TickLease(base["host"], base["port"]):
            suite = fixed.prepare(base)
            if any(suite[k] != value for k,value in parent["reference"].items()):
                raise ValueError("Simulator map, vehicle, route or client/server version differs")
            independent = independent_route(base, suite)
            write_json(out/"routes.json", dict(reference=parent["reference"], short=suite["route"], independent=independent))
            for p in scheduled:
                run = out/"runs"/p["id"]
                run.mkdir(parents=True)
                schedule = limits["probe"]["schedule"] if p["role"] == "probe" else limits["timing_profiles"][p["timing_profile"]]
                collector_plan = dict(p, role="train" if p["role"]=="train" else "validation")
                cfg_run = dict(limits, plans=[collector_plan], schedule=schedule)
                fixed.validate_config(cfg_run)
                with (run/"signals.jsonl").open("x",encoding="utf8") as sidecar:
                    fixed.WorldSession = session_type(sidecar)
                    result = fixed.run_one(run,cfg_run,dict(base,seed=p["seed"]),suite,collector_plan)
                if result["status"] != "passed":
                    raise RuntimeError("%s saved %s frames: %s" % (p["id"],result["rows"],result.get("error",result["end_reason"])))
                row = validate_run(run,p,result,schedule,base,parent,cfg)
                if p["role"] == "probe":
                    details["probe"] = row
                else:
                    details["roles"].append(row)
                print(p["id"],row["rows"],"frames",flush=True)
        unique(parent["training"]+parent["development"]+details["roles"])
    except (Exception, KeyboardInterrupt) as exc:
        finish(out, "capture", "interrupted", CAPTURE, error=str(exc), **details)
        raise
    finally:
        fixed.WorldSession = old
    return finish(out, "capture", "passed", CAPTURE, **details)
