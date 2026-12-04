"""Fixed-pedal acquisition using the sealed collector and a real instrumented CARLA session."""
import argparse
from pathlib import Path
import sys
import traceback
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drivedna_offline.personal_driving.low_speed import collect as collector
from drivedna_offline.personal_driving.low_speed.receipts import verify_capture
from drivedna_offline.simulation.common import digest, file_digest, read_json, utc_now, write_json
from drivedna_offline.simulation.session import WorldSession

OUT = ROOT / "reports/round17"


def new_folder(kind):
    stamp = utc_now().replace("-", "").replace(":", "")
    folder = OUT / (kind + "_" + stamp + "_" + uuid4().hex[:8])
    folder.mkdir(parents=True, exist_ok=False)
    print(folder, flush=True)
    return folder


def config_at(path):
    cfg = read_json(path)
    if cfg["schema"] != "round17-v1" or file_digest(ROOT/cfg["previous_config"]) != cfg["previous_config_sha256"]:
        raise ValueError("Invalid protocol or changed inherited schedule")
    plans = cfg["plans"]
    if len({p["id"] for p in plans}) != len(plans) or any(p["role"] not in ("train","development","confirmation") for p in plans):
        raise ValueError("Duplicate plan ID or unknown role")
    if any(p["vehicle"] == cfg["unseen"] and p["role"] != "confirmation" for p in plans):
        raise ValueError("Held vehicle leaked into development")
    return cfg, read_json(ROOT/cfg["previous_config"])


def vector(v):
    return [float(getattr(v, k)) for k in ("x","y","z")]


def vehicle_binding(vehicle):
    physics = vehicle.get_physics_control()
    intrinsic = {key:getattr(physics,key) for key in (
        "mass","moi","max_rpm","drag_coefficient","clutch_strength","gear_switch_time","final_ratio",
        "damping_rate_full_throttle","damping_rate_zero_throttle_clutch_engaged",
        "damping_rate_zero_throttle_clutch_disengaged","use_gear_autobox","use_sweep_wheel_collision")}
    intrinsic["center_of_mass"] = vector(physics.center_of_mass)
    for key in ("steering_curve","torque_curve"):
        intrinsic[key] = [[float(p.x),float(p.y)] for p in getattr(physics,key)]
    intrinsic["gears"] = [{k:getattr(g,k) for k in ("ratio","down_ratio","up_ratio")} for g in physics.forward_gears]
    intrinsic["wheels"] = [{k:getattr(w,k) for k in ("radius","damping_rate","tire_friction","lat_stiff_max_load",
        "lat_stiff_value","long_stiff_value","max_brake_torque","max_handbrake_torque","max_steer_angle")} for w in physics.wheels]
    return dict(type_id=vehicle.type_id,actor_id=vehicle.id,intrinsic=intrinsic,
                physics_sha256=digest(intrinsic),wheel_positions_at_spawn_cm=[vector(w.position) for w in physics.wheels],
                available_signals=[k for k in dir(vehicle) if any(t in k for t in ("telemet","wheel","gear","rpm","contact"))],
                signal_source="Actual spawned actor; get_control().gear and pedals logged per snapshot in dynamics.jsonl")


class MeasuredSession(WorldSession):
    def track(self, actor):
        result = super().track(actor)
        if actor.type_id.startswith("vehicle."):
            self.initialization["vehicle_binding"] = vehicle_binding(actor)
        return result


def acquire(config_path, probe, probe_folder):
    cfg, previous = config_at(config_path)
    out = new_folder("probe" if probe else "capture")
    result = dict(schema="round17-capture-v1",purpose="probe" if probe else "identification",status="running",
                  config=cfg,config_sha256=file_digest(config_path),collector_sha256=file_digest(Path(__file__)),
                  probe=str(probe_folder.resolve()) if probe_folder else None,groups=[],actual_runs=0)
    write_json(out/"manifest.json", result)
    try:
        expected_physics = {}
        if not probe:
            prior = read_json(probe_folder/"manifest.json")
            if prior["purpose"]!="probe" or prior["status"]!="passed" or prior["config_sha256"]!=result["config_sha256"] or prior["collector_sha256"]!=result["collector_sha256"]:
                raise ValueError("A successful matching instrumented probe is required")
            result["probe_sha256"]=file_digest(probe_folder/"manifest.json")
            for group in prior["groups"]:
                raw=ROOT/"reports/low_speed"/group["raw"]
                if file_digest(raw/"manifest.json")!=group["sha256"]:raise ValueError("Probe receipt changed")
                saved=verify_capture(raw)["results"][0]
                expected_physics[group["vehicle"]]=saved["initialization"]["vehicle_binding"]["physics_sha256"]
        for car,type_id in cfg["vehicles"].items():
            base=read_json(ROOT/previous["base_config"])
            base["vehicle"]=type_id
            base_path=out/(car+"_base.json")
            write_json(base_path,base)
            plans=[p for p in cfg["plans"] if p["vehicle"]==car]
            if probe:
                plans=[dict(plans[0],id="r17_probe_"+car,seed=cfg["probe_seed"],role="probe",timing_profile="probe")]
            for name in dict.fromkeys(p["timing_profile"] for p in plans):
                group=[p for p in plans if p["timing_profile"]==name]
                raw_plans=[dict(p,round17_role=p["role"],role="train" if p["role"]=="train" else "validation") for p in group]
                schedule=previous["probe"]["schedule"] if probe else previous["timing_profiles"][name]
                settings=dict(previous,base_config=str(base_path),plans=raw_plans,schedule=schedule)
                path=out/(car+"_"+name+".json")
                write_json(path,settings)
                # The archived collector has no session-factory argument. This standalone, single-owner
                # process supplies a WorldSession subclass solely to read physics from the actor at spawn.
                original=collector.WorldSession
                try:
                    collector.WorldSession=MeasuredSession
                    raw=collector.collect(path)
                finally:
                    collector.WorldSession=original
                batch=verify_capture(raw)
                result["groups"].append(dict(vehicle=car,profile=name,raw=raw.name,sha256=file_digest(raw/"manifest.json")))
                result["actual_runs"]+=batch["actual_runs"]
                write_json(out/"manifest.json",result)
                if batch["status"]!="passed" or len(batch["results"])!=len(group):
                    raise RuntimeError("Incomplete acquisition: "+str(raw))
                for row in batch["results"]:
                    init=row["initialization"];binding=init["vehicle_binding"];clean=row["cleanup"]
                    if (binding["type_id"]!=type_id or row["collision_events"] or not clean["success"] or clean["remaining_actor_ids"]
                            or clean["restored_settings"]!=init["original_settings"] or row["rows"]<3
                            or not init["experiment_settings"]["synchronous_mode"] or not init["world_reloaded"]
                            or binding["physics_sha256"]!=expected_physics.get(car,binding["physics_sha256"])):
                        raise ValueError("Configuration or cleanup mismatch: "+row["id"])
        result["status"]="passed"
        return 0
    except (Exception,KeyboardInterrupt):
        result["status"]="interrupted"
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write_json(out/"manifest.json",result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/round17.json")
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--probe",action="store_true")
    g.add_argument("--probe-receipt",type=Path)
    args=parser.parse_args()
    raise SystemExit(acquire(args.config,args.probe,args.probe_receipt))
