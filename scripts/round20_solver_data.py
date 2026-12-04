"""Fresh fixed-input solver-only acquisitions on the frozen simulation route."""
from datetime import datetime

from round19_archive import CAPTURE, ROOT, deref, finish, link, protocol, receipt
from round18_archive import unique
from round18_models import load_snapshot
from round19_capture import session_type, validate_run
from round19_dynamics import frozen_models, inputs
from drivedna_offline.personal_driving.low_speed import collect as fixed
from drivedna_offline.simulation.common import load_config, write_json
from drivedna_offline.simulation.geometry import route_stations


SOURCE = "scripts/round20_solver_data.py"
PLANS = (
    ("r20_solver_01", 20007, .242, .119, "confirmation_short", None),
    ("r20_solver_02", 20008, .253, .147, "confirmation_long", None),
    ("r20_solver_approach_01", 20021, .228, .135, "approach", 39.),
    ("r20_solver_approach_02", 20022, .252, .150, "approach", 37.),
)
APPROACH = (("hold", 1.), ("coast", 1.), ("launch", 2.5), ("brake", 4.), ("hold", 2.))


def plans():
    return [dict(id=name, seed=seed, role="solver_holdout", launch_throttle=t, normal_brake=b,
                 timing_profile=profile, start_station_m=start) for name, seed, t, b, profile, start in PLANS]


def collect_solver(out, freeze):
    r, limits, _ = frozen_models(freeze)
    if r.get("model_family") != "round20_transitions":
        raise ValueError("Round 20 freeze required")
    _, cfg, _, _, _ = load_snapshot(deref(r["parent"]))
    base = load_config(ROOT/limits["base_config"])
    base["fixed_delta_seconds"] = limits["model"]["dt"]
    details = dict(freeze=link(freeze), plan=plans(), roles=[], physics_sha256=r["physics_sha256"])
    development = receipt(deref(r["development"]), "development")
    capture = inputs(deref(development["capture"]), "development")
    details["route_sha256"] = capture["files"]["routes.json"]
    write_json(out/"registered.json", details)
    old = fixed.WorldSession
    try:
        with fixed.TickLease(base["host"], base["port"]):
            suite = fixed.prepare(base)
            reference = r["routes"]["reference"]
            if any(suite[key] != value for key, value in reference.items()):
                raise ValueError("Actual simulator differs from the frozen vehicle/map/route")
            route = suite["route"]
            stations = route_stations(route["points"])
            for p in plans():
                idx = (0 if p["start_station_m"] is None else
                       max(i for i, s in enumerate(stations) if s <= p["start_station_m"]))
                offset = float(stations[idx])
                length = float(stations[-1])-offset
                local_route = dict(route, points=route["points"][idx:], goal_station_m=length, length_m=length)
                schedule = (APPROACH if p["timing_profile"] == "approach" else
                            limits["timing_profiles"][p["timing_profile"]])
                run = out/"runs"/p["id"]
                run.mkdir(parents=True)
                collector_plan = dict(p, role="validation")
                run_cfg = dict(limits, plans=[collector_plan], schedule=schedule)
                fixed.validate_config(run_cfg)
                with (run/"signals.jsonl").open("x", encoding="utf-8") as sidecar:
                    fixed.WorldSession = session_type(sidecar)
                    result = fixed.run_one(run, run_cfg, dict(base, seed=p["seed"]),
                                           dict(suite, route=local_route), collector_plan)
                row = validate_run(run, p, result, schedule, base, r, cfg)
                details["roles"].append(dict(row, route_offset_m=offset))
    except (Exception, KeyboardInterrupt) as exc:
        finish(out, "solver_capture", "interrupted", CAPTURE+[SOURCE], error=str(exc), **details)
        raise
    finally:
        fixed.WorldSession = old
    unique(r["training"]+[row for row in capture["roles"] if row["role"]=="solver_holdout"]+details["roles"])
    return finish(out, "solver_capture", "passed", CAPTURE+[SOURCE], **details)


def solver_inputs(folder, freeze):
    index = receipt(folder, "solver_capture", True)
    model = receipt(freeze, "freeze", True)
    roles = index["roles"]
    if (index["freeze"] != link(freeze) or index["plan"] != plans() or
            [r["plan"] for r in roles] != plans() or index["physics_sha256"] != model["physics_sha256"] or
            datetime.fromisoformat(index["utc"]) <= datetime.fromisoformat(model["utc"]) or
            any(r["raw"] != str(folder.resolve()) for r in roles)):
        raise ValueError("Solver holdouts are not bound to the frozen model and registration")
    unique(model["training"]+roles)
    return index
