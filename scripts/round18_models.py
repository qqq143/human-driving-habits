"""Load sealed research models and bind post-freeze CARLA confirmation receipts."""
import gzip
import json
from pathlib import Path

from round18_archive import CONFIG, ROOT, RAW, checked, sources, unique
from drivedna_offline.personal_driving.low_speed.receipts import verify_capture
from drivedna_offline.personal_driving.phase_dynamics import PhaseDynamics, stable_baseline
from drivedna_offline.round5.common import load_sealed
from drivedna_offline.simulation.common import digest, file_digest, read_json

BOUND = ("configs/round18.json", "scripts/round18.py", "scripts/round18_archive.py", "scripts/round18_models.py",
         "scripts/collect_round18.py", "scripts/verify_round18.py", "scripts/audit_round18.py",
         "drivedna_offline/personal_driving/phase_dynamics.py", "scripts/round17_scoring.py",
         "scripts/round13_scoring.py", "scripts/round14_scoring.py", "scripts/verify_round15.py",
         "drivedna_offline/personal_driving/coast_response.py", "drivedna_offline/personal_driving/launch_response.py",
         "drivedna_offline/personal_driving/low_speed/collect.py", "drivedna_offline/simulation/session.py")


def phase_weights(path):
    with gzip.open(path,"rt",encoding="utf8") as stream:
        return json.load(stream)


def load_snapshot(folder):
    folder = Path(folder).resolve()
    r = load_sealed(folder/"freeze.json")
    if r["schema"]!="round18-freeze-v1" or r["selected"] not in ("phase","precision"):
        raise ValueError("Expected selected Round 18 freeze")
    for key in BOUND:
        checked(ROOT/key,r["code"][key])
    for name, sha in r["files"].items():
        checked(folder/name,sha)
    cfg,limits,ref,train,dev,base=sources()
    if (r["training"]!=train or r["development"]!=dev or r["confirmation_plan"]!=cfg["plans"]
            or r["physics_sha256"]!=cfg["physics_sha256"] or r["limits"]!=limits
            or r["reference"]!=ref or read_json(folder/"selection.json")["selected"]!=r["selected"]):
        raise ValueError("Frozen sources, limits, configuration or choice changed")
    if r["selected"]=="phase":
        w=phase_weights(folder/"phase.json.gz")
        if w["training_ids"]!=sorted(k["id"] for k in train) or w["policy"]!=cfg["fit"]:
            raise ValueError("Phase weights from a different training cohort")
        candidate=PhaseDynamics(w)
    else:
        candidate=stable_baseline(base,cfg["fit"]["tie_decimals"])
    return r,cfg,limits,base,candidate


def verified_capture(folder, frozen, purpose="confirmation"):
    r,cfg,limits,_,_=load_snapshot(frozen)
    return capture_roles(folder,frozen,r,cfg,limits,purpose)


def capture_roles(folder,frozen,r,cfg,limits,purpose):
    m=load_sealed(Path(folder)/"manifest.json")
    if (m["schema"]!="round18-capture-v1" or m["status"]!="passed" or m["purpose"]!=purpose
            or m["freeze_sha256"]!=file_digest(Path(frozen)/"freeze.json") or m["started_utc"]<=r["frozen_utc"]
            or Path(m["freeze"]).resolve()!=Path(frozen).resolve()):
        raise ValueError("Wrong capture, purpose or freeze chronology")
    probe_rows=[]
    if purpose=="confirmation":
        probe=Path(m["probe"])
        checked(probe/"manifest.json",m["probe_sha256"])
        probe_rows=capture_roles(probe,frozen,r,cfg,limits,"probe")
    result=[]
    plans={p["id"]:p for p in cfg["plans"]}
    for group in m["groups"]:
        raw=RAW/group["raw"]
        checked(raw/"manifest.json",group["sha256"])
        batch=verify_capture(raw)
        suite=batch["suite"]
        if (batch["status"]!="passed" or batch["source_kind"]!="carla_simulation" or batch["new_mpc_runs"]!=0
                or any(suite[k]!=r["reference"][k] for k in ("map_hash","map","route","vehicle","versions"))
                or batch["base_config"]["fixed_delta_seconds"]!=limits["model"]["dt"]):
            raise ValueError("Different vehicle, route, clock or incomplete acquisition")
        for k,sha in batch["code"].items():checked(ROOT/k,sha)
        for raw_result in batch["results"]:
            name=raw_result["id"];init=raw_result["initialization"];clean=raw_result["cleanup"]
            physics=init["vehicle_binding"]
            plan=(plans[name] if purpose=="confirmation" else dict(id="r18_tesla_probe",role="validation",seed=1800,
                     timing_profile="probe",launch_throttle=.23,normal_brake=.12))
            if not all(raw_result[k]==v for k,v in plan.items()):
                raise ValueError("Unexpected whole-run role, input or seed")
            schedule=limits["probe"]["schedule"] if purpose=="probe" else limits["timing_profiles"][plan["timing_profile"]]
            if (raw_result["status"]!="passed" or raw_result["collision_events"] or raw_result["learned_control"] or not clean["success"]
                    or clean["remaining_actor_ids"] or clean["restored_settings"]!=init["original_settings"] or not init["world_reloaded"]
                    or not init["experiment_settings"]["synchronous_mode"] or physics["type_id"]!=cfg["vehicle"]
                    or digest(physics["intrinsic"])!=cfg["physics_sha256"] or physics["physics_sha256"]!=cfg["physics_sha256"]
                    or batch["config"]["schedule"]!=schedule or raw_result["rows"]!=1+round(sum(v for _,v in schedule)/limits["model"]["dt"])):
                raise ValueError("Physical identity, pedal schedule, completeness or restoration mismatch")
            source=raw/"runs"/name
            result.append(dict(id=name, role=purpose, original_role="validation", raw=raw.name, rows=raw_result["rows"],
                seed=plan["seed"], profile=plan["timing_profile"], physics_sha256=physics["physics_sha256"],
                steps_sha256=file_digest(source/"steps.csv"),dynamics_sha256=file_digest(source/"dynamics.jsonl")))
    expected=set(plans) if purpose=="confirmation" else {"r18_tesla_probe"}
    if {a["id"] for a in result}!=expected or len(result)!=len(expected):
        raise ValueError("Incomplete or repeated whole confirmations")
    unique(r["training"]+r["development"]+probe_rows+result)
    return result
