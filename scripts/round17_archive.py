"""Verify acquisition and frozen dynamics without reading confirmation labels for fitting."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from collect_round17 import config_at
from round16_archive import load_snapshot
from drivedna_offline.personal_driving.low_speed.receipts import verify_capture
from drivedna_offline.personal_driving.shared_vehicle import SharedResponse
from drivedna_offline.round5.common import load_sealed
from drivedna_offline.simulation.common import digest, file_digest, read_json

RAW=ROOT/"reports/low_speed"


def checked(path, expected):
    if file_digest(path)!=expected:
        raise ValueError("Digest mismatch: "+str(path))


def check_unique(rows, historical):
    if len({r["id"] for r in rows})!=len(rows) or len({r["steps_sha256"] for r in rows})!=len(rows):
        raise ValueError("Duplicate run ID or raw trajectory")
    if {r["steps_sha256"] for r in rows}&{r["steps_sha256"] for r in historical} or {r["id"] for r in rows}&{r["id"] for r in historical}:
        raise ValueError("New roles overlap historical trajectories")


def records(folder,cfg,previous):
    m=read_json(folder/"manifest.json")
    if m["status"]!="passed" or m["purpose"]!="identification" or m["schema"]!="round17-capture-v1" or cfg!=m["config"]:
        raise ValueError("Expected complete instrumented identification batch")
    checked(ROOT/"scripts/collect_round17.py",m["collector_sha256"])
    probe=Path(m["probe"])
    checked(probe/"manifest.json",m["probe_sha256"])
    pm=read_json(probe/"manifest.json")
    if pm["purpose"]!="probe" or pm["status"]!="passed" or pm["config"]!=cfg or pm["config_sha256"]!=m["config_sha256"]:
        raise ValueError("Mismatched engineering probe")
    plans={r["id"]:r for r in cfg["plans"]}
    parent=read_json(ROOT/cfg["previous_freeze"]/"freeze.json")
    reference=parent["reference_simulation"]
    result=[];bindings={};probe_ids=set()
    for purpose,groups in [("probe",pm["groups"]),("study",m["groups"])]:
        for group in groups:
            car=group["vehicle"];raw=RAW/group["raw"]
            checked(raw/"manifest.json",group["sha256"])
            batch=verify_capture(raw);suite=batch["suite"]
            for name,sha in batch["code"].items():checked(ROOT/name,sha)
            if (batch["status"]!="passed" or suite["vehicle"]!=cfg["vehicles"][car] or suite["map_hash"]!=reference["map_hash"]
                or suite["route"]!=reference["route"] or suite["versions"]!=reference["versions"]
                or batch["base_config"]["fixed_delta_seconds"]!=previous["model"]["dt"]):
                raise ValueError("Map, route, clock or runtime mismatch: "+str(raw))
            expected_schedule=previous["probe"]["schedule"] if purpose=="probe" else previous["timing_profiles"][group["profile"]]
            if batch["config"]["schedule"]!=expected_schedule:raise ValueError("Wrong fixed-pedal sequence")
            for r in batch["results"]:
                init=r["initialization"];binding=init["vehicle_binding"];clean=r["cleanup"]
                if (r["status"]!="passed" or r["collision_events"] or not clean["success"] or clean["remaining_actor_ids"]
                    or clean["restored_settings"]!=init["original_settings"] or not init["world_reloaded"]
                    or not init["experiment_settings"]["synchronous_mode"] or r["rows"]!=1+round(sum(d for _,d in expected_schedule)/previous["model"]["dt"])
                    or binding["type_id"]!=cfg["vehicles"][car] or digest(binding["intrinsic"])!=binding["physics_sha256"]):
                    raise ValueError("Actor, acquisition length or restoration mismatch: "+r["id"])
                if purpose=="probe":
                    if car in bindings:raise ValueError("Duplicate vehicle probe")
                    bindings[car]=binding["physics_sha256"];probe_ids.add(r["id"])
                    continue
                plan=plans[r["id"]]
                if (r["round17_role"]!=plan["role"] or any(r[k]!=plan[k] for k in ("id","vehicle","timing_profile","seed","launch_throttle","normal_brake"))
                    or r["role"]!=("train" if plan["role"]=="train" else "validation") or binding["physics_sha256"]!=bindings[car]):
                    raise ValueError("Role, vehicle physics or pedal assignment mismatch")
                source=raw/"runs"/r["id"]
                result.append(dict(plan,binding=binding,raw=raw.name,raw_sha256=group["sha256"],rows=r["rows"],
                    steps_sha256=file_digest(source/"steps.csv"),dynamics_sha256=file_digest(source/"dynamics.jsonl"),
                    map=suite["map"],dt=previous["model"]["dt"],schedule_sha256=digest(expected_schedule)))
    if {r["id"] for r in result}!=set(plans) or set(bindings)!=set(cfg["vehicles"]) or probe_ids.intersection(plans):
        raise ValueError("Incomplete or contaminated collection")
    check_unique(result,parent["roles"])
    return result


def baselines(cfg):
    folder=ROOT/cfg["previous_freeze"];opened=ROOT/cfg["opened_round16"]
    checked(folder/"freeze.json",cfg["previous_freeze_sha256"]);checked(opened/"manifest.json",cfg["opened_sha256"])
    manifest=read_json(opened/"manifest.json")
    if manifest["freeze_sha256"]!=cfg["previous_freeze_sha256"] or not manifest["evaluation_complete"]:
        raise ValueError("Incorrect opened baseline")
    for name,sha in manifest["artifacts"].items():checked(opened/"paired"/name,sha)
    _,_,_,models=load_snapshot(folder)
    return models["candidate"]


def load_freeze(folder):
    r=load_sealed(folder/"freeze.json")
    if r["schema"]!="round17-freeze-v1":raise ValueError("Expected a sealed round 17 freeze")
    for k,sha in r["code"].items():checked(ROOT/k,sha)
    for k,sha in r["files"].items():checked(folder/k,sha)
    cfg,previous=config_at(folder/"config.json")
    cap=Path(r["capture"]);checked(cap/"manifest.json",r["capture_sha256"])
    rows=records(cap,cfg,previous)
    if rows!=r["roles"] or [v["id"] for v in rows if v["role"]=="confirmation"]!=r["confirmation"]:
        raise ValueError("Snapshot role/vehicle binding changed")
    weights=read_json(folder/"weights.json")
    for name,fit in weights.items():
        expected=[v["id"] for v in rows if v["role"]=="train" and (name!="A_tesla_only" or v["vehicle"]==cfg["primary"])]
        if fit["training_ids"]!=expected or (name=="B")!=fit["interactions"]:raise ValueError("Training/source mismatch")
    if r["selected"]!=read_json(folder/"selection.json")["selected"]:
        raise ValueError("Selection drift")
    return r,cfg,previous,weights,baselines(cfg)


def models_for(car,binding,weights,baseline,cfg):
    if binding["type_id"]!=cfg["vehicles"][car]:
        raise ValueError("Model requested for a different actor configuration")
    models={k:SharedResponse(w,binding) for k,w in weights.items() if k!="A_tesla_only" or car==cfg["primary"]}
    if car==cfg["primary"]:models["R16"]=baseline
    return models
