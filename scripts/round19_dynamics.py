"""Matched original-source retrace, whole-trip evidence screening, and frozen scoring."""
from collections import defaultdict
import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np

from round19_archive import ROOT, MODEL, checked, deref, finish, link, protocol, receipt, table
from round19_history import HistoryReplay, HistoryResponse, labelled, crosscheck, evidence
from round20_transition import TransitionResponse, collect_examples, fit_examples, leave_trip_out
from round18_archive import frame_for, unique
from round18_models import load_snapshot, verified_capture
from drivedna_offline.personal_driving.phase_dynamics import neighbours, transition_inputs
from drivedna_offline.simulation.common import read_json, write_json


ROUND20_MODEL = MODEL + ["scripts/round20_transition.py", "scripts/round20.py"]


def inputs(capture, purpose, frozen=None):
    cfg=protocol()
    cap=receipt(capture,"capture",True)
    expected=[r for r in cfg["plans"] if (r["role"]=="confirmation")==(purpose=="confirmation")]
    if (cap["purpose"]!=purpose or cap["parent"]!=link(ROOT/cfg["parent"],"freeze.json")
            or [r["plan"] for r in cap["roles"]]!=expected or not cap["probe"]
            or (frozen and cap["freeze"]!=link(frozen))):
        raise ValueError("Wrong acquisition, identities or preregistered whole roles")
    for role,plan in zip(cap["roles"],expected):
        if role["id"]!=plan["id"] or role["role"]!=plan["role"] or Path(role["raw"]).resolve()!=Path(capture).resolve():
            raise ValueError("Role or raw source is inconsistent")
    return cap


def retrace(out, parent, model, cfg, limits):
    r18=read_json(ROOT/cfg["opened"]/"manifest.json")
    opened=verified_capture(Path(r18["capture"]),ROOT/cfg["parent"])
    row=next(r for r in opened if r["id"]=="r18_tesla_01")
    d=frame_for(row);rp=HistoryReplay(model,d,limits["round14_policy"])
    records=defaultdict(list)
    for r in sorted(parent["training"],key=lambda a:a["id"]):
        tr=HistoryReplay(model,frame_for(r),limits["round14_policy"])
        for j in range(1,len(tr.v)-1):
            mode,cell,x=transition_inputs(tr.v[j],tr.a[j],tr.t[j+1],tr.b[j+1],tr.t[j],tr.b[j],
                 tr.prior[j],tr.gear[j],tr.clock[j+1],model.narx["hysteresis_mps"])
            for name in (mode,cell):
                if name in model.cells:
                    records[name].append((r["id"],int(tr.frames[j]),tr.v[j+1]))
    trace=[];nearest=[]
    offset=int(rp.frames[0])
    for case,first,last in (("neutral_start",504,524),("brake_drop",543,544)):
        i=first-offset;end=last-offset
        free={p["state_frame"]:p for p in rp.trajectory(i,end)}
        for j in range(i,end):
            k=j+1; sf=int(rp.frames[j])
            for arm in ("measured_reset","free"):
                if arm=="free" and sf not in free:continue
                p=rp.single(j,True) if arm=="measured_reset" else free[sf]
                v,a=(rp.v[j],rp.a[j]) if arm=="measured_reset" else (p["input_speed"],p["input_acceleration"])
                prev=rp.prior[j] if arm=="measured_reset" or j==i else free[sf-1]["mode"]
                mode,cell,x=transition_inputs(v,a,rp.t[k],rp.b[k],rp.t[j],rp.b[j],prev,p["input_gear"],rp.clock[k],model.narx["hysteresis_mps"])
                key=cell if cell in model.cells else mode
                loc=model.cells[key];ids,dist=neighbours(loc.tree,loc.z,np.array(x)/loc.scale,loc.k,loc.decimals)
                w=1./np.maximum(dist,1e-7)**2
                nearest_val=0.
                for ix,(idx,weight) in enumerate(zip(ids,w/w.sum())):
                    run,frame,actual=records[key][idx]
                    if actual!=loc.y[idx]:raise ValueError("Training indices drifted")
                    nearest_val+=weight*actual
                    nearest.append(dict(case=case,arm=arm,target=int(rp.frames[k]),rank=ix+1,cell=key,training_run=run,
                         training_origin=frame,training_target=frame+1,weight=weight,entry_mps=loc.x[idx,0],next_mps=actual))
                if abs(nearest_val-p["raw"])>1e-10:raise ValueError("Neighbour reconstruction differs")
                trace.append(dict(case=case,arm=arm,origin=sf,target=int(rp.frames[k]),prior=prev,mode=p["mode"],
                    cell=cell,train_rows=len(loc.y),train_runs=len(model.narx["cells"][key]["runs"]),entry_mps=v,
                    entry_a=a,actual_entry_mps=rp.v[j],gear_used=int(p["input_gear"]),gear_read_origin=int(rp.gear[j]),
                    gear_read_target=int(rp.gear[k]),command_t=rp.t[k],command_b=rp.b[k],
                    readback_t=d.actual_throttle.iat[k],readback_b=d.actual_brake.iat[k],raw=p["raw"],
                    adopted=p["speed"],actual=rp.v[k],forward_actual=d.forward_speed_mps.iat[k],outside=p["outside"],reason=p["reason"]))
    table(out/"failure_trace.csv",trace);table(out/"failure_neighbours.csv",nearest)


def scoring(out, roles, models, limits):
    # The older scorer is hash-frozen. Supply the replay implementation to this private
    # module instance while retaining all its original plans, gates and event functions.
    spec=importlib.util.spec_from_file_location("_round19_scoring",ROOT/"scripts/round17_scoring.py")
    scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    scorer.CausalReplay=HistoryReplay
    runs=[(r["id"],frame_for(r)) for r in roles]
    flags,summary=scorer.assess(out/"paired","tesla",runs,models,limits)
    from round18 import add_event_checks
    add_event_checks(out/"paired",flags)
    return flags,summary


def develop(out, capture):
    c=protocol();cap=inputs(capture,"development")
    parent,_,limits,_,base=load_snapshot(ROOT/c["parent"])
    train=parent["training"]+[r for r in cap["roles"] if r["role"]=="train"]
    dev=[r for r in cap["roles"] if r["role"]=="development"]
    unique(parent["training"]+parent["development"]+cap["roles"])
    if Path(out).resolve().parents[1].name == "round20":
        return develop_transitions(out, capture, cap, c, parent, limits, base, train, dev)
    retrace(out,parent,base,c,limits)
    tr=[x for r in train for x in labelled(r,c["study"])]
    hold=[x for r in dev for x in labelled(r,c["study"])]
    studies={}
    for name,data,loo in (("leave_trip_out",tr,True),("development",hold,False)):
        folds,pred=crosscheck(tr,data,c["study"],loo)
        table(out/(name+"_folds.csv"),folds)
        table(out/(name+"_predictions.csv"),pred)
        studies[name]=evidence(folds,c["study"]["minimum_comparable_runs"] if loo else len(dev))
    branches=[k for k in studies["leave_trip_out"] if all(e[k]["supported"] for e in studies.values())]
    models={"R18":base}
    if branches:
        raw=json.dumps(tr,separators=(",",":"),allow_nan=False).encode()
        (out/"history.json.gz").write_bytes(gzip.compress(raw,mtime=0))
        for k in branches:models[k]=HistoryResponse(base,tr,[k],c["study"])
        if len(branches)>1:models["combined"]=HistoryResponse(base,tr,branches,c["study"])
    checks,summary=scoring(out,dev,models,limits)
    selected=None
    original=summary["R18"]
    for name,candidate in summary.items():
        if name=="R18":continue
        affected=branches if name=="combined" else [name]
        ev=["stop" if k=="braking" else "restart" for k in affected]
        if (all(candidate[k]["ontime_complete"]>original[k]["ontime_complete"] for k in ev)
                and candidate["completed"]>original["completed"] and candidate["failed_state_runs"]<=original["failed_state_runs"]
                and all(candidate[k]["false"]<=original[k]["false"] for k in ("hold","full_release","moving_release","partial_release"))
                and all(candidate[k]["ontime_complete"]>=original[k]["ontime_complete"] for k in ("stop","restart"))):
            selected=name
    valid={k:sum(r["signal_valid_frames"][k] for r in cap["roles"] if r["role"]=="train") for k in cap["probe"]["getters"]}
    return finish(out,"development","passed" if selected else "failed",MODEL,study=studies,selected=selected,
        retained_branches=branches,training=train,development=dev,reference=parent["reference"],limits=limits,
        capture=link(capture),parent=link(ROOT/c["parent"],"freeze.json"),native_signals_train=valid,
        reason="development_supported" if selected else "no_development_supported_transition",checks=checks,summary=summary,
        frozen_confirmation_opened=False,solver_holdouts_used_for_fit=False)


def develop_transitions(out, capture, cap, c, parent, limits, base, train, dev):
    study = c["study"]
    k = study["k"]
    minimum = limits["model"]["minimum_runs"]
    examples = collect_examples([(r["id"], frame_for(r)) for r in train], base, limits["round14_policy"])
    weights = fit_examples(examples, k, minimum)
    folds = leave_trip_out(examples, k, minimum, study["braking_min_delta_mps"])
    table(out/"transition_folds.csv", folds)
    branches = []
    for name in ("engagement", "braking"):
        results = [r for r in folds if r["branch"] == name]
        wins = sum(r["joint_improvement"] for r in results)
        if (name in weights and len(results) >= study["minimum_comparable_runs"] and 2*wins > len(results)
                and sum(r["candidate_missed"] for r in results) < sum(r["base_missed"] for r in results)
                and sum(r["candidate_false"] for r in results) <= sum(r["base_false"] for r in results)):
            branches.append(name)
    models = {"R18": base}
    for name in branches:
        models[name] = TransitionResponse(base, weights, [name], k)
    if len(branches) > 1:
        models["combined"] = TransitionResponse(base, weights, branches, k)
    checks, summary = scoring(out, dev, models, limits)
    original = summary["R18"]
    import pandas as pd
    failures = {}
    for filename, keys in (("states", ["run", "mode"]), ("rollouts", ["run", "horizon"])):
        records = pd.read_csv(out/"paired"/(filename+".csv"))
        for name, rows in records.groupby("model"):
            failures.setdefault(name, set()).update((filename, *row) for row in
                 rows.loc[~rows["passed"], keys].itertuples(index=False, name=None))
    selected = None
    for name, current in summary.items():
        if name == "R18":
            continue
        affected = branches if name == "combined" else [name]
        events = ["stop" if label == "braking" else "restart" for label in affected]
        if (all(current[e]["ontime_complete"] > original[e]["ontime_complete"] for e in events)
                and current["completed"] > original["completed"]
                and failures[name] <= failures["R18"]
                and all(not prior or checks[name][key] for key, prior in checks["R18"].items())
                and all(current[e]["ontime_complete"] >= original[e]["ontime_complete"] for e in ("stop", "restart"))
                and all(current[kind]["false"] <= original[kind]["false"] for kind in
                        ("hold", "full_release", "moving_release", "partial_release"))):
            selected = name
    (out/"history.json.gz").write_bytes(gzip.compress(
        json.dumps(weights, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    return finish(out, "development", "passed" if selected else "failed", ROUND20_MODEL, model_family="round20_transitions",
        selected=selected, retained_branches=branches, training=train, development=dev, reference=parent["reference"],
        limits=limits, capture=link(capture), parent=link(ROOT/c["parent"], "freeze.json"),
        checks=checks, summary=summary, frozen_confirmation_opened=False, solver_holdouts_used_for_fit=False)


def freeze(out, development, verification):
    d=receipt(development,"development",True);v=receipt(verification,"numeric_development",True)
    cfg=protocol()
    if (not d["selected"] or v["archive"]!=link(development) or v["python"]!="3.8.10"
            or not v["verified"] or v["selection"]!=d["selected"]):
        raise ValueError("Development choice and independent raw numerical replay required")
    capture=deref(d["capture"])
    cap=inputs(capture,"development")
    routes=read_json(capture/"routes.json")
    if not routes["independent"]:raise ValueError("Missing independently frozen route")
    import shutil
    shutil.copyfile(Path(development)/"history.json.gz",out/"history.json.gz")
    plan=[r for r in cfg["plans"] if r["role"]=="confirmation"]
    sources = ROUND20_MODEL if d.get("model_family") == "round20_transitions" else MODEL
    return finish(out,"freeze","passed",sources,selected=d["selected"],branches=d["retained_branches"],training=d["training"],
        model_family=d.get("model_family"),
        development=link(development),numeric=link(verification),parent=d["parent"],routes=routes,
        physics_sha256=cap["probe"]["physics_sha256"],confirmation_plan=plan,limits=d["limits"],study=cfg["study"])


def frozen_models(folder):
    c=protocol()
    r=receipt(folder,"freeze",True)
    parent,_,limits,_,base=load_snapshot(deref(r["parent"]))
    d=receipt(deref(r["development"]),"development",True)
    n=receipt(deref(r["numeric"]),"numeric_development",True)
    if (r["parent"]!=link(ROOT/c["parent"],"freeze.json") or r["selected"]!=d["selected"]
            or r["training"]!=d["training"] or r["limits"]!=limits or n["archive"]!=r["development"]
            or r["files"]["history.json.gz"]!=d["files"]["history.json.gz"] or r["study"]!=c["study"]
            or r.get("model_family")!=d.get("model_family")):
        raise ValueError("Frozen choice, weights, training or native receipt differ")
    with gzip.open(Path(folder)/"history.json.gz","rt",encoding="utf8") as f:tr=json.load(f)
    branches=r["branches"] if r["selected"]=="combined" else [r["selected"]]
    candidate = (TransitionResponse(base, tr, branches, r["study"]["k"])
                 if r.get("model_family") == "round20_transitions" else HistoryResponse(base,tr,branches,r["study"]))
    return r,limits,{"R18":base,r["selected"]:candidate}


def confirm(out, freeze, capture):
    r,limits,models=frozen_models(freeze);cap=inputs(capture,"confirmation",freeze)
    from datetime import datetime
    if datetime.fromisoformat(r["utc"])>=datetime.fromisoformat(cap["utc"]):
        raise ValueError("Wrong freeze/capture chronology")
    unique(r["training"]+cap["roles"])
    checks,summary=scoring(out,cap["roles"],models,limits)
    flags=checks[r["selected"]]
    status="passed" if all(flags.values()) else "failed" if all(v for k,v in flags.items() if k.endswith("_coverage")) else "insufficient_evidence"
    sources = ROUND20_MODEL if r.get("model_family") == "round20_transitions" else MODEL
    return finish(out,"confirmation",status,sources,selected=r["selected"],checks=checks,summary=summary,roles=cap["roles"],
                  model_family=r.get("model_family"),
                  evaluation_complete=True,freeze=link(freeze),capture=link(capture),physics_sha256=r["physics_sha256"])
