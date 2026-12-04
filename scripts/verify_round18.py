"""Replay original decimal CSV and JSONL on the CARLA interpreter, including release gates."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

from round18_archive import ROOT, RAW, checked, new_dir, sources
from round18_models import BOUND, capture_roles, load_snapshot, phase_weights
from verify_round15 import group_rows, replay
from drivedna_offline.personal_driving.extensions.hybrid import MODES, regime
from drivedna_offline.personal_driving.launch_response import CausalReplay, pedal_history
from drivedna_offline.personal_driving.phase_dynamics import PhaseDynamics, stable_baseline
from drivedna_offline.round5.common import load_sealed, seal
from drivedna_offline.simulation.common import file_digest, read_json, write_json


class NativeReplay(CausalReplay):
    def __init__(self, model, source, cfg):
        self.model=model
        with (source/"steps.csv").open(encoding="utf8",newline="") as f:raw=list(csv.DictReader(f))
        with (source/"dynamics.jsonl").open(encoding="utf8") as f:dyn=[json.loads(line) for line in f]
        self.frames=np.asarray([int(r["frame"]) for r in raw])
        if list(self.frames)!=[r["frame"] for r in dyn]:raise ValueError("Source frame grid mismatch")
        self.v,self.t,self.b=[np.array([float(r[k]) for r in raw]) for k in ("speed_mps","throttle","brake")]
        self.gear=[r["actual_gear"] for r in dyn]
        self.a=np.r_[np.nan,np.diff(self.v)/model.narx["dt"]]
        self.clock=pedal_history(self.t,self.b,model.narx["dt"],cfg["round14_policy"]["pedal_exposure_s"])
        self.prior=[None]*len(raw)
        for i in range(1,len(raw)-1):
            self.prior[i+1]=regime(self.v[i],self.t[i+1],self.b[i+1],self.prior[i],model.narx["hysteresis_mps"])


def require(test, detail):
    if not test:raise ValueError(detail)


def truth(value):
    if value not in ("True","False"):raise ValueError("Invalid boolean column")
    return value=="True"


def consecutive(values, predicate, n):
    flags=[predicate(v) for v in values]
    return any(all(flags[i:i+n]) for i in range(len(flags)-n+1))


def run_checks(rep, tables, cfg, model_name):
    limits=cfg["model"];roll=cfg["rollout"];sp=cfg["stop_evaluation"]
    origin=rep.frames[0]; counts=defaultdict(list); dt=limits["dt"]
    for i in range(1,len(rep.v)-1):
        p=rep.single(i);counts[p["mode"]].append(p["speed"]-rep.v[i+1])
    state_pass={}
    for row in tables["states"]:
        err=np.array(counts.pop(row["mode"]))
        rmse=float(np.sqrt(np.mean(err**2)));peak=float(np.max(np.abs(err)))
        require(np.allclose([rmse,peak],[float(row["rmse"]),float(row["peak"])],rtol=0,atol=1e-8),"State errors changed")
        ok=rmse<=limits["max_validation_rmse_mps"] and peak<=limits["max_validation_peak_mps"]
        require(ok==truth(row["passed"]) and len(err)==int(row["samples"]),"State decision changed")
        state_pass[row["mode"]]=(ok,len(err))
    require(not counts,"Unaccounted state")
    rollout_pass=[]
    for row in tables["rollouts"]:
        steps=round(float(row["horizon"])/dt);stride=round(roll["stride_seconds"]/dt)
        errors=[];done=0;planned=0
        for i in range(2,len(rep.v)-steps,stride):
            seq=rep.trajectory(i,i+steps);planned+=1
            if not seq[-1]["reason"]:
                done+=1;errors.extend(p["speed"]-p["actual_target_speed"] for p in seq)
        require(planned==int(row["planned"]) and done==int(row["completed"]),"Window denominator changed")
        ok=False
        if errors:
            rmse=float(np.sqrt(np.mean(np.square(errors))));peak=max(abs(v) for v in errors)
            require(np.allclose([rmse,peak],[float(row["rmse"]),float(row["peak"])],rtol=0,atol=1e-8),"Recursive errors changed")
            ok=(done>=roll["minimum_windows_per_run"] and done/planned>=roll["minimum_supported_fraction"] and
                rmse<=roll["max_rmse_mps"] and peak<=roll["max_peak_mps"])
        require(ok==truth(row["passed"]),"Per-run/horizon decision changed");rollout_pass.append(ok)
    z,n=sp["near_zero_mps"],sp["consecutive_frames"]
    events={"stop":[],"restart":[]}
    real_stops={int(rep.frames[i]) for i in range(1,len(rep.v)-n+1) if rep.v[i-1]>z and max(rep.v[i:i+n])<=z and rep.b[i]>.01}
    real_restarts={int(rep.frames[i]) for i in range(n,len(rep.v)-n+1) if max(rep.v[i-n:i])<=z and min(rep.v[i:i+n])>z}
    for row in tables["events"]:
        start,end,actual=[int(row[k])-origin for k in ("start","end","actual_frame")]
        seq=rep.trajectory(start,end); stop=row["kind"]=="stop"
        speeds=[rep.v[start]]+[p["speed"] for p in seq if not p["reason"]]
        flags=[v<=z if stop else v>z for v in speeds]
        first=next((i for i in range(1,len(flags)-n+1) if not flags[i-1] and all(flags[i:i+n])),None)
        predicted=None if first is None else int(rep.frames[start+first])
        recorded=int(float(row["predicted_frame"])) if row["predicted_frame"] else None
        complete=not seq[-1]["reason"]
        require(predicted==recorded and complete==truth(row["complete"]) and seq[-1]["reason"]==row["terminal_reason"],"Event timing or termination changed")
        (real_stops if stop else real_restarts).remove(int(rep.frames[actual]))
        timely=(predicted is not None and abs(predicted-rep.frames[actual])<=sp["max_abs_timing_frames"] and
                start<=actual-sp["lookback_frames"] and end>=actual+sp["lookahead_frames"])
        err=rep.single(actual-1)["speed"]-rep.v[actual]
        ok=timely and (not stop or abs(err)<=limits["max_validation_peak_mps"])
        require(ok==truth(row["passed"]),"Event gate changed")
        events[row["kind"]].append((ok,complete,timely,bool(stop and rep.v[actual-1]>=sp["fast_entry_mps"])))
    require(not real_stops and not real_restarts,"Missing real event")
    controls=defaultdict(list)
    for key in ("holds","stationary_release","controls"):
        for row in tables[key]:
            start,end=[int(row[k])-origin for k in ("start","end")]
            path=rep.trajectory(start,end)
            valid=[p for p in path if not p["reason"]];abort=path[-1]["reason"]
            require(abort==row["abort"],"Control termination changed")
            pred=[p["speed"] for p in valid]
            if key=="holds":
                false=any(v>z for v in pred);required=True
            elif key=="stationary_release":
                false=consecutive(pred,lambda v:v>.05,n)
                required=(end-start>=cfg["round14_policy"]["release_control_minimum_frames"] and max(rep.v[start+1:end+1])<=z)
                require(required==truth(row["eligible"]) and false==truth(row["false_launch"]),"Stationary release changed")
            else:
                required=truth(row["eligible"])
                false=any(p["mode"]=="hold" or p["rule"]=="brake_to_rest" for p in valid) or consecutive(pred,lambda v:v<=z,n)
                require(false==truth(row["false_stop"]),"Moving release changed")
            require(truth(row["passed"])==(required and not false and not abort),"Control gate changed")
            if required:
                controls[key].append(not false and not abort)
                if key=="stationary_release" and abs(rep.b[start]-1.)<=1e-6:controls["full_release"].append(not false and not abort)
    return state_pass,rollout_pass,events,controls


def aggregate(data, model, cfg, expected):
    limits=cfg["model"];sp=cfg["stop_evaluation"]
    flags={}
    for mode in MODES:
        fit=model.narx["modes"][mode];states=[s[0][mode] for s in data if mode in s[0]]
        flags[mode+"_coverage"]=(fit["checks"]["rank"] and fit["checks"]["solver"] and min(fit["train_samples"],sum(s[1] for s in states))>=limits["minimum_samples"]
                                 and min(fit["train_runs"],len(states))>=limits["minimum_runs"])
        flags[mode+"_single"]=bool(states) and all(s[0] for s in states)
    flags["recursive"]=all(ok for s in data for ok in s[1])
    flags["special_coverage"]=(sum(any(e[3] for e in s[2]["stop"]) for s in data)>=sp["minimum_event_runs"]
                            and sum(bool(s[3]["controls"]) for s in data)>=sp["min_control_runs"])
    for name in ("stop","restart"):
        events=[e for s in data for e in s[2][name]]
        flags["stop_timing_and_error" if name=="stop" else "restart"]=bool(events) and all(e[0] for e in events)
        flags[name+"_complete_and_ontime"]=bool(events) and all(e[0] and e[1] for e in events)
    for key,flag in (("holds","hold"),("controls","moving_controls"),("stationary_release","stationary_release"),("full_release","full_release")):
        rows=[v for s in data for v in s[3][key]]
        flags[flag]=bool(rows) and all(rows)
        if key in ("stationary_release","full_release"):
            flags[flag+"_coverage"]=sum(bool(s[3][key]) for s in data)>=cfg["round14_policy"]["minimum_release_control_runs"]
    require(flags==expected,"Recomputed gate disagreement: "+str({k:(v,expected.get(k)) for k,v in flags.items() if expected.get(k)!=v}))
    return flags


def verify(out, folder, development):
    artifact="manifest.json"
    receipt=load_sealed(folder/artifact)
    for name,sha in receipt["files"].items():checked(folder/name,sha)
    if development:
        require(receipt["schema"]=="round18-development-v1","Wrong development result")
        cfg,limits,_,tr,rows,base=sources()
        require(receipt["training"]==tr and receipt["development"]==rows,"Development role changed")
        for key in BOUND:checked(ROOT/key,receipt["code"][key])
        models={"R16":base,"precision":stable_baseline(base,cfg["fit"]["tie_decimals"]),"phase":PhaseDynamics(phase_weights(folder/"phase.json.gz"))}
        gates=read_json(folder/"selection.json")["checks"]
    else:
        require(receipt["schema"]=="round18-confirm-v1" and receipt["evaluation_complete"],"Invalid evaluation")
        frozen=Path(receipt["freeze"]);cap=Path(receipt["capture"])
        checked(frozen/"freeze.json",receipt["freeze_sha256"]);checked(cap/"manifest.json",receipt["capture_sha256"])
        r,cfg,limits,base,candidate=load_snapshot(frozen)
        rows=capture_roles(cap,frozen,r,cfg,limits,"confirmation")
        require(receipt["roles"]==rows and r["selected"]==receipt["selected"],"Incorrect confirmation or model")
        models={"R16":base,r["selected"]:candidate};gates=receipt["checks"]
    require(set(models)==set(gates),"Incorrect model set")
    loc=folder/"paired"
    singles=group_rows(loc/"steps.csv");windows=group_rows(loc/"windows.csv")
    tables={k:group_rows(loc/(k+".csv")) for k in ("states","rollouts","events","holds","stationary_release","controls")}
    counts={label:dict(singles=0,windows=0,recursive_steps=0,max_delta_mps=0.) for label in models}
    parts=defaultdict(list)
    for row in rows:
        run=row["id"];source=RAW/row["raw"]/"runs"/run
        replay(source,run,models,limits,singles,windows,counts)
        for name,model in models.items():
            local={k:g.pop((run,name),[]) for k,g in tables.items()}
            parts[name].append(run_checks(NativeReplay(model,source,limits),local,limits,name))
    require(not singles and not windows and not any(tables.values()),"Unaccounted scores")
    checked_gates={m:aggregate(parts[m],models[m],limits,gates[m]) for m in models}
    status=None
    if not development:
        flags=checked_gates[receipt["selected"]]
        status="passed" if all(flags.values()) else "failed" if all(v for k,v in flags.items() if k.endswith("_coverage")) else "insufficient_evidence"
        require(status==receipt["status"],"Release outcome differs")
    result=dict(kind="raw_numeric_development" if development else "raw_numeric_confirmation",status="passed",python=sys.version.split()[0],
                archive_sha256=file_digest(folder/artifact),archive=str(folder.resolve()),verified_models=list(models),replayed=counts,
                outcome=status,gates=checked_gates,absolute_tolerance_mps=1e-8)
    write_json(out/"manifest.json",seal(result));print(json.dumps(counts,indent=2),"dynamics decision",status,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--development",type=Path);g.add_argument("--evaluation",type=Path)
    a=p.parse_args();verify(new_dir("numeric"),a.development or a.evaluation,bool(a.development))
