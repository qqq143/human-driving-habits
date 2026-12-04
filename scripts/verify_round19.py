"""Independent Python 3.8 reread of original decimal records and frozen R19 scores."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from round19_archive import ROOT, MODEL, checked, deref, finish, link, new_stage, protocol, receipt
from round18_archive import RAW
from round18_models import load_snapshot
from round19_history import HistoryResponse, HistoryReplay, labelled, crosscheck, evidence
from round20_transition import TransitionResponse, collect_examples, fit_examples, leave_trip_out
from verify_round15 import group_rows
from verify_round18 import NativeReplay, aggregate, require, run_checks


class NativeHistory(HistoryReplay, NativeReplay):
    __init__=NativeReplay.__init__


def numeric(out,folder,development):
    if sys.version_info[:3]!=(3,8,10):raise ValueError("Use the CARLA Python 3.8.10 interpreter")
    cfg=protocol();d=receipt(folder,"development" if development else "confirmation")
    parent,_,limits,_,base=load_snapshot(ROOT/cfg["parent"])
    if development and d.get("model_family") == "round20_transitions":
        rows=d["development"];models={"R18":base}
        training_sources=[]
        for r in d["training"]:
            source=RAW/r["raw"]/"runs"/r["id"]
            checked(source/"steps.csv",r["steps_sha256"])
            checked(source/"dynamics.jsonl",r["dynamics_sha256"])
            training_sources.append((r["id"],source))
        study=cfg["study"];k=study["k"];minimum=limits["model"]["minimum_runs"]
        examples=collect_examples(training_sources,base,limits,NativeHistory)
        weights=fit_examples(examples,k,minimum)
        with gzip.open(folder/"history.json.gz","rt",encoding="utf-8") as f:
            frozen=json.load(f)
        require(weights.keys()==frozen.keys(),"Native transition branches differ")
        for branch in frozen:
            require(weights[branch].keys()==frozen[branch].keys(),"Native transition labels differ")
            for side,recorded in frozen[branch].items():
                rebuilt=weights[branch][side]
                require(len(rebuilt)==len(recorded),"Native transition row count differs")
                for rr,nr in zip(recorded,rebuilt):
                    require(all(rr[k]==nr[k] for k in ("run","event","driven")) and
                            np.allclose(rr["x"],nr["x"],rtol=0,atol=1e-12) and
                            all(abs(rr[k]-nr[k])<=1e-12 for k in ("speed","baseline")),
                            "Native raw transition weight differs")
        folds=leave_trip_out(examples,k,minimum,study["braking_min_delta_mps"])
        with (folder/"transition_folds.csv").open(encoding="utf-8",newline="") as f:
            prior=list(csv.DictReader(f))
        require(len(folds)==len(prior),"Transition fold count differs")
        for recorded, computed in zip(prior,folds):
            for field,value in computed.items():
                same=(abs(float(recorded[field])-value)<1e-8 if isinstance(value,float) else
                      recorded[field]==str(value))
                require(same,"Transition fold disagreement: "+field)
        for name in d["checks"]:
            if name!="R18":
                branches=d["retained_branches"] if name=="combined" else [name]
                models[name]=TransitionResponse(base,weights,branches,k)
    elif development:
        rows=d["development"];models={"R18":base}
        train=[x for r in d["training"] for x in labelled(r,cfg["study"])]
        for key,labels,loo in (("leave_trip_out",train,True),("development",[x for r in rows for x in labelled(r,cfg["study"])],False)):
            folds,_=crosscheck(train,labels,cfg["study"],loo)
            result=evidence(folds,cfg["study"]["minimum_comparable_runs"] if loo else len(rows))
            require(result==d["study"][key],"Native raw observable gate differs")
            with (folder/(key+"_folds.csv")).open(encoding="utf8",newline="") as stream:recorded=list(csv.DictReader(stream))
            require(len(recorded)==len(folds),"Fold count differs")
            for a,b in zip(recorded,folds):
                for k,val in b.items():
                    if val is None:require(a[k]=="","Missing fold value")
                    elif isinstance(val,(int,float)):require(abs(float(a[k])-val)<1e-8,"Fold statistic differs: "+k)
                    else:require(a[k]==val,"Wrong fold identity")
        for name in d["checks"]:
            if name!="R18":
                models[name]=HistoryResponse(base,train,d["retained_branches"] if name=="combined" else [name],cfg["study"])
    else:
        from round19_dynamics import frozen_models, inputs
        freeze=deref(d["freeze"]);_,limits,models=frozen_models(freeze)
        rows=inputs(deref(d["capture"]),"confirmation",freeze)["roles"]
        require(rows==d["roles"] and d["evaluation_complete"],"Wrong evaluation cohort")
    names=("steps","windows","states","rollouts","events","holds","controls","stationary_release")
    tables={n:group_rows(folder/"paired"/(n+".csv")) for n in names}
    parts=defaultdict(list);counts=defaultdict(lambda:dict(singles=0,windows=0,recursive_steps=0,max_delta_mps=0.))
    for row in rows:
        for name,model in models.items():
            source=RAW/row["raw"]/"runs"/row["id"];rep=NativeHistory(model,source,limits)
            key=(row["id"],name);cnt=counts[name]
            steps=tables["steps"].pop(key)
            require([int(s["frame"]) for s in steps]==list(rep.frames[2:]),"Raw single frame list differs")
            for j,s in enumerate(steps,1):
                p=rep.single(j);delta=max(abs(p["speed"]-float(s["prediction"])),abs(p["raw"]-float(s["raw"])))
                require(delta<=1e-8 and p["rule"]==s["rule"] and p["mode"]==s["mode"] and p["outside"]==s["outside"],"Single prediction differs")
                cnt["singles"]+=1;cnt["max_delta_mps"]=max(cnt["max_delta_mps"],delta)
            pending={(float(h),j) for h in limits["rollout"]["horizons_seconds"] for j in
                     range(2,len(rep.v)-round(h/.05),round(limits["rollout"]["stride_seconds"]/.05))}
            for w in tables["windows"].pop(key):
                start=int(w["start"])-rep.frames[0];h=float(w["horizon"]);pending.remove((h,start))
                seq=rep.trajectory(start,start+round(h/.05));last=seq[-1]
                step=int(float(w["first_failure_step"])) if w["first_failure_step"] else None
                delta=abs(last["speed"]-float(w["speed"]))
                require(delta<=1e-8 and int(w["target_frame"])==last["target_frame"]
                        and step==(len(seq) if last["reason"] else None)
                        and all(last[k]==w[k] for k in ("rule","mode","outside","reason")),"Recursive decision differs")
                cnt["windows"]+=1;cnt["recursive_steps"]+=len(seq);cnt["max_delta_mps"]=max(cnt["max_delta_mps"],delta)
            require(not pending,"Incomplete planned denominator")
            local={k:tables[k].pop(key,[]) for k in names[2:]}
            parts[name].append(run_checks(rep,local,limits,name))
    require(not any(tables.values()),"Unclaimed evaluation records")
    flags={name:aggregate(parts[name],model,limits,d["checks"][name]) for name,model in models.items()}
    if not development:require((d["status"]=="passed")==all(flags[d["selected"]].values()),"Dynamics gate differs")
    sources = MODEL
    if d.get("model_family") == "round20_transitions":
        from round19_dynamics import ROUND20_MODEL
        sources = ROUND20_MODEL
    return finish(out,"numeric_development" if development else "numeric_confirmation","passed",sources,verified=True,
                  python=sys.version.split()[0],selection=d["selected"],counts=dict(counts),gates=flags,archive=link(folder),outcome=d["status"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--development",type=Path);g.add_argument("--evaluation",type=Path)
    a=p.parse_args();path=a.development or a.evaluation
    out=new_stage("numeric",[path])
    try:
        raise SystemExit(numeric(out,path,bool(a.development)))
    except (Exception,KeyboardInterrupt) as exc:
        finish(out,"numeric","interrupted",error=str(exc))
        raise
