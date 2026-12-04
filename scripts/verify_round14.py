"""Read-only numerical replay of both round 14 models from raw CSV/JSONL, also on Python 3.8."""
import argparse
import csv
from copy import deepcopy
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from verify_round13 import checked
from drivedna_offline.personal_driving.brake_response import BrakeResponseModel
from drivedna_offline.personal_driving.extensions.hybrid import regime
from drivedna_offline.personal_driving.launch_response import LaunchResponse,TargetedRelease,pedal_history
from drivedna_offline.simulation.common import read_json


def csv_rows(path):
    with path.open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream))


def verify(folder):
    result=read_json(folder/"manifest.json")
    frozen=Path(result["freeze"])
    checked(frozen,{"freeze.json":result["freeze_sha256"]})
    receipt=read_json(frozen/"freeze.json")
    checked(ROOT,receipt["code"]);checked(ROOT,receipt["historical_code"])
    checked(frozen,receipt["files"]);checked(folder/"paired",result["artifacts"])
    for directory in (receipt["capture"],receipt["supplement"]):
        directory=Path(directory)
        checked(directory,{"manifest.json":receipt["captures"][directory.name]})
        checked(directory,read_json(directory/"manifest.json")["artifacts"])
    narx,tr,update=[read_json(frozen/file) for file in ("narx.json","transition.json","updates.json")]
    cfg=read_json(frozen/"config.json")
    dt=narx["dt"]
    primary=BrakeResponseModel(narx,tr,update)
    alternate=primary
    if receipt["release_admitted"]:
        adjusted=deepcopy(update)
        adjusted["domains"]["moving/release"]=read_json(frozen/"release.json")
        alternate=TargetedRelease(primary,BrakeResponseModel(narx,tr,adjusted))
    models={"round13":LaunchResponse(primary),"candidate":LaunchResponse(alternate,read_json(frozen/"launch.json") if receipt["launch_admitted"] else None)}
    steps=csv_rows(folder/"paired/steps.csv")
    windows=csv_rows(folder/"paired/windows.csv")
    worst=0.;counts={};planned={};compared=0
    for run in result["runs"]:
        source=Path(receipt["capture"])/"runs"/run
        observed=csv_rows(source/"steps.csv")
        with (source/"dynamics.jsonl").open(encoding="utf8") as f:
            dy=[json.loads(line) for line in f]
        frame=np.array([int(p["frame"]) for p in observed])
        if not np.array_equal(frame,[p["frame"] for p in dy]) or np.any(np.diff(frame)!=1):
            raise ValueError("Noncontiguous raw trace")
        v,t,b=[np.array([float(p[c]) for p in observed]) for c in ("speed_mps","throttle","brake")]
        a=np.r_[np.nan,np.diff(v)/dt]
        gear=[p["actual_gear"] for p in dy]
        clock=pedal_history(t,b,dt,cfg["round14_policy"]["pedal_exposure_s"])
        prior=[None]*len(v);mode=None
        for i in range(1,len(v)-1):
            prior[i]=mode
            mode=regime(v[i],t[i+1],b[i+1],mode,narx["hysteresis_mps"])
        for name,model in models.items():
            sub=[s for s in steps if s["model"]==name and s["run"]==run]
            if [int(s["frame"]) for s in sub]!=frame[2:].tolist():raise ValueError("Missing scored steps")
            for j,row in enumerate(sub,1):
                p=model.step(v[j],a[j],t[j+1],b[j+1],t[j],b[j],prior[j],gear[j],clock[j+1],False)
                delta=max(abs(p[k]-float(row[z])) for k,z in (("speed","prediction"),("raw","raw")))
                if not math.isfinite(delta) or delta>1e-8 or p["rule"]!=row["rule"]:raise ValueError("Single-step mismatch")
                worst=max(worst,delta)
            counts[name]=counts.get(name,0)+len(sub)
            cases=[r for r in windows if r["model"]==name and r["run"]==run]
            expected={(h,j) for h in cfg["rollout"]["horizons_seconds"]
                      for j in range(2,len(v)-round(h/dt),round(cfg["rollout"]["stride_seconds"]/dt))}
            if len(cases)!=len(expected):raise ValueError("Unexpected planned count")
            for row in cases:
                j=int(row["start"])-frame[0]
                expected.remove((float(row["horizon"]),j))
                pv,pa,pm,pg=v[j],a[j],prior[j],gear[j]
                for k in range(j,int(row["end"])-frame[0]):
                    p=model.step(pv,pa,t[k+1],b[k+1],t[k],b[k],pm,pg,clock[k+1],True)
                    compared+=1
                    if p["reason"]:break
                    pv,pa,pm=p["speed"],p["acceleration"],p["mode"]
                    if pg==0 and pv>.05:pg=1
                delta=abs(p["speed"]-float(row["speed"]))
                if not math.isfinite(delta) or delta>1e-8 or int(frame[k+1])!=int(row["target_frame"]) or p["reason"]!=row["reason"]:
                    raise ValueError("Recursive first-failure or final state mismatch")
                worst=max(worst,delta)
            planned[name]=planned.get(name,0)+len(cases)
    return dict(python=sys.version.split()[0],evaluation=folder.name,steps=counts,windows=planned,
                recursive_steps_executed=compared,maximum_difference_mps=worst,tolerance_mps=1e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation",type=Path,required=True)
    print(json.dumps(verify(parser.parse_args().evaluation),indent=2))

