"""Replay the three frozen models from raw confirmation telemetry (also on Python 3.8)."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from drivedna_offline.simulation.common import file_digest, read_json
from drivedna_offline.personal_driving.brake_response import BrakeResponseModel
from drivedna_offline.personal_driving.stop_transition import StopModel


def checked(folder,mapping):
    for name,expected in mapping.items():
        if file_digest(folder/name)!=expected:
            raise ValueError("Digest mismatch: "+str(folder/name))


def verify(out):
    result=read_json(out/"manifest.json")
    frozen=Path(result["freeze"])
    checked(frozen,{"freeze.json":result["freeze_sha256"]})
    receipt=read_json(frozen/"freeze.json")
    checked(ROOT,receipt["code"])
    checked(frozen,receipt["files"])
    checked(frozen,receipt["development_files"])
    checked(out/"paired",result["artifacts"])
    cap=Path(receipt["capture"])
    checked(cap,{"manifest.json":result["capture_sha256"]})
    checked(cap,read_json(cap/"manifest.json")["artifacts"])
    base,transition,updates=[read_json(frozen/name) for name in ("narx.json","transition.json","updates.json")]
    models=dict(baseline=StopModel(base),round12=StopModel(base,transition),
                candidate=BrakeResponseModel(base,transition,updates))
    counts={k:0 for k in models}
    residual_rules=0
    scores={}
    with (out/"paired/steps.csv").open(encoding="utf8",newline="") as f:
        for row in csv.DictReader(f):
            key=(row["run"],row["model"],int(row["frame"]))
            if key in scores:
                raise ValueError("Duplicate scored step")
            scores[key]=row
    worst=0.
    for run in result["runs"]:
        with (cap/"runs"/run/"steps.csv").open(encoding="utf8",newline="") as f:
            raw=list(csv.DictReader(f))
        for label,model in models.items():
            mode=None
            for i in range(2,len(raw)):
                state,cmd=raw[i-1],raw[i]
                v=float(state["speed_mps"])
                a=(v-float(raw[i-2]["speed_mps"]))/base["dt"]
                pedals=[float(r[k]) for r in (cmd,state) for k in ("throttle","brake")]
                prediction=model.step(v,a,*pedals,mode,enforce_support=False)
                key=(run,label,int(cmd["frame"]))
                row=scores.pop(key)
                if (prediction["rule"],prediction["mode"])!=(row["rule"],row["mode"]):
                    raise ValueError("Rule/state mismatch: "+str(key))
                mode=prediction["mode"]
                for archived,field in (("prediction","speed"),("raw","raw")):
                    delta=abs(float(row[archived])-prediction[field])
                    if not math.isfinite(delta) or delta>1e-8:
                        raise ValueError("Numerical mismatch: "+str(key))
                    worst=max(worst,delta)
                counts[label]+=1
                residual_rules+=int(label=="candidate" and prediction["rule"]=="moving_brake_residual")
    if scores:
        raise ValueError("Extraneous scored steps")
    return dict(python=sys.version.split()[0],source=out.name,counts=counts,
                residual_rule_steps=residual_rules,max_abs_difference_mps=worst,tolerance_mps=1e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation",type=Path,required=True)
    print(json.dumps(verify(parser.parse_args().evaluation),indent=2))

