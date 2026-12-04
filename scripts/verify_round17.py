"""Python 3.8 raw-frame numerical replay; no fit, pandas or simulator required."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from round17_archive import RAW,checked,load_freeze,models_for
from verify_round15 import group_rows,replay
from drivedna_offline.round5.common import load_sealed


def verify(folder):
    result=load_sealed(folder/"manifest.json")
    if result["schema"]!="round17-confirm-v1" or not result["evaluation_complete"]:raise ValueError("Incomplete confirmation")
    for name,sha in result["files"].items():checked(folder/name,sha)
    frozen=Path(result["freeze"]);checked(frozen/"freeze.json",result["freeze_sha256"])
    r,cfg,limits,weights,baseline=load_freeze(frozen)
    if r["confirmation"]!=result["confirmation"]:raise ValueError("Mismatched independent roles")
    counts={}
    for car,s in result["vehicles"].items():
        entries=[e for e in r["roles"] if e["role"]=="confirmation" and e["vehicle"]==car]
        if not entries or s["physics_sha256"]!=entries[0]["binding"]["physics_sha256"] or s["selected"]!=r["selected"].get(car):
            raise ValueError("Evaluation bound to another configuration")
        models=models_for(car,entries[0]["binding"],weights,baseline,cfg)
        if set(models)!=set(s["checks"]):raise ValueError("Wrong model set")
        singles=group_rows(folder/car/"steps.csv");windows=group_rows(folder/car/"windows.csv")
        stats={name:dict(singles=0,windows=0,recursive_steps=0,max_delta_mps=0.) for name in models}
        for entry in entries:
            source=RAW/entry["raw"]/"runs"/entry["id"]
            replay(source,entry["id"],models,limits,singles,windows,stats)
        if singles or windows:raise ValueError("Unaccounted rows")
        counts[car]=stats
    return dict(python=sys.version.split()[0],freeze=frozen.name,confirmation=folder.name,absolute_tolerance_mps=1e-8,models=counts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation",type=Path,required=True)
    print(json.dumps(verify(p.parse_args().evaluation),indent=2))
