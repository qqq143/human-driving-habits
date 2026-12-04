"""Independent Python 3.8 numerical replay of every sealed single step and planned window."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from round16_archive import load_snapshot
from verify_round13 import checked
from verify_round15 import group_rows, replay
from drivedna_offline.personal_driving.low_speed.receipts import verify_capture
from drivedna_offline.simulation.common import read_json


def verify(evaluation):
    result=read_json(evaluation/"manifest.json")
    if result.get("schema")!="round16-confirm-v1" or not result.get("evaluation_complete"):
        raise ValueError("No complete round 16 confirmation")
    frozen=Path(result["freeze"])
    checked(frozen,{"freeze.json":result["freeze_sha256"]})
    checked(evaluation,{"report.md":result["report_sha256"],"summary.json":result["summary_sha256"]})
    checked(evaluation/"paired",result["artifacts"])
    receipt,cfg,_,models=load_snapshot(frozen)
    if result["model_ids"]!=dict(round14=receipt["round14_sha256"],round15=receipt["parent_sha256"],candidate=result["freeze_sha256"]):
        raise ValueError("Model IDs disagree with the snapshot")
    cap=Path(receipt["capture"])
    checked(cap,{"manifest.json":receipt["capture_sha256"]})
    manifest=read_json(cap/"manifest.json")
    if manifest["purpose"]!="identification" or manifest["status"]!="passed" or manifest["config"]!=cfg:
        raise ValueError("Mismatched fixed-pedal acquisition")
    raw_runs={}
    for group in manifest["groups"]:
        raw=ROOT/"reports/low_speed"/group["capture"]
        checked(raw,{"manifest.json":group["manifest_sha256"]})
        batch=verify_capture(raw)
        for record in batch["results"]:
            if record["role"]=="validation":
                run=record["id"]
                if run in raw_runs or record["status"]!="passed":
                    raise ValueError("Repeated or incomplete raw confirmation")
                raw_runs[run]=raw/"runs"/run
    plans={r["id"] for r in cfg["plans"] if r["role"]=="validation"}
    if (set(raw_runs)!=plans or set(result["runs"])!=plans or receipt["confirmation"]!=result["confirmation"]
            or {r["id"] for r in receipt["confirmation"]}!=plans or plans.intersection(receipt["training"])):
        raise ValueError("Independent split mismatch")
    rows=group_rows(evaluation/"paired/steps.csv")
    windows=group_rows(evaluation/"paired/windows.csv")
    counts={k:dict(singles=0,windows=0,recursive_steps=0,max_delta_mps=0.) for k in models}
    for entry in receipt["confirmation"]:
        run=entry["id"]
        source=raw_runs[run]
        if source.parents[1].name!=entry["capture"]:
            raise ValueError("Run originates from an unbound capture")
        checked(source,{"steps.csv":entry["steps_sha256"]})
        replay(source,run,models,cfg,rows,windows,counts)
    if rows or windows:
        raise ValueError("Unaccounted scored rows")
    return dict(python=sys.version.split()[0],confirmation=evaluation.name,status=result["status"],
                components=receipt["components"],runs=len(raw_runs),tolerance_mps=1e-8,replay=counts)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation",type=Path,required=True)
    print(json.dumps(verify(parser.parse_args().evaluation),indent=2))

