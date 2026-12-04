"""Inspect a single recorded step or recursively replay a planned confirmation window."""
import argparse
from pathlib import Path
from uuid import uuid4

import pandas as pd

from round13 import read_runs
from round15 import load_frozen, capture_roles
from round15_evidence import focus_replay
from verify_round13 import checked
from drivedna_offline.simulation.common import ROOT, read_json


def inspect(args):
    folder = args.evaluation.resolve()
    result = read_json(folder/"manifest.json")
    if result.get("schema") != "round15-confirm-v1":
        raise ValueError("Expected a completed round 15 confirmation")
    frozen = Path(result["freeze"])
    checked(frozen, {"freeze.json": result["freeze_sha256"]})
    checked(folder/"paired", result["artifacts"])
    receipt, cfg, base, models = load_frozen(frozen)
    capture = Path(receipt["capture"])
    checked(capture, {"manifest.json": receipt["capture_sha256"]})
    roles = capture_roles(capture, cfg, receipt["reference_simulation"])
    if roles != receipt["confirmation"] or args.run not in {r["id"] for r in roles}:
        raise ValueError("Run differs from bound confirmation")
    if args.frame is not None:
        steps = pd.read_csv(folder/"paired/steps.csv")
        near = steps[(steps.run==args.run) & steps.frame.between(args.frame-2,args.frame+2)]
        if near[near.frame==args.frame].model.nunique() != len(models):
            raise ValueError("Frame absent from scored steps")
        print(near[["frame","model","mode","v","a","actual_gear_previous","throttle","brake","raw",
                    "prediction","actual","error","rule","outside"]].to_string(index=False))
        return
    runs = read_runs(roles, lambda row: row["id"]==args.run, base.narx["dt"])
    if args.start is not None:
        if args.horizon is None:
            raise ValueError("Planned starts require --horizon")
        case = (args.run,"rollout",args.start,args.horizon)
    else:
        case = (args.run,args.kind,args.event_frame,None)
    output = args.output or ROOT/"reports/round15"/("inspect_"+uuid4().hex[:12])
    focus_replay(output,runs,models,cfg,folder/"paired",[case])
    print(output.resolve())
    print(pd.read_csv(output/"first_failures.csv")[["model","start","first_divergence_frame","first_free_failure_step",
          "first_free_failure_frame","free_reason","free_bounds","observed_at_free_failure"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--run", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--start", type=int)
    source.add_argument("--event-frame", type=int)
    source.add_argument("--frame", type=int)
    parser.add_argument("--kind", choices=("stop","restart"), default="stop")
    parser.add_argument("--horizon", type=float, choices=(1,3))
    parser.add_argument("--output", type=Path)
    inspect(parser.parse_args())

