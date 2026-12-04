"""Compare teacher-forced and recursive states on a specific archived confirmation window."""
import argparse
from pathlib import Path

import pandas as pd

from audit_round12 import load_run
from round14 import opened_models
from round14_scoring import trace_event
from verify_round13 import checked
from drivedna_offline.personal_driving.launch_response import CausalReplay
from drivedna_offline.simulation.common import read_json


def inspect(folder,run,start=None,horizon=None,event_frame=None,kind="stop"):
    result=read_json(folder/"manifest.json")
    frozen=Path(result["freeze"])
    checked(frozen,{"freeze.json":result["freeze_sha256"]})
    receipt=read_json(frozen/"freeze.json")
    checked(frozen,receipt["files"])
    checked(Path(__file__).resolve().parents[1],{**receipt["code"],**receipt["historical_code"]})
    checked(folder/"paired",result["artifacts"])
    if run not in result["runs"]:
        raise ValueError("Unknown confirmation run")
    cap=Path(receipt["capture"])
    checked(cap,{"manifest.json":receipt["captures"][cap.name]})
    checked(cap,read_json(cap/"manifest.json")["artifacts"])
    cfg=read_json(frozen/"config.json")
    d=load_run(cap,run)
    _,models=opened_models(frozen,receipt)
    if event_frame is None:
        if horizon is None:
            raise ValueError("A planned-window start requires --horizon")
        planned=pd.read_csv(folder/"paired/windows.csv").fillna({"reason":""})
        group=planned[(planned.run==run)&(planned.start==start)&(planned.horizon==horizon)]
        kind="rollout"
    else:
        events=pd.read_csv(folder/"paired/events.csv").fillna({"terminal_reason":""})
        group=events[(events.run==run)&(events.kind==kind)&(events.actual_frame==event_frame)]
    if len(group)!=len(models):
        raise ValueError("No matching planned window")
    summaries=[];rows=[]
    for ref in group.itertuples():
        replay=CausalReplay(models[ref.model],d,cfg["round14_policy"])
        first=int(ref.start-d.frame.iloc[0]);last=int(ref.end-d.frame.iloc[0])
        path=replay.trajectory(first,last)
        terminal=ref.reason if event_frame is None else ref.terminal_reason
        if path[-1]["reason"]!=terminal or (event_frame is None and path[-1]["target_frame"]!=ref.target_frame):
            raise ValueError("Reported terminal frame differs from independent replay")
        s,details=trace_event(replay,run,kind,first,last,path,d,cfg["round14_policy"])
        summaries.append(dict(model=ref.model,run=run,start=ref.start,horizon=horizon,event_frame=event_frame,**s))
        rows.extend(dict(**item,model=ref.model) for item in details)
    return pd.DataFrame(summaries),pd.DataFrame(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation",type=Path,required=True)
    parser.add_argument("--run",required=True)
    target=parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--start",type=int)
    target.add_argument("--event-frame",type=int)
    parser.add_argument("--kind",choices=["stop","restart"],default="stop")
    parser.add_argument("--horizon",type=float)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    summary,trace=inspect(args.evaluation,args.run,args.start,args.horizon,args.event_frame,args.kind)
    if args.output:
        args.output.mkdir(parents=True,exist_ok=False)
        summary.to_csv(args.output/"summary.csv",index=False)
        trace.to_csv(args.output/"steps.csv",index=False)
    print(summary[["model","run","start","first_free_failure_step","first_free_failure_frame","free_reason","free_bounds","observed_at_free_failure"]].to_string(index=False))

