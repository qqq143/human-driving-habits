"""Audit the predeclared feature screen on every applicable origin, including
still-moving frames immediately BEFORE a real stop. This does not select a model."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from round19_archive import MODEL, finish, link, new_stage, protocol, receipt, table
from round19_history import Nearest, branch, labelled, samples, vector


def audit(out, development):
    record=receipt(development,"development");cfg=protocol()["study"]
    train=record["training"];dev=record["development"]
    training=[x for row in train for x in labelled(row,cfg)]
    results=[]; examples=[]
    for row in train+dev:
        role=row["role"];name=row["id"]
        frames,motion,commands=samples(row,with_commands=True)
        speeds=np.array([r[0] for r in motion]);z=cfg["engagement_min_mps"]
        stops={k for k in range(1,len(speeds)-2) if speeds[k-1]>z and max(speeds[k:k+3])<=z}
        engines={}
        for kind in ("braking","engagement"):
            other=[r for r in training if r["kind"]==kind and r["run"]!=name]
            for label,size in (("instant",8),("history",20)):engines[kind,label]=Nearest(other,size,cfg["k"])
        age=0;stats=defaultdict(list)
        for j in range(len(speeds)-6):
            k=j+1;t,b=commands[k];v=speeds[j];truth=speeds[k]
            age=age+1 if t>.01 and b<=.01 else 0
            kind=branch(v,t,b)
            if j<8 or not kind:continue
            if kind=="braking":
                target=v-truth>=cfg["braking_min_delta_mps"] and (k in stops or k+1 in stops)
                group=("target" if target else "moving_with_stop_in_next_five" if truth>z and min(speeds[k+1:k+6])<=z
                       else "other")
            else:
                target=min(speeds[k:k+3])>z;group="target" if target else "still_waiting_or_transient"
            x=vector(motion[j-8:j+1],t,b,age,cfg["history_frames"])
            for label in ("instant","history"):
                y,p=engines[kind,label].predict(x);alert=p>=cfg["decision_probability"]
                stats[kind,label,group].append((target,alert,y-truth))
                if alert and not target:
                    examples.append(dict(role=role,run=name,state_frame=int(frames[j]),target_frame=int(frames[k]),
                        kind=kind,model=label,group=group,entry=v,gear=motion[j][1],command_throttle=t,
                        command_brake=b,actual=truth,estimate=y,score=p))
        for (kind,label,group),items in stats.items():
            target,alert,error=np.array(items).T
            results.append(dict(role=role,run=name,kind=kind,model=label,group=group,n=len(items),
                targets=int(target.sum()),missed=int(((target==1)&(alert==0)).sum()),
                false_alerts=int(((target==0)&(alert==1)).sum()),
                speed_rmse=float(np.sqrt(np.mean(error**2))),speed_peak=float(max(abs(error)))))
    table(out/"all_applicable_origins_by_trip.csv",results)
    table(out/"false_alert_frames.csv",examples)
    totals=[]
    for role in ("train","development"):
        for kind in ("braking","engagement"):
            for label in ("instant","history"):
                rows=[r for r in results if (r["role"],r["kind"],r["model"])==(role,kind,label)]
                totals.append(dict(role=role,kind=kind,model=label,**{k:sum(r[k] for r in rows)
                                  for k in ("n","targets","missed","false_alerts")},
                    false_pre_stop=sum(r["false_alerts"] for r in rows if r["group"]=="moving_with_stop_in_next_five")))
    return finish(out,"origin_census","passed",MODEL+["scripts/audit_round19.py"],development=link(development),
                  censuses=totals,model_selection=False,confirmation_used=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development",type=Path,required=True)
    a=p.parse_args()
    raise SystemExit(audit(new_stage("origin_census",[a.development]),a.development))
