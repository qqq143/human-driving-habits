"""Whole-run training diagnostics for observability before a stop and brake-release support."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from audit_round12 import stop_indices
from drivedna_offline.personal_driving.brake_response import make_training_rows
from drivedna_offline.personal_driving.extensions.hybrid import FEATURES


def approach_examples(runs,cfg):
    spec=cfg["round14_policy"]
    columns=spec["historical_features"]
    records=[]
    for run,d in runs:
        v,a,t,b,g=d[["speed_mps","acceleration_mps2","throttle","brake","actual_gear"]].to_numpy().T
        stops=set(stop_indices(v))
        age=0
        for j in range(len(v)-1):
            k=j+1
            age=age+1 if b[k]>.01 else 0
            if j<6 or k+spec["continue_frames"]>len(v) or b[k]<=.01 or t[k]>.01:
                continue
            if not spec["approach_entry_mps"][0]<=v[j]<=spec["approach_entry_mps"][1]:
                continue
            fast=k+1 in stops and v[j]-v[k]>=spec["fast_approach_delta_mps"]
            continuing=min(v[k:k+spec["continue_frames"]])>.05 and v[k]<v[j]
            if not (fast or continuing):
                continue
            x=[v[j],a[j],b[k],b[k]-b[j],t[k]-t[j],age*cfg["model"]["dt"],
               *[v[j]-v[j-lag] for lag in spec["moving_history_frames"]],t[j-5:j+1].mean(),g[j],g[j]-g[j-6]]
            records.append(dict(run=run,frame=int(d.frame.iloc[k]),fast=bool(fast),target=v[k],**dict(zip(columns,x))))
    return pd.DataFrame(records)


def history_study(runs,cfg):
    ex=approach_examples(runs,cfg)
    columns=cfg["round14_policy"]["historical_features"]
    k=cfg["round14_policy"]["brake_neighbors"]
    rows=[]
    predictions=[]
    for run,held in ex.groupby("run"):
        train=ex[ex.run!=run]
        for label,fields in (("single",columns[:5]),("history",columns)):
            x=train[fields].to_numpy()
            scale=np.maximum(x.std(axis=0),1e-6)
            target=(train.target-train.v).to_numpy()
            tags=train.fast.to_numpy(float)
            tree=cKDTree(x/scale)
            q=held[fields].to_numpy()/scale
            ds,ids=tree.query(q,k=k)
            weight=1/np.maximum(ds,1e-7)
            prob=np.average(tags[ids],weights=weight,axis=1)
            pred=held.v.to_numpy()+np.average(target[ids],weights=weight,axis=1)
            truth=held.fast.to_numpy()
            detect=prob>=.5
            for f,y,actual,hat,score in zip(held.frame,truth,held.target,pred,prob):
                predictions.append(dict(run=run,frame=f,model=label,fast=y,raw_target=actual,prediction=hat,fast_score=score))
            error=pred-held.target.to_numpy()
            balanced=(detect[truth].mean()+(~detect[~truth]).mean())/2 if truth.any() and (~truth).any() else None
            rows.append(dict(run=run,model=label,fast=int(truth.sum()),continuing=int((~truth).sum()),
                hits=int(detect[truth].sum()),false_fast=int(detect[~truth].sum()),
                false_near_zero=int((pred[~truth]<=.05).sum()),balanced_accuracy=balanced,
                approach_squared_error=float(np.square(error[truth]).sum()),continue_squared_error=float(np.square(error[~truth]).sum())))
    scores=pd.DataFrame(rows)
    paired=scores.pivot(index="run",columns="model",values="balanced_accuracy").dropna()
    totals=scores.groupby("model").sum(numeric_only=True)
    passed=(len(paired)>=2 and int((paired.history>paired.single).sum())>len(paired)/2
            and totals.loc["history","approach_squared_error"]<totals.loc["single","approach_squared_error"]
            and totals.loc["history","false_fast"]<=totals.loc["single","false_fast"]
            and totals.loc["history","false_near_zero"]<=totals.loc["single","false_near_zero"])
    return scores,pd.DataFrame(predictions),dict(passed=bool(passed),eligible_runs=len(paired),improved_runs=int((paired.history>paired.single).sum()))


def fit_release(runs,narx):
    rows=[r for r in make_training_rows(runs,narx) if r["mode"]=="moving" and r["phase"]=="release"
          and abs(r["x"][FEATURES.index("negative_brake_change")]-.10)<=1e-6]
    if len({r["run_id"] for r in rows})<2:
        raise ValueError("Insufficient gear-in-motion release runs")
    fields={}
    evidence=[]
    frames=dict(runs)
    for r in rows:
        row=dict(run=r["run_id"],frame=int(frames[r["run_id"]].frame.iloc[r["row_index"]+1]))
        for col in ("acceleration","negative_brake_change"):
            row[col]=float(r["x"][FEATURES.index(col)])
        evidence.append(row)
    for col in ("acceleration","negative_brake_change"):
        vals=[r[col] for r in evidence]
        fields[col]=[min(vals),max(vals)]
    return dict(fields=fields,runs=sorted({r["run_id"] for r in rows}),samples=len(rows)),evidence

