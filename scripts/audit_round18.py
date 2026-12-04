"""Read-only train-fold observability, raw-frame alignment and inherited precision diagnosis."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from round18_archive import RAW, frame_for, new_dir, sources
from round16_studies import FIELDS, brake_predictions, brake_rows
from audit_round12 import load_run
from drivedna_offline.personal_driving.launch_response import CausalReplay
from drivedna_offline.personal_driving.phase_dynamics import stable_baseline
from drivedna_offline.simulation.common import write_json


def numeric_case(out, archive, baseline, cfg, limits):
    old = load_run(RAW / archive["raw"], archive["id"])
    native = frame_for(archive)
    stable = stable_baseline(baseline, cfg["fit"]["tie_decimals"])
    rows = []
    for label, frame in (("previous_pandas", old), ("native_binary64", native)):
        for name, model in (("R16", baseline), ("stable", stable)):
            rep = CausalReplay(model, frame, limits["round14_policy"])
            i = int(6987 - frame.frame.iat[0] - 1)
            step = rep.single(i)
            rows.append(dict(reader=label, model=name, run=archive["id"], frame=6987, throttle=rep.t[i+1].hex(),
                             exposure=rep.clock[i+1,1].hex(), rule=step["rule"], raw=step["raw"], prediction=step["speed"]))
    pd.DataFrame(rows).to_csv(out / "6987.csv", index=False)
    return rows


def audit(out):
    cfg, limits, _, tr, dev, baseline = sources()
    frames = {r["id"]:frame_for(r) for r in tr}
    matches = brake_rows(list(frames.items()), limits)
    for name, part in matches.groupby("run"):
        d = frames[name]
        indices = part.state_frame.to_numpy(int) - int(d.frame.iat[0])
        for col in cfg["audit"]["signal_fields"]:
            matches.loc[part.index, col] = d[col].to_numpy()[indices]
    matches.to_csv(out / "braking_training.csv", index=False)
    folds = []
    for name, held in matches.groupby("run"):
        train = matches[matches.run != name]
        for variant, features in (("basic", FIELDS + ["gear"]), ("body_vertical", FIELDS + ["gear"] + cfg["audit"]["signal_fields"])):
            probability, pred = brake_predictions(train, held, features, limits["round14_policy"]["brake_neighbors"])
            fast = held.fast.to_numpy(bool)
            marked = probability >= .5
            error = pred-held.target.to_numpy()
            folds.append(dict(run=name, variant=variant, rapid=int(fast.sum()), continuing=int((~fast).sum()),
                missed=int((fast & ~marked).sum()), false_rapid=int((~fast & marked).sum()),
                false_stop=int((~fast & (pred<=.05)).sum()), rapid_sse=float(np.sum(error[fast]**2)),
                continuing_sse=float(np.sum(error[~fast]**2)),
                balanced=float((marked[fast].mean()+(~marked[~fast]).mean())/2) if fast.any() and (~fast).any() else None))
    scores = pd.DataFrame(folds)
    scores.to_csv(out / "braking_leave_run_out.csv",index=False)
    totals=scores.groupby("variant").sum(numeric_only=True)
    paired=scores.pivot(index="run",columns="variant",values="balanced").dropna()
    base, more=totals.loc["basic"],totals.loc["body_vertical"]
    improved=int((paired.body_vertical > paired.basic).sum())
    usable=bool(improved>len(paired)/2 and more.rapid_sse<base.rapid_sse and more.false_rapid<=base.false_rapid and more.false_stop<=base.false_stop)
    record=next(row for row in dev if row["id"]=="r17_tesla_08")
    d=frame_for(record)
    origin=int(d.frame.iat[0]); j=7133-origin-1
    rep=CausalReplay(baseline,d,limits["round14_policy"])
    rows=[]
    for i in range(j-3,j+4):
        p=rep.single(i,True)
        rows.append(dict(state_frame=int(d.frame.iat[i]),target_frame=int(d.frame.iat[i+1]),command_frame=int(d.command_frame.iat[i+1]),
            dt_s=d.simulation_time_s.iat[i+1]-d.simulation_time_s.iat[i],v=rep.v[i],forward=d.forward_speed_mps.iat[i],
            measured=rep.v[i+1],forward_target=d.forward_speed_mps.iat[i+1],entry_a=rep.a[i],actual_a=rep.a[i+1],
            prior_body_vertical_v=d.vz_mps.iat[i],prior_body_vertical_a=d.sim_az_mps2.iat[i],
            actual_gear=int(d.actual_gear.iat[i]),throttle=rep.t[i+1],applied_throttle=d.actual_throttle.iat[i+1],
            brake=rep.b[i+1],applied_brake=d.actual_brake.iat[i+1],raw=p["raw"],prediction=p["speed"],rejection=p["outside"],rule=p["rule"]))
    pd.DataFrame(rows).to_csv(out/"7133_alignment.csv",index=False)
    q=np.array([rep.v[j],rep.a[j],rep.b[j+1],rep.b[j+1]-rep.b[j],rep.t[j+1]-rep.t[j]])
    same=matches[(matches.gear==rep.gear[j]) & (matches.brake.sub(rep.b[j+1]).abs()<1e-5) &
                 (matches.delta_brake.abs()<1e-8) & (matches.delta_throttle.abs()<1e-8)].copy()
    same["distance"]=np.linalg.norm((same[FIELDS].to_numpy()-q)/np.maximum(matches[FIELDS].std(ddof=0).to_numpy(),1e-6),axis=1)
    nearby=same.sort_values("distance").groupby("fast").head(8)
    nearby.to_csv(out/"7133_training_controls.csv",index=False)
    precision=numeric_case(out,record,baseline,cfg,limits)
    result=dict(training_ids=[r["id"] for r in tr],opened=record,case_7133=rows[3],matching_same_gear_and_brake=len(same),
                near_fast=int(nearby.fast.sum()),near_continues=int((~nearby.fast).sum()),usable_new_body_signal=usable,
                folds=len(paired),improved_folds=improved,totals=json.loads(totals.to_json(orient="index")),precision=precision)
    write_json(out/"diagnosis.json",result)
    print("36 whole training runs; comparable folds / improved",len(paired),improved,"admitted",usable)
    print(nearby[["run","frame","v","a","brake","fast","target","distance"]].head(7).to_string(index=False))
    print(pd.DataFrame(precision)[["reader","model","raw","prediction"]].to_string(index=False))


if __name__=="__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    audit(new_dir("diagnosis"))
