"""Training-only matched response evidence and observable braking-signal checks."""
import numpy as np
import pandas as pd
from round16_studies import FIELDS,brake_rows,brake_predictions


def response_pairs(out,roles,frames):
    pieces=[]
    for r in roles:
        if r["role"]!="train":raise ValueError("Only training responses may support a model change")
        d=frames[r["id"]]
        q=pd.DataFrame(dict(seed=r["seed"],vehicle=r["vehicle"],run=r["id"],phase=d.phase_applied,
            gear=d.actual_gear.shift(),band_mps=np.floor(d.speed_mps.shift()*2)/2,throttle=d.actual_throttle.round(4),
            brake=d.actual_brake.round(4),response=d.acceleration_mps2))
        keys=["seed","phase","gear","band_mps","throttle","brake"]
        g=q.groupby(keys).response.agg(["median","size"]).reset_index()
        g["vehicle"]=r["vehicle"];g["run"]=r["id"]
        pieces.append(g[g["size"]>=3])
    combined=pd.concat(pieces,ignore_index=True)
    left=combined[combined.vehicle=="tesla"];right=combined[combined.vehicle=="lincoln"]
    paired=left.merge(right,on=keys,suffixes=("_tesla","_lincoln"),validate="one_to_one")
    paired["lincoln_minus_tesla_mps2"]=paired.median_lincoln-paired.median_tesla
    paired.to_csv(out/"train_matched_responses.csv",index=False)
    return paired


def brake_observability(out,roles,frames,previous):
    observations=[];folds=[]
    for car in sorted({r["vehicle"] for r in roles}):
        subset=[(r["id"],frames[r["id"]]) for r in roles if r["vehicle"]==car]
        data=dict(subset)
        rows=brake_rows(subset,previous)
        if rows.empty:continue
        rows["vehicle"]=car
        for i,row in rows.iterrows():
            d=data[row.run];j=int(row.state_frame-d.frame.iat[0])
            rows.at[i,"previous_gear_change"]=d.actual_gear.iat[j]-d.actual_gear.iat[j-1]
        observations.extend(rows.to_dict("records"))
        for run,held in rows.groupby("run"):
            train=rows[rows.run!=run]
            if len(train)<5:continue
            for name,features in (("basic",FIELDS),("gear_history",FIELDS+["gear","previous_gear_change"])):
                probability,speed=brake_predictions(train,held,features,5)
                marked=probability>=.5
                fast=held.fast.to_numpy(bool);target=held.target.to_numpy()
                folds.append(dict(vehicle=car,run=run,variant=name,rapid=int(fast.sum()),continuing=int((~fast).sum()),
                    missed=int(np.sum(fast&~marked)),false_rapid=int(np.sum(~fast&marked)),
                    false_stop=int(np.sum(~fast&(speed<=previous["stop_evaluation"]["near_zero_mps"]))),
                    rapid_rmse=float(np.sqrt(np.mean((speed[fast]-target[fast])**2))) if fast.any() else None,
                    continuing_rmse=float(np.sqrt(np.mean((speed[~fast]-target[~fast])**2))) if (~fast).any() else None))
    pd.DataFrame(observations).to_csv(out/"training_braking_inputs.csv",index=False)
    pd.DataFrame(folds).to_csv(out/"gear_leave_one_run_out.csv",index=False)
