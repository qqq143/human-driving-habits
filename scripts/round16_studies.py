"""Whole-run development diagnostics. All interpolation, scaling and fitting is train-only."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from audit_round12 import stop_indices
from round14_scoring import score_event
from drivedna_offline.personal_driving.coast_response import CoastEstimate, Response16, coast_samples, fit_coast, fit_wait, waiting_age
from drivedna_offline.personal_driving.launch_response import CausalReplay, LaunchResponse, fit_launch, launch_examples
from drivedna_offline.personal_driving.low_speed_transitions import TransitionResponse

FIELDS = ["v","a","brake","delta_brake","delta_throttle"]


def brake_rows(runs,cfg):
    rows=[]
    spec=cfg["round14_policy"]
    for run,d in runs:
        v,a,t,b,api=d[["speed_mps","acceleration_mps2","actual_throttle","actual_brake","forward_api_acceleration_mps2"]].to_numpy().T
        stops=set(stop_indices(v))
        for j in range(1,len(v)-spec["continue_frames"]):
            k=j+1
            if not (spec["approach_entry_mps"][0]<=v[j]<=spec["approach_entry_mps"][1] and b[k]>.01 and t[k]<=.01):
                continue
            fast=v[j]-v[k]>=spec["fast_approach_delta_mps"] and (k in stops or k+1 in stops)
            continuing=min(v[k:k+spec["continue_frames"]])>.05 and v[k]<v[j]
            if fast or continuing:
                rows.append(dict(run=run,frame=int(d.frame.iloc[k]),state_frame=int(d.frame.iloc[j]),
                    fast=bool(fast),kind=("stop" if k in stops else "approach") if fast else "continues",
                    v=v[j],a=a[j],api=api[j],brake=b[k],delta_brake=b[k]-b[j],delta_throttle=t[k]-t[j],
                    gear=int(d.actual_gear.iloc[j]),forward_entry=d.forward_speed_mps.iloc[j],target=v[k]))
    return pd.DataFrame(rows)


def brake_predictions(train, held, fields, k):
    x=train[fields].to_numpy();scale=np.maximum(x.std(axis=0),1e-6)
    q=held[fields].to_numpy()/scale
    tree=cKDTree(x/scale)
    distances,idx=tree.query(q,k=k)
    weights=1/np.maximum(distances,1e-7)
    scores=np.average(train.fast.to_numpy(float)[idx],axis=1,weights=weights)
    speed=held.v.to_numpy()+np.average((train.target-train.v).to_numpy()[idx],axis=1,weights=weights)
    return scores,speed


def braking_study(training,dev,cfg,folder):
    rows=brake_rows(training,cfg)
    rows.to_csv(folder/"brake_training_rows.csv",index=False)
    results=[]; predictions=[]
    for run,held in rows.groupby("run"):
        train=rows[rows.run!=run]
        for label,fields in (("speed_difference",FIELDS),("prior_forward_api",["v","api",*FIELDS[2:]])):
            s,p=brake_predictions(train,held,fields,cfg["round14_policy"]["brake_neighbors"])
            y=held.fast.to_numpy();detected=s>=.5;error=p-held.target.to_numpy()
            balanced=(detected[y].mean()+(~detected[~y]).mean())/2 if y.any() and (~y).any() else None
            results.append(dict(run=run,model=label,n_fast=y.sum(),n_continuing=(~y).sum(),
                balanced=balanced,false_fast=detected[~y].sum(),false_stop=(p[~y]<=.05).sum(),
                sse_fast=np.square(error[y]).sum(),sse_continuing=np.square(error[~y]).sum()))
            predictions.extend(dict(run=run,frame=int(f),kind=k,model=label,score=z,prediction=h,actual=actual)
                        for f,k,z,h,actual in zip(held.frame,held.kind,s,p,held.target))
    folds=pd.DataFrame(results)
    folds.to_csv(folder/"brake_leave_run_out.csv",index=False)
    pd.DataFrame(predictions).to_csv(folder/"brake_fold_predictions.csv",index=False)
    comp=folds.pivot(index="run",columns="model",values="balanced").dropna()
    totals=folds.groupby("model").sum(numeric_only=True)
    old,new=totals.loc["speed_difference"],totals.loc["prior_forward_api"]
    improved=int((comp.prior_forward_api>comp.speed_difference).sum())
    distinguishable=(improved>len(comp)/2 and new.sse_fast<old.sse_fast and new.sse_continuing<=old.sse_continuing
                     and new.false_fast<=old.false_fast and new.false_stop<=old.false_stop)
    neighbours=[]
    data=dict(dev)
    for run,frame in (("r15_validation_03",4572),("r15_validation_04",5104)):
        d=data[run];k=d.index[d.frame==frame][0];j=k-1
        query=np.array([d.speed_mps.iloc[j],d.acceleration_mps2.iloc[j],d.brake.iloc[k],
                       d.brake.iloc[k]-d.brake.iloc[j],d.throttle.iloc[k]-d.throttle.iloc[j]])
        same=rows[rows.gear.eq(d.actual_gear.iloc[j])].copy()
        same["distance"]=np.linalg.norm((same[FIELDS].to_numpy()-query)/np.maximum(rows[FIELDS].std(ddof=0),1e-6).to_numpy(),axis=1)
        for tag,sub in same.groupby("fast"):
            for row in sub.nsmallest(5,"distance").to_dict("records"):
                neighbours.append(dict(query_run=run,query_frame=frame,query_speed=query[0],query_a=query[1],
                    query_api=d.forward_api_acceleration_mps2.iloc[j],query_brake=query[2],query_actual=d.speed_mps.iloc[k],**row))
    pd.DataFrame(neighbours).to_csv(folder/"brake_neighbours.csv",index=False)
    return dict(dual_class_folds=len(comp),improved_folds=improved,distinguishable=bool(distinguishable),
                input_abs_difference_p95=float((rows.api-rows.a).abs().quantile(.95)),fast=int(rows.fast.sum()),
                continuing=int((~rows.fast).sum()),training_runs=rows.run.nunique(),
                trained_brake_candidate=False,recursive_api_availability="Measured at origin only; no wheel-speed or future acceleration in the rollout.")


def coast_study(training,model,cfg,folder):
    spec=cfg["policy16"]["coast"];policy=cfg["round14_policy"]
    examples=coast_samples(training,spec["near_zero_mps"])
    data=dict(training)
    frame=pd.DataFrame(examples)
    frame.to_csv(folder/"coast_training_samples.csv",index=False)
    records=[]
    for run,held in frame.groupby("run"):
        fit=fit_coast([r for r in examples if r["run"]!=run],spec)
        predictor=CoastEstimate(fit)
        replay=CausalReplay(model,data[run],policy)
        for row in held.itertuples():
            j=int(row.frame-replay.frames[0])-1
            p=replay.single(j,True)
            new=predictor(row.v,row.a) if p["mode"]=="creep" and not p["outside"] and p["reason"] in ("","nonphysical_rollout") else None
            records.append(dict(run=run,frame=row.frame,entry=row.v,entry_a=row.a,actual=row.target,
                forward_entry=row.forward_entry,forward_target=row.forward_next,old=p["speed"],old_reason=p["reason"],
                new=p["speed"] if new is None else new,admitted=new is not None))
    d=pd.DataFrame(records)
    d.to_csv(folder/"coast_leave_run_out.csv",index=False)
    metrics={}
    for key in ("old","new"):
        metrics[key]=dict(rmse=float(np.sqrt(np.mean((d[key]-d.actual)**2))),negative=int((d[key]<0).sum()),
                          false_motion=int(((d[key]>.05)&(d.actual<=.05)).sum()),
                          missed_motion=int(((d[key]<=.05)&(d.actual>.05)).sum()))
    return dict(samples=len(d),folds=d.run.nunique(),admitted=int(d.admitted.sum()),
                opposite_sign_transitions=int(((d.forward_entry*d.forward_target<0)&(d.forward_entry.abs()>1e-5)&(d.forward_target.abs()>1e-5)).sum()),
                true_motion=int((d.actual>.05).sum()),metrics=metrics,
                admitted_train=metrics["new"]["rmse"]<metrics["old"]["rmse"] and metrics["new"]["negative"]<metrics["old"]["negative"]
                   and metrics["new"]["false_motion"]<=metrics["old"]["false_motion"] and metrics["new"]["missed_motion"]<=metrics["old"]["missed_motion"]),fit_coast(examples,spec)


def waiting_study(training,round15,cfg,folder):
    policy=cfg["round14_policy"]
    round14=round15.previous
    examples=launch_examples(training,round14.narx,policy)
    events=[r for r in examples if r["kind"]=="engage"]
    runs=dict(training);rows=[]
    for run in sorted({r["run"] for r in events}):
        other=[r for r in examples if r["run"]!=run]
        reference=LaunchResponse(round14.base,fit_launch(other,policy))
        fit=fit_wait([r for r in other if r["kind"]=="engage"])
        previous=TransitionResponse(reference,round15.release_cells,round15.motion_threshold)
        revised=Response16(previous,{"waiting":fit,"threshold":round15.motion_threshold},["waiting"])
        replays={k:CausalReplay(m,runs[run],policy) for k,m in (("old",previous),("new",revised))}
        for e in (r for r in events if r["run"]==run):
            t,x=e["x"];nearest=reference.predict_local("engage",[t,x])
            new_age=waiting_age(fit,t,x)
            d=runs[run];j=int(e["frame"]-d.frame.iloc[0])
            if nearest is None:
                rows.append(dict(run=run,frame=e["frame"],supported=False,actual_age=e["age"],actual_speed=e["target"]))
                continue
            age=round(nearest["age"])
            # Outside the proposed fit, both use the same legacy onset.
            changed=new_age if new_age is not None else age
            waiting=reference.fitted["waiting_speed_mps"]
            after={}
            sp=cfg["stop_evaluation"]
            start=max(1,j-sp["lookback_frames"])
            end=min(len(d)-1,j+sp["lookahead_frames"])
            for key,replay in replays.items():
                path,timing=score_event(replay,start,end,j,"restart",sp)
                after[key+"_event_timing"]=timing["timing"]
                after[key+"_event_complete"]=not bool(timing["terminal_reason"])
                by_frame={p["target_frame"]:p["speed"] for p in path if not p["reason"]}
                for offset in (0,1,2):
                    after[f"{key}_free_plus_{offset}"]=by_frame.get(e["frame"]+offset)
                    after[f"{key}_reset_plus_{offset}"]=replay.single(j+offset-1)["speed"]
            rows.append(dict(run=run,frame=e["frame"],supported=True,candidate_in_domain=new_age is not None,
                throttle=t,exposure=x,actual_age=e["age"],old_age=age,new_age=changed,
                old_lag=age-e["age"],new_lag=changed-e["age"],actual_speed=e["target"],engagement_speed=nearest["target"],
                old_speed=nearest["target"] if e["age"]>=age else waiting,new_speed=nearest["target"] if e["age"]>=changed else waiting,
                measured_plus_1=d.speed_mps.iloc[j+1],measured_plus_2=d.speed_mps.iloc[j+2],**after))
    scores=pd.DataFrame(rows);scores.to_csv(folder/"neutral_wait_leave_run_out.csv",index=False)
    d=scores[scores.supported];g={}
    for k in ("old","new"):
        lag=d[k+"_lag"];g[k]=dict(age_mae=float(lag.abs().mean()),exact=int(lag.eq(0).sum()),
            early=int((lag<-2).sum()),on_time=int((lag.abs()<=2).sum()),first_speed_rmse=float(np.sqrt(np.mean((d[k+"_speed"]-d.actual_speed)**2))))
    return dict(n=len(scores),comparable=len(d),folds=scores.run.nunique(),metrics=g,
                engagement_speed_rmse=float(np.sqrt(np.mean((d.engagement_speed-d.actual_speed)**2))),
                admitted_train=g["new"]["age_mae"]<g["old"]["age_mae"] and g["new"]["first_speed_rmse"]<g["old"]["first_speed_rmse"]
                    and g["new"]["early"]<=g["old"]["early"]),fit_wait(events)

