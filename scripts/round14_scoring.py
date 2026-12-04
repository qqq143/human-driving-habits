"""Score the historical protocol with causal pedal clocks and recursively propagated gear."""
import json

import numpy as np
import pandas as pd

from audit_round13 import bounds
from round12_scoring import first_streak,score_run
from round13_scoring import TABLES,gates
from drivedna_offline.personal_driving.launch_response import CausalReplay


def actual_plan(run,d,base,cfg):
    plan={key:[] for key in TABLES}
    score_run(run,d,"round13",base,cfg,plan)
    return plan


def measured_restarts(d,spec):
    v=d.speed_mps.to_numpy()
    n=spec["consecutive_frames"]
    for j in range(n,len(v)-n+1):
        if max(v[j-n:j])<=spec["near_zero_mps"] and min(v[j:j+n])>spec["near_zero_mps"]:
            yield j


def coast_controls(d,spec):
    t,b,v=d.throttle.to_numpy(),d.brake.to_numpy(),d.speed_mps.to_numpy()
    idle=(t<=.01)&(b<=.01)
    for k in range(2,len(v)):
        if not idle[k] or b[k-1]<=.01 or v[k-1]>.05:
            continue
        end=k
        while end+1<len(v) and idle[end+1]:
            end+=1
        eligible=end-k+1>=spec["release_control_minimum_frames"] and max(v[k:end+1])<=.05
        yield k-1,end,bool(eligible)


def score_event(replay,start,end,actual,kind,spec):
    path=replay.trajectory(start,end)
    valid=[p for p in path if not p["reason"]]
    speeds=np.asarray([replay.v[start]]+[p["speed"] for p in valid])
    flags=speeds<=spec["near_zero_mps"] if kind=="stop" else speeds>spec["near_zero_mps"]
    n=spec["consecutive_frames"]
    first=next((j for j in range(1,len(flags)-n+1) if not flags[j-1] and flags[j:j+n].all()),None)
    lag=None if first is None else start+first-actual
    reason=(path[-1]["reason"] or "missed") if first is None else "detected"
    if start>actual-spec["lookback_frames"] or end<actual+spec["lookahead_frames"]:
        reason="short_record"
    return path, dict(predicted_frame=None if lag is None else int(replay.frames[actual])+lag,lag=lag,
        reason=reason,terminal_reason=path[-1]["reason"],
        timing=(reason if reason!="detected" else "early" if lag < -spec["max_abs_timing_frames"]
                else "late" if lag>spec["max_abs_timing_frames"] else "on_time"))


def release_control(replay,start,end,eligible,spec):
    path=replay.trajectory(start,end)
    hit=first_streak([p["speed"] for p in path if not p["reason"]],lambda v:v>.05,spec["consecutive_frames"])
    return dict(start=int(replay.frames[start]),end=int(replay.frames[end]),eligible=eligible,
                first_false_motion=None if hit is None else int(replay.frames[start+hit+1]),
                false_launch=hit is not None,abort=path[-1]["reason"],
                passed=eligible and hit is None and not path[-1]["reason"])


def assess_launch(run,d,model,cfg):
    sp=cfg["stop_evaluation"]; replay=CausalReplay(model,d,cfg["round14_policy"])
    rows=[]
    for i in measured_restarts(d,sp):
        start,end=max(1,i-sp["lookback_frames"]),min(len(d)-1,i+sp["lookahead_frames"])
        _,r=score_event(replay,start,end,i,"restart",sp)
        rows.append(dict(run=run,kind="restart",actual_frame=int(replay.frames[i]),**r))
    for start,end,ok in coast_controls(d,cfg["round14_policy"]):
        rows.append(dict(run=run,kind="stationary_release",**release_control(replay,start,end,ok,sp)))
    return rows


def trace_event(r,run,kind,start,end,path,d,policy):
    events=[]
    first_significant=None
    first_free=None
    first_observed=None
    for n,j in enumerate(range(start,end)):
        k=j+1
        obs=r.single(j,True)
        rec=dict(run=run,kind=kind,start=int(r.frames[start]),step=n+1,frame=int(r.frames[k]),
                 actual_previous_speed=r.v[j],actual_speed=r.v[k],forward_speed=d.forward_speed_mps.iloc[k],
                 gear_previous=int(r.gear[j]),gear_actual=int(r.gear[k]),actual_throttle=r.t[k],actual_brake=r.b[k],
                 actual_previous_acceleration=r.a[j],actual_api_acceleration=d.forward_api_acceleration_mps2.iloc[k],
                 observed_mode=obs["mode"],observed_raw=obs["raw"],observed_speed=obs["speed"],observed_rule=obs["rule"],
                 observed_reason=obs["reason"],observed_outside=obs["outside"])
        ctx=dict(**obs,input_speed=r.v[j],input_acceleration=r.a[j],throttle=r.t[k],brake=r.b[k])
        rec["observed_bounds"]=bounds(r.model.base,ctx,r.t[j],r.b[j])
        if obs["reason"] and first_observed is None:first_observed=n+1
        if n<len(path):
            free=path[n]
            rec.update(free_mode=free["mode"],free_rule=free["rule"],free_raw=free["raw"],
                free_primary_speed=free["primary_speed"],free_speed=free["speed"],free_gear=free["input_gear"],
                free_input_speed=free["input_speed"],free_input_acceleration=free["input_acceleration"],
                free_acceleration=free["acceleration"],free_reason=free["reason"],free_outside=free["outside"],
                free_bounds=bounds(r.model.base,free,r.t[j],r.b[j]))
            if first_significant is None and (abs(free["input_speed"]-r.v[j])>=policy["meaningful_divergence_mps"]
                    or abs(free["input_acceleration"]-r.a[j])>=policy["meaningful_divergence_mps2"] or obs["mode"]!=free["mode"]):
                first_significant=n+1
            if free["reason"]:first_free=rec
        events.append(rec)
    first=first_free or {}
    summary=dict(first_divergence_step=first_significant,first_divergence_frame=None if first_significant is None else int(r.frames[start+first_significant]),
        first_observed_failure_step=first_observed,first_free_failure_step=first.get("step"),first_free_failure_frame=first.get("frame"),
        free_reason=first.get("free_reason",""),free_bounds=first.get("free_bounds",""),
        observed_at_free_failure=first.get("observed_reason",""),observed_bounds_at_free_failure=first.get("observed_bounds",""),
        last_free_speed=path[-1]["speed"],last_measured_speed=path[-1]["actual_target_speed"])
    return summary,events


def last_transition(frames,values,end,predicate):
    idx=np.flatnonzero(predicate(values[:-1],values[1:])[:end])
    return int(frames[idx[-1]+1]) if len(idx) else None


def evaluate(folder,runs,models,cfg,primary):
    folder.mkdir(parents=True,exist_ok=False)
    tables={key:[] for key in (*TABLES,"common_windows","stationary_release","special_trace","release_failures",
                               "restart_events","approach","coverage","jerk")}
    spec=cfg["stop_evaluation"];limits=cfg["rollout"]; model_cfg=cfg["model"]
    for name,d in runs:
        plan=actual_plan(name,d,primary,cfg)
        origin=int(d.frame.iloc[0])
        errs={}
        for label,model in models.items():
            r=CausalReplay(model,d,cfg["round14_policy"])
            key=dict(run=name,model=label)
            singles=[]
            for j in range(1,len(d)-1):
                p=r.single(j);k=j+1
                singles.append(dict(**key,frame=int(r.frames[k]),mode=p["mode"],actual=r.v[k],
                    v=r.v[j],a=r.a[j],actual_gear_previous=int(r.gear[j]),throttle=r.t[k],brake=r.b[k],raw=p["raw"],
                    primary_speed=p["primary_speed"],prediction=p["speed"],rule=p["rule"],error=p["speed"]-r.v[k],outside=p["outside"]))
            tables["steps"].extend(singles)
            for mode,group in pd.DataFrame(singles).groupby("mode"):
                rmse=np.sqrt(np.mean(group.error**2));peak=group.error.abs().max()
                tables["states"].append(dict(**key,mode=mode,samples=len(group),rmse=rmse,peak=peak,
                    passed=rmse<=model_cfg["max_validation_rmse_mps"] and peak<=model_cfg["max_validation_peak_mps"]))
            for ref in plan["windows"]:
                h=ref["horizon"];start=int(ref["start"]-origin);end=start+round(h/model.narx["dt"])
                path=r.trajectory(start,end);last=path[-1]
                errors=None if last["reason"] else np.asarray([p["speed"]-p["actual_target_speed"] for p in path])
                errs[label,h,start]=errors
                tables["windows"].append(dict(**key,horizon=h,start=origin+start,end=origin+end,**last,
                    first_failure_step=len(path) if errors is None else None,peak=None if errors is None else np.max(abs(errors))))
            for ref in plan["events"]:
                i,start,end=[int(ref[k])-origin for k in ("actual_frame","start","end")]
                kind=ref["kind"]
                path,timing=score_event(r,start,end,i,kind,spec)
                p=singles[i-2];frame=int(r.frames[i])
                event=dict(**key,kind=kind,actual_frame=frame,start=origin+start,end=origin+end,fast=ref["fast"],
                    **timing,raw_mps=p["raw"],pred_mps=p["prediction"],actual_mps=r.v[i],overestimate=p["error"],
                    passed=timing["timing"]=="on_time" and (kind!="stop" or abs(p["error"])<=model_cfg["max_validation_peak_mps"]))
                tables["events"].append(event)
                if kind=="stop":
                    for offset in (-3,-2,-1,0):
                        if i+offset>=2:
                            tables["approach"].append(dict(**singles[i+offset-2],stop_frame=frame,offset=offset))
                else:
                    info,trace=trace_event(r,name,kind,start,end,path,d,cfg["round14_policy"])
                    teacher=[r.v[start]]+[e["observed_speed"] for e in trace]
                    cut=first_streak(teacher,lambda x:x>.05,spec["consecutive_frames"])
                    entered=next((e["frame"] for e in trace if e.get("free_mode")=="launch"),None)
                    prev_i=i-1
                    while prev_i>=1 and singles[prev_i-1]["mode"]=="launch":prev_i-=1
                    tables["restart_events"].append(dict(**event,**info,gear_before=int(r.gear[i-1]),gear_at_event=int(r.gear[i]),
                        brake_release_frame=last_transition(r.frames,r.b,i,lambda b,n:(b>.01)&(n<=.01)),
                        throttle_on_frame=last_transition(r.frames,r.t,i,lambda a,b:(a<=.01)&(b>.01)),
                        observed_launch_phase_start=(origin+prev_i+2 if singles[i-2]["mode"]=="launch" else None),
                        first_free_launch_in_window=entered,observed_reset_motion_frame=None if cut is None else origin+start+cut))
                    tables["special_trace"].extend(dict(v,model=label) for v in trace)
            for ref in plan["controls"]:
                start,end=int(ref["start"])-origin,int(ref["end"])-origin
                path=r.trajectory(start,end);valid=[p for p in path if not p["reason"]]
                false=any(p["rule"]=="brake_to_rest" or p["mode"]=="hold" for p in valid) or first_streak(
                    [p["speed"] for p in valid],lambda x:x<=.05,spec["consecutive_frames"]) is not None
                row=dict(**key,start=ref["start"],end=ref["end"],eligible=ref["eligible"],false_stop=false,abort=path[-1]["reason"],
                    passed=ref["eligible"] and not false and not path[-1]["reason"])
                tables["controls"].append(row)
                info,trace=trace_event(r,name,"release",start,end,path,d,cfg["round14_policy"])
                tables["release_failures"].append(dict(**row,**info))
                tables["special_trace"].extend(dict(v,model=label) for v in trace)
            for ref in plan["holds"]:
                start,end=int(ref["start"])-origin,int(ref["end"])-origin
                path=r.trajectory(start,end)
                bad=next((p["target_frame"] for p in path if not p["reason"] and p["speed"]>.05),None)
                tables["holds"].append(dict(**key,start=ref["start"],end=ref["end"],false_motion=bad,abort=path[-1]["reason"],
                    passed=bad is None and not path[-1]["reason"]))
            for start,end,eligible in coast_controls(d,cfg["round14_policy"]):
                tables["stationary_release"].append(dict(**key,**release_control(r,start,end,eligible,spec)))
        for h in limits["horizons_seconds"]:
            starts=[int(ref["start"])-origin for ref in plan["windows"] if ref["horizon"]==h]
            common=[s for s in starts if all(errs[label,h,s] is not None for label in models)]
            for label in models:
                group=[r for r in tables["windows"] if r["run"]==name and r["model"]==label and r["horizon"]==h]
                for w in group:w["completed_by_all"]=int(w["start"])-origin in common
                finished=[s for s in starts if errs[label,h,s] is not None]
                def metrics(indices):
                    if not indices:return None,None
                    e=np.concatenate([errs[label,h,s] for s in indices])
                    return float(np.sqrt(np.mean(e**2))),float(np.max(abs(e)))
                rmse,peak=metrics(finished);shared_rmse,shared_peak=metrics(common)
                support=len(finished)/len(starts);negative=sum(w["reason"]=="nonphysical_rollout" for w in group)
                row=dict(run=name,model=label,horizon=h,planned=len(starts),completed=len(finished),negative=negative,
                    outside=len(starts)-len(finished)-negative,support=support,rmse=rmse,peak=peak,
                    passed=len(finished)>=limits["minimum_windows_per_run"] and support>=limits["minimum_supported_fraction"]
                    and rmse is not None and rmse<=limits["max_rmse_mps"] and peak<=limits["max_peak_mps"])
                tables["rollouts"].append(row)
                tables["common_windows"].append(dict(run=name,model=label,horizon=h,planned=len(starts),completed_common=len(common),
                    scored_frames=len(common)*round(h/primary.narx["dt"]),common_rmse=shared_rmse,common_peak=shared_peak))
                if label=="round13":
                    ref=next(r for r in plan["rollouts"] if r["horizon"]==h)
                    for field in ("completed","planned","negative","outside","peak","rmse"):
                        if ref[field] is None and row[field] is None:continue
                        if not np.isclose(ref[field],row[field],atol=1e-10,rtol=0):
                            raise ValueError("Round 13 protocol mismatch: "+field)
        j=d.jerk_mps3.abs()
        tables["jerk"].append(dict(run=name,p95_mps3=j.quantile(.95),peak_mps3=j.max(),peak_frame=d.frame[j.idxmax()]))
    flags={}
    for label,model in models.items():
        flags[label],cover=gates(tables,label,model.narx,cfg)
        tables["coverage"].extend(cover)
        idle=[v for v in tables["stationary_release"] if v["model"]==label and v["eligible"]]
        flags[label]["stationary_release_coverage"]=len({v["run"] for v in idle})>=cfg["round14_policy"]["minimum_release_control_runs"]
        flags[label]["stationary_release"]=bool(idle) and all(v["passed"] for v in idle)
    for table,rows in tables.items():
        pd.DataFrame(rows).to_csv(folder/(table+".csv"),index=False)
    return flags

