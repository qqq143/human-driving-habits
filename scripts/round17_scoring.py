"""Same truth-labelled events and rolling origins for every eligible model on a vehicle."""
from itertools import combinations
import numpy as np
import pandas as pd

from audit_round12 import stop_indices
from round12_scoring import first_streak
from round13_scoring import gates
from round14_scoring import coast_controls, measured_restarts, release_control, score_event, trace_event
from drivedna_offline.personal_driving.launch_response import CausalReplay


def truth_plan(d,cfg):
    spec=cfg["stop_evaluation"];n=spec["consecutive_frames"];z=spec["near_zero_mps"]
    v=d.speed_mps.to_numpy();b=d.brake.to_numpy()
    stops=[i for i in stop_indices(v,z,n) if b[i]>.01]
    events=[("stop",i) for i in stops]+[("restart",i) for i in measured_restarts(d,spec)]
    holds=[]
    for i in stops:
        end=i
        while end+1<len(v) and v[end+1]<=z and b[end+1]>.01:end+=1
        if end-i>=n:holds.append((i,end))
    controls=[]
    phases=d.phase_applied
    for _,seg in d.groupby(phases.ne(phases.shift()).cumsum()):
        if phases.iloc[seg.index[0]]!="gentle_brake" or len(seg)!=3:continue
        start=seg.index[0]-1;last=seg.index[-1];end=min(last+spec["control_tail_frames"],len(d)-1)
        ok=z<v[start]<=spec["control_max_entry_mps"] and min(v[start:end+1])>z and v[last]<v[start]
        controls.append((start,end,bool(ok)))
    return events,holds,controls,list(coast_controls(d,cfg["round14_policy"]))


def errors(values):
    return (float(np.sqrt(np.mean(values**2))),float(max(abs(values)))) if len(values) else (None,None)


def assess(folder,car,runs,models,cfg):
    folder.mkdir(parents=True,exist_ok=False)
    limits=cfg["model"];roll=cfg["rollout"];spec=cfg["stop_evaluation"];dt=limits["dt"]
    tables={t:[] for t in ("steps","states","windows","rollouts","common_windows","events","controls","holds",
                            "stationary_release","coverage","jerk","approach","migration")}
    for run,d in runs:
        events,holds,controls,releases=truth_plan(d,cfg)
        origin=int(d.frame.iloc[0]);all_errors={}
        for label,model in models.items():
            key=dict(vehicle=car,model=label,run=run)
            replay=CausalReplay(model,d,cfg["round14_policy"])
            singles=[]
            for i in range(1,len(d)-1):
                p=replay.single(i);j=i+1
                singles.append(dict(key,frame=int(replay.frames[j]),mode=p["mode"],raw=p["raw"],prediction=p["speed"],rule=p["rule"],
                    outside=p["outside"],actual=replay.v[j],error=p["speed"]-replay.v[j],entry=replay.v[i],entry_a=replay.a[i],
                    gear=int(replay.gear[i]),throttle=replay.t[j],brake=replay.b[j]))
            tables["steps"].extend(singles)
            for mode,group in pd.DataFrame(singles).groupby("mode"):
                rmse,peak=errors(group.error.to_numpy())
                tables["states"].append(dict(key,mode=mode,samples=len(group),rmse=rmse,peak=peak,
                       passed=rmse<=limits["max_validation_rmse_mps"] and peak<=limits["max_validation_peak_mps"]))
            for horizon in roll["horizons_seconds"]:
                steps=round(horizon/dt);windows=[]
                for i in range(2,len(d)-steps,round(roll["stride_seconds"]/dt)):
                    path=replay.trajectory(i,i+steps);last=path[-1];failed=bool(last["reason"])
                    err=None if failed else np.array([p["speed"]-p["actual_target_speed"] for p in path])
                    all_errors[label,horizon,i]=err
                    windows.append(dict(key,horizon=horizon,start=origin+i,end=origin+i+steps,first_failure_step=len(path) if failed else None,
                        **last,rmse=errors(err)[0] if not failed else None,peak=errors(err)[1] if not failed else None))
                tables["windows"].extend(windows)
                finished=[all_errors[label,horizon,w["start"]-origin] for w in windows if not w["reason"]]
                rmse,peak=errors(np.concatenate(finished) if finished else [])
                denom=len(windows);done=len(finished);support=done/denom if denom else 0.
                negative=sum(w["reason"]=="nonphysical_rollout" for w in windows)
                tables["rollouts"].append(dict(key,horizon=horizon,planned=denom,completed=done,negative=negative,outside=denom-done-negative,
                    support=support,rmse=rmse,peak=peak,passed=done>=roll["minimum_windows_per_run"] and support>=roll["minimum_supported_fraction"]
                    and rmse<=roll["max_rmse_mps"] and peak<=roll["max_peak_mps"]))
            for kind,i in events:
                start=max(1,i-spec["lookback_frames"]);end=min(len(d)-1,i+spec["lookahead_frames"])
                path,timing=score_event(replay,start,end,i,kind,spec)
                single=singles[i-2];delta=single["error"]
                tables["events"].append(dict(key,kind=kind,actual_frame=origin+i,start=origin+start,end=origin+end,**timing,
                    fast=kind=="stop" and replay.v[i-1]>=spec["fast_entry_mps"],overestimate=delta,actual=single["actual"],prediction=single["prediction"],
                    complete=not path[-1]["reason"],passed=timing["timing"]=="on_time" and (kind!="stop" or abs(delta)<=limits["max_validation_peak_mps"])))
                if kind=="stop":
                    for offset in (-3,-2,-1,0):
                        if i+offset>=2:tables["approach"].append(dict(singles[i+offset-2],stop_frame=origin+i,offset=offset))
            for start,end in holds:
                path=replay.trajectory(start,end)
                bad=next((p["target_frame"] for p in path if not p["reason"] and p["speed"]>spec["near_zero_mps"]),None)
                tables["holds"].append(dict(key,start=origin+start,end=origin+end,false_motion=bad,abort=path[-1]["reason"],
                                           passed=bad is None and not path[-1]["reason"]))
            for start,end,eligible in controls:
                path=replay.trajectory(start,end);valid=[p for p in path if not p["reason"]]
                false=any(p["rule"]=="brake_to_rest" or p["mode"]=="hold" for p in valid) or first_streak(
                    [p["speed"] for p in valid],lambda x:x<=spec["near_zero_mps"],spec["consecutive_frames"]) is not None
                tables["controls"].append(dict(key,start=origin+start,end=origin+end,eligible=eligible,false_stop=false,
                    abort=path[-1]["reason"],passed=eligible and not false and not path[-1]["reason"]))
            for start,end,eligible in releases:
                path=replay.trajectory(start,end);score=release_control(replay,start,end,eligible,spec)
                tables["stationary_release"].append(dict(key,**score,full=abs(replay.b[start]-1.)<=1e-6,complete=not path[-1]["reason"],
                    first_failure=path[-1]["target_frame"] if path[-1]["reason"] else None))
        # Pairwise shared windows avoid changes in the comparison set when adding an unrelated ablation.
        for horizon in roll["horizons_seconds"]:
            starts=[s for label,h,s in all_errors if label==next(iter(models)) and h==horizon]
            groups=list(combinations(models,2))
            if len(models)>2:groups.append(tuple(models))
            for group in groups:
                ids=[s for s in starts if all(all_errors[m,horizon,s] is not None for m in group)]
                for m in group:
                    e=np.concatenate([all_errors[m,horizon,s] for s in ids]) if ids else []
                    rmse,peak=errors(e)
                    tables["common_windows"].append(dict(vehicle=car,run=run,horizon=horizon,comparison="|".join(sorted(group)),model=m,
                        planned=len(starts),completed_common=len(ids),scored_frames=len(e),rmse=rmse,peak=peak))
            for a,b in combinations(models,2):
                for s in starts:
                    left=all_errors[a,horizon,s] is not None;right=all_errors[b,horizon,s] is not None
                    tables["migration"].append(dict(vehicle=car,run=run,horizon=horizon,start=origin+s,old=a,new=b,
                        transition=("both_completed" if right else "newly_failed") if left else ("newly_completed" if right else "both_failed")))
        jerk=d.jerk_mps3.abs()
        tables["jerk"].append(dict(vehicle=car,run=run,p95_mps3=jerk.quantile(.95),peak_mps3=jerk.max(),peak_frame=d.frame[jerk.idxmax()]))
    checks={};summary={}
    for label,model in models.items():
        flags,cover=gates(tables,label,model.narx,cfg)
        for row in cover:
            mode=row["mode"];cell=model.narx["modes"][mode]
            n=cell.get("by_vehicle",{}).get(car,{}) if label!="R16" else {"samples":cell["train_samples"],"runs":cell["train_runs"]}
            row.update(vehicle=car,configuration_train_samples=n.get("samples",0),configuration_train_runs=n.get("runs",0))
            row["configuration_coverage"]=row["configuration_train_samples"]>=limits["minimum_samples"] and row["configuration_train_runs"]>=limits["minimum_runs"]
            flags[mode+"_coverage"]=bool(flags[mode+"_coverage"] and row["configuration_coverage"])
        tables["coverage"].extend(cover)
        def mine(name):return [r for r in tables[name] if r["model"]==label]
        releases=[r for r in mine("stationary_release") if r["eligible"]]
        for name,subset in (("stationary_release",releases),("full_release",[r for r in releases if r["full"]])):
            flags[name+"_coverage"]=len({r["run"] for r in subset})>=cfg["round14_policy"]["minimum_release_control_runs"]
            flags[name]=bool(subset) and all(r["passed"] for r in subset)
        checks[label]=flags
        roll_data=mine("rollouts")
        s=dict(planned=sum(r["planned"] for r in roll_data),completed=sum(r["completed"] for r in roll_data),
            negative=sum(r["negative"] for r in roll_data),domain=sum(r["outside"] for r in roll_data),
            failed_state_gates=sum(not v for k,v in flags.items() if k.endswith("_single")),
            failed_state_runs=sum(not r["passed"] for r in mine("states")))
        for kind in ("stop","restart"):
            ev=[r for r in mine("events") if r["kind"]==kind]
            s[kind]=dict(total=len(ev),ontime=sum(r["timing"]=="on_time" for r in ev),
                ontime_complete=sum(r["timing"]=="on_time" and r["complete"] for r in ev),
                interrupted=sum(not r["complete"] for r in ev),early=sum(r["timing"]=="early" for r in ev),
                late=sum(r["timing"]=="late" for r in ev),missed=sum(r["timing"]=="missed" for r in ev))
        for name,items,wrong in [("full_release",[r for r in releases if r["full"]],"false_launch"),
            ("partial_release",[r for r in releases if not r["full"]],"false_launch"),("hold",mine("holds"),"false_motion"),
            ("moving_release",[r for r in mine("controls") if r["eligible"]],"false_stop")]:
            s[name]=dict(eligible=len(items),complete=sum(not r["abort"] for r in items),false=sum(bool(r[wrong]) for r in items))
        summary[label]=s
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(folder/(name+".csv"),index=False)
    return checks,summary


def matched_diagnostics(folder,runs,models,cfg,refs):
    folder.mkdir(parents=True,exist_ok=False)
    details=[];matches=[]
    for case,ref in refs.items():
        candidates=[]
        for run,d in runs:
            # Sign and phase are observed at entry; comparison never seeks a particular future outcome.
            for j in range(7,len(d)-8):
                if d.actual_gear.iat[j-1]!=ref["gear"] or d.phase_applied.iat[j]!=ref["phase"]:continue
                vv=d.speed_mps.iat[j-1]
                if (vv<=.05)!=(ref["v"]<=.05):continue
                dist=((vv-ref["v"])**2+((d.acceleration_mps2.iat[j-1]-ref["a"])/3)**2+
                      ((d.throttle.iat[j]-ref["throttle"])/.1)**2+((d.brake.iat[j]-ref["brake"])/.1)**2)
                candidates.append((float(dist),run,j))
        if not candidates:
            matches.append(dict(case=case,status="no_matching_phase_gear_speed"));continue
        distance,run,j=min(candidates);d=dict(runs)[run];start=j-6;end=j+8
        for label,model in models.items():
            replay=CausalReplay(model,d,cfg["round14_policy"]);path=replay.trajectory(start,end)
            info,steps=trace_event(replay,run,case,start,end,path,d,cfg["round14_policy"])
            matches.append(dict(case=case,status="matched",run=run,model=label,matched_frame=int(d.frame.iat[j]),distance=distance,**info))
            details.extend(dict(row,model=label,matched_frame=int(d.frame.iat[j])) for row in steps)
    pd.DataFrame(matches).to_csv(folder/"first_failures.csv",index=False)
    pd.DataFrame(details).to_csv(folder/"steps.csv",index=False)
