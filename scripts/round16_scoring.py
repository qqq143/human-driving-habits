"""Inherited R14–15 gates plus descriptive zero-pedal controls and traceable branches."""
from itertools import groupby

import numpy as np
import pandas as pd

from round14_scoring import evaluate,trace_event
from round15_evidence import paired_tables
from drivedna_offline.personal_driving.launch_response import CausalReplay


def coasting_controls(runs,models,cfg):
    rows=[]
    threshold=cfg["stop_evaluation"]["near_zero_mps"]
    count=cfg["stop_evaluation"]["consecutive_frames"]
    def first_moving(speeds):
        return next((i for i in range(len(speeds)-count+1) if min(speeds[i:i+count])>threshold),None)
    for run,d in runs:
        idle=(d.actual_throttle.eq(0)&d.actual_brake.eq(0)).to_numpy()
        spans=[]
        for flag,indices in groupby(range(2,len(d)),key=lambda k:idle[k]):
            indices=list(indices)
            if not flag:
                continue
            end=indices[-1]
            start=next((k-1 for k in indices if d.actual_gear.iloc[k-1]==1 and d.speed_mps.iloc[k-1]<=threshold),None)
            if start is not None and end-start>=count:
                spans.append((start,end))
        for label,model in models.items():
            replay=CausalReplay(model,d,cfg["round14_policy"])
            for start,end in spans:
                actual=first_moving(replay.v[start+1:end+1])
                path=replay.trajectory(start,end)
                predicted=first_moving([p["speed"] for p in path if not p["reason"]])
                rows.append(dict(run=run,model=label,start=int(replay.frames[start]),end=int(replay.frames[end]),
                    actual_motion=actual is not None,predicted_motion=predicted is not None,complete=not path[-1]["reason"],
                    actual_frame=None if actual is None else int(replay.frames[start+1+actual]),
                    predicted_frame=None if predicted is None else int(replay.frames[start+1+predicted]),
                    passed=not path[-1]["reason"] and (actual is None)==(predicted is None),abort=path[-1]["reason"]))
    return pd.DataFrame(rows,columns=["run","model","start","end","actual_motion","predicted_motion","complete",
                                     "actual_frame","predicted_frame","passed","abort"])


def score(folder,runs,models,cfg,primary):
    checks=evaluate(folder,runs,models,cfg,primary)
    pairs=[("round14","round15")]+[("round15",m) for m in models if m not in ("round14","round15")]
    releases=paired_tables(folder,runs,models,cfg,pairs)
    coast=coasting_controls(runs,models,cfg)
    coast.to_csv(folder/"coasting_controls.csv",index=False)
    states=pd.read_csv(folder/"states.csv")
    roll=pd.read_csv(folder/"rollouts.csv")
    events=pd.read_csv(folder/"events.csv")
    restart=pd.read_csv(folder/"restart_events.csv")
    controls=pd.read_csv(folder/"controls.csv")
    holds=pd.read_csv(folder/"holds.csv")
    summary={}
    for name in models:
        ev=events[events.model==name];w=roll[roll.model==name]
        stationary=releases[(releases.model==name)&releases.eligible]
        full=stationary[stationary.full]
        checks[name]["full_release_coverage"]=full.run.nunique()>=cfg["round14_policy"]["minimum_release_control_runs"]
        checks[name]["full_release"]=bool(len(full) and full.passed.all())
        motion=coast[(coast.model==name)&coast.actual_motion];static=coast[(coast.model==name)&~coast.actual_motion]
        neutral=restart[(restart.model==name)&restart.gear_before.eq(0)]
        move=controls[controls.model.eq(name)&controls.eligible];hold=holds[holds.model.eq(name)]
        item=dict(planned=int(w.planned.sum()),completed=int(w.completed.sum()),negative=int(w.negative.sum()),
            domain=int(w.outside.sum()),full_eligible=len(full),full_complete=int(full.complete.sum()),
            full_false=int(full.false_launch.sum()),partial_eligible=len(stationary)-len(full),
            partial_complete=int(stationary[~stationary.full].complete.sum()),release_false=int(stationary.false_launch.sum()),
            genuine_coast_controls=len(motion),genuine_coast_correct=int(motion.passed.sum()),
            static_coast_false=int(static.predicted_motion.sum()),moving_controls_complete=int(move.abort.isna().sum()),
            moving_controls_eligible=len(move),moving_false=int(move.false_stop.sum()),hold_complete=int(hold.abort.isna().sum()),
            hold_total=len(hold),hold_false=int(hold.false_motion.notna().sum()),neutral_n=len(neutral),
            neutral_rmse=float(np.sqrt(np.mean(neutral.overestimate**2))) if len(neutral) else None,
            state_gates={mode:int(g.passed.sum()) for mode,g in states[states.model==name].groupby("mode")})
        for kind,g in ev.groupby("kind"):
            item[kind+"_total"]=len(g);item[kind+"_ontime"]=int(g.timing.eq("on_time").sum())
            item[kind+"_ontime_complete"]=int((g.timing.eq("on_time")&g.terminal_reason.isna()).sum())
            item[kind+"_timing"]={str(k):int(v) for k,v in g.timing.value_counts().items()}
        summary[name]=item
    return checks,summary


def choose_components(summary,training):
    base=summary["round15"]
    def keeps_events(s):
        return all(s[k]>=base[k] for k in ("restart_ontime","restart_ontime_complete","stop_ontime","stop_ontime_complete",
                   "genuine_coast_correct","partial_complete","moving_controls_complete","hold_complete")) and all(
                   s[k]<=base[k] for k in ("release_false","moving_false","hold_false","static_coast_false"))
    def test(name,s):
        if name=="coast":
            return training["coast"]["admitted_train"] and s["negative"]<base["negative"] and s["completed"]>base["completed"] and keeps_events(s)
        if name=="waiting":
            return training["waiting"]["admitted_train"] and s["neutral_n"]==base["neutral_n"] and s["neutral_n"]>0 and s["neutral_rmse"]<base["neutral_rmse"] and keeps_events(s)
        return s["full_complete"]>base["full_complete"] and s["full_false"]<=base["full_false"] and keeps_events(s)
    admitted=[k for k in ("release","coast","waiting") if test(k,summary[k])]
    return admitted,test


def focus(folder,runs,models,cfg,spans):
    folder.mkdir(exist_ok=False)
    histories=[];first=[]
    data=dict(runs)
    for run,kind,begin,end,anchor in spans:
        d=data[run];origin=int(d.frame.iloc[0])
        for label,model in models.items():
            replay=CausalReplay(model,d,cfg["round14_policy"])
            path=replay.trajectory(begin-origin,end-origin)
            info,rows=trace_event(replay,run,kind,begin-origin,end-origin,path,d,cfg["round14_policy"])
            first.append(dict(run=run,kind=kind,anchor=anchor,model=label,start=begin,end=end,**info))
            for row in rows:
                j=int(row["frame"])-origin-1
                p=replay.single(j,True);idx=row["step"]-1
                row["actual_forward_prior"]=d.forward_speed_mps.iloc[j]
                row["prior_api_acceleration"]=d.forward_api_acceleration_mps2.iloc[j]
                row["observed_previous_version"]=p.get("round15_speed")
                row["free_previous_version"]=path[idx].get("round15_speed") if idx<len(path) else None
                row["throttle_age"]=int(replay.clock[j+1,0])
                histories.append(dict(model=label,anchor=anchor,**row))
    pd.DataFrame(first).to_csv(folder/"first_failures.csv",index=False)
    pd.DataFrame(histories).to_csv(folder/"steps.csv",index=False)

