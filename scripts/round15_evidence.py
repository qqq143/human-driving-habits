"""Paired first failures and causal development replays for the round 15 protocol."""
import numpy as np
import pandas as pd

from audit_round12 import load_run
from round14_scoring import coast_controls, release_control, trace_event
from drivedna_offline.personal_driving.launch_response import CausalReplay


def migration(windows, old, new):
    keys=["run","horizon","start","end"]
    cols=["reason","first_failure_step","target_frame","mode","rule","outside","speed"]
    def side(label):
        data=windows[windows.model==label].set_index(keys)[cols].copy()
        if data.index.has_duplicates:raise ValueError("Repeated planned start: "+label)
        data["reason"]=data.reason.fillna("")
        return data.add_prefix(label+"_").sort_index()
    a,b=side(old),side(new)
    if not a.index.equals(b.index):raise ValueError("Models did not use the same planned windows")
    d=a.join(b)
    left,right=d[old+"_reason"],d[new+"_reason"]
    d["transition"]=np.select([left.eq("")&right.eq(""),left.ne("")&right.eq(""),left.eq("")&right.ne("")],
                              ["both_completed","newly_completed","newly_failed"],default="both_failed")
    d["later_domain_after_negative"]=(left.eq("nonphysical_rollout") & right.isin(["outside_full_feature_support","unsupported_dynamics_domain"])
                                        & (d[new+"_first_failure_step"]>d[old+"_first_failure_step"]))
    d["old_model"]=old;d["new_model"]=new
    return d.reset_index()


def release_scores(runs,models,cfg):
    records=[]
    for run,frame in runs:
        for label,model in models.items():
            replay=CausalReplay(model,frame,cfg["round14_policy"])
            for j,end,eligible in coast_controls(frame,cfg["round14_policy"]):
                path=replay.trajectory(j,end)
                first,last=path[0],path[-1]
                score=release_control(replay,j,end,eligible,cfg["stop_evaluation"])
                records.append(dict(run=run,model=label,gear=int(replay.gear[j]),previous_brake=replay.b[j],
                    actual_brake=replay.b[j+1],actual_throttle=replay.t[j+1],entry=replay.v[j],entry_a=replay.a[j],
                    full=abs(replay.b[j]-1.)<=1e-6,complete=not bool(last["reason"]),actual_peak=replay.v[j:end+1].max(),
                    first_raw=first["raw"],first_chosen=first["speed"],first_rule=first["rule"],
                    abort_step=len(path) if last["reason"] else None,abort_frame=last["target_frame"] if last["reason"] else None,
                    **score))
    return pd.DataFrame(records)


def paired_tables(folder,runs,models,cfg,pairs):
    w=pd.read_csv(folder/"windows.csv")
    pairs_df=pd.concat([migration(w,a,b) for a,b in pairs],ignore_index=True)
    pairs_df.to_csv(folder/"window_migrations.csv",index=False)
    counts=pairs_df.groupby(["old_model","new_model","run","horizon","transition"]).size()
    counts.rename("count").to_csv(folder/"migration_counts.csv")
    s=release_scores(runs,models,cfg)
    s.to_csv(folder/"full_release.csv",index=False)
    return s


def focus_replay(out,runs,models,cfg,windows_dir,cases):
    """Return per-step reset/free traces, plus first different accepted model output."""
    out.mkdir(parents=True,exist_ok=False)
    specs=cfg["round14_policy"]
    runs=dict(runs)
    logs=[]; summaries=[]; disagreements=[]
    for run,kind,frame,horizon in cases:
        data=runs[run];origin=int(data.frame.iloc[0])
        refs=pd.read_csv(windows_dir/("windows.csv" if kind=="rollout" else "events.csv"))
        refs=refs[refs.run==run]
        if kind=="rollout":
            refs=refs[(refs.start==frame)&(refs.horizon==horizon)]
        else:
            refs=refs[(refs.actual_frame==frame)&(refs.kind==kind)]
        spans=refs[["start","end"]].drop_duplicates()
        if len(spans)!=1:raise ValueError("No unique recorded window: "+str((run,kind,frame,horizon)))
        start,end=map(int,spans.iloc[0])
        key=dict(run=run,kind=kind,case_frame=frame)
        traces={}
        for label,model in models.items():
            r=CausalReplay(model,data,specs)
            path=r.trajectory(start-origin,end-origin)
            info,steps=trace_event(r,run,kind,start-origin,end-origin,path,data,specs)
            split=frame-start-1
            at=steps[split] if 0<=split<len(steps) and kind!="rollout" else {}
            first_launch=next((p["target_frame"] for p in path if p["mode"]=="launch"),None)
            first_power=next((p["target_frame"] for p in path if p["throttle"]>.01),None)
            def where_mode(row):
                return row.get("free_mode") if row else None
            summaries.append(dict(**key,model=label,start=start,end=end,at_event_mode=where_mode(at),
                at_event_throttle=at.get("actual_throttle"),at_event_actual_speed=at.get("actual_speed"),
                at_event_prediction=at.get("free_speed"),first_free_launch_frame=first_launch,first_predicted_power_frame=first_power,
                **info))
            for line in steps:
                j=line["step"]-1
                obs=r.single(start-origin+j,True)
                line["observed_acceleration"]=obs["acceleration"]
                line["observed_previous_version_rule"]=obs.get("round14_rule")
                if j<len(path):line["free_previous_version_rule"]=path[j].get("round14_rule")
                logs.append(dict(line,case_frame=frame,model=label))
            traces[label]=path
        names=list(models)
        for i,label in enumerate(names[1:],1):
            for older in names[:i]:
                old,new=traces[older],traces[label]
                first=next(((a,b) for a,b in zip(old,new) if abs(a["speed"]-b["speed"])>1e-8
                       or a["mode"]!=b["mode"] or a["reason"]!=b["reason"]),None)
                row=dict(**key,older=older,newer=label)
                if first:
                    for prefix,p in zip(("old","new"),first):
                        row.update({prefix+"_"+k:p[k] for k in ("target_frame","input_speed","input_acceleration","mode",
                                   "rule","raw","speed","acceleration","reason","outside")})
                for prefix,p in (("old",old[-1]),("new",new[-1])):
                    row[prefix+"_first_rejected_frame"]=p["target_frame"] if p["reason"] else None
                    row[prefix+"_first_rejected_field"]=p["outside"] if p["reason"] else None
                disagreements.append(row)
    pd.DataFrame(logs).to_csv(out/"steps.csv",index=False)
    pd.DataFrame(summaries).to_csv(out/"first_failures.csv",index=False)
    pd.DataFrame(disagreements).to_csv(out/"first_model_divergence.csv",index=False)

