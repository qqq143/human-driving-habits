"""Three-way scoring with the frozen round 12 event and rollout definitions."""
import numpy as np
import pandas as pd

from round12_scoring import Replay, score_run
from audit_round13 import diagnose_window

TABLES = ("steps","states","windows","rollouts","events","holds","controls")


def gates(tables, label, narx, cfg):
    model_cfg = cfg["model"]
    spec = cfg["stop_evaluation"]
    def selected(table):
        return [r for r in tables[table] if r["model"]==label]
    flags, coverage = {}, []
    for mode,cell in narx["modes"].items():
        rows=[r for r in selected("states") if r["mode"]==mode]
        count=sum(r["samples"] for r in rows)
        count_runs=len({r["run"] for r in rows})
        flags[mode+"_coverage"]=(min(cell["train_samples"],count)>=model_cfg["minimum_samples"]
            and min(cell["train_runs"],count_runs)>=model_cfg["minimum_runs"]
            and cell["checks"]["solver"] and cell["checks"]["rank"])
        flags[mode+"_single"]=bool(rows) and all(r["passed"] for r in rows)
        coverage.append(dict(model=label,mode=mode,narx_train_samples=cell["train_samples"],
                             narx_train_runs=cell["train_runs"],scoring_samples=count,scoring_runs=count_runs,
                             solver=cell["checks"]["solver"],rank=cell["checks"]["rank"]))
    stops=[r for r in selected("events") if r["kind"]=="stop"]
    restarts=[r for r in selected("events") if r["kind"]=="restart"]
    controls=[r for r in selected("controls") if r["eligible"]]
    holds=selected("holds")
    flags.update(
        recursive=bool(selected("rollouts")) and all(r["passed"] for r in selected("rollouts")),
        special_coverage=(len({r["run"] for r in stops if r["fast"]})>=spec["minimum_event_runs"]
                          and len({r["run"] for r in controls})>=spec["min_control_runs"]),
        stop_timing_and_error=bool(stops) and all(r["passed"] for r in stops),
        moving_controls=bool(controls) and all(not r["abort"] for r in controls)
                        and sum(r["false_stop"] for r in controls)<=spec["max_false_stops"],
        hold=bool(holds) and all(r["passed"] for r in holds),
        restart=bool(restarts) and all(r["passed"] for r in restarts))
    return {name:bool(v) for name,v in flags.items()},coverage


def common_scores(runs, models, windows, cfg):
    index=["run","horizon","start"]
    complete=windows.assign(done=windows.reason.eq("")).pivot(index=index,columns="model",values="done")
    if complete.isna().any().any() or set(complete)!=set(models):
        raise ValueError("Models used different planned windows")
    shared=complete.all(axis=1)
    rows=[]
    for name,d in runs:
        for horizon in cfg["rollout"]["horizons_seconds"]:
            flags=shared.loc[(name,horizon)]
            starts=flags.index[flags]
            for label,model in models.items():
                replay=Replay(model,d)
                residuals=[]
                for frame in starts:
                    start=int(frame-d.frame.iloc[0])
                    history=replay.trajectory(start,start+round(horizon/model.narx["dt"]))
                    if history[-1]["reason"]:
                        raise ValueError("Common subset failed on replay")
                    residuals.extend(p["speed"]-p["actual_target_speed"] for p in history)
                rows.append(dict(run=name,horizon=horizon,model=label,planned=len(flags),
                    completed_common=len(starts),scored_frames=len(residuals),
                    common_rmse=np.sqrt(np.mean(np.square(residuals))) if residuals else None,
                    common_peak=max(map(abs,residuals)) if residuals else None))
    shared.name="completed_by_all"
    return rows,shared


def evaluate_set(folder,runs,models,cfg,trace_labels=()):
    folder.mkdir(exist_ok=False)
    tables={key:[] for key in TABLES}
    jerk=[]
    for name,d in runs:
        for label,model in models.items():
            score_run(name,d,label,model,cfg,tables)
        absolute=d.jerk_mps3.abs()
        jerk.append(dict(run=name,samples_absolute_jerk=int(absolute.count()),
            p95_mps3=absolute.quantile(.95),peak_mps3=absolute.max(),peak_frame=d.frame[absolute.idxmax()]))
    windows=pd.DataFrame(tables["windows"])
    common,shared=common_scores(runs,models,windows,cfg)
    windows=windows.join(shared,on=["run","horizon","start"])
    windows.to_csv(folder/"windows.csv",index=False)
    for key in TABLES:
        if key!="windows":
            pd.DataFrame(tables[key]).to_csv(folder/(key+".csv"),index=False)
    events=pd.DataFrame(tables["events"])
    if not events.empty:
        tolerance=cfg["stop_evaluation"]["max_abs_timing_frames"]
        events["timing"]=np.select(
            [events.reason.ne("detected"),events.lag.lt(-tolerance),events.lag.gt(tolerance)],
            [events.reason,"early","late"],default="on_time")
        columns=["predicted_frame","lag","timing","terminal_reason","overestimate","passed"]
        paired=events.pivot(index=["run","kind","actual_frame"],columns="model",values=columns)
        paired.columns=["_".join(names) for names in paired.columns]
        paired.to_csv(folder/"event_comparison.csv")
    pd.DataFrame(jerk).to_csv(folder/"jerk.csv",index=False)
    pd.DataFrame(common).to_csv(folder/"common_windows.csv",index=False)

    steps=pd.DataFrame(tables["steps"]).set_index(["run","model","frame"])
    approach,diagnostics,details=[],[],[]
    frames=dict(runs)
    for key in ("events","controls","holds"):
        for r in tables[key]:
            kind=r.get("kind",key)
            run,label=r["run"],r["model"]
            if kind=="stop":
                for offset in (-3,-2,-1,0):
                    idx=(run,label,r["actual_frame"]+offset)
                    if idx not in steps.index:continue
                    s=steps.loc[idx]
                    approach.append(dict(run=run,model=label,stop_frame=r["actual_frame"],offset=offset,
                        frame=idx[-1],entry=s.v,actual=s.actual,prediction=s.prediction,
                        raw=s.raw,mode=s["mode"],rule=s.rule,error=s.error,fast=r["fast"]))
            if label not in trace_labels or kind not in ("restart","controls"):
                continue
            d=frames[run]
            replay=Replay(models[label],d)
            summary,trace=diagnose_window(replay,run,kind,int(r["start"]-d.frame.iloc[0]),
                                          int(r["end"]-d.frame.iloc[0]),r.get("eligible",True))
            diagnostics.append(dict(**summary,model=label))
            details.extend(dict(**line,model=label) for line in trace)
    approach=pd.DataFrame(approach)
    approach.to_csv(folder/"approach.csv",index=False)
    if len(approach):
        scores=approach.groupby(["model","run","offset"]).error.agg(
            count="count",mean="mean",rmse=lambda x:np.sqrt(np.mean(x*x)),peak=lambda x:x.abs().max())
        scores.to_csv(folder/"approach_metrics.csv")
    if diagnostics:
        pd.DataFrame(diagnostics).to_csv(folder/"special_first_failure.csv",index=False)
        pd.DataFrame(details).to_csv(folder/"special_step_trace.csv",index=False)
    flags,coverage={},[]
    for label,model in models.items():
        flags[label],rows=gates(tables,label,model.narx,cfg)
        coverage.extend(rows)
    pd.DataFrame(coverage).to_csv(folder/"coverage.csv",index=False)
    return flags

