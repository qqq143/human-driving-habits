"""Freeze train-only stop-transition overlay, then score sealed whole runs in pairs."""
import argparse
from pathlib import Path
import shutil
import sys
import traceback
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd

from audit_round12 import BASE,load_run,stop_indices
from round12_scoring import score_run
from drivedna_offline.personal_driving.stop_transition import StopModel,fit_transition
from drivedna_offline.personal_driving.low_speed.receipts import verify_capture
from drivedna_offline.simulation.common import read_json, write_json, file_digest, utc_now

CONFIG=ROOT/"configs/round12_identification.json"
CODE=["scripts/round12.py","scripts/audit_round12.py","scripts/round12_scoring.py",
      "drivedna_offline/personal_driving/stop_transition.py","drivedna_offline/personal_driving/extensions/hybrid.py",
      "drivedna_offline/personal_driving/low_speed/evaluate.py","drivedna_offline/personal_driving/low_speed/receipts.py"]


def capture_data(folder):
    m=verify_capture(folder)
    if (m["status"]!="passed" or m["source_kind"]!="carla_simulation" or m["actual_runs"]!=len(m["config"]["plans"])
            or any(r["status"]!="passed" or r["collision_events"] or not r["cleanup"]["success"]
                   or r["cleanup"]["remaining_actor_ids"] or r["initialization"]["original_settings"]!=r["cleanup"]["restored_settings"]
                   for r in m["results"])):
        raise ValueError("Capture, cleanup or integrity incomplete")
    return m


def score_set(folder, runs, base, transition, cfg):
    folder.mkdir(exist_ok=False)
    tables={k:[] for k in ("steps","states","windows","rollouts","events","holds","controls")}
    for name,d in runs:
        for label,params in [("baseline",None),("candidate",transition)]:
            score_run(name,d,label,StopModel(base,params),cfg,tables)
    for name,rows in tables.items():
        pd.DataFrame(rows).to_csv(folder/(name+".csv"),index=False)
    rollout=pd.DataFrame(tables["windows"])
    keys=["run","horizon","start"]
    if not rollout[rollout.model=="baseline"][keys].reset_index(drop=True).equals(
        rollout[rollout.model=="candidate"][keys].reset_index(drop=True)):
        raise ValueError("Paired windows differ")
    events=pd.DataFrame(tables["events"])
    if events.empty:
        comparison=pd.DataFrame(columns=["run","kind","actual_frame"])
    else:
        comparison=events.pivot(index=["run","kind","actual_frame"],columns="model",
            values=["predicted_frame","lag","overestimate","reason","passed","raw_mps","pred_mps"])
        comparison.columns=["_".join(col) for col in comparison.columns]
        comparison=comparison.reset_index()
    comparison.to_csv(folder/"event_comparison.csv",index=False)
    def candidate(key):
        return [x for x in tables[key] if x["model"]=="candidate"]
    s=cfg["stop_evaluation"]
    gates={}
    for mode,cell in base["modes"].items():
        groups=[r for r in candidate("states") if r["mode"]==mode]
        gates[mode+"_coverage"]=bool(cell["train_samples"]>=cfg["model"]["minimum_samples"] and
            cell["train_runs"]>=cfg["model"]["minimum_runs"] and sum(r["samples"] for r in groups)>=cfg["model"]["minimum_samples"]
            and len(groups)>=cfg["model"]["minimum_runs"] and cell["checks"]["rank"] and cell["checks"]["solver"])
        gates[mode+"_one_step"]=bool(groups) and all(bool(r["passed"]) for r in groups)
    stops=[r for r in candidate("events") if r["kind"]=="stop"]
    controls=[r for r in candidate("controls") if r["eligible"]]
    spec_coverage=(len({r["run"] for r in stops if r["fast"]})>=s["minimum_event_runs"] and
                   len({r["run"] for r in controls})>=s["min_control_runs"])
    gates.update(recursive=all(bool(r["passed"]) for r in candidate("rollouts")),special_coverage=spec_coverage,
        stop_timing_and_error=bool(stops) and all(bool(r["passed"]) for r in stops),
        moving_controls=bool(controls) and sum(r["false_stop"] for r in controls)<=s["max_false_stops"] and all(not r["abort"] for r in controls),
        hold=bool(candidate("holds")) and all(bool(r["passed"]) for r in candidate("holds")),
        restart=any(r["kind"]=="restart" for r in candidate("events")) and
                all(bool(r["passed"]) for r in candidate("events") if r["kind"]=="restart"))
    return {k:bool(v) for k,v in gates.items()}


def freeze(capture,out):
    old=read_json(BASE/"manifest.json")
    for path,sha in old["artifacts"].items():
        if file_digest(ROOT/path)!=sha:raise ValueError("Changed historical archive: "+path)
    manifest=capture_data(capture)
    cfg=read_json(CONFIG)
    if cfg!=manifest["config"] or (ROOT/cfg["historical_evaluation"]).resolve()!=BASE:
        raise ValueError("Capture plan mismatch")
    for key in ("vehicle","map_hash","route"):
        if manifest["suite"][key]!=old["suite"][key]:raise ValueError("Geometry or vehicle mismatch")
    if cfg["model"]!=old["config"]["model"] or cfg["rollout"]!=old["config"]["rollout"] or cfg["velocity_signal"]!="speed_norm":
        raise ValueError("Protocol mismatch")
    ids=set()
    digests=set()
    training=[]
    development=[]
    entries=[]
    train_events=[]
    sources={}
    def add(folder,plan,previous):
        rid=plan["id"]
        source=folder/"runs"/rid
        report=read_json(source/"report.json")
        h=file_digest(source/"steps.csv")
        if report["role"]!=plan["role"] or rid in ids or h in digests or report["status"]!="passed":
            raise ValueError("Role, completion or isolation failure: "+rid)
        ids.add(rid)
        digests.add(h)
        role="development" if previous and plan["role"]=="validation" else plan["role"]
        entries.append(dict(id=rid,capture=folder.name,role=role,steps_sha256=h))
        if role!="validation":
            d=load_run(folder,rid)
            if role=="development":
                development.append((rid,d))
                return
            training.append((rid,d))
            v=d.speed_mps.to_numpy()
            for i in stop_indices(v):
                if d.brake[i]>0 and v[i-1]>=cfg["stop_evaluation"]["fast_entry_mps"]:
                    record=dict(run=rid,capture=folder.name)
                    for side,j in [("before",i-1),("after",i)]:
                        for col in ("frame","forward_speed_mps","speed_mps","actual_gear","actual_brake","actual_throttle","acceleration_mps2"):
                            record[side+"_"+col]=d[col][j]
                    train_events.append(record)
    for row in old["input_roles"]:
        folder=ROOT/"reports/low_speed"/row["capture"]
        if row["capture"] not in sources:
            capture_data(folder)
            sources[row["capture"]]=file_digest(folder/"manifest.json")
        if row["steps_sha256"]!=file_digest(folder/"runs"/row["id"]/"steps.csv"):raise ValueError("Historical input changed")
        add(folder,row,True)
    for plan in cfg["plans"]:
        add(capture,plan,False)
    base=read_json(Path(old["model_directory"])/"model.json")
    if base["delay_steps"]!=0:raise ValueError("Zero-delay NARX required")
    transition=fit_transition(training,cfg["stop_evaluation"])
    pd.DataFrame(train_events).to_csv(out/"training_events.csv",index=False)
    shutil.copy2(Path(old["model_directory"])/"model.json",out/"narx.json")
    shutil.copy2(CONFIG,out/"config.json")
    write_json(out/"transition.json",transition)
    dev=score_set(out/"development",development,base,transition,cfg)
    write_json(out/"development_checks.json",dev)
    receipt=dict(status="frozen",created_utc=utc_now(),baseline=BASE.name,baseline_sha256=file_digest(BASE/"manifest.json"),
        capture=str(capture.resolve()),capture_sha256=file_digest(capture/"manifest.json"),roles=entries,
        old_capture_hashes=sources,code={p:file_digest(ROOT/p) for p in CODE},
        files={p:file_digest(out/p) for p in ("config.json","narx.json","transition.json")},
        protocol="Fixed original NARX coefficients, delay and full support; train-only 3-NN brake transition. Near-zero speed is training hold median. Score each sustained stop or restart once from six frames before onset. An aborted moving control or hold is incomplete. Events use three consecutive threshold samples, missed or late transitions fail.")
    write_json(out/"freeze.json",receipt)


def confirm(folder,out):
    receipt=read_json(folder/"freeze.json")
    for f,h in receipt["files"].items():
        if file_digest(folder/f)!=h:raise ValueError("Frozen weights/config changed")
    for f,h in receipt["code"].items():
        if file_digest(ROOT/f)!=h:raise ValueError("Frozen implementation changed: "+f)
    cap=Path(receipt["capture"])
    if file_digest(cap/"manifest.json")!=receipt["capture_sha256"]:raise ValueError("Changed capture")
    capture_data(cap)
    runs=[]
    cfg=read_json(folder/"config.json")
    plans={p["id"] for p in cfg["plans"] if p["role"]=="validation"}
    for entry in receipt["roles"]:
        if entry["role"]=="validation":
            if entry["id"] not in plans or entry["capture"]!=cap.name:raise ValueError("Invalid confirmation role")
            runs.append((entry["id"],load_run(cap,entry["id"])))
    if {name for name,_ in runs}!=plans:raise ValueError("Incomplete confirmation")
    criteria=score_set(out/"paired",runs,read_json(folder/"narx.json"),read_json(folder/"transition.json"),cfg)
    status="passed" if all(criteria.values()) else "failed" if criteria["special_coverage"] else "insufficient_evidence"
    write_json(out/"manifest.json",dict(status=status,checks=criteria,freeze=str(folder.resolve()),
        freeze_sha256=file_digest(folder/"freeze.json"),capture=cap.name,runs=sorted(plans),mpc_runs=0,
        artifacts={p.name:file_digest(p) for p in (out/"paired").glob("*.csv")}))
    return 0 if status=="passed" else 2


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("freeze").add_argument("--capture",type=Path,required=True)
    sub.add_parser("confirm").add_argument("--freeze",type=Path,required=True)
    args=parser.parse_args()
    out=ROOT/"reports/round12"/(args.action+"_"+utc_now().replace(":","").replace("-","")+"_"+uuid4().hex[:8])
    out.mkdir(parents=True,exist_ok=False)
    print(out,flush=True)
    try:
        code=0
        if args.action=="freeze":freeze(args.capture.resolve(),out)
        else:code=confirm(args.freeze,out)
    except (Exception,KeyboardInterrupt):
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    sys.exit(code)

