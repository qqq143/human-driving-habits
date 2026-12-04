"""Develop paired dynamics, seal the training and selection, and score that exact capture."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys
import traceback

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audit_round12 import load_run
from audit_round13 import check_telemetry
from collect_round17 import config_at,new_folder
from round17_archive import RAW,baselines,checked,load_freeze,models_for,records
from round17_scoring import assess,matched_diagnostics
from round17_studies import response_pairs,brake_observability
from drivedna_offline.personal_driving.shared_vehicle import fit_shared
from drivedna_offline.round5.common import seal,load_sealed
from drivedna_offline.simulation.common import file_digest,read_json,write_json

CONFIG=ROOT/"configs/round17.json"
CODE=("scripts/round17.py","scripts/round17_archive.py","scripts/round17_scoring.py","scripts/round17_studies.py",
      "scripts/round17_report.py","scripts/verify_round17.py","scripts/collect_round17.py","drivedna_offline/personal_driving/shared_vehicle.py",
      "drivedna_offline/personal_driving/extensions/hybrid.py","drivedna_offline/personal_driving/launch_response.py",
      "drivedna_offline/personal_driving/low_speed/collect.py","drivedna_offline/simulation/session.py",
      "scripts/round13_scoring.py","scripts/round14_scoring.py","scripts/audit_round12.py","scripts/audit_round13.py",
      "scripts/round16_studies.py","scripts/verify_round15.py","scripts/round16_archive.py")


def materialize(rows,role):
    result={}
    for row in rows:
        if row["role"]!=role:raise ValueError("Wrong role passed to "+role+" loader")
        d=load_run(RAW/row["raw"],row["id"])
        check_telemetry(d,row["dt"])
        if len(d)!=row["rows"]:raise ValueError("Capture length mismatch")
        result[row["id"]]=d
    return result


def inventory(out,rows,cfg):
    old=read_json(ROOT/cfg["previous_freeze"]/"freeze.json")
    inherited={(r["capture"],r["id"]):r["role"] for r in old["roles"]}
    current={(r["raw"],r["id"]):r for r in rows}
    fresh_raw={r["raw"] for r in rows}
    result=[]
    ids=[];hashes=[]
    for folder in sorted(RAW.glob("capture_*")):
        if not (folder/"manifest.json").is_file():continue
        m=read_json(folder/"manifest.json");suite=m.get("suite") or {};plans=m["config"]["plans"]
        actual={r["id"]:r for r in m.get("results",[])}
        for plan in plans:
            r=actual.get(plan["id"],{});key=(folder.name,plan["id"]);rec=current.get(key)
            hist=inherited.get(key);r17role=rec["role"] if rec else "development_opened" if hist in ("development","validation") else "historical_train" if hist=="train" else "excluded"
            src=folder/"runs"/plan["id"]/"steps.csv"
            sha=file_digest(src) if src.exists() else None
            init=r.get("initialization") or {};bind=init.get("vehicle_binding",{});rawrole=plan.get("round17_role",plan["role"])
            if plan["id"].startswith("r17_probe_"):r17role="excluded_probe"
            if folder.name not in fresh_raw and sha:
                ids.append(plan["id"]);hashes.append(sha)
            result.append(dict(raw=folder.name,id=plan["id"],source_qualified_id=folder.name+"/"+plan["id"],role=r17role,
                original_role=rawrole,status=r.get("status","not_executed"),frames=r.get("rows",0),sha256=sha,
                configured_blueprint=suite.get("vehicle"),actual_type_id=bind.get("type_id"),physics_sha256=bind.get("physics_sha256"),
                physics_evidence="actor_readback" if bind else "unrecorded",map=suite.get("map"),map_sha256=suite.get("map_hash"),
                step_s=m["config"]["model"]["dt"],schedule=plan.get("timing_profile"),schedule_sha256=digest_schedule(m),
                launch_throttle=plan.get("launch_throttle"),normal_brake=plan.get("normal_brake"),seed=plan.get("seed")))
    table=pd.DataFrame(result)
    table["repeated_id"]=table.id.duplicated(keep=False)
    table["repeated_source_bytes"]=table.sha256.notna() & table.sha256.duplicated(keep=False)
    table.to_csv(out/"carla_inventory.csv",index=False)
    if set(hashes)&{r["steps_sha256"] for r in rows} or set(ids)&{r["id"] for r in rows}:
        raise ValueError("Fresh run overlaps an archived source")
    return table


def digest_schedule(batch):
    from drivedna_offline.simulation.common import digest
    return digest(batch["config"].get("schedule",[]))


def old_development(out,cfg,previous,baseline):
    old=read_json(ROOT/cfg["previous_freeze"]/"freeze.json")
    data={}
    for row in old["confirmation"]:
        d=load_run(RAW/row["capture"],row["id"]);check_telemetry(d,previous["model"]["dt"])
        data[row["id"]]=d
    folder=out/"opened_round16"
    checks,_=assess(folder,"tesla",list(data.items()),{"R16":baseline},previous)
    reference=ROOT/cfg["opened_round16"]
    if checks["R16"]!=read_json(reference/"manifest.json")["checks"]["candidate"]:
        raise ValueError("Inherited scoring gates differ on historical runs")
    for table,cols in [("steps",["run","frame","mode","raw","prediction","actual","error","outside","rule"]),
                       ("windows",["run","start","horizon","target_frame","first_failure_step","speed","raw","reason","outside"])]:
        before=pd.read_csv(reference/"paired"/(table+".csv")).query("model=='candidate'")[cols].reset_index(drop=True)
        after=pd.read_csv(folder/(table+".csv"))[cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(before,after,check_dtype=False,rtol=0,atol=1e-8)
    refs={}
    for case,run,frame in (("rapid_brake","r16_validation_06",10648),("early_launch","r16_validation_10",13820),("zero_pedal","r16_validation_05",9906)):
        d=data[run];j=frame-int(d.frame.iat[0])
        refs[case]=dict(reference_run=run,frame=frame,gear=int(d.actual_gear.iat[j-1]),phase=str(d.phase_applied.iat[j]),
            v=float(d.speed_mps.iat[j-1]),a=float(d.acceleration_mps2.iat[j-1]),brake=float(d.brake.iat[j]),throttle=float(d.throttle.iat[j]),
            entry_forward=float(d.forward_speed_mps.iat[j-1]),actual=float(d.speed_mps.iat[j]),forward=float(d.forward_speed_mps.iat[j]),
            previous_api=float(d.forward_api_acceleration_mps2.iat[j-1]),target_api=float(d.forward_api_acceleration_mps2.iat[j]))
    return refs


def improvement(folder,summary,old,new):
    common=pd.read_csv(folder/"common_windows.csv");pair="|".join(sorted([old,new]))
    def metric(label):
        group=common[(common.comparison==pair)&(common.model==label)&(common.scored_frames>0)]
        return float(np.sqrt(np.average(group.rmse**2,weights=group.scored_frames))) if len(group) else None
    a,b=summary[old],summary[new];rmse_old,rmse_new=metric(old),metric(new)
    rules=dict(coverage=b["completed"]>=a["completed"],
         error=rmse_new is not None and rmse_old is not None and rmse_new<rmse_old,
         states=b["failed_state_gates"]<=a["failed_state_gates"] and b["failed_state_runs"]<=a["failed_state_runs"],
         stop=b["stop"]["ontime_complete"]>=a["stop"]["ontime_complete"],
         restart=b["restart"]["ontime_complete"]>=a["restart"]["ontime_complete"])
    return dict(old=old,new=new,old_common_rmse=rmse_old,new_common_rmse=rmse_new,
                rules=rules,admitted=all(rules.values()))


def develop(out,capture,freeze):
    cfg,previous=config_at(CONFIG);baseline=baselines(cfg)
    cap_sha=file_digest(capture/"manifest.json")
    rows=records(capture,cfg,previous)
    train=[r for r in rows if r["role"]=="train"];dev=[r for r in rows if r["role"]=="development"]
    if any(r["vehicle"]==cfg["unseen"] for r in train+dev):raise ValueError("Unseen vehicle entered model development")
    inventory(out,rows,cfg)
    refs=old_development(out,cfg,previous,baseline)
    write_json(out/"reference_cases.json",refs)
    td=materialize(train,"train");dd=materialize(dev,"development")
    paired=response_pairs(out,train,td);brake_observability(out,train,td,previous)
    shared_settings=dict(previous["model"],delay_steps=cfg["fit"]["delay_steps"],regularization=cfg["fit"]["regularization"])
    subset=[r for r in train if r["vehicle"]==cfg["primary"]]
    weights={"A":fit_shared(train,td,shared_settings,False),"B":fit_shared(train,td,shared_settings,True),
             "A_tesla_only":fit_shared(subset,{r["id"]:td[r["id"]] for r in subset},shared_settings,False)}
    write_json(out/"weights.json",weights)
    selected={};decisions={};development={}
    for car in sorted({r["vehicle"] for r in dev}):
        group=[r for r in dev if r["vehicle"]==car];models=models_for(car,group[0]["binding"],weights,baseline,cfg)
        runs=[(r["id"],dd[r["id"]]) for r in group]
        folder=out/("development_"+car)
        checks,summary=assess(folder,car,runs,models,previous)
        matched_diagnostics(folder/"matched_replays",runs,models,previous,refs)
        decisions[car]=[improvement(folder,summary,"A","B")]
        chosen="B" if decisions[car][0]["admitted"] else "A"
        if car==cfg["primary"]:
            decisions[car].append(improvement(folder,summary,"R16",chosen))
            if not decisions[car][-1]["admitted"]:chosen="R16"
        selected[car]=chosen;development[car]=dict(checks=checks,summary=summary)
    selection=dict(selected=selected,decisions=decisions,unseen_scored=["A","B"],development=development,
                   matched_training_cells=len(paired))
    write_json(out/"selection.json",selection);shutil.copyfile(CONFIG,out/"config.json")
    checked(capture/"manifest.json",cap_sha)
    receipt=dict(schema="round17-freeze-v1" if freeze else "round17-development-v1",capture=str(capture.resolve()),
        capture_sha256=cap_sha,roles=rows,training=[r["id"] for r in train],development=[r["id"] for r in dev],
        confirmation=[r["id"] for r in rows if r["role"]=="confirmation"],selected=selected,
        code={p:file_digest(ROOT/p) for p in CODE},files={p.relative_to(out).as_posix():file_digest(p) for p in out.rglob("*") if p.is_file()})
    write_json(out/("freeze.json" if freeze else "manifest.json"),seal(receipt))
    print("training / development / sealed",len(train),len(dev),len(receipt["confirmation"]),"selected",selected,flush=True)


def confirm(out,folder):
    from round17_report import render
    receipt,cfg,previous,weights,baseline=load_freeze(folder)
    refs=read_json(folder/"reference_cases.json")
    all_results={}
    confirmation=[r for r in receipt["roles"] if r["role"]=="confirmation"]
    for car in cfg["vehicles"]:
        group=[r for r in confirmation if r["vehicle"]==car]
        data=materialize(group,"confirmation");models=models_for(car,group[0]["binding"],weights,baseline,cfg)
        loc=out/car
        checks,summary=assess(loc,car,list(data.items()),models,previous)
        matched_diagnostics(loc/"matched_replays",list(data.items()),models,previous,refs)
        selected=receipt["selected"].get(car)
        flags=checks[selected] if selected else {}
        status=("insufficient_evidence" if not selected else "passed" if all(flags.values())
                else "failed" if all(v for k,v in flags.items() if k.endswith("_coverage")) else "insufficient_evidence")
        all_results[car]=dict(type=cfg["vehicles"][car],physics_sha256=group[0]["binding"]["physics_sha256"],selected=selected,
            seen_in_shared_training=car!=cfg["unseen"],baseline_scope="same archived blueprint, historical per-actor physics unrecorded" if car==cfg["primary"] else "R16 unbound",
            status=status,failed_measured_gates={m:[k for k,v in g.items() if not v and not k.endswith("_coverage")] for m,g in checks.items()},
            checks=checks,summary=summary)
    status="passed" if all(v["status"]=="passed" for k,v in all_results.items() if k!=cfg["unseen"]) else "failed" if any(v["status"]=="failed" for v in all_results.values()) else "insufficient_evidence"
    (out/"report.md").write_text(render(out,folder,all_results),encoding="utf8")
    write_json(out/"manifest.json",seal(dict(schema="round17-confirm-v1",evaluation_complete=True,status=status,
        freeze=str(folder.resolve()),freeze_sha256=file_digest(folder/"freeze.json"),confirmation=receipt["confirmation"],vehicles=all_results,
        passed_configurations=[k for k,v in all_results.items() if v["status"]=="passed"],
        files={p.relative_to(out).as_posix():file_digest(p) for p in out.rglob("*") if p.is_file()})))
    print("Scored",receipt["confirmation"],{k:v["status"] for k,v in all_results.items()},out/"report.md")
    return 0 if status=="passed" else 2


def inspect(folder,car,run,frame):
    m=load_sealed(folder/"manifest.json")
    if m["schema"]!="round17-confirm-v1" or car not in m["vehicles"]:raise ValueError("Invalid confirmation or car")
    checked(folder/car/"steps.csv",m["files"][car+"/steps.csv"])
    d=pd.read_csv(folder/car/"steps.csv")
    g=d[(d.run==run)&d.frame.between(frame-1,frame+1)]
    if g[g.frame==frame].model.nunique()!=len(m["vehicles"][car]["summary"]):raise ValueError("Unscored target frame")
    print(g[["run","frame","model","mode","gear","throttle","brake","entry","actual","raw","prediction","error","outside"]].to_string(index=False))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    for name in ("develop","freeze"):sub.add_parser(name).add_argument("--capture",type=Path,required=True)
    sub.add_parser("confirm").add_argument("--freeze",type=Path,required=True)
    q=sub.add_parser("inspect");q.add_argument("--evaluation",type=Path,required=True);q.add_argument("--vehicle",required=True)
    q.add_argument("--run",required=True);q.add_argument("--frame",type=int,required=True)
    a=p.parse_args()
    if a.command=="inspect":
        inspect(a.evaluation,a.vehicle,a.run,a.frame);return 0
    out=new_folder(a.command)
    try:
        if a.command=="confirm":return confirm(out,a.freeze.resolve())
        develop(out,a.capture.resolve(),a.command=="freeze");return 0
    except (Exception,KeyboardInterrupt):
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise


if __name__=="__main__":raise SystemExit(main())
