"""Round 14 audit, train-only selection/freeze, and new whole-run confirmation."""
import argparse
from copy import deepcopy
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd

from audit_round12 import load_run
from round12 import capture_data
from round13 import CAPTURES, read_runs, verify_roles
from round14_scoring import assess_launch,evaluate
from round14_training import fit_release,history_study
from verify_round13 import checked
from drivedna_offline.personal_driving.brake_response import BrakeResponseModel
from drivedna_offline.personal_driving.launch_response import LaunchResponse,TargetedRelease,fit_launch,launch_examples
from drivedna_offline.simulation.common import read_json,write_json,file_digest,utc_now

CONFIG=ROOT/"configs/round14_identification.json"
SUPPLEMENT=ROOT/"configs/round14_release_training.json"
OUT=ROOT/"reports/round14"
DEPENDENCIES=["scripts/round14.py","scripts/round14_scoring.py","scripts/round14_training.py","scripts/verify_round13.py",
              "drivedna_offline/personal_driving/launch_response.py","drivedna_offline/personal_driving/low_speed/collect.py"]


def previous():
    cfg=read_json(CONFIG)
    result=ROOT/cfg["previous_confirm"]
    checked(result,{"manifest.json":cfg["previous_confirm_sha256"]})
    m=read_json(result/"manifest.json")
    checked(result/"paired",m["artifacts"])
    frozen=Path(m["freeze"])
    checked(frozen,{"freeze.json":m["freeze_sha256"]})
    receipt=read_json(frozen/"freeze.json")
    checked(frozen,receipt["files"])
    checked(frozen,receipt["development_files"])
    checked(ROOT,receipt["code"])
    original=read_json(frozen/"config.json")
    for key in ("rollout","model","stop_evaluation","velocity_signal","base_config"):
        if cfg[key]!=original[key]:raise ValueError("Round 13 thresholds or telemetry changed: "+key)
    for name,sha in {**receipt["old_capture_hashes"],Path(receipt["capture"]).name:receipt["capture_sha256"]}.items():
        checked(CAPTURES/name,{"manifest.json":sha})
        capture_data(CAPTURES/name)
    verify_roles(receipt["roles"],original)
    return result,frozen,receipt,cfg


def model_files(folder):
    return [read_json(folder/name) for name in ("narx.json","transition.json","updates.json")]


def primary_and_release(folder,release):
    narx,tr,update=model_files(folder)
    primary=BrakeResponseModel(narx,tr,update)
    if release is None:return primary,primary
    adjusted=deepcopy(update)
    adjusted["domains"]["moving/release"]=release
    return primary,TargetedRelease(primary,BrakeResponseModel(narx,tr,adjusted))


def archived_development(receipt,dt):
    return read_runs(receipt["roles"],lambda r:r["role"]=="validation" and "historical_role" not in r,dt)


def audit(out):
    result,frozen,receipt,cfg=previous()
    native={}
    for frame in (8472,8045,8270):
        cmd=[sys.executable,"-X","utf8",str(ROOT/"scripts/inspect_round13.py"),"--evaluation",str(result),
             "--run","r13_validation_09","--frame",str(frame)]
        p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf8")
        (out/("inspect_"+str(frame)+".log")).write_text(p.stdout,encoding="utf8")
        native[str(frame)]=dict(command=cmd,exit=p.returncode)
    if [v["exit"] for v in native.values()]!=[0,1,1]:
        raise ValueError("Unexpected inspect_round13 behavior")
    primary,_=primary_and_release(frozen,None)
    runs=archived_development(receipt,primary.narx["dt"])
    evaluate(out/"paired",runs,{"round13":LaunchResponse(primary)},cfg,primary)
    old=pd.read_csv(result/"paired/windows.csv").query("model=='candidate'").sort_values(["run","horizon","start"])
    new=pd.read_csv(out/"paired/windows.csv").sort_values(["run","horizon","start"])
    for col in ("run","horizon","start","reason","target_frame","first_failure_step","speed","input_acceleration"):
        pd.testing.assert_series_equal(old[col].reset_index(drop=True),new[col].reset_index(drop=True),check_dtype=False)
    for table,keys,cols in [("events",["run","kind","actual_frame"],["predicted_frame","reason","passed"]),
                            ("controls",["run","start"],["abort","false_stop","passed"])]:
        a=pd.read_csv(result/("paired/"+table+".csv")).query("model=='candidate'").sort_values(keys)
        b=pd.read_csv(out/("paired/"+table+".csv")).sort_values(keys)
        pd.testing.assert_frame_equal(a[keys+cols].reset_index(drop=True),b[keys+cols].reset_index(drop=True),check_dtype=False)
    trace=pd.read_csv(out/"paired/special_trace.csv")
    steps=pd.read_csv(out/"paired/steps.csv")
    focus=[("r13_validation_09",f) for f in (8472,8045,8270,8325,8117)]+[("r13_validation_11",9793)]
    pd.concat([steps[(steps.run==r)&(steps.frame==f)] for r,f in focus]).to_csv(out/"focus_steps.csv",index=False)
    pd.concat([trace[(trace.run==r)&(trace.frame==f)] for r,f in focus]).to_csv(out/"focus_trace.csv",index=False)
    write_json(out/"manifest.json",dict(status="reproduced",original_freeze=frozen.name,baseline_sha256=file_digest(frozen/"freeze.json"),
        recovery_commands=native,planned_windows=len(new),training_runs=sum(r["role"]=="train" for r in receipt["roles"])))


def assignments(primary_capture,supplement):
    result,frozen,old,cfg=previous()
    previous_suite=read_json(Path(old["capture"])/"manifest.json")["suite"]
    entries=[dict(id=r["id"],role="train" if r["role"]=="train" else "development",
        origin_role=r["role"],capture=r["capture"],steps_sha256=r["steps_sha256"]) for r in old["roles"]]
    for folder,expected in ((primary_capture,cfg),(supplement,read_json(SUPPLEMENT))):
        manifest=capture_data(folder)
        if manifest["config"]!=expected or folder.parent!=CAPTURES or any(manifest["suite"][k]!=previous_suite[k]
            for k in ("map","map_hash","vehicle","route","versions")):
            raise ValueError("New capture plan, geometry or simulator differs")
        results={r["id"]:r for r in manifest["results"]}
        if set(results)!={p["id"] for p in expected["plans"]}:raise ValueError("Incomplete new whole runs")
        for p in expected["plans"]:
            if results[p["id"]]["seed"]!=p["seed"] or results[p["id"]]["role"]!=p["role"] or (folder==supplement and p["role"]!="train"):
                raise ValueError("Sealed assignment changed")
            entries.append(dict(id=p["id"],role=p["role"],capture=folder.name,steps_sha256=file_digest(folder/"runs"/p["id"]/"steps.csv")))
    if (len({r["id"] for r in entries})!=len(entries) or len({r["steps_sha256"] for r in entries})!=len(entries)
            or any(r.get("origin_role") in ("validation","development") and r["role"]=="train" for r in entries)):
        raise ValueError("Duplicate trajectory or leakage")
    return frozen,old,cfg,entries


def launch_cross_validation(training,records,primary,cfg):
    data=[]
    for run,d in training:
        fit=fit_launch([e for e in records if e["run"]!=run],cfg["round14_policy"])
        for label,model in (("round13",LaunchResponse(primary)),("launch_only",LaunchResponse(primary,fit))):
            data.extend(dict(**r,model=label) for r in assess_launch(run,d,model,cfg))
    return pd.DataFrame(data)


def promotion(events,controls,before,after):
    starts=lambda m:int((events[events.model==m].timing=="on_time").sum())
    false=lambda m:int(controls[controls.eligible.fillna(False).astype(bool)&(controls.model==m)].false_launch.sum())
    return bool(starts(after)>starts(before) and false(after)<=false(before))


def freeze(capture,supplement,out):
    frozen,old,cfg,roles=assignments(capture,supplement)
    for name in ("narx.json","transition.json","updates.json"):
        shutil.copyfile(frozen/name,out/name)
    shutil.copyfile(CONFIG,out/"config.json")
    shutil.copyfile(SUPPLEMENT,out/"supplement_config.json")
    narx=read_json(out/"narx.json")
    training=read_runs(roles,lambda r:r["role"]=="train",narx["dt"])
    dev=archived_development(old,narx["dt"])
    study,predictions,history_gate=history_study(training,cfg)
    study.to_csv(out/"stop_history_folds.csv",index=False)
    predictions.to_csv(out/"stop_history_predictions.csv",index=False)
    write_json(out/"history_gate.json",history_gate)
    if history_gate["passed"]:
        raise ValueError("History observability passed; a separate online approach candidate needs development before freezing.")
    release,evidence=fit_release(training,narx)
    pd.DataFrame(evidence).to_csv(out/"release_training.csv",index=False)
    write_json(out/"release.json",release)
    primary,adjusted=primary_and_release(out,release)
    records=launch_examples(training,narx,cfg["round14_policy"])
    fitted=fit_launch(records,cfg["round14_policy"])
    write_json(out/"launch.json",fitted)
    pd.DataFrame([r for r in records if r["kind"]=="engage"]).to_csv(out/"engagement_training.csv",index=False)
    cv=launch_cross_validation(training,records,primary,cfg)
    cv.to_csv(out/"launch_leave_run_out.csv",index=False)
    variants=dict(round13=LaunchResponse(primary),launch_only=LaunchResponse(primary,fitted),
                  release_only=LaunchResponse(adjusted),combined=LaunchResponse(adjusted,fitted))
    devflags=evaluate(out/"development",dev,variants,cfg,primary)
    write_json(out/"development_checks.json",devflags)
    events=pd.read_csv(out/"development/restart_events.csv")
    idle=pd.read_csv(out/"development/stationary_release.csv")
    controls=pd.read_csv(out/"development/controls.csv").query("eligible")
    launch_ok=promotion(cv[cv.kind=="restart"],cv[cv.kind=="stationary_release"],"round13","launch_only") and promotion(events,idle,"round13","launch_only")
    def eligible_release(base,changed):
        p=controls[controls.model==base];q=controls[controls.model==changed]
        return q.abort.isna().sum()>p.abort.isna().sum() and q.false_stop.sum()<=p.false_stop.sum()
    release_ok=bool(eligible_release("round13","release_only") and (not launch_ok or eligible_release("launch_only","combined")))
    selected=("combined" if release_ok else "launch_only") if launch_ok else ("release_only" if release_ok else "round13")
    receipt=dict(status="frozen",created_utc=utc_now(),primary_freeze=str(frozen),primary_sha256=file_digest(frozen/"freeze.json"),
        previous_confirm=cfg["previous_confirm"],previous_confirm_sha256=cfg["previous_confirm_sha256"],
        capture=str(capture),supplement=str(supplement),captures={p.name:file_digest(p/"manifest.json") for p in (capture,supplement)},
        roles=roles,launch_admitted=bool(launch_ok),release_admitted=release_ok,history=history_gate,selected=selected,
        historical_code=old["code"],code={p:file_digest(ROOT/p) for p in DEPENDENCIES},
        files={p.relative_to(out).as_posix():file_digest(p) for p in out.rglob("*") if p.is_file()})
    write_json(out/"freeze.json",receipt)
    print("selected =",selected, "history =",history_gate,flush=True)


def opened_models(folder,receipt):
    primary,adjusted=primary_and_release(folder,read_json(folder/"release.json"))
    baseline=LaunchResponse(primary)
    candidate=LaunchResponse(adjusted if receipt["release_admitted"] else primary,
                             read_json(folder/"launch.json") if receipt["launch_admitted"] else None)
    return primary,dict(round13=baseline,candidate=candidate)


def confirm(folder,out):
    receipt=read_json(folder/"freeze.json")
    checked(ROOT,receipt["code"]);checked(ROOT,receipt["historical_code"]);checked(folder,receipt["files"])
    capture,supplement=Path(receipt["capture"]),Path(receipt["supplement"])
    for f in (capture,supplement):checked(f,{"manifest.json":receipt["captures"][f.name]})
    frozen,_,cfg,roles=assignments(capture,supplement)
    if roles!=receipt["roles"] or cfg!=read_json(folder/"config.json") or file_digest(frozen/"freeze.json")!=receipt["primary_sha256"]:
        raise ValueError("Frozen roles or protocol changed")
    primary,models=opened_models(folder,receipt)
    runs=read_runs(roles,lambda r:r["role"]=="validation",primary.narx["dt"])
    if {n for n,_ in runs}!={p["id"] for p in cfg["plans"] if p["role"]=="validation"}:raise ValueError("Sealed runs incomplete")
    flags=evaluate(out/"paired",runs,models,cfg,primary)
    gates=flags["candidate"]
    sufficient=gates["special_coverage"] and gates["stationary_release_coverage"] and all(v for k,v in gates.items() if k.endswith("_coverage"))
    status="passed" if all(gates.values()) else "failed" if sufficient else "insufficient_evidence"
    write_json(out/"manifest.json",dict(status=status,created_utc=utc_now(),source_kind="carla_simulation",checks=flags,
        freeze=str(folder),freeze_sha256=file_digest(folder/"freeze.json"),selected=receipt["selected"],capture=capture.name,
        runs=[r for r,_ in runs],new_mpc_runs=0,artifacts={p.name:file_digest(p) for p in (out/"paired").glob("*.csv")}))
    print("status =",status,flush=True)
    return 0 if status=="passed" else 2


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("audit")
    f=sub.add_parser("freeze")
    f.add_argument("--capture",type=Path,required=True);f.add_argument("--supplement",type=Path,required=True)
    sub.add_parser("confirm").add_argument("--freeze",type=Path,required=True)
    args=parser.parse_args()
    out=OUT/(args.action+"_"+utc_now().replace(":","").replace("-","")+"_"+uuid4().hex[:8])
    out.mkdir(parents=True,exist_ok=False);print(out,flush=True)
    try:
        status=0
        if args.action=="audit":audit(out)
        elif args.action=="freeze":freeze(args.capture.resolve(),args.supplement.resolve(),out)
        else:status=confirm(args.freeze.resolve(),out)
    except (Exception,KeyboardInterrupt):
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    sys.exit(status)

