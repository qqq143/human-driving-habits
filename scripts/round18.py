"""Round 18 matched development, pre-acquisition freeze and post-freeze confirmation."""
import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import shutil
import traceback

import numpy as np
import pandas as pd

from round18_archive import CONFIG, ROOT, checked, frame_for, new_dir, sources
from round18_models import BOUND, capture_roles, load_snapshot
from round17_scoring import assess
from drivedna_offline.personal_driving.phase_dynamics import fit_phase, PhaseDynamics, stable_baseline
from drivedna_offline.round5.common import load_sealed, seal
from drivedna_offline.simulation.common import file_digest, read_json, write_json


def add_event_checks(folder, checks):
    events=pd.read_csv(folder/"events.csv")
    if events.empty:raise ValueError("Empty event table")
    for model, flags in checks.items():
        for kind in ("stop","restart"):
            rows=events[(events.model==model)&(events.kind==kind)]
            flags[kind+"_complete_and_ontime"]=bool(len(rows) and (rows.complete & rows.passed).all())


def comparisons(folder, summary):
    single=pd.read_csv(folder/"steps.csv")
    before=pd.read_csv(folder/"approach.csv")
    shared=pd.read_csv(folder/"common_windows.csv")
    evidence={}
    for name in ("precision","phase"):
        pair=shared[shared.comparison=="|".join(sorted(["R16",name]))]
        rows={}
        for label in ("R16",name):
            s=summary[label]
            e=single[(single.model==label)&(single["mode"]=="braking")].error
            common=pair[(pair.model==label)&(pair.scored_frames>0)]
            rows[label]=dict(braking_rmse=float(np.sqrt(np.mean(e**2))),
                approach_peak=float(before[(before.model==label)&(before.offset<0)].error.abs().max()),
                stops=s["stop"]["ontime_complete"],restarts=s["restart"]["ontime_complete"],
                complete=s["completed"],failed_states=s["failed_state_runs"],
                wrong=sum(s[k]["false"] for k in ("hold","full_release","partial_release","moving_release")),
                wrong_by_control={k:s[k]["false"] for k in ("hold","full_release","partial_release","moving_release")},
                common_windows=int(common.completed_common.sum()),common_rmse=float(np.sqrt(np.average(common.rmse**2,weights=common.scored_frames))) if len(common) else None)
        old,new=rows["R16"],rows[name]
        no_extra_false=all(new["wrong_by_control"][k]<=v for k,v in old["wrong_by_control"].items())
        families=dict(braking=new["braking_rmse"]<old["braking_rmse"] and new["approach_peak"]<old["approach_peak"],
            events=new["stops"]+new["restarts"]>old["stops"]+old["restarts"],
            recursive=new["complete"]>old["complete"] and new["common_rmse"] is not None and new["common_rmse"]<old["common_rmse"])
        precision_guard=(new["complete"]>=old["complete"] and new["stops"]>=old["stops"] and new["restarts"]>=old["restarts"]
                         and new["failed_states"]<=old["failed_states"] and no_extra_false)
        evidence[name]=dict(metrics=rows,improved=families,no_additional_false=no_extra_false,precision_guard=precision_guard,
                            structural_supported=no_extra_false and sum(families.values())>=2)
    return evidence


def develop(out):
    cfg,limits,ref,train,dev,base=sources()
    training={r["id"]:frame_for(r) for r in train}
    candidate=fit_phase(train,training,cfg["fit"],limits)
    blob=json.dumps(candidate,separators=(",",":"),allow_nan=False).encode()
    (out/"phase.json.gz").write_bytes(gzip.compress(blob,compresslevel=5,mtime=0))
    runs=[(r["id"],frame_for(r)) for r in dev]
    models=dict(R16=base,precision=stable_baseline(base,cfg["fit"]["tie_decimals"]),phase=PhaseDynamics(candidate))
    folder=out/"paired";checks,summary=assess(folder,"tesla",runs,models,limits)
    add_event_checks(folder,checks)
    support=comparisons(folder,summary)
    selected="phase" if support["phase"]["structural_supported"] else "precision" if support["precision"]["precision_guard"] else None
    write_json(out/"selection.json",dict(selected=selected,development=support,checks=checks,summary=summary))
    source=dict(schema="round18-development-v1",training=train,development=dev,reference=ref,selected=selected,limits=limits,
                code={p:file_digest(ROOT/p) for p in BOUND},config_sha256=file_digest(CONFIG))
    source["files"]={p.relative_to(out).as_posix():file_digest(p) for p in out.rglob("*") if p.is_file()}
    write_json(out/"manifest.json",seal(source))
    print("Selected", selected, json.dumps(support,indent=1),flush=True)
    return 0 if selected else 2


def freeze(out, development, verification):
    d=load_sealed(development/"manifest.json")
    if d["schema"]!="round18-development-v1" or d["selected"] not in ("precision","phase"):
        raise ValueError("No development-supported candidate")
    cfg,limits,ref,tr,dev,_=sources()
    if (d["training"]!=tr or d["development"]!=dev or d["limits"]!=limits or d["reference"]!=ref or d["config_sha256"]!=file_digest(CONFIG)):
        raise ValueError("Different roles, physics or protocol")
    for name,sha in d["files"].items():checked(development/name,sha)
    for name in BOUND:checked(ROOT/name,d["code"][name])
    native=load_sealed(verification/"manifest.json")
    if (native["kind"]!="raw_numeric_development" or native["python"]!="3.8.10" or native["status"]!="passed"
            or native["archive_sha256"]!=file_digest(development/"manifest.json") or d["selected"] not in native["verified_models"]):
        raise ValueError("Missing independent native replay of selected model")
    for p in ["selection.json"]+(["phase.json.gz"] if d["selected"]=="phase" else []):
        shutil.copyfile(development/p,out/p)
    shutil.copyfile(CONFIG,out/"config.json")
    frozen=dict(schema="round18-freeze-v1",frozen_utc=datetime.now(timezone.utc).isoformat(),selected=d["selected"],reference=ref,
        limits=limits,training=tr,development=dev,development_archive=str(development.resolve()),development_sha256=file_digest(development/"manifest.json"),
        native_verification=str(verification.resolve()),native_sha256=file_digest(verification/"manifest.json"),confirmation_plan=cfg["plans"],
        physics_sha256=cfg["physics_sha256"],code=d["code"],files={p.name:file_digest(p) for p in out.iterdir()})
    write_json(out/"freeze.json",seal(frozen));load_snapshot(out)
    print("Verified and frozen",d["selected"],"for",len(cfg["plans"]),"new whole runs",flush=True)
    return 0


def confirm(out, frozen, capture):
    r,cfg,limits,baseline,candidate=load_snapshot(frozen)
    rows=capture_roles(capture,frozen,r,cfg,limits,"confirmation")
    runs=[(a["id"],frame_for(a)) for a in rows]
    models={"R16":baseline,r["selected"]:candidate}
    checks,summary=assess(out/"paired","tesla",runs,models,limits)
    add_event_checks(out/"paired",checks)
    selected=r["selected"]
    flags=checks[selected];complete=all(flags.values())
    status="passed" if complete else "failed" if all(v for k,v in flags.items() if k.endswith("_coverage")) else "insufficient_evidence"
    result=dict(schema="round18-confirm-v1",evaluation_complete=True,status=status,selected=selected,source_kind="carla_simulation",
        freeze=str(frozen.resolve()),freeze_sha256=file_digest(frozen/"freeze.json"),capture=str(capture.resolve()),capture_sha256=file_digest(capture/"manifest.json"),
        physics_sha256=cfg["physics_sha256"],roles=rows,checks=checks,summary=summary)
    steps=pd.read_csv(out/"paired/steps.csv")
    errors=steps[(steps.model==selected)&(steps.error.abs()>limits["model"]["max_validation_peak_mps"])]
    roll=pd.read_csv(out/"paired/rollouts.csv")
    first=errors.iloc[0] if len(errors) else None
    result["first_single_peak_failure"]=None if first is None else dict(run=first.run,frame=int(first.frame),mode=first["mode"],error_mps=float(first.error))
    bad=roll[(roll.model==selected)&(~roll.passed)]
    result["first_rollout_failure"]=None if bad.empty else json.loads(bad.iloc[0].to_json())
    failed=[k for k,v in flags.items() if not v]
    (out/"report.md").write_text("# Model 3 独立动力学确认\n\n"+f"冻结模型 {selected}，验收 {status}。全部 {len(rows)} 趟计入。\n\n"+
        "未满足的门槛为 "+(", ".join(failed) or "无")+"。\n\n"+
        "[逐趟五态单步](paired/states.csv) · [覆盖与拟合](paired/coverage.csv) · [逐时域递推](paired/rollouts.csv) · [共同窗](paired/common_windows.csv) · [全部首错](paired/windows.csv) · [完成迁移](paired/migration.csv) · [停车前与转换帧](paired/approach.csv) · [起停事件](paired/events.csv) · [保持](paired/holds.csv) · [松刹](paired/stationary_release.csv) · [继续运动](paired/controls.csv)\n",encoding="utf8")
    result["files"]={p.relative_to(out).as_posix():file_digest(p) for p in out.rglob("*") if p.is_file()}
    write_json(out/"manifest.json",seal(result))
    print(status,selected,summary[selected],failed,result["first_single_peak_failure"],flush=True)
    return 0 if complete else 2


def decision(result):
    if result.get("schema")!="round18-confirm-v1" or not result.get("evaluation_complete"):
        raise ValueError("Incomplete independent dynamics confirmation")
    flags=result["checks"][result["selected"]]
    failed=[k for k,v in flags.items() if v is not True]
    if result["status"]!="passed" or failed:
        raise ValueError("Independent Model 3 dynamics gates: "+", ".join(failed))


def inspect(folder,run,frame):
    m=load_sealed(folder/"manifest.json")
    checked(folder/"paired/steps.csv",m["files"]["paired/steps.csv"])
    rows=pd.read_csv(folder/"paired/steps.csv")
    g=rows[(rows.run==run)&rows.frame.between(frame-1,frame+1)]
    if g[g.frame==frame].model.nunique()!=len(m["checks"]):raise ValueError("Unscored frame")
    print(g[["run","frame","model","mode","gear","throttle","brake","entry","actual","raw","prediction","error","outside"]].to_string(index=False))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    sub.add_parser("develop")
    q=sub.add_parser("freeze");q.add_argument("--development",type=Path,required=True);q.add_argument("--verification",type=Path,required=True)
    q=sub.add_parser("confirm");q.add_argument("--freeze",type=Path,required=True);q.add_argument("--capture",type=Path,required=True)
    q=sub.add_parser("inspect");q.add_argument("--evaluation",type=Path,required=True);q.add_argument("--run",required=True);q.add_argument("--frame",type=int,required=True)
    a=p.parse_args()
    if a.command=="inspect":inspect(a.evaluation,a.run,a.frame);return 0
    out=new_dir(a.command)
    try:
        if a.command=="develop":return develop(out)
        if a.command=="freeze":return freeze(out,a.development,a.verification)
        return confirm(out,a.freeze,a.capture)
    except (Exception,KeyboardInterrupt):
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise


if __name__=="__main__":raise SystemExit(main())
