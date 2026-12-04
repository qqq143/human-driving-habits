"""Develop with opened runs, seal a train-only candidate and score its own independent CARLA batch."""
import argparse
from pathlib import Path
import shutil
import sys
import traceback
from uuid import uuid4

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from round12 import capture_data
from round13 import CAPTURES, read_runs
from round15 import capture_roles, isolated, load_frozen as load_round15
from round16_archive import WEIGHTS, load_snapshot
from round16_report import render
from round16_scoring import choose_components, focus, score
from round16_studies import braking_study, coast_study, waiting_study
from verify_round13 import checked
from drivedna_offline.personal_driving.coast_response import Response16, release_cells
from drivedna_offline.personal_driving.low_speed_transitions import full_release_examples
from drivedna_offline.simulation.common import file_digest, read_json, utc_now, write_json

CONFIG = ROOT/"configs/round16_identification.json"
OUT = ROOT/"reports/round16"
CODE = ("scripts/round16.py","scripts/round16_archive.py","scripts/round16_scoring.py","scripts/round16_studies.py",
        "scripts/round16_report.py","scripts/collect_round16.py","scripts/verify_round16.py",
        "scripts/verify_round15.py","scripts/verify_round14.py","drivedna_offline/personal_driving/coast_response.py")


def new_folder(label):
    folder=OUT/(label+"_"+utc_now().replace(":","").replace("-","")+"_"+uuid4().hex[:8])
    folder.mkdir(parents=True,exist_ok=False)
    print(folder,flush=True)
    return folder


def partition(inherited, added):
    """Old confirmations become opened development. Only actual preassigned new confirmations may be scored."""
    history=[dict(r,role="development" if r["role"]=="validation" else r["role"],parent_role=r["role"]) for r in inherited]
    roles=history+list(added)
    isolated(roles)
    if any(row["role"]=="train" and row.get("parent_role","train")!="train" for row in roles):
        raise ValueError("Opened historical evaluation cannot be used for fitting")
    return roles


def historical(config):
    folder=ROOT/config["parent_freeze"]
    opened=ROOT/config["opened_evaluation"]
    checked(folder,{"freeze.json":config["parent_sha256"]})
    checked(opened,{"manifest.json":config["opened_sha256"]})
    parent,old_cfg,primary,models=load_round15(folder)
    result=read_json(opened/"manifest.json")
    if (result["freeze_sha256"]!=config["parent_sha256"] or result["confirmation"]!=parent["confirmation"]
            or result["selected"]!=parent["selected"] or result["schema"]!="round15-confirm-v1"):
        raise ValueError("Opened development evaluations do not match the designated parent")
    checked(opened,{"report.md":result["report_sha256"]})
    checked(opened/"paired",result["artifacts"])
    for k in ("model","rollout","stop_evaluation","round14_policy","round15_policy","velocity_signal","base_config"):
        if config[k]!=old_cfg[k]:
            raise ValueError("The inherited protocol changed: "+k)
    cap=Path(parent["capture"])
    checked(cap,{"manifest.json":parent["capture_sha256"]})
    if capture_roles(cap,old_cfg,parent["reference_simulation"])!=parent["confirmation"]:
        raise ValueError("Opened raw runs do not match archived confirmation")
    sources=dict(parent["sources"])
    sources.update({g["capture"]:g["manifest_sha256"] for g in read_json(cap/"manifest.json")["groups"]})
    if {r["capture"] for r in parent["roles"]}!=set(sources):
        raise ValueError("Unbound historical run")
    for name,expected in sources.items():
        checked(CAPTURES/name,{"manifest.json":expected})
        capture_data(CAPTURES/name)
    for row in parent["roles"]:
        checked(CAPTURES/row["capture"],{"runs/"+row["id"]+"/steps.csv":row["steps_sha256"]})
    return parent,primary,{"round14":models["round14"],"round15":models["candidate"]},sources


def check_batch(folder, config, reference):
    m=read_json(folder/"manifest.json")
    if m.get("round")!=16 or m.get("purpose")!="identification" or m.get("status")!="passed":
        raise ValueError("A complete round 16 identification capture is required")
    probe=Path(m["probe"])
    p=read_json(probe/"manifest.json")
    if (p["purpose"]!="engineering_probe" or p["status"]!="passed" or p["config_sha256"]!=m["config_sha256"]
            or p["actual_runs"]!=1 or p["config"]!=config):
        raise ValueError("The bound engineering probe does not match the batch")
    group=p["groups"][0]
    raw=CAPTURES/group["capture"]
    checked(raw,{"manifest.json":group["manifest_sha256"]})
    probe_run=capture_data(raw)["results"][0]
    if probe_run["id"]!=config["probe"]["id"] or probe_run["rows"]<3 or len(probe_run["cleanup"]["actor_ids"])<2:
        raise ValueError("Incomplete RPC/actor probe")
    roles=capture_roles(folder,config,reference)
    fixed={r["id"]:(r["role"],r["seed"],r["timing_profile"]) for r in config["plans"]}
    actual={r["id"]:(r["role"],r["seed"],r["timing_profile"]) for r in roles}
    if fixed!=actual or probe_run["id"] in actual:
        raise ValueError("Batch differs from the prespecified whole-run roles")
    return roles


def case_spans(opened):
    cases=[]
    def window(table,run,anchor,kind,**criteria):
        d=pd.read_csv(opened/"paired"/(table+".csv"))
        g=d[(d.run==run)&(d.model=="candidate")]
        for k,value in criteria.items():
            g=g[g[k]==value]
        if len(g)!=1:
            raise ValueError("No unique previously opened diagnostic window: "+str((run,anchor,kind)))
        row=g.iloc[0]
        cases.append((run,kind,int(row.start),int(row.end),anchor))
    window("events","r15_validation_03",4572,"braking",actual_frame=4573)
    window("events","r15_validation_04",5104,"stop",actual_frame=5104)
    window("events","r15_validation_01",2779,"restart",actual_frame=2779)
    window("windows","r15_validation_01",2842,"rollout",start=2840,horizon=1)
    window("full_release","r15_validation_03",4647,"full_release",start=4646)
    window("controls","r15_validation_02",3809,"moving_release",start=3805)
    return cases


def compare_parent_results(paired, opened):
    """Check both baseline trajectories, including failed window endpoints, against old scored raw runs."""
    for name,cols in (("steps",["run","frame","actual","mode","raw","prediction","rule","outside"]),
                      ("windows",["run","horizon","start","end","first_failure_step","target_frame","mode","reason","outside","speed"]),
                      ("events",["run","kind","actual_frame","predicted_frame","timing","terminal_reason"])):
        baseline=pd.read_csv(opened/"paired"/(name+".csv"))
        current=pd.read_csv(paired/(name+".csv"))
        for old,new in (("round14","round14"),("candidate","round15")):
            before=baseline.loc[baseline.model==old,cols].reset_index(drop=True)
            after=current.loc[current.model==new,cols].reset_index(drop=True)
            pd.testing.assert_frame_equal(before,after,check_dtype=False,atol=1e-8,rtol=0)


def develop(out, capture, seal=False):
    cfg=read_json(CONFIG)
    parent,primary,baselines,sources=historical(cfg)
    parent_folder=ROOT/cfg["parent_freeze"]
    opened=ROOT/cfg["opened_evaluation"]
    added=[];capture_hash=None
    if capture is not None:
        capture_hash=file_digest(capture/"manifest.json")
        added=check_batch(capture,cfg,parent["reference_simulation"])
        sources.update({g["capture"]:g["manifest_sha256"] for g in read_json(capture/"manifest.json")["groups"]})
    roles=partition(parent["roles"],added)
    dt=primary.narx["dt"]
    training=read_runs(roles,lambda r:r["role"]=="train",dt)
    dev=read_runs(roles,lambda r:r.get("parent_role")=="validation",dt)
    if [name for name,_ in dev]!=[r["id"] for r in parent["confirmation"]]:
        raise ValueError("Unexpected opened evaluation runs")
    for name in WEIGHTS:
        shutil.copyfile(parent_folder/name,out/name)
    shutil.copyfile(CONFIG,out/"config.json")
    studies=out/"training"
    studies.mkdir()
    brake=braking_study(training,dev,cfg,studies)
    coast,coast_fit=coast_study(training,baselines["round15"],cfg,studies)
    wait,wait_fit=waiting_study(training,baselines["round15"],cfg,studies)
    evidence=dict(braking=brake,coast=coast,waiting=wait)
    write_json(studies/"summary.json",evidence)
    threshold=cfg["policy16"]["coast"]["near_zero_mps"]
    full_rows=full_release_examples(training,threshold)
    pd.DataFrame(full_rows).to_csv(studies/"release_support.csv",index=False)
    adjusted=release_cells(read_json(out/"full_release_response.json"),full_rows)
    fit=dict(coast=coast_fit,waiting=wait_fit,release=adjusted,threshold=threshold)
    write_json(out/"response.json",fit)
    def variant(components):
        return Response16(baselines["round15"],fit,components)
    single_models={**baselines,**{k:variant([k]) for k in ("release","coast","waiting")}}
    _,singles=score(out/"singles",dev,single_models,cfg,primary)
    compare_parent_results(out/"singles",opened)
    admitted,criterion=choose_components(singles,evidence)
    selected=list(admitted)
    if len(admitted)>1:
        joint_models={**baselines,"candidate":variant(admitted)}
        _,joint=score(out/"joint",dev,joint_models,cfg,primary)
        if not all(criterion(k,joint["candidate"]) for k in admitted):
            selected=[max(admitted,key=lambda k:singles[k]["completed"])]
        write_json(out/"joint_summary.json",joint)
    final_models={**baselines,"candidate":variant(selected)}
    dev_checks,final=score(out/"development",dev,final_models,cfg,primary)
    compare_parent_results(out/"development",opened)
    focus_models={**single_models,"candidate":final_models["candidate"]}
    focus(out/"focus",dev,focus_models,cfg,case_spans(opened))
    selection=dict(individually_admitted=admitted,selected=selected,singles=singles,final=final,checks=dev_checks)
    write_json(out/"selection.json",selection)
    validation=[r for r in roles if r["role"]=="validation"]
    receipt=dict(created_utc=utc_now(),parent_freeze=str(parent_folder),parent_sha256=cfg["parent_sha256"],
        round14_sha256=parent["primary_sha256"],opened_evaluation=str(opened),opened_sha256=cfg["opened_sha256"],
        components=selected,training=[r["id"] for r in roles if r["role"]=="train"],development=[n for n,_ in dev],
        roles=roles,sources=sources,confirmation=validation,reference_simulation=parent["reference_simulation"],
        capture=str(capture) if capture else None,capture_sha256=capture_hash,
        fit_sources=dict(coast=coast_fit["runs"],waiting=wait_fit["runs"],release={g:c.get("matched_range_runs",[]) for g,c in adjusted.items()}),
        code={**parent["code"],**{k:file_digest(ROOT/k) for k in CODE}},
        files={p.relative_to(out).as_posix():file_digest(p) for p in out.rglob("*") if p.is_file()})
    if capture:
        checked(capture,{"manifest.json":capture_hash})
    if seal:
        if len(validation)<cfg["model"]["minimum_runs"]:
            raise ValueError("At least two new whole confirmation runs are needed")
        write_json(out/"freeze.json",dict(receipt,schema="round16-dynamics-v1",status="frozen"))
    else:
        write_json(out/"manifest.json",dict(receipt,schema="round16-development-v1",status="development_complete"))
    print("train / opened / sealed:",len(training),len(dev),len(validation),"; selected:",selected,flush=True)


def confirmation_roles(r,cfg):
    cap=Path(r["capture"])
    checked(cap,{"manifest.json":r["capture_sha256"]})
    m=check_batch(cap,cfg,r["reference_simulation"])
    expected=[row for row in m if row["role"]=="validation"]
    isolated(r["roles"])
    if expected!=r["confirmation"] or expected!=[row for row in r["roles"] if row["role"]=="validation"]:
        raise ValueError("Bound confirmation manifests differ")
    return expected


def confirm(out,folder):
    r,cfg,primary,models=load_snapshot(folder)
    validation=confirmation_roles(r,cfg)
    runs=read_runs(validation,lambda row:True,primary.narx["dt"])
    checks,summary=score(out/"paired",runs,models,cfg,primary)
    coverage=all(v for k,v in checks["candidate"].items() if k.endswith("_coverage"))
    status="passed" if all(checks["candidate"].values()) else "failed" if coverage else "insufficient_evidence"
    write_json(out/"summary.json",summary)
    (out/"report.md").write_text(render(out,folder,status,checks,summary),encoding="utf8")
    write_json(out/"manifest.json",dict(schema="round16-confirm-v1",created_utc=utc_now(),status=status,evaluation_complete=True,
        freeze=str(folder),freeze_sha256=file_digest(folder/"freeze.json"),components=r["components"],
        capture=r["capture"],capture_sha256=r["capture_sha256"],confirmation=validation,runs=[name for name,_ in runs],
        model_ids=dict(round14=r["round14_sha256"],round15=r["parent_sha256"],candidate=file_digest(folder/"freeze.json")),
        checks=checks,source_kind="carla_simulation",mpc_runs=0,report_sha256=file_digest(out/"report.md"),
        summary_sha256=file_digest(out/"summary.json"),artifacts={p.name:file_digest(p) for p in (out/"paired").glob("*.csv")}))
    print("independent assessment:",status,";",out/"report.md",flush=True)
    return 0 if status=="passed" else 2


def inspect(args):
    folder=args.evaluation.resolve()
    m=read_json(folder/"manifest.json")
    if m.get("schema")!="round16-confirm-v1" or args.run not in m["runs"]:
        raise ValueError("Expected an archived round 16 confirmation and a matching run")
    frozen=Path(m["freeze"])
    checked(frozen,{"freeze.json":m["freeze_sha256"]})
    checked(folder/"paired",m["artifacts"])
    r,cfg,base,models=load_snapshot(frozen)
    roles=confirmation_roles(r,cfg)
    if roles!=m["confirmation"]:
        raise ValueError("Confirmation roles changed")
    if args.frame is not None:
        table=pd.read_csv(folder/"paired/steps.csv")
        group=table[table.run.eq(args.run)&table.frame.between(args.frame-2,args.frame+2)]
        if group[group.frame.eq(args.frame)].model.nunique()!=len(models):
            raise ValueError("No scored frame")
        print(group[["frame","model","mode","v","a","throttle","brake","raw","prediction","actual","error","rule","outside"]].to_string(index=False))
        return
    table=pd.read_csv(folder/"paired/windows.csv")
    group=table[table.run.eq(args.run)&table.start.eq(args.start)&table.horizon.eq(args.horizon)]
    if len(group)!=len(models) or group.end.nunique()!=1:
        raise ValueError("No matching planned window")
    runs=read_runs(roles,lambda row:row["id"]==args.run,base.narx["dt"])
    out=new_folder("inspect")
    focus(out/"trace",runs,models,cfg,[(args.run,"rollout",args.start,int(group.end.iloc[0]),args.start)])
    print(pd.read_csv(out/"trace/first_failures.csv")[["model","first_free_failure_frame","free_reason","free_bounds"]].to_string(index=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("develop",help="Fit train components and compare on the opened round 15 runs").add_argument("--capture",type=Path)
    sub.add_parser("freeze",help="Repeat train-only development and bind the independent whole runs").add_argument("--capture",type=Path,required=True)
    sub.add_parser("confirm",help="Score only the confirmation roles bound to the supplied snapshot").add_argument("--freeze",type=Path,required=True)
    sub.add_parser("check-capture",help="Verify acquisition receipts, probe, roles and cleanup without scoring").add_argument("--capture",type=Path,required=True)
    show=sub.add_parser("inspect",help="Inspect a scored frame or replay a planned window")
    show.add_argument("--evaluation",type=Path,required=True)
    show.add_argument("--run",required=True)
    target=show.add_mutually_exclusive_group(required=True)
    target.add_argument("--frame",type=int)
    target.add_argument("--start",type=int)
    show.add_argument("--horizon",type=float,choices=[1,3],default=1)
    args=parser.parse_args()
    if args.command=="inspect":
        inspect(args)
        return 0
    if args.command=="check-capture":
        cfg=read_json(CONFIG)
        parent,_,_,_=historical(cfg)
        roles=check_batch(args.capture,cfg,parent["reference_simulation"])
        partition(parent["roles"],roles)
        print("Verified",len(roles),"fixed-pedal runs;",[(r["id"],r["role"]) for r in roles])
        return 0
    out=new_folder(args.command)
    try:
        if args.command=="confirm":
            return confirm(out,args.freeze.resolve())
        develop(out,args.capture.resolve() if args.capture else None,args.command=="freeze")
        return 0
    except (Exception,KeyboardInterrupt):
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise


if __name__=="__main__":
    raise SystemExit(main())

