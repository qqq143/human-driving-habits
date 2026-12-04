"""Develop, freeze and evaluate round 15 low-speed dynamics on bound whole CARLA runs."""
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

from audit_round12 import stop_indices
from round12 import capture_data
from round13 import CAPTURES,read_runs
from round14_scoring import assess_launch,evaluate,score_event
from round15_evidence import focus_replay,paired_tables
from round15_report import render
from verify_round13 import checked
from drivedna_offline.personal_driving.launch_response import CausalReplay,LaunchResponse,fit_launch,launch_examples
from drivedna_offline.personal_driving.low_speed.collect_round15 import timing_groups
from drivedna_offline.personal_driving.low_speed_transitions import TransitionResponse,fit_full_release,full_release_examples,frozen_models,reference_models
from drivedna_offline.simulation.common import file_digest,read_json,utc_now,write_json

CONFIG=ROOT/"configs/round15_identification.json"
OUT=ROOT/"reports/round15"
WEIGHTS=("narx.json","transition.json","updates.json","release.json","launch.json")
CODE=("scripts/round15.py","scripts/round15_evidence.py","scripts/round15_report.py","scripts/report_round13.py",
      "drivedna_offline/personal_driving/low_speed_transitions.py","drivedna_offline/personal_driving/low_speed/collect_round15.py")
KNOWN=[("r14_validation_07","rollout",6097,1.),("r14_validation_07","stop",6518,None),
       ("r14_validation_07","stop",6547,None)]
RESTARTS=[("r14_validation_"+run,"restart",frame,None) for run,frame in
          (("07",6496),("07",6522),("07",6551),("08",7008),("10",8601),("10",8707))]


def historical(cfg):
    old=ROOT/cfg["previous_confirm"]
    checked(old,{"manifest.json":cfg["previous_confirm_sha256"]})
    result=read_json(old/"manifest.json")
    frozen=Path(result["freeze"])
    if result["freeze_sha256"]!=cfg["primary_freeze_sha256"]:
        raise ValueError("Wrong primary reference freeze")
    checked(frozen,{"freeze.json":result["freeze_sha256"]})
    receipt=read_json(frozen/"freeze.json")
    checked(frozen,receipt["files"])
    checked(ROOT,{**receipt["historical_code"],**receipt["code"]})
    checked(old/"paired",result["artifacts"])
    original=read_json(frozen/"config.json")
    for key in ("model","rollout","stop_evaluation","round14_policy","velocity_signal","base_config"):
        if original[key]!=cfg[key]:raise ValueError("Scoring protocol changed: "+key)
    ancestor=Path(receipt["primary_freeze"])
    checked(ancestor,{"freeze.json":receipt["primary_sha256"]})
    parent=read_json(ancestor/"freeze.json")
    sources={**parent["old_capture_hashes"],Path(parent["capture"]).name:parent["capture_sha256"],**receipt["captures"]}
    for name,sha in sources.items():
        checked(CAPTURES/name,{"manifest.json":sha})
        capture_data(CAPTURES/name)
    if {s["capture"] for s in receipt["roles"]}!=set(sources):
        raise ValueError("Unbound historical raw source")
    for r in receipt["roles"]:
        checked(CAPTURES/r["capture"],{"runs/"+r["id"]+"/steps.csv":r["steps_sha256"]})
    return old,frozen,receipt,sources


def capture_roles(folder,cfg,reference_suite):
    suite=read_json(folder/"manifest.json")
    if (suite.get("schema")!="round15-timing-capture-v1" or suite["status"]!="passed" or suite["config"]!=cfg
            or suite["source_kind"]!="carla_simulation" or suite["actual_runs"]!=len(cfg["plans"])):
        raise ValueError("Incomplete or mismatched round 15 acquisition")
    groups=dict(timing_groups(cfg));roles=[]
    if len(suite["groups"])!=len(groups) or {g["timing_profile"] for g in suite["groups"]}!=set(groups):
        raise ValueError("Timing profiles missing or repeated")
    for group in suite["groups"]:
        profile=group["timing_profile"];raw=(CAPTURES/group["capture"]).resolve()
        if raw.parent!=CAPTURES or group["status"]!="passed":raise ValueError("Invalid raw capture")
        checked(raw,{"manifest.json":group["manifest_sha256"]})
        m=capture_data(raw)
        if m["config"]!=groups[profile] or m["actual_runs"]!=group["actual_runs"]:
            raise ValueError("Capture differs from fixed input plan")
        if any(m["suite"][k]!=reference_suite[k] for k in ("map","map_hash","route","vehicle","versions")):
            raise ValueError("Simulation conditions changed")
        realized={r["id"]:r for r in m["results"]}
        for plan in groups[profile]["plans"]:
            run=plan["id"];report=realized[run]
            if report["role"]!=plan["role"] or report["seed"]!=plan["seed"]:
                raise ValueError("Raw run assignment changed: "+run)
            roles.append(dict(id=run,role=plan["role"],capture=raw.name,timing_profile=profile,seed=plan["seed"],
                              steps_sha256=file_digest(raw/"runs"/run/"steps.csv")))
    return roles


def isolated(roles):
    if any(r["role"] not in {"train", "development", "validation"} for r in roles):
        raise ValueError("Unknown whole-run role")
    if len({r["id"] for r in roles})!=len(roles) or len({r["steps_sha256"] for r in roles})!=len(roles):
        raise ValueError("Duplicate run ID or raw trajectory hash across roles")
    if any(r["role"]=="train" and r.get("historical_role","train")!="train" for r in roles):
        raise ValueError("Opened historical evaluation leaked into training")


def startup_cv(training,main_model,records,hold_speed,cfg):
    spec=cfg["stop_evaluation"];policy=cfg["round15_policy"];limit=policy["motion_threshold_mps"]
    examples=launch_examples(training,main_model.narx,cfg["round14_policy"])
    results=[]
    for run,d in training:
        # Fit the learned R14 launch component and release response without this whole run.
        fitted=fit_launch([r for r in examples if r["run"]!=run],cfg["round14_policy"])
        old=LaunchResponse(main_model.base,fitted)
        cells=fit_full_release([r for r in records if r["run"]!=run],hold_speed,limit,policy["minimum_training_runs"])
        variants={"round14_fold":old,"release_only":TransitionResponse(old,cells),
                  "handoff_only":TransitionResponse(old,motion_threshold=limit)}
        for label,model in variants.items():
            key=dict(run=run,model=label)
            events=assess_launch(run,d,model,cfg)
            replay=CausalReplay(model,d,cfg["round14_policy"])
            for row in events:
                item=dict(row,model=label)
                if row["kind"]=="stationary_release":
                    j=int(row["start"]-d.frame.iloc[0])
                    item["full"]=abs(replay.b[j]-1.)<=1e-6
                results.append(item)
            for i in stop_indices(replay.v,spec["near_zero_mps"],spec["consecutive_frames"]):
                if replay.b[i]<=.01:continue
                start=max(1,i-spec["lookback_frames"]);end=min(len(d)-1,i+spec["lookahead_frames"])
                _,timing=score_event(replay,start,end,i,"stop",spec)
                results.append(dict(**key,kind="stop",actual_frame=int(replay.frames[i]),**timing))
    return pd.DataFrame(results)


def selection(dev,release,folds):
    events=pd.read_csv(dev/"events.csv")
    def timely(label,kind):
        return set(events[(events.model==label)&(events.kind==kind)&(events.timing=="on_time")][["run","actual_frame"]].itertuples(index=False,name=None))
    def count(table,label):
        g=table[(table.model==label)&table.eligible.eq(True)&table.full.eq(True)]
        return len(g),int(g.passed.sum()),int(g.false_launch.sum())
    old_count=count(release,"round14")
    fold_release=folds[folds.kind=="stationary_release"]
    fa,fb=count(fold_release,"round14_fold"),count(fold_release,"release_only")
    def better_release(label):
        n,done,false=count(release,label)
        return n==old_count[0] and done>old_count[1] and false<=old_count[2]
    release_ok=bool(fb[1]>fa[1] and fb[2]<=fa[2] and better_release("release_only"))
    targets={("r14_validation_07",6518),("r14_validation_07",6547)}
    def restores(label):
        return (targets.issubset(timely(label,"stop"))
                and len(timely(label,"stop"))>len(timely("round14","stop"))
                and len(timely(label,"restart"))>=len(timely("round14","restart")))
    handoff_ok=bool(restores("handoff_only"))
    combined_ok=bool(release_ok and handoff_ok and better_release("combined") and restores("combined"))
    selected="combined" if combined_ok else "handoff_only" if handoff_ok else "release_only" if release_ok else "round14"
    return dict(selected=selected,release_pass=release_ok,handoff_pass=handoff_ok,combined_pass=combined_ok)


def preparation(out,capture=None):
    cfg=read_json(CONFIG)
    old,fr,receipt,sources=historical(cfg)
    flags={k:receipt[k] for k in ("launch_admitted","release_admitted")}
    roles=[dict(r,historical_role=r["role"],role="train" if r["role"]=="train" else "development") for r in receipt["roles"]]
    refcap=Path(receipt["capture"])
    raw_suite=read_json(refcap/"manifest.json")["suite"]
    if capture is not None:
        capture_hash = file_digest(capture/"manifest.json")
        new_roles = capture_roles(capture,cfg,raw_suite)
        if any(row["role"] != "validation" for row in new_roles):
            raise ValueError("The fixed round 15 plan reserves all new whole runs for confirmation")
        roles.extend(new_roles)
    isolated(roles)
    for name in WEIGHTS:shutil.copyfile(fr/name,out/name)
    shutil.copyfile(CONFIG,out/"config.json")
    primary,r13,r14=reference_models(out,flags)
    dt=primary.narx["dt"]
    training=read_runs(roles,lambda r:r["role"]=="train",dt)
    dev=read_runs(roles,lambda r:r.get("historical_role")=="validation",dt)
    if {name for name,_ in dev}!=set(read_json(old/"manifest.json")["runs"]):
        raise ValueError("Development split differs from previously opened confirmation")
    spec=cfg["round15_policy"];threshold=spec["motion_threshold_mps"]
    records=full_release_examples(training,threshold)
    pd.DataFrame(records).to_csv(out/"release_training_support.csv",index=False)
    hold=read_json(out/"transition.json")["hold_speed"]
    cells=fit_full_release(records,hold,threshold,spec["minimum_training_runs"])
    write_json(out/"full_release_response.json",cells)
    folds=startup_cv(training,r14,records,hold,cfg)
    folds.to_csv(out/"training_leave_run_out.csv",index=False)
    models={"round13":r13,"round14":r14,"release_only":TransitionResponse(r14,cells),
            "handoff_only":TransitionResponse(r14,motion_threshold=threshold),"combined":TransitionResponse(r14,cells,threshold)}
    folder=out/"development"
    devchecks=evaluate(folder,dev,models,cfg,primary)
    s=paired_tables(folder,dev,models,cfg,[("round13","round14"),("round14","release_only"),
                                           ("round14","handoff_only"),("round14","combined")])
    select=selection(folder,s,folds)
    write_json(out/"development_selection.json",dict(**select,checks=devchecks))
    focus_replay(out/"focus",dev,models,cfg,old/"paired",KNOWN+RESTARTS)
    steps=pd.read_csv(folder/"steps.csv")
    old_steps=pd.read_csv(old/"paired/steps.csv")
    for new,label in (("round13","round13"),("round14","candidate")):
        keys=["run","frame","mode","prediction","raw","rule"]
        pd.testing.assert_frame_equal(steps[steps.model==new][keys].reset_index(drop=True),
            old_steps[old_steps.model==label][keys].reset_index(drop=True),check_dtype=False,rtol=0,atol=1e-9)
    # Match complete old window endings and failure reasons, not just their aggregate.
    old_windows=pd.read_csv(old/"paired/windows.csv")
    new_windows=pd.read_csv(folder/"windows.csv")
    for new,label in (("round13","round13"),("round14","candidate")):
        keys=["run","horizon","start","end","target_frame","reason","first_failure_step","speed","outside"]
        pd.testing.assert_frame_equal(new_windows[new_windows.model==new][keys].reset_index(drop=True),
            old_windows[old_windows.model==label][keys].reset_index(drop=True),check_dtype=False,rtol=0,atol=1e-8)
    d=dict(dev)["r14_validation_07"]
    telemetry=d[d.frame.between(6473,6480)][["frame","speed_mps","forward_speed_mps","actual_gear","actual_brake",
        "actual_throttle","phase_applied","forward_api_acceleration_mps2","acceleration_mps2"]].copy()
    telemetry["stop_onset"]=telemetry.frame.isin(d.frame.iloc[stop_indices(d.speed_mps.to_numpy())])
    telemetry.merge(steps[(steps.run=="r14_validation_07")&(steps.model=="round14")],on="frame").to_csv(out/"brake_6476_6477.csv",index=False)
    print("development selected =",select["selected"],flush=True)
    if capture is None:
        write_json(out/"manifest.json",dict(schema="round15-development-v1", status="development_complete",
            primary=str(fr),primary_sha256=cfg["primary_freeze_sha256"],selected=select["selected"],
            reference_flags=flags,training=[n for n,_ in training],development=[n for n,_ in dev],
            roles=roles,selection=select,code={**receipt["historical_code"],**receipt["code"],
            **{k:file_digest(ROOT/k) for k in CODE}},
            files={p.relative_to(out).as_posix():file_digest(p) for p in out.rglob("*") if p.is_file()}))
        return
    validate=[r for r in roles if r["role"]=="validation"]
    if len(validate)<cfg["model"]["minimum_runs"]:
        raise ValueError("No independent confirmation split")
    checked(capture, {"manifest.json": capture_hash})
    freeze=dict(schema="round15-dynamics-v1",status="frozen",created_utc=utc_now(),selected=select["selected"],
        selection=select,reference_flags=flags,primary_freeze=str(fr),primary_sha256=cfg["primary_freeze_sha256"],
        round13_freeze=receipt["primary_freeze"],round13_sha256=receipt["primary_sha256"],
        previous_confirm=cfg["previous_confirm"],previous_confirm_sha256=cfg["previous_confirm_sha256"],
        capture=str(capture),capture_sha256=capture_hash,roles=roles,confirmation=validate,
        reference_simulation={k:raw_suite[k] for k in ("map","map_hash","vehicle","route","versions")},
        model_summary=dict(previous=receipt["selected"],full_release_by_gear=cells,
             handoff_mps=threshold,training_runs=len(training),scoring="Inherited R14 five-state, stop/restart, 0.5 s stride 1/3 s support plus stationary full-release stratum"),
        sources=sources,code={**receipt["historical_code"],**receipt["code"],**{k:file_digest(ROOT/k) for k in CODE}},
        files={p.relative_to(out).as_posix():file_digest(p) for p in out.rglob("*") if p.is_file()})
    write_json(out/"freeze.json",freeze)


def load_frozen(folder):
    r=read_json(folder/"freeze.json")
    if r.get("schema")!="round15-dynamics-v1" or r.get("status")!="frozen":raise ValueError("Expected a frozen round 15 receipt")
    checked(ROOT,r["code"]);checked(folder,r["files"])
    cfg=read_json(folder/"config.json")
    primary,models=frozen_models(folder,r,cfg)
    return r,cfg,primary,models


def confirm(folder,out):
    r,cfg,primary,models=load_frozen(folder)
    cap=Path(r["capture"])
    checked(cap,{"manifest.json":r["capture_sha256"]})
    realized=capture_roles(cap,cfg,r["reference_simulation"])
    planned=[p for p in realized if p["role"]=="validation"]
    if planned!=r["confirmation"] or planned!=[p for p in r["roles"] if p["role"]=="validation"]:
        raise ValueError("Sealed confirmation differs from bound whole runs")
    isolated(r["roles"])
    runs=read_runs(planned,lambda row:True,primary.narx["dt"])
    paired=out/"paired"
    checks=evaluate(paired,runs,models,cfg,primary)
    releases=paired_tables(paired,runs,models,cfg,[("round13","round14"),("round14","candidate"),("round13","candidate")])
    for label in models:
        g=releases[(releases.model==label)&releases.full&releases.eligible]
        checks[label]["full_release_coverage"]=g.run.nunique()>=cfg["round14_policy"]["minimum_release_control_runs"]
        checks[label]["full_release"]=bool(len(g) and g.passed.all())
    gates=checks["candidate"]
    enough=all(v for k,v in gates.items() if k.endswith("_coverage"))
    status="passed" if all(gates.values()) else "failed" if enough else "insufficient_evidence"
    (out/"report.md").write_text(render(out,folder.name,r["selected"],status,checks),encoding="utf8")
    write_json(out/"manifest.json",dict(schema="round15-confirm-v1",status=status,created_utc=utc_now(),
        freeze=str(folder),freeze_sha256=file_digest(folder/"freeze.json"),selected=r["selected"],source_kind="carla_simulation",
        capture=str(cap),capture_sha256=r["capture_sha256"],confirmation=planned,runs=[n for n,_ in runs],
        model_ids={"round13":r["round13_sha256"],"round14":r["primary_sha256"],"candidate":file_digest(folder/"freeze.json")},
        checks=checks,mpc_runs=0,artifacts={p.name:file_digest(p) for p in paired.glob("*.csv")},report_sha256=file_digest(out/"report.md")))
    print("status =",status,"; report =",out/"report.md",flush=True)
    return 0 if status=="passed" else 2


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("develop",help="Fit on historical train roles and replay already-opened round 14 runs")
    sub.add_parser("freeze",help="Repeat development and seal with the acquired whole-run roles").add_argument("--capture",type=Path,required=True)
    sub.add_parser("confirm",help="Load the supplied snapshot and score its bound confirmation runs").add_argument("--freeze",type=Path,required=True)
    args=parser.parse_args()
    out=OUT/(args.action+"_"+utc_now().replace(":","").replace("-","")+"_"+uuid4().hex[:8])
    out.mkdir(parents=True,exist_ok=False);print(out,flush=True)
    try:
        rc=0
        if args.action=="confirm":rc=confirm(args.freeze.resolve(),out)
        else:preparation(out,args.capture.resolve() if args.action=="freeze" else None)
    except (Exception,KeyboardInterrupt):
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    sys.exit(rc)

