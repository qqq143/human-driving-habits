"""Fit the round 13 overlay on designated runs, then open the held-out runs once."""
import argparse
from pathlib import Path
import shutil
import sys
import traceback
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd

from audit_round12 import load_run, stop_indices
from audit_round13 import PREVIOUS, check_telemetry, historical_inputs
from round12 import CODE as HISTORICAL_CODE, capture_data
from round12_scoring import Replay
from round13_scoring import evaluate_set
from drivedna_offline.personal_driving.brake_response import BrakeResponseModel, estimate_updates, make_training_rows
from drivedna_offline.personal_driving.stop_transition import StopModel
from drivedna_offline.simulation.common import file_digest, read_json, write_json, utc_now

CONFIG = ROOT / "configs/round13_identification.json"
CAPTURES = ROOT / "reports/low_speed"
CODE = HISTORICAL_CODE + ["scripts/audit_round13.py","scripts/round13_scoring.py","scripts/round13.py",
    "drivedna_offline/personal_driving/brake_response.py","drivedna_offline/personal_driving/low_speed/collect.py"]


def inputs(capture):
    old, receipt = historical_inputs()
    cfg = read_json(CONFIG)
    if ROOT / cfg["previous_confirm"] != PREVIOUS or file_digest(PREVIOUS/"manifest.json") != cfg["previous_confirm_sha256"]:
        raise ValueError("Previous confirmation is not the designated control")
    old_cfg = read_json(old/"config.json")
    for key in ("model","rollout","stop_evaluation","velocity_signal"):
        if cfg[key] != old_cfg[key]:
            raise ValueError("Changed evaluation protocol: "+key)
    manifest = capture_data(capture)
    if manifest["config"] != cfg:
        raise ValueError("Capture differs from the locked plan")
    previous = read_json(Path(receipt["capture"])/"manifest.json")
    for key in ("map","map_hash","vehicle","route","versions"):
        if manifest["suite"][key] != previous["suite"][key]:
            raise ValueError("Changed simulation conditions: "+key)
    original = {**receipt["old_capture_hashes"],Path(receipt["capture"]).name:receipt["capture_sha256"]}
    for name, digest in original.items():
        if file_digest(CAPTURES/name/"manifest.json") != digest:
            raise ValueError("Historical capture changed: "+name)
        capture_data(CAPTURES/name)
    roles = [dict(r, role="development" if r["role"]=="validation" else r["role"],
                  historical_role=r["role"]) for r in receipt["roles"]]
    by_id = {r["id"]:r for r in manifest["results"]}
    for plan in cfg["plans"]:
        name = plan["id"]
        if by_id[name]["role"] != plan["role"] or by_id[name]["seed"] != plan["seed"]:
            raise ValueError("Whole-run assignment changed: "+name)
        roles.append(dict(id=name,role=plan["role"],capture=capture.name,
                          steps_sha256=file_digest(capture/"runs"/name/"steps.csv")))
    verify_roles(roles,cfg)
    return old, cfg, roles, original


def verify_roles(roles,cfg):
    if (len({r["id"] for r in roles}) != len(roles)
            or len({r["steps_sha256"] for r in roles}) != len(roles)):
        raise ValueError("Duplicate trajectory or run ID across roles")
    planned = {p["id"]:p["role"] for p in cfg["plans"]}
    actual = {r["id"]:r["role"] for r in roles if "historical_role" not in r}
    if actual != planned or not {"train","validation"} <= set(actual.values()):
        raise ValueError("Incomplete round 13 split")
    if any(r["role"]=="train" and r.get("historical_role","train")!="train" for r in roles):
        raise ValueError("Historical held-out run leaked into fitting")
    for r in roles:
        if file_digest(CAPTURES/r["capture"]/"runs"/r["id"]/"steps.csv") != r["steps_sha256"]:
            raise ValueError("Trajectory hash changed: "+r["id"])


def read_runs(roles,select,dt):
    result=[]
    for row in roles:
        if select(row):
            data=load_run(CAPTURES/row["capture"],row["id"])
            check_telemetry(data,dt)
            result.append((row["id"],data))
    return result


def comparators(narx,transition,updates):
    return {"baseline":StopModel(narx),"round12":StopModel(narx,transition),
            "candidate":BrakeResponseModel(narx,transition,updates)}


def held_training_response(training, rows, narx, transition, cfg):
    records=[]
    for name,d in training:
        if name not in {p["id"] for p in cfg["plans"] if p["role"]=="train"}:
            continue
        # The fixed NARX and round 12 profiles predate every round 13 trajectory.
        update=estimate_updates([r for r in rows if r["run_id"]!=name],narx,cfg["round13_model"])
        old=Replay(StopModel(narx,transition),d)
        new=Replay(BrakeResponseModel(narx,transition,update),d)
        stop=set(stop_indices(old.v))
        groups={"before_stop":[],"still_moving":[]}
        for i in range(1,len(d)-6):
            if old.b[i+1]<=.01 or old.t[i+1]>.01 or old.v[i+1]>=old.v[i]:
                continue
            group="before_stop" if i+2 in stop else "still_moving" if min(old.v[i+1:i+7])>.05 else None
            if group:
                groups[group].append([p.single(i)["speed"]-old.v[i+1] for p in (old,new)])
        for group,errors in groups.items():
            for j,label in enumerate(("round12","candidate")):
                e=np.asarray(errors)[:,j] if errors else []
                records.append(dict(run=name,sample=group,model=label,count=len(e),
                    rmse=np.sqrt(np.mean(np.square(e))) if len(e) else None,
                    max_absolute=max(map(abs,e)) if len(e) else None))
    return records


def freeze(capture,out):
    old,cfg,roles,sources=inputs(capture)
    for file in ("narx.json","transition.json"):
        shutil.copyfile(old/file,out/file)
    shutil.copyfile(CONFIG,out/"config.json")
    narx,transition=(read_json(out/f) for f in ("narx.json","transition.json"))
    training=read_runs(roles,lambda r:r["role"]=="train",narx["dt"])
    development=read_runs(roles,lambda r:r.get("historical_role")=="validation",narx["dt"])
    rows=make_training_rows(training,narx)
    update=estimate_updates(rows,narx,cfg["round13_model"])
    write_json(out/"updates.json",update)
    pd.DataFrame(held_training_response(training,rows,narx,transition,cfg)).to_csv(out/"training_cross_run.csv",index=False)
    models=comparators(narx,transition,update)
    ablations={"round12":models["round12"],"support_only":BrakeResponseModel(narx,transition,update,response=False),
              "response_only":BrakeResponseModel(narx,transition,update,support=False),"candidate":models["candidate"]}
    separate=evaluate_set(out/"ablation",development,ablations,cfg,("support_only","response_only","candidate"))
    dev=evaluate_set(out/"development",development,models,cfg,("round12","candidate"))
    write_json(out/"development_checks.json",dict(ablation=separate,three_models=dev))
    receipt=dict(status="frozen",created_utc=utc_now(),previous_confirm=str(PREVIOUS),previous_freeze=str(old),
        previous_confirm_sha256=cfg["previous_confirm_sha256"],previous_freeze_sha256=file_digest(old/"freeze.json"),
        capture=str(capture),capture_sha256=file_digest(capture/"manifest.json"),old_capture_hashes=sources,roles=roles,
        code={k:file_digest(ROOT/k) for k in CODE},files={k:file_digest(out/k) for k in
            ("narx.json","transition.json","config.json","updates.json","training_cross_run.csv","development_checks.json")},
        development_files={p.relative_to(out).as_posix():file_digest(p) for sub in ("development","ablation") for p in (out/sub).glob("*.csv")},
        protocol="Fixed NARX and stop classifier. Only train-role telemetry fits release support and five-neighbour moving-brake residual. Round 12 held-out runs are development. Whole round 13 validation roles sealed. All planned windows in denominator. Scores and stop definitions inherited.")
    write_json(out/"freeze.json",receipt)


def confirm(folder,out):
    receipt=read_json(folder/"freeze.json")
    for root,entries in ((ROOT,receipt["code"]),(folder,receipt["files"]),(folder,receipt["development_files"])):
        for file,sha in entries.items():
            if file_digest(root/file)!=sha:
                raise ValueError("Changed frozen artifact: "+file)
    capture=Path(receipt["capture"])
    if file_digest(capture/"manifest.json")!=receipt["capture_sha256"]:
        raise ValueError("Capture changed since freeze")
    old,cfg,roles,_=inputs(capture)
    if (roles!=receipt["roles"] or cfg!=read_json(folder/"config.json")
            or receipt["previous_freeze_sha256"]!=file_digest(old/"freeze.json")):
        raise ValueError("Frozen inputs or roles changed")
    narx,transition,updates=(read_json(folder/f) for f in ("narx.json","transition.json","updates.json"))
    runs=read_runs(roles,lambda r:r["role"]=="validation",narx["dt"])
    flags=evaluate_set(out/"paired",runs,comparators(narx,transition,updates),cfg,("round12","candidate"))
    candidate=flags["candidate"]
    status="passed" if all(candidate.values()) else "failed" if candidate["special_coverage"] else "insufficient_evidence"
    write_json(out/"manifest.json",dict(status=status,created_utc=utc_now(),freeze=str(folder.resolve()),
        freeze_sha256=file_digest(folder/"freeze.json"),capture=capture.name,capture_sha256=receipt["capture_sha256"],
        runs=[name for name,_ in runs],checks=flags,source_kind="real_carla_fixed_pedal",mpc_runs=0,
        artifacts={p.name:file_digest(p) for p in (out/"paired").glob("*.csv")}))
    return 0 if status=="passed" else 2


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_subparsers(dest="action",required=True)
    actions.add_parser("freeze").add_argument("--capture",type=Path,required=True)
    actions.add_parser("confirm").add_argument("--freeze",type=Path,required=True)
    args=parser.parse_args()
    out=ROOT/"reports/round13"/(args.action+"_"+utc_now().replace(":","").replace("-","")+"_"+uuid4().hex[:8])
    out.mkdir(parents=True,exist_ok=False)
    print(out,flush=True)
    try:
        code=0
        if args.action=="freeze":
            freeze(args.capture.resolve(),out)
        else:
            code=confirm(args.freeze.resolve(),out)
    except (Exception,KeyboardInterrupt):
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    sys.exit(code)

