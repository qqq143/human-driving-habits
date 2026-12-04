"""Execute extensions on existing frozen development artifacts; no test access."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import traceback
from uuid import uuid4
import pandas as pd
import numpy as np
import scipy

from drivedna_offline.simulation.common import ROOT, read_json, write_json, file_digest, utc_now
from ..report import load_report
from .estimation import fit_kalman
from .hybrid import fit_hybrid
from .uncertainty import fit_domain, check_domain, trip_bootstrap
from .learning import fit_correlated_idm, learn_choices
from .report import render_report


def verify(folder):
    folder=Path(folder).resolve();folder.relative_to((ROOT/"reports/algorithm_extensions").resolve())
    manifest=read_json(folder/"manifest.json")
    if manifest["status"]=="running":raise ValueError("Extension run is still running")
    for name,checksum in manifest["artifacts"].items():
        path=(ROOT/name).resolve();path.relative_to(ROOT.resolve())
        if file_digest(path)!=checksum:raise ValueError("Modified extension artifact: "+name)
    return manifest


def run(config_path=ROOT/"configs/personal_driving_extensions.json"):
    config=read_json(config_path)
    if config["protocol"]!="personal-driving-extensions-v1" or config["activation"]!="none":raise ValueError("Invalid extension protocol")
    run_id=utc_now().replace(":", "").replace("-", "")+"_"+uuid4().hex[:8]
    folder=ROOT/"reports/algorithm_extensions"/run_id
    model=ROOT/"models/algorithm_extensions"/run_id
    folder.mkdir(parents=True,exist_ok=False);model.mkdir(parents=True,exist_ok=False)
    manifest={"run_id":run_id,"status":"running","config":config,"source_kind":"real_archived_development_data",
        "test_samples_read":0,"new_carla_runs":0,"sqlite_writes":0,"control_eligible":False,
        "software":{"python":sys.version,"numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__},
        "code":{str(p.relative_to(ROOT)):file_digest(p) for p in Path(__file__).parent.glob('*.py') if p.name!="page.py"}}
    write_json(folder/"manifest.json",manifest);print(folder,flush=True)
    write_json(model/"config.json",config)
    try:
        source=ROOT/config["source_report"];parent=load_report(source)
        if parent["status"]!="completed":raise ValueError("Incomplete parent artifacts")
        source_model=Path(parent["model_folder"])
        data=pd.read_csv(source_model/"anchors.csv.gz")
        if not data.role.isin(["train","validation"]).all():raise ValueError("No test anchors allowed")
        rows=data.where(pd.notna(data),None).to_dict("records")
        train=[r for r in rows if r["role"]=="train"];val=[r for r in rows if r["role"]=="validation"]
        split=read_json(source_model/"splits.json")
        role_by_key={r["trip_key"]:(r["role"],r["sha256"]) for r in split["assignments"]}
        if any(role_by_key.get(r["trip_key"])!=(r["role"],r["sha256"]) for r in rows):raise ValueError("Frozen source role mismatch")
        manifest.update(parent_manifest_sha256=file_digest(source/"manifest.json"),source_anchors_sha256=file_digest(source_model/"anchors.csv.gz"),
            split_sha256=file_digest(source_model/"splits.json"),train_samples=len(train),validation_samples=len(val))
        kalman=fit_kalman(train,val,config["kalman"])
        write_json(model/"kalman.json",kalman);print("Kalman fit/evaluation complete",flush=True)
        domains={};decisions=[]
        for user in sorted({r["dataset_id"]+"/"+r["driver_id"] for r in train}):
            selected=[r for r in train if r["dataset_id"]+"/"+r["driver_id"]==user]
            domains[user]=fit_domain(selected,**config["domain"])
        for r in val:
            key=r["dataset_id"]+"/"+r["driver_id"]
            decisions.append({"trip_key":r["trip_key"],"time_s":r["time_s"],**check_domain(domains[key],r)})
        write_json(model/"domains.json",domains)
        pd.DataFrame(decisions).to_csv(folder/"domain_decisions.csv",index=False)
        manifest["domain_rejections"]=sum(not r["supported"] for r in decisions)
        # Fixed comparisons; bootstrap complete trips, never individual frames.
        by_trip=defaultdict(list)
        for cell in read_json(source/"style_comparison.json")["cells"]:
            e=cell["quantile_median_mae"];n=cell["scored_samples"]
            if "personal" in e and "uniform" in e and n["personal"]==n["uniform"]:
                by_trip[(cell["user"],cell["trip_key"])].append((e["personal"],e["uniform"]))
        by_user=defaultdict(list)
        for (user,trip),errors in by_trip.items():
            by_user[user].append({"user":user,"trip_key":trip,"metric":"conditional_acceleration_mae","unit":"m/s^2",
                "candidate":sum(e[0] for e in errors)/len(errors),"baseline":sum(e[1] for e in errors)/len(errors)})
        bootstrap={user:trip_bootstrap(values,seed=config["seed"],**config["bootstrap"]) for user,values in by_user.items()}
        write_json(folder/"uncertainty.json",bootstrap)
        historical=ROOT/parent["config"]["historical_control"]
        receipt=read_json(historical/"control_manifest.json")
        manifest.update(historical_control=str(historical.relative_to(ROOT)),historical_control_manifest_sha256=file_digest(historical/"control_manifest.json"))
        for name,checksum in receipt["artifacts"].items():
            if file_digest(historical/name)!=checksum:raise ValueError("Historical CARLA log changed")
        suite=read_json(historical/"suite.json");training=[];validation=[]
        rules=parent["config"]["identification"]
        for plan in suite["plans"]:
            d=pd.read_csv(historical/"runs"/plan["run_id"]/"steps.csv")
            if plan["case_id"] in rules["train_cases"]:training.append((plan["run_id"],d))
            elif plan["case_id"] in rules["validation_cases"]:validation.append((plan["run_id"],d))
        hybrid=fit_hybrid(training,validation,config["hybrid"])
        write_json(model/"hybrid.json",hybrid);print("Hybrid dynamics: "+hybrid["status"],flush=True)
        write_json(model/"idm_correlated.json",fit_correlated_idm([],seed=config["seed"],**config["idm"]))
        write_json(model/"irl.json",learn_choices([]))
        manifest.update(status="completed",hybrid_status=hybrid["status"],
            algorithms={"causal_kalman":"fitted_on_real_train_anchors","hybrid_narx":hybrid["status"],
                "domain_gate":"fitted_on_real_train_anchors","trip_bootstrap":"executed_on_development_validation",
                "map_speed_preview":"implemented_engineering_tests_only","correlated_bayesian_idm":"not_executed_missing_leader_evidence",
                "feasible_choice_irl":"not_executed_missing_verified_choices","feedback_transition":"implemented_preview_only"},
            limitations=["历史 6 次仿真重复使用作开发；新闭环实跑未执行", "Kalman 仅评价 1 秒锚点的一步创新，未替换原始差分或未来预测模型",
                "状态模型未通过不能解除 MPC 门槛；低速样本与独立试验覆盖仍不足", "bootstrap 按行程抽样；验证驾驶员仅两名，不能推广到多人总体",
                "时序相关 IDM 使用 AR(1) 广义后验，不是论文的完整层次 GP 模型；真实训练待验证"])
        for name,expected in manifest["code"].items():
            if file_digest(ROOT/name)!=expected:raise ValueError("Extension sources changed during run")
    except (Exception,KeyboardInterrupt) as exc:
        manifest.update(status="failed",error=str(exc),traceback=traceback.format_exc())
    manifest["artifacts"]={str(p.relative_to(ROOT)):file_digest(p) for directory in (model,folder) for p in directory.glob('*') if p.is_file() and p.name!="manifest.json"}
    write_json(folder/"manifest.json",manifest)
    render_report(folder,model,manifest)
    manifest['artifacts'][str((folder/'report.html').relative_to(ROOT))]=file_digest(folder/'report.html')
    write_json(folder/'manifest.json',manifest)
    return folder


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['run','verify']);parser.add_argument('--run',type=Path)
    args=parser.parse_args()
    if args.command=='run':
        folder=run();print(folder);return 0 if read_json(folder/'manifest.json')['status']=='completed' else 2
    if not args.run:parser.error('--run is required')
    print(verify(args.run)['status']);return 0

if __name__=='__main__':sys.exit(main())
