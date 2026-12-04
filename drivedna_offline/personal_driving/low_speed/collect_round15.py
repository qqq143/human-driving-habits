"""Run each preassigned timing schedule through the unmodified fixed-pedal collector."""
import argparse
from pathlib import Path
import traceback
from uuid import uuid4

from .collect import collect, validate_config
from drivedna_offline.simulation.common import ROOT, file_digest, read_json, utc_now, write_json


def timing_groups(config):
    plans = config["plans"]
    ids = [plan["id"] for plan in plans]
    profiles = config["timing_profiles"]
    if len(ids)!=len(set(ids)) or not ids or set(profiles)!={p["timing_profile"] for p in plans}:
        raise ValueError("Incomplete timing assignment or duplicate run ID")
    for name,schedule in profiles.items():
        group = dict(config, schedule=schedule, plans=[p for p in plans if p["timing_profile"]==name])
        validate_config(group)
        yield name, group


def collect_profiles(config_path):
    config = read_json(config_path)
    groups = list(timing_groups(config))
    tag = utc_now().replace(":","").replace("-","")+"_"+uuid4().hex[:8]
    out = ROOT/"reports/round15"/("capture15_"+tag)
    out.mkdir(parents=True, exist_ok=False)
    print(out, flush=True)
    manifest = dict(schema="round15-timing-capture-v1",status="running",source_kind="carla_simulation",
                    config=config,config_sha256=file_digest(config_path),groups=[],actual_runs=0,mpc_runs=0)
    write_json(out/"manifest.json",manifest)
    try:
        for index,(name,group) in enumerate(groups):
            child_config=out/("plan_"+str(index+1)+".json")
            write_json(child_config,group)
            raw=collect(child_config)
            result=read_json(raw/"manifest.json")
            manifest["groups"].append(dict(timing_profile=name,capture=raw.name,manifest_sha256=file_digest(raw/"manifest.json"),
                actual_runs=result["actual_runs"],status=result["status"]))
            manifest["actual_runs"]+=result["actual_runs"]
            write_json(out/"manifest.json",manifest)
            if result["status"]!="passed":
                manifest["status"]="failed" if manifest["actual_runs"] else "not_executed"
                break
        else:
            manifest["status"]="passed"
    except (Exception,KeyboardInterrupt):
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
        manifest["status"]="interrupted"
        raise
    finally:
        write_json(out/"manifest.json",manifest)
    return 0 if manifest["status"]=="passed" else 2


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    raise SystemExit(collect_profiles(parser.parse_args().config))

