"""Short RPC/actor probe and preassigned whole-run captures for round 16 (Python 3.8)."""
import argparse
from pathlib import Path
import sys
import traceback
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from drivedna_offline.personal_driving.low_speed.collect import collect
from drivedna_offline.personal_driving.low_speed.collect_round15 import timing_groups
from drivedna_offline.personal_driving.low_speed.receipts import verify_capture
from drivedna_offline.simulation.common import file_digest, read_json, utc_now, write_json


def acquire(config_path, probe=False, probe_receipt=None):
    config = read_json(config_path)
    if config.get("round")!=16:
        raise ValueError("Expected round 16 plan")
    groups = list(timing_groups(config))
    if probe:
        spec = config["probe"]
        plan = dict(config["plans"][0], id=spec["id"], seed=spec["seed"], timing_profile="engineering_probe")
        groups = [("engineering_probe",dict(config,schedule=spec["schedule"],plans=[plan]))]
    else:
        if probe_receipt is None:
            raise ValueError("Supply the successful --probe-receipt from this configuration")
        pre = read_json(probe_receipt/"manifest.json")
        if pre.get("purpose")!="engineering_probe" or pre["status"]!="passed" or pre["config_sha256"]!=file_digest(config_path):
            raise ValueError("Probe incomplete or belongs to another plan")
        group = pre["groups"][0]
        raw = ROOT/"reports/low_speed"/group["capture"]
        if file_digest(raw/"manifest.json")!=group["manifest_sha256"]:
            raise ValueError("Probe raw receipt changed")
        verify_capture(raw)
    stamp = utc_now().replace(":","").replace("-","")+"_"+uuid4().hex[:8]
    out = ROOT/"reports/round16"/(("probe_" if probe else "capture_")+stamp)
    out.mkdir(parents=True,exist_ok=False)
    print(out,flush=True)
    # Use the existing timing-capture schema so the same raw receipt verifier can be used.
    manifest = dict(schema="round15-timing-capture-v1",round=16,purpose="engineering_probe" if probe else "identification",
                    config=config,config_sha256=file_digest(config_path),groups=[],actual_runs=0,mpc_runs=0,
                    source_kind="carla_simulation",status="running",probe=str(probe_receipt) if probe_receipt else None)
    write_json(out/"manifest.json",manifest)
    try:
        for profile, group in groups:
            child = out/(profile+".json")
            write_json(child,group)
            raw = collect(child)
            m = verify_capture(raw)
            clean = all(v.get("cleanup",{}).get("success") and not v["cleanup"]["remaining_actor_ids"]
                        and v["cleanup"]["restored_settings"]==v["initialization"]["original_settings"]
                        and not v["collision_events"] for v in m["results"])
            ok = m["status"]=="passed" and len(m["results"])==len(group["plans"]) and clean
            if probe and ok:
                q=m["results"][0]
                ok = (q["rows"]>=3 and len(q["cleanup"]["actor_ids"])>=2 and
                      q["initialization"]["experiment_settings"]["synchronous_mode"] and
                      q["initialization"]["world_reloaded"])
            manifest["groups"].append(dict(timing_profile=profile,capture=raw.name,manifest_sha256=file_digest(raw/"manifest.json"),
                                           status="passed" if ok else "failed",actual_runs=m["actual_runs"]))
            manifest["actual_runs"]+=m["actual_runs"]
            write_json(out/"manifest.json",manifest)
            if not ok:
                manifest["status"]="failed" if manifest["actual_runs"] else "not_executed"
                break
        else:
            manifest["status"]="passed"
    except (Exception,KeyboardInterrupt):
        manifest["status"]="interrupted"
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf8")
        raise
    finally:
        write_json(out/"manifest.json",manifest)
    return 0 if manifest["status"]=="passed" else 2


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/round16_identification.json")
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--probe",action="store_true")
    choice.add_argument("--probe-receipt",type=Path)
    args=parser.parse_args()
    raise SystemExit(acquire(args.config,args.probe,args.probe_receipt))

