"""Run the predefined Model 3 probe or independent fixed-pedal batch after freezing."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import traceback

from collect_round17 import MeasuredSession
from round18_archive import ROOT, new_dir
from round18_models import load_snapshot, verified_capture
from drivedna_offline.personal_driving.low_speed import collect as fixed
from drivedna_offline.personal_driving.low_speed.receipts import verify_capture
from drivedna_offline.round5.common import seal
from drivedna_offline.simulation.common import file_digest, write_json


def execute(freeze, probe, receipt):
    snap,cfg,limits,_,_=load_snapshot(freeze)
    purpose="probe" if probe else "confirmation"
    if not probe:
        verified_capture(receipt,freeze,"probe")
    folder=new_dir("probe" if probe else "capture")
    m=dict(schema="round18-capture-v1",purpose=purpose,started_utc=datetime.now(timezone.utc).isoformat(),
        freeze=str(freeze.resolve()),freeze_sha256=file_digest(freeze/"freeze.json"),probe=str(receipt.resolve()) if receipt else None,
        probe_sha256=file_digest(receipt/"manifest.json") if receipt else None,groups=[],actual_runs=0,status="running")
    write_json(folder/"manifest.json",m)
    plans=[dict(id="r18_tesla_probe",role="validation",seed=1800,timing_profile="probe",launch_throttle=.23,normal_brake=.12)] if probe else snap["confirmation_plan"]
    original=fixed.WorldSession
    try:
        # The existing single-owner collector owns the clock, actors and restoration.
        fixed.WorldSession=MeasuredSession
        for profile in dict.fromkeys(p["timing_profile"] for p in plans):
            chosen=[p for p in plans if p["timing_profile"]==profile]
            schedule=limits["probe"]["schedule"] if probe else limits["timing_profiles"][profile]
            config=dict(limits,plans=chosen,schedule=schedule)
            settings=folder/(profile+".json");write_json(settings,config)
            raw=fixed.collect(settings);b=verify_capture(raw)
            m["groups"].append(dict(raw=raw.name,sha256=file_digest(raw/"manifest.json")))
            m["actual_runs"]+=b["actual_runs"];write_json(folder/"manifest.json",m)
            if b["status"]!="passed":raise RuntimeError("Incomplete CARLA acquisition: "+str(raw))
            if any(row["initialization"]["vehicle_binding"]["physics_sha256"]!=cfg["physics_sha256"] for row in b["results"]):
                raise ValueError("Actual vehicle differs from frozen physics")
        m["status"]="passed";write_json(folder/"manifest.json",seal(m))
        roles=verified_capture(folder,freeze,purpose)
        print(purpose,"verified",len(roles),"whole runs",sum(r["rows"] for r in roles),"frames",flush=True)
    except (Exception,KeyboardInterrupt):
        m["status"]="interrupted";m["error"]=traceback.format_exc();write_json(folder/"manifest.json",seal(m))
        raise
    finally:
        fixed.WorldSession=original


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze",type=Path,required=True)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument("--probe",action="store_true");group.add_argument("--probe-receipt",type=Path)
    a=p.parse_args();execute(a.freeze,a.probe,a.probe_receipt)
