"""Verify independent evidence, frozen control constraints and exact Model 3 identity before RPC."""
import argparse
from pathlib import Path
import sys

from round18_archive import ROOT, checked, new_dir
from round18_models import capture_roles, load_snapshot
from drivedna_offline.round5.common import load_sealed
from drivedna_offline.simulation.common import file_digest, read_json, write_json


def inspect_gate(evaluation, numerical):
    result=load_sealed(evaluation/"manifest.json")
    if result.get("schema")!="round18-confirm-v1" or not result["evaluation_complete"]:
        raise ValueError("Expected completed Round 18 confirmation")
    for name,sha in result["files"].items():checked(evaluation/name,sha)
    frozen=Path(result["freeze"]);capture=Path(result["capture"])
    checked(frozen/"freeze.json",result["freeze_sha256"]);checked(capture/"manifest.json",result["capture_sha256"])
    r,cfg,limits,_,candidate=load_snapshot(frozen)
    roles=capture_roles(capture,frozen,r,cfg,limits,"confirmation")
    audit=load_sealed(numerical/"manifest.json")
    choice=r["selected"]
    if (audit.get("kind")!="raw_numeric_confirmation" or audit["python"]!="3.8.10" or audit["status"]!="passed"
            or audit["archive_sha256"]!=file_digest(evaluation/"manifest.json") or audit["gates"]!=result["checks"]
            or result["selected"]!=choice or audit["outcome"]!=result["status"] or roles!=result["roles"]
            or result["physics_sha256"]!=cfg["physics_sha256"]):
        raise ValueError("Candidate, independent scores, physics or native replay do not match")
    control_file=ROOT/"configs/personal_driving.json";base_file=ROOT/limits["base_config"]
    checked(control_file,cfg["controller_config_sha256"]);checked(base_file,cfg["sim_base_sha256"])
    settings=read_json(control_file)["mpc"];base=read_json(base_file)
    if candidate.narx["dt"]!=base["fixed_delta_seconds"] or candidate.narx["dt"]!=settings["dt"] or base["vehicle"]!=cfg["vehicle"]:
        raise ValueError("Controller clock or vehicle mismatch")
    flags=result["checks"][choice]
    reasons=[k for k,v in flags.items() if v is not True]
    permitted=result["status"]=="passed" and not reasons and bool(flags)
    return dict(status="eligible" if permitted else "blocked",evaluation=str(evaluation.resolve()),verification=str(numerical.resolve()),
        model_loaded=choice,frozen=str(frozen),physics_sha256=cfg["physics_sha256"],type_id=cfg["vehicle"],
        control_period_s=settings["dt"],solver_budget_s=settings["max_solve_seconds"],constraints=settings,
        gates=flags,failed_gates=reasons,independent_status=result["status"],rpc_attempts=0,applied_cycles=0,closed_loop_runs=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation",type=Path,required=True);p.add_argument("--numerical",type=Path,required=True)
    a=p.parse_args();out=new_dir("mpc_preflight")
    report=inspect_gate(a.evaluation,a.numerical)
    write_json(out/"manifest.json",report)
    print(report["status"],report["model_loaded"],"failed gates",report["failed_gates"],"applied cycles",0)
    sys.exit(0 if report["status"]=="eligible" else 2)
