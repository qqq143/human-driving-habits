"""Explicit paired CARLA execution; Python 3.8, never called by Streamlit."""
import argparse
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from drivedna_offline.simulation.cli import prepare_suite, summarize_suite
from drivedna_offline.simulation.runner import run_one
from drivedna_offline.simulation.session import TickLease
from .common import digest, load_sealed, read_json, utc_now, verify_sources, write_json


def prepare_pairs(study):
    study = Path(study).resolve()
    frozen = load_sealed(study / "frozen_study.json")
    verify_sources(frozen["software_sources"])
    protocol = frozen["protocol"]
    plans = []
    for scenario in protocol["simulation"]["scenarios"]:
        for repeat in range(1, protocol["simulation"]["repeats"] + 1):
            pair_id = scenario + "_pair_" + str(repeat)
            for mode in ("default", "personalized"):
                plans.append({"scenario": scenario, "repeat": repeat, "pair_id": pair_id, "mode": mode,
                                       "run_id": pair_id + "_" + mode + "_" + uuid4().hex})
    folder, suite = prepare_suite(frozen["baseline_config"], study / "simulation", protocol["simulation"]["scenarios"], 1, "round5_paired", plans=plans)
    if frozen["baseline_preflight"]["status"] != "passed":
        suite["preparation_error"] = "Round-four default preflight not verified; paired simulation not executed"
    suite["personalization"] = deepcopy(frozen["mapping"])
    suite["shared_safety"] = {k: protocol["simulation"][k] for k in ("emergency_deceleration_mps2", "emergency_margin_m")}
    suite["study_context"] = {"study_id": frozen["study_id"], "frozen_hash": frozen["content_hash"],
        "profile_snapshot_hash": frozen["candidate_profile_hash"], "mapping_hash": frozen["mapping_hash"],
        "sqlite_candidate": frozen["sqlite_candidate"], "source_vehicle": protocol["source_vehicle"],
        "driver_id": protocol["driver_id"], "ground_truth": "使用仿真真值"}
    suite["round5_software_sources"] = frozen["software_sources"]
    suite["manifest_hash"] = digest({k: v for k, v in suite.items() if k != "manifest_hash"})
    write_json(folder / "suite.json", suite)
    for plan in suite["plans"]:
        write_json(folder / "runs" / plan["run_id"] / "report.json", dict(plan, suite_id=suite["suite_id"],
            phase=suite["phase"], source_kind="carla_simulation", status="not_executed", metrics={},
            end_reason="preparation_failed" if suite.get("preparation_error") else "scheduled", error=suite.get("preparation_error")))
    summarize_suite(folder)
    return folder, suite


def execute_pairs(folder, suite):
    if suite["manifest_hash"] != digest({k: v for k, v in suite.items() if k != "manifest_hash"}):
        raise ValueError("Pair suite was modified after freezing")
    verify_sources(suite["round5_software_sources"])
    config = suite["config"]
    with TickLease(config["host"], config["port"]):
        for plan in suite["plans"]:
            path = Path(folder) / "runs" / plan["run_id"]
            if (path / "steps.csv").exists():
                continue
            verify_sources(suite["round5_software_sources"])
            result = run_one(suite, plan, path)
            print(plan["pair_id"], plan["mode"], result["status"], result["end_reason"], flush=True)
            summarize_suite(folder)
            if result.get("interrupted") or not result.get("cleanup", {}).get("success"):
                break
    return summarize_suite(folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Execute frozen default/personalized pairs with CARLA Python 3.8")
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--suite", type=Path, help="Resume an existing suite; never overwrites runs with telemetry")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if args.suite:
        folder = args.suite if args.suite.is_dir() else args.suite.parent
        suite = read_json(folder / "suite.json")
        frozen = load_sealed(args.study / "frozen_study.json")
        if suite["study_context"]["frozen_hash"] != frozen["content_hash"]:
            raise ValueError("Suite belongs to a different frozen study")
    else:
        folder, suite = prepare_pairs(args.study)
    print("Suite:", folder / "suite.json", flush=True)
    if args.prepare_only:
        return 1 if suite.get("preparation_error") else 0
    result = execute_pairs(folder, suite)
    print("Summary:", folder / "summary.json", flush=True)
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
