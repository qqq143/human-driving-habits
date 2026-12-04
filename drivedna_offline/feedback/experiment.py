"""Explicit Python 3.8 CARLA feedback validation and activated-trip CLI."""
import argparse
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from drivedna_offline.simulation.cli import prepare_suite, summarize_suite
from drivedna_offline.simulation.common import digest, read_json, write_json
from drivedna_offline.simulation.runner import run_one
from drivedna_offline.simulation.session import TickLease
from .policy import OUTPUT, code_hashes, verify_code, protocol
from .store import FeedbackStore


def controls(before, after, rules):
    return {"before": before, "after": after, "transition_seconds": rules["transition_seconds"], "effective_at_s": rules["effective_at_s"]}


def prepare_validation(store, candidate_id, output=OUTPUT):
    candidate = store.frozen_candidate(candidate_id)
    rules = candidate["protocol"]
    plans = []
    for scene in rules["scenarios"]:
        for repeat in range(1, rules["repeats"] + 1):
            for mode in ("before", "after"):
                plans.append({"run_id": uuid4().hex, "pair_id": scene + "_" + str(repeat),
                              "scenario": scene, "repeat": repeat, "mode": mode})
    folder, suite = prepare_suite(candidate["config"], output, rules["scenarios"], rules["repeats"], "round6_validation", plans=plans)
    suite.update(feedback_candidate=candidate, candidate_hash=digest(candidate), feedback_sources=code_hashes(),
                 feedback_controls={"before": controls(candidate["before"], candidate["before"], rules),
                                    "after": controls(candidate["before"], candidate["after"], rules)},
                 shared_safety={k: rules[k] for k in ("emergency_deceleration_mps2", "emergency_margin_m")},
                 feedback_context={"candidate_id": candidate_id, "dataset_id": candidate["dataset_id"],
                     "driver_id": candidate["driver_id"], "base_version": candidate["base_version"],
                     "candidate_version": candidate["version"], "scope": candidate["scope"],
                     "demo_feedback": candidate["demo_feedback"], "public_driver_endorsement": False})
    suite["manifest_hash"] = digest({k: v for k, v in suite.items() if k != "manifest_hash"})
    write_json(folder / "suite.json", suite)
    return folder, suite


def execute_validation(folder, suite):
    if digest({k: v for k, v in suite.items() if k != "manifest_hash"}) != suite["manifest_hash"]:
        raise ValueError("Validation suite was modified after freezing")
    verify_code(suite["feedback_sources"])
    with TickLease(suite["config"]["host"], suite["config"]["port"]):
        for plan in suite["plans"]:
            path = Path(folder) / "runs" / plan["run_id"]
            if (path / "steps.csv").exists():
                continue
            verify_code(suite["feedback_sources"])
            result = run_one(suite, plan, path)
            print(plan["pair_id"], plan["mode"], result["status"], result["end_reason"], flush=True)
            summarize_suite(folder)
            if result.get("interrupted") or not result.get("cleanup", {}).get("success"):
                break
    # Evaluation is independent of whether the preference is long-term or temporary.
    from .evaluate import evaluate
    result = evaluate(folder)
    write_json(Path(folder) / "evaluation.json", result)
    return result


def execute_trip(store, dataset, driver, scene, trip_id, output=OUTPUT):
    root = store.root(dataset, driver)
    plan = {"run_id": uuid4().hex, "scenario": scene, "repeat": 1, "mode": "active"}
    folder, suite = prepare_suite(root["config"], Path(output) / "active", [scene], 1, "round6_active", plans=[plan])
    if suite.get("preparation_error"):
        # Log connection failure without consuming a queued activation or trip.
        run_one(suite, plan, folder / "runs" / plan["run_id"])
        summarize_suite(folder)
        return folder, "not_executed"
    with TickLease(suite["config"]["host"], suite["config"]["port"]):
        state = store.state(dataset, driver)
        selected_version = state["scheduled_version"] or state["active_version"]
        applicable = [c for c in store.candidates(dataset, driver) if c["version"] == selected_version or
                      (c["scope"] == "temporary" and c["trip_id"] == trip_id)]
        for candidate in applicable:
            store._validated(candidate)
            certified = read_json(candidate["evaluation"]["path"])["validated_context"]
            if any(suite[k] != certified[k] for k in ("map", "vehicle", "routes", "config", "software")):
                raise ValueError("Actual map/routes/software differ from validated preference context")
        snapshot = store.begin_trip(dataset, driver, scene, trip_id, suite["config"])
        rules = protocol()
        suite.update(feedback_context=snapshot, feedback_controls={"active": controls(snapshot["before"], snapshot["after"], rules)},
                     shared_safety={k: rules[k] for k in ("emergency_deceleration_mps2", "emergency_margin_m")})
        suite["manifest_hash"] = digest({k: v for k, v in suite.items() if k != "manifest_hash"})
        write_json(folder / "suite.json", suite)
        terminal = "interrupted"
        try:
            result = run_one(suite, plan, folder / "runs" / plan["run_id"])
            terminal = "completed" if result["status"] == "passed" else "failed"
            if result.get("interrupted"):
                terminal = "interrupted"
        finally:
            store.end_trip(trip_id, terminal)
        summarize_suite(folder)
        # This episode is a truthful future-feedback association for its selected
        # long-term version; a temporary override must not masquerade as that version.
        if not snapshot["temporary_candidate_id"]:
            report_path = folder / "runs" / plan["run_id"] / "report.json"
            from drivedna_offline.simulation.common import file_digest
            with store.transaction():
                store.conn.execute("INSERT INTO feedback_experiments VALUES(?,?,?,?,?,?,?)", (plan["run_id"], dataset, driver,
                    snapshot["profile_version"], scene, str(report_path), file_digest(report_path)))
    return folder, result["status"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Explicit CARLA feedback experiments; never invoked by page refresh")
    parser.add_argument("--database")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    sub = parser.add_subparsers(dest="command", required=True)
    validation = sub.add_parser("validate")
    validation.add_argument("--candidate", required=True)
    validation.add_argument("--prepare-only", action="store_true")
    active = sub.add_parser("trip")
    active.add_argument("--dataset", default="DriveDNA-Sample")
    active.add_argument("--driver", default="driver_078")
    active.add_argument("--scenario", choices=["straight", "stop", "curve"], required=True)
    active.add_argument("--trip-id", required=True)
    args = parser.parse_args(argv)
    with FeedbackStore(args.database, initialize_profiles=False) as store:
        if args.command == "validate":
            folder, suite = prepare_validation(store, args.candidate, args.output)
            print("Validation:", folder, flush=True)
            if args.prepare_only:
                return 0
            result = execute_validation(folder, suite)
            store.record_evaluation(folder)
            print("Preference evaluation:", result["status"], flush=True)
            return 0 if result["status"] == "passed" else 2
        folder, status = execute_trip(store, args.dataset, args.driver, args.scenario, args.trip_id, args.output)
        print("Trip:", folder, status)
        return 0 if status == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
