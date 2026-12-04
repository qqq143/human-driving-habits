"""Main Python CLI: feedback metadata, receipts, scheduling and offline reports."""
import argparse
from pathlib import Path
from drivedna_offline.simulation.common import ROOT, dumps
from .policy import LABELS
from .store import FeedbackStore

DEFAULT_STUDY = ROOT / "reports/round5/20261105T093452.525536Z_7bfad31d"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Structured operator feedback; no automatic CARLA launches")
    parser.add_argument("--database")
    sub = parser.add_subparsers(dest="command", required=True)
    bootstrap = sub.add_parser("bootstrap")
    bootstrap.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    demo = sub.add_parser("demo")
    demo.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    submit = sub.add_parser("submit")
    for target in (submit, sub.add_parser("list"), sub.add_parser("schedule")):
        target.add_argument("--dataset", default="DriveDNA-Sample")
        target.add_argument("--driver", default="driver_078")
    submit.add_argument("--base-version", type=int, required=True)
    submit.add_argument("--run-id", required=True)
    submit.add_argument("--kind", choices=list(LABELS), required=True)
    submit.add_argument("--scenario", choices=["straight", "stop", "curve"], required=True)
    submit.add_argument("--scope", choices=["temporary", "long_term"], required=True)
    submit.add_argument("--provider", required=True)
    submit.add_argument("--source", default="local_cli")
    submit.add_argument("--demo", action="store_true")
    submit.add_argument("--key", required=True)
    submit.add_argument("--trip-id")
    schedule = sub.choices["schedule"]
    schedule.add_argument("--version", type=int, required=True)
    schedule.add_argument("--provider", required=True)
    report = sub.add_parser("report")
    report.add_argument("--suite", type=Path, required=True)
    close = sub.add_parser("close-trip")
    close.add_argument("--trip-id", required=True)
    args = parser.parse_args(argv)
    with FeedbackStore(args.database) as store:
        if args.command == "bootstrap":
            value = store.bootstrap(args.study)
        elif args.command == "demo":
            root = store.bootstrap(args.study)
            value = []
            for kind, scene in (("softer_start", "straight"), ("smoother_deceleration", "stop"), ("slower_curve", "curve")):
                experiment = next(e for e in store.experiments(root["dataset_id"], root["driver_id"]) if e["scenario"] == scene and e["version"] == root["version"])
                candidate = store.submit(dataset_id=root["dataset_id"], driver_id=root["driver_id"], base_version=root["version"],
                    run_id=experiment["run_id"], kind=kind, scenario=scene, scope="long_term", provider="development_operator_demo",
                    source="round6_explicit_demo", provider_role="demo", idempotency_key="round6-demo-v1-" + kind)
                value.append({k: candidate[k] for k in ("candidate_id", "kind", "version", "status", "changes")})
        elif args.command == "submit":
            value = store.submit(dataset_id=args.dataset, driver_id=args.driver, base_version=args.base_version, run_id=args.run_id,
                kind=args.kind, scenario=args.scenario, scope=args.scope, provider=args.provider, source=args.source,
                provider_role="demo" if args.demo else "operator", idempotency_key=args.key, trip_id=args.trip_id)
        elif args.command == "list":
            value = {"state": store.state(args.dataset, args.driver), "candidates": store.candidates(args.dataset, args.driver),
                     "experiments": store.experiments(args.dataset, args.driver), "history": store.history(args.dataset, args.driver)}
        elif args.command == "schedule":
            value = store.schedule(args.dataset, args.driver, args.version, args.provider)
        elif args.command == "close-trip":
            store.end_trip(args.trip_id, "abandoned")
            value = store.get_trip(args.trip_id)
        else:
            from .evaluate import render
            render(args.suite)
            value = store.record_evaluation(args.suite)
            value = {k: value[k] for k in ("evaluation_id", "candidate_id", "status")}
        print(dumps(value))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
