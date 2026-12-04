"""Prepare real-data studies and publish reports in the main Python environment."""
import argparse
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from drivedna_offline.memory import ProfileStore
from drivedna_offline.simulation.report import load_run
from .common import PROTOCOL, OUTPUT, ROOT, digest, file_digest, read_json, seal, source_hashes, utc_now, write_json
from .data import discover, fixed_split, load_entry, quality_report, regular_profile
from .mapping import build_mapping


def find_preflight(baseline):
    for path in sorted((OUTPUT / "preflight").glob("*/suite.json"), reverse=True):
        suite = read_json(path)
        # Number of repetitions is scheduling metadata, not a driving condition.
        # Preflight intentionally runs each scene once before the three pairs.
        if {k: v for k, v in suite["config"].items() if k != "repeats"} != {k: v for k, v in baseline.items() if k != "repeats"}:
            continue
        runs = [load_run(path.parent / "runs" / p["run_id"] / "report.json")[0] for p in suite["plans"]]
        if {r["scenario"] for r in runs} == {"straight", "stop", "curve"} and all(
            r["status"] == "passed" and r["source_kind"] == "carla_simulation" for r in runs
        ):
            return {"status": "passed", "suite_path": str(path), "suite_sha256": file_digest(path),
                    "run_ids": [r["run_id"] for r in runs], "verified_at_utc": utc_now()}
    return {"status": "not_executed", "reason": "No verified three-scenario baseline preflight with this configuration"}


def prepare(protocol_path=PROTOCOL, output=OUTPUT, database=None, root=None):
    protocol = read_json(protocol_path)
    if protocol.get("protocol_version") != "round5-personalization-v1":
        raise ValueError("Unsupported round-five protocol")
    identity = utc_now().replace(":", "").replace("-", "").replace("+0000", "Z") + "_" + uuid4().hex[:8]
    folder = Path(output).resolve() / identity
    folder.mkdir(parents=True, exist_ok=False)
    state = {"study_id": identity, "status": "preparing", "created_at_utc": utc_now(), "source_kind": protocol["source_kind"]}
    write_json(folder / "preparation.json", state)
    try:
        manifest = discover(protocol, root)
        write_json(folder / "source_manifest.json", seal(manifest))
        if manifest["missing_files"] or manifest["subset_index_rows"] != protocol["expected_trips"] or manifest["found_files"] != protocol["expected_trips"]:
            raise ValueError("Model X subset is incomplete; see source_manifest.json")
        protocol["index_sha256"] = manifest["index_sha256"]
        drives = [load_entry(entry, protocol) for entry in manifest["entries"]]
        quality = [quality_report(d, e, protocol) for d, e in zip(drives, manifest["entries"])]
        write_json(folder / "quality_report.json", quality)
        if any(q["status"] != "qualified" for q in quality):
            raise ValueError("At least one whole trip does not qualify; see quality_report.json")
        split = fixed_split(drives, protocol["assignments"])
        write_json(folder / "split_manifest.json", split)
        training = [d for d in drives if d.metadata["session_id"] in split["assignments"]["train"]]
        validation = [d for d in drives if d.metadata["session_id"] in split["assignments"]["validation"]]
        # No test trip is passed to either estimator or mapping function.
        profiles = regular_profile(training, protocol)
        profiles["analysis"].update(algorithm_version="round5-training-statistics-v1",
            regular_magnitude_limits={"acceleration_mps2": protocol["mapping"]["regular_accel_max_mps2"],
                                      "deceleration_mps2": protocol["mapping"]["regular_decel_max_mps2"]},
            source_scope="Training trips only. Validation checks mapping; test remains held out.")
        profile = profiles["drivers"][0]
        profile["round5_candidate"] = {"training_sessions": split["assignments"]["train"],
            "source_vehicle": protocol["source_vehicle"], "target_vehicle": "vehicle.tesla.model3",
            "passenger_preference_validated": False, "road_context": "unknown"}
        write_json(folder / "candidate_profile.json", seal(profiles))
        validation_profiles = regular_profile(validation, protocol)
        validation_statistics = validation_profiles["drivers"][0]["observed_statistics"]
        write_json(folder / "validation_statistics.json", seal({"session_ids": split["assignments"]["validation"],
            "statistics": validation_statistics, "used_for": "predeclared mapping acceptance or fallback only"}))
        baseline = read_json(ROOT / protocol["baseline_config"])
        reference = read_json(ROOT / protocol["baseline_reference_suite"])
        if baseline != reference["config"]:
            raise ValueError("Baseline differs from round-four frozen configuration")
        mapping = build_mapping(profile["observed_statistics"], validation_statistics, protocol, baseline)
        write_json(folder / "parameter_mapping.json", mapping)
        with ProfileStore(database) as store:
            previous = store.list_versions(profile["dataset_id"], profile["driver_id"])
            old_hashes = {r["version"]: r["content_hash"] for r in previous}
            saved = store.save_profile(profile, analysis=profiles["analysis"], profile_schema_version=profiles["schema_version"])
            for version, checksum in old_hashes.items():
                if store.get_version(profile["dataset_id"], profile["driver_id"], version)["content_hash"] != checksum:
                    raise ValueError("Historical SQLite profile changed")
            record = {k: saved.record[k] for k in ("dataset_id", "driver_id", "version", "content_hash", "algorithm_version", "sample_count", "valid_seconds")}
            record.update(database_path=str(store.path), created=saved.created, historical_versions_preserved=sorted(old_hashes))
        write_json(folder / "sqlite_candidate.json", record)
        frozen = seal({"study_id": identity, "frozen_at_utc": utc_now(), "protocol": protocol,
            "source_kind": protocol["source_kind"], "source_manifest_hash": seal(manifest)["content_hash"],
            "split_hash": split["content_hash"], "candidate_profile_hash": seal(profiles)["content_hash"],
            "mapping_hash": mapping["content_hash"], "sqlite_candidate": record,
            "mapping": mapping, "baseline_config": deepcopy(baseline),
            "baseline_reference": protocol["baseline_reference_suite"],
            "baseline_preflight": find_preflight(baseline),
            "software_sources": source_hashes(), "test_used_before_freeze": False,
            "test_policy": "Behavior summaries computed by report command only after this artifact is frozen"})
        write_json(folder / "frozen_study.json", frozen)
        state.update(status="prepared", frozen_hash=frozen["content_hash"], finished_at_utc=utc_now())
    except Exception as exc:
        state.update(status="failed", error=str(exc), finished_at_utc=utc_now())
        write_json(folder / "preparation.json", state)
        raise
    write_json(folder / "preparation.json", state)
    return folder


def main(argv=None):
    parser = argparse.ArgumentParser(description="Round-five real-data acceptance, freeze and report")
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--config", type=Path, default=PROTOCOL)
    prep.add_argument("--output", type=Path, default=OUTPUT)
    prep.add_argument("--database", type=Path)
    report = commands.add_parser("report")
    report.add_argument("--study", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        print(prepare(args.config, args.output, args.database))
    else:
        from .report import create_report
        print(create_report(args.study))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
