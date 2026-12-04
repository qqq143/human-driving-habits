"""Explicit offline CLI. Frozen history is read, new artifacts use unique folders."""
import argparse
from collections import Counter
import importlib.metadata
from pathlib import Path
import sys
import traceback
from uuid import uuid4
import numpy as np
import pandas as pd

from drivedna_offline.simulation.common import ROOT, file_digest, read_json, write_json, utc_now
from drivedna_offline.round8.common import load_sealed
from drivedna_offline.round8.common import verify_files
from drivedna_offline.pooled.pipeline import context
from drivedna_offline.round5.data import load_entry
from .signals import extract_records
from .habits import fit_profiles, predict_profile
from .dynamics import telemetry_diagnostics, fit_plant
from .behavior import fit_idm, fit_maxent_choice
from .evaluation import compare_styles, strict_forecast_gate, training_group_folds
from .candidates import propose_parameters

CONFIG = ROOT/"configs/personal_driving.json"


def sources():
    # Rendering is not part of model fitting or control; UI edits must not force
    # re-estimation or consume validation data. Runtime/numerical code is frozen.
    return {str(p.relative_to(ROOT)): file_digest(p) for p in Path(__file__).parent.glob("*.py")
            if p.name not in ("page.py", "report.py")}


def load_config(path=CONFIG):
    c = read_json(path)
    if c["protocol"] != "personal-driving-v2" or c["vehicle_policy"] != "provenance_only" or c["activation"] != "none":
        raise ValueError("Unsupported experimental scope")
    if file_digest(ROOT/c["frozen_route"]) != c["frozen_route_sha256"]:
        raise ValueError("Frozen route document changed")
    return c


def protected_history(source):
    """Validate old manifests/code/data first. Do not create any new test samples."""
    result = context(ROOT/source)
    evaluation = load_sealed(ROOT/source/"evaluation.json")
    verify_files(ROOT/source, evaluation["artifacts"])
    return result


def run(config_path=CONFIG):
    c = load_config(config_path)
    run_id = utc_now().replace(":", "").replace("-", "")+"_"+uuid4().hex[:8]
    model = ROOT/"models/personal_driving"/run_id
    report = ROOT/"reports/personal_driving"/run_id
    model.mkdir(parents=True, exist_ok=False); report.mkdir(parents=True, exist_ok=False)
    write_json(model/"config.json", c)
    frozen_sources = sources()
    manifest = {"run_id": run_id, "model_folder": str(model), "report_folder": str(report),
        "created_at_utc": utc_now(), "config": c, "code": frozen_sources,
        "dependencies": {n: importlib.metadata.version(n) for n in ("numpy", "pandas", "scipy")},
        "python": sys.version, "status": "running", "activation": "none", "test_samples_constructed": 0}
    write_json(report/"manifest.json", manifest)
    print(report, flush=True)
    try:
        _, prep, processed, source_manifest, split, _, _, protocol = protected_history(c["source_run"])
        manifest["split_sha256"] = file_digest(processed/"splits.json")
        manifest["source_preparation_sha256"] = file_digest(ROOT/c["source_run"]/"preparation.json")
        manifest["split_counts"] = dict(Counter(r["role"] for r in split["assignments"]))
        write_json(model/"splits.json", split)
        write_json(model/"training_inner_folds.json", training_group_folds([r for r in split["assignments"] if r["role"] == "train"]))
        entries = {r["trip_key"]: r for r in source_manifest["entries"]}
        rows, quality, source_checksums = [], [], {}
        for assignment in split["assignments"]:
            if assignment["role"] == "test":
                continue
            entry = entries[assignment["trip_key"]]
            drive = load_entry(entry, protocol)
            records, diagnostic = extract_records(drive, assignment, c)
            rows.extend(records); quality.append(diagnostic)
            source_checksums[entry["actual_path"]] = entry["sha256"]
            print(assignment["trip_key"], assignment["role"], len(records), flush=True)
        train = [r for r in rows if r["role"] == "train"]
        validation = [r for r in rows if r["role"] == "validation"]
        write_json(report/"signal_quality.json", quality)
        pd.DataFrame(rows).to_csv(model/"anchors.csv.gz", index=False, compression="gzip")
        profiles = fit_profiles(train, c["habit"])
        write_json(model/"profiles.json", profiles)
        bounds = read_json(ROOT/"configs/round10_context.json")["policy"]["bounds"]
        proposals = []
        for user in sorted(set(profiles["models"])-{"population"}):
            dataset, driver = user.rsplit("/", 1)
            for speed in (2.5, 10., 20., 32.5):
                proposals.append({"speed_mps": speed, **propose_parameters(profiles, dataset, driver, speed, c["mpc"], bounds)})
        write_json(model/"parameter_proposals.json", proposals)
        # Confirm serialization does not change any fixed-input inference.
        reloaded = read_json(model/"profiles.json")
        replay = 0
        for row in validation[::max(1, len(validation)//100)]:
            args = (row["dataset_id"], row["driver_id"], row["action"], row["speed_mps"])
            if predict_profile(profiles, *args) != predict_profile(reloaded, *args):
                raise RuntimeError("Profile model reload changed a prediction")
            replay += 1
        write_json(report/"style_comparison.json", compare_styles(profiles, train, validation))
        write_json(model/"idm.json", fit_idm([]))
        write_json(model/"irl.json", fit_maxent_choice([], ["speed_error", "acceleration", "jerk", "headway_error"]))
        historical = ROOT/c["historical_control"]
        control_manifest = read_json(historical/"control_manifest.json")
        for name, checksum in control_manifest["artifacts"].items():
            if file_digest(historical/name) != checksum:
                raise ValueError("Historical control evidence changed: "+name)
        suite = read_json(historical/"suite.json")
        training_runs, validation_runs, diagnostics = [], [], []
        for plan in suite["plans"]:
            path = historical/"runs"/plan["run_id"]/"steps.csv"
            if not path.is_file():
                continue
            data = pd.read_csv(path)
            diagnostics.append({"run_id": plan["run_id"], "source_sha256": file_digest(path),
                "source_kind": "historical_real_carla", **telemetry_diagnostics(data, c["identification"]["dt"])})
            if plan["case_id"] in c["identification"]["train_cases"]:
                training_runs.append((plan["run_id"], data))
            elif plan["case_id"] in c["identification"]["validation_cases"]:
                validation_runs.append((plan["run_id"], data))
        write_json(report/"telemetry_diagnostics.json", diagnostics)
        plant = fit_plant(training_runs, validation_runs, c["identification"])
        write_json(model/"plant.json", plant)
        forecast = pd.read_csv(ROOT/c["source_run"]/"metrics.csv")
        write_json(report/"forecast_gate.json", strict_forecast_gate(forecast, c["forecast_gate"]))
        write_json(report/"conflicts.json", {
            "merge_markers": [str(p.relative_to(ROOT)) for root in (ROOT/"drivedna_offline", ROOT/"tests")
                for p in root.rglob("*.py") if any(line.startswith(("<<<<<<< ", ">>>>>>> ", "=======")) for line in p.read_text(encoding="utf-8-sig").splitlines())],
            "legacy_replay_sources_preserved": True,
            "new_entrypoint": "drivedna_offline.personal_driving.pipeline",
            "new_runtime": "drivedna_offline.personal_driving.runtime",
            "changes": {
                "G01": "delayed bounded robust ARX; moving-only domain; full-episode gate rejects unvalidated low-speed states",
                "G02": "actual-state MPC with predicted acceleration/jerk/pedal/stopping constraints and explicit infeasibility fallback",
                "G03": "MPC tracks actual applied pedals; normal rise/release constraints; standalone tracking PI and bumpless transfer tested",
                "G04": "past-only local linear derivative; boundary resets; update-cadence diagnostics; raw channels retained",
                "G05": "vehicle-independent conditional ordered quantile curves; equal user/trip weights and support fallbacks",
                "G06": "whole-training-run delay CV, bounded identification, sensitivity rank/condition, residual and free-rollout validation",
                "G07": "conditional per-trip/unit Wasserstein and own/uniform/wrong-user comparisons; response timing unavailable",
                "G08": "whole-trip inner folds and original/added cohort, horizon, user, trip, regime nonregression gates",
                "G09": "velocity-tangent acceleration projection and position/velocity residuals; original extremes unchanged"}})
        manifest.update(status="completed", source_kind="real_driving_and_historical_real_carla",
            training_anchors=len(train), validation_anchors=len(validation), replayed_inputs=replay,
            plant_status=plant["status"], carla_new_runs="not_executed",
            carla_reason=("explicit separate development CLI required" if plant.get("complete_episode_control_accepted")
                          else "startup_low_speed_hold_not_validated" if plant.get("development_model_accepted")
                          else "plant_identification_gate_not_passed"),
            idm="not_executed: leader identity/continuity is unknown", irl="not_executed: verified context and choice sets unavailable",
            source_checksums=source_checksums, sqlite_writes=0, learned_policy_activated=False)
        if sources() != frozen_sources:
            raise RuntimeError("Implementation changed during the frozen run")
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="failed", error=str(exc), traceback=traceback.format_exc(), carla_new_runs="not_executed")
    manifest["artifacts"] = {str(p.relative_to(ROOT)): file_digest(p) for directory in (model, report)
        for p in directory.glob("*") if p.is_file() and p.name != "manifest.json"}
    write_json(report/"manifest.json", manifest)
    from .report import render_report
    render_report(report)
    return report


def verify(folder):
    folder = Path(folder).resolve()
    folder.relative_to((ROOT/"reports/personal_driving").resolve())
    record = read_json(folder/"manifest.json")
    for name, checksum in record["artifacts"].items():
        path = (ROOT/name).resolve(); path.relative_to(ROOT.resolve())
        if file_digest(path) != checksum:
            raise ValueError("Modified artifact: "+name)
    for name, checksum in record.get("source_checksums", {}).items():
        if file_digest(name) != checksum:
            raise ValueError("Modified source: "+name)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["run", "verify", "report"])
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--run", type=Path)
    args = p.parse_args()
    if args.command == "run":
        folder = run(args.config)
        print(folder, flush=True)
        return 0 if read_json(folder/"manifest.json")["status"] == "completed" else 2
    if not args.run:
        p.error("--run is required")
    record = verify(args.run)
    if args.command == "report":
        from .report import render_report
        render_report(args.run)
    print(record["status"], "verified", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
