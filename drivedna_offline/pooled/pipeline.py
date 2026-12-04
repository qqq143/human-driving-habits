"""Local pooled development: immutable preparation, train-only fit, validation, replay."""
import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
import pandas as pd

from drivedna_offline.development.forecast_model import ResidualForecaster, train_candidates
from drivedna_offline.prediction.common import check_sources, load_task, versions
from drivedna_offline.prediction.models import RidgeModel, predictions, postprocess
from drivedna_offline.prediction.windows import build_samples, feature_names
from drivedna_offline.round5.data import load_entry
from drivedna_offline.round8.common import (ROOT, code_hashes, file_digest, load_sealed, read_json,
    require_inside, seal, utc_now, verify_files, write_json, write_once, memory_usage)
from drivedna_offline.round8.data import inspect, validate_assignment
from drivedna_offline.round8.learning import balanced_weights, fit_weighted_grid
from drivedna_offline.round8.metrics import cases_for
from drivedna_offline.round8.pipeline import read_batch, save_batch
from .data import scan_local, historical_roles, split_pooled
from .evaluate import original_cohort, score, verdict
from . import habits

CONFIG = ROOT/"configs/pooled_training.json"
MODELS = ROOT/"models/pooled"
REPORTS = ROOT/"reports/pooled"


def sources():
    result = code_hashes()
    for path in list(Path(__file__).parent.glob("*.py"))+[ROOT/"drivedna_offline/development/forecast_model.py"]:
        result[str(path.relative_to(ROOT))] = file_digest(path)
    return result


def load_config(path):
    c = read_json(path)
    if c["protocol"] != "local-pooled-forecast-v1" or c["activation"] != "none":
        raise ValueError("Unsupported offline development protocol")
    if c["architectures"] != ["regime_residual"] or c["alphas"] != [10000.] or c["shared_ridge_alpha"] != 1000.:
        raise ValueError("Keep the pre-expansion architectures and penalties fixed")
    if c["split"] != {"train_fraction": .6, "validation_fraction": .2, "test_fraction": .2}:
        raise ValueError("Unsupported whole-trip fractions")
    return c


def prepare(config_path=CONFIG):
    started = time.perf_counter()
    c = load_config(config_path)
    run_id = utc_now().replace(":", "").replace("-", "").replace("+0000", "Z")+"_"+uuid4().hex[:8]
    folder = MODELS/run_id
    processed = ROOT/"data/processed/drivedna_sample/pooled"/run_id
    folder.mkdir(parents=True, exist_ok=False)
    processed.mkdir(parents=True, exist_ok=False)
    print("Preparing "+str(folder), flush=True)
    protocol = read_json(ROOT/c["data_protocol"])
    protocol["data_root"] = c["data_root"]
    for name, value in {"config.json": c, "task.json": load_task(ROOT/c["task"]),
                        "data_protocol.json": protocol,
                        "dependencies.json": {**versions(), "pyarrow": importlib.metadata.version("pyarrow")}}.items():
        write_once(folder/name, value)
    manifest = None
    result = {"run_id": run_id, "processed_folder": str(processed), "source_kind": "real_driving", "code": sources()}
    try:
        manifest = scan_local(ROOT/c["data_root"], protocol)
        print("Local scan: "+str(manifest["status_counts"])+"; path bindings="+str(len(manifest["path_bindings"])), flush=True)
        # Fixed quality/provenance audit covers raw test sources too, but makes no
        # forecast test windows and estimates no learned preprocessing from them.
        drives = inspect(manifest, protocol, processed/"normalized")
        if manifest["unindexed_files"] or any(e["status"] == "ambiguous_locations" for e in manifest["entries"]):
            raise ValueError("Unresolved local identity or duplicate locations; see manifest")
        previous = list((ROOT/"models/round8").glob("*/preparation.json"))+list(MODELS.glob("*/preparation.json"))
        locked, evidence = historical_roles(manifest["entries"], previous)
        if not locked:
            raise ValueError("Historical frozen roles are required")
        split = split_pooled(manifest["entries"], locked, c)
        if any(not any(r["role"] == side for r in split["assignments"]) for side in ("train", "validation", "test")):
            raise ValueError("Insufficient whole-trip roles")
        estimated = sum(int(r["valid_human_seconds"])+1 for r in split["assignments"] if r["role"] != "test")*182*8
        if estimated > c["max_window_array_bytes"]:
            raise ValueError("Window memory budget exceeded")
        write_json(processed/"splits.json", seal(split))
        write_json(processed/"historical_roles.json", seal({"evidence": evidence, "roles": locked}))
        reference = require_inside(ROOT/c["reference_run"])
        ref_prep = load_sealed(reference/"preparation.json")
        ref_split = load_sealed(Path(ref_prep["processed_folder"])/"splits.json")
        old_train = {r["trip_key"] for r in ref_split["assignments"] if r["role"] == "train"}
        train_keys = {r["trip_key"] for r in split["assignments"] if r["role"] == "train"}
        by_key = {"/".join((d.metadata["dataset_id"], d.metadata["driver_id"], d.metadata["session_id"])): d for d in drives}
        cfg = habits.configuration(protocol)
        for name, keys in (("pooled_profiles", train_keys), ("original_profiles", old_train)):
            write_json(processed/(name+".json"), seal(habits.freeze([by_key[k] for k in sorted(keys)], split["assignments"], cfg)))
        result.update(status="ready", training_status="not_executed", coverage=manifest["coverage"],
            estimated_window_tensor_bytes=estimated, split_counts=dict(Counter(r["role"] for r in split["assignments"])),
            test_policy=c["test_policy"], memory=memory_usage())
    except (ValueError, OSError, TypeError, KeyError) as exc:
        result.update(status="blocked", training_status="not_executed", reason=str(exc))
    if manifest is not None:
        write_json(processed/"manifest.json", seal(manifest))
    result.update(prepared_at_utc=utc_now(), prepare_seconds=time.perf_counter()-started,
        processed_hashes={p.name: file_digest(p) for p in processed.glob("*.json")},
        input_hashes={p.name: file_digest(p) for p in folder.glob("*.json")})
    write_once(folder/"preparation.json", seal(result))
    return folder, result


def context(folder, *, check_code=True):
    folder = require_inside(folder, MODELS)
    prep = load_sealed(folder/"preparation.json")
    if prep["status"] != "ready":
        raise ValueError("Preparation blocked: "+prep.get("reason", "unknown"))
    if check_code:
        check_sources(prep["code"])
    verify_files(folder, prep["input_hashes"])
    processed = require_inside(prep["processed_folder"])
    verify_files(processed, prep["processed_hashes"])
    manifest, split = load_sealed(processed/"manifest.json"), load_sealed(processed/"splits.json")
    if file_digest(manifest["index_path"]) != manifest["index_sha256"]:
        raise ValueError("Source index changed")
    for e in manifest["entries"]:
        if e["actual_path"] and file_digest(e["actual_path"]) != e["sha256"]:
            raise ValueError("Source bytes changed: "+e["trip_key"])
    validate_assignment(split["assignments"], load_sealed(processed/"historical_roles.json")["roles"])
    return folder, prep, processed, manifest, split, read_json(folder/"config.json"), read_json(folder/"task.json"), read_json(folder/"data_protocol.json")


def development_batch(folder, manifest, split, protocol, task, role):
    if role not in ("train", "validation"):
        raise ValueError("Test windows are prohibited in pooled development")
    keys = {r["trip_key"] for r in split["assignments"] if r["role"] == role}
    batch = build_samples([load_entry(e, protocol) for e in manifest["entries"] if e["trip_key"] in keys], task, role)
    if batch.metadata.empty:
        raise ValueError("No valid windows for "+role)
    m = batch.metadata
    m["trip_key"] = m.dataset_id+"/"+m.driver_id+"/"+m.trip_id
    m["scene"], m["test_exposure"] = "unknown", "development"
    save_batch(folder, role, batch)
    return batch


def train(folder):
    folder, prep, processed, manifest, split, c, task, protocol = context(folder)
    # Reserve a single fitting attempt; crashes/interruptions stay archived.
    lock = folder/"training_attempt.json"
    with lock.open("x", encoding="utf-8") as stream:
        json.dump({"started_at_utc": utc_now(), "status": "started", "test_forecast_windows": 0}, stream)
    status = {"status": "failed", "test_forecast_windows": 0}
    started = time.perf_counter()
    try:
        print("Building train-only windows", flush=True)
        batch = development_batch(folder, manifest, split, protocol, task, "train")
        weights = balanced_weights(batch.metadata)
        model = train_candidates(batch, task, c)["regime_residual_10000"]
        model.save(folder/"residual")
        ridge = fit_weighted_grid(batch.X, batch.y, weights, [c["shared_ridge_alpha"]], feature_names(task))[0]
        ridge.save(folder/"ridge.npz")
        user_keys = batch.metadata.dataset_id+"/"+batch.metadata.driver_id
        freeze = {"fit_role": "train", "fit_trips": sorted(batch.metadata.trip_key.unique()),
            "windows": len(batch.X), "driver_weight_totals": {u: float(weights[user_keys == u].sum()) for u in sorted(user_keys.unique())},
            "feature_policy": "causal speed and acceleration only; no vehicle feature or routing",
            "frozen_at_utc": utc_now(), "hyperparameter_selection": "none", "independent_test": "not_executed",
            "artifacts": {str(p.relative_to(folder)): file_digest(p) for p in folder.rglob("*")
                          if p.is_file() and (p.suffix == ".npz" or p.name == "model.json")}}
        write_once(folder/"model_frozen.json", seal(freeze))
        print("Models frozen; building development validation windows", flush=True)
        valid = development_batch(folder, manifest, split, protocol, task, "validation")
        reference = require_inside(ROOT/c["reference_run"])
        old_frozen = load_sealed(reference/"shared_frozen.json")
        verify_files(reference, old_frozen["artifacts"])
        original = read_batch(reference, "validation")
        mask = original_cohort(valid, original)
        previous = require_inside(ROOT/c["reference_candidate"])
        if ResidualForecaster.load(previous).task != task:
            raise ValueError("Previous candidate task differs")
        forecasts = predictions(valid.X, RidgeModel.load(reference/"shared_model.npz"), task)
        forecasts["previous_ridge"] = forecasts.pop("ridge")
        forecasts.update(previous_residual=ResidualForecaster.load(previous).predict(valid.X),
            pooled_ridge=postprocess(ridge.predict(valid.X), task), pooled_residual=model.predict(valid.X))
        if not np.array_equal(forecasts["pooled_residual"], ResidualForecaster.load(folder/"residual").predict(valid.X)):
            raise ValueError("Residual model reload mismatch")
        if not np.array_equal(ridge.predict(valid.X), RidgeModel.load(folder/"ridge.npz").predict(valid.X)):
            raise ValueError("Ridge model reload mismatch")
        metrics = score(valid, forecasts, task, mask)
        metrics.to_csv(folder/"metrics.csv", index=False, encoding="utf-8")
        np.savez_compressed(folder/"validation_predictions.npz", sample_id=valid.metadata.sample_id.to_numpy(str),
                            y=valid.y, original_mask=mask, **forecasts)
        write_once(folder/"cases.json", {"cases": cases_for(valid, forecasts, task, "all_validation")})
        val_keys = {r["trip_key"] for r in split["assignments"] if r["role"] == "validation"}
        drives = [load_entry(e, protocol) for e in manifest["entries"] if e["trip_key"] in val_keys]
        cfg = habits.configuration(protocol)
        original_keys = set(valid.metadata.loc[mask, "trip_key"])
        comparisons = {name: habits.compare(drives, load_sealed(processed/(name+".json")), cfg, original_keys)
                       for name in ("original_profiles", "pooled_profiles")}
        write_once(folder/"habit_comparison.json", seal({"matching": "pooled", "fit_role": "train", "results": comparisons,
            "limits": "Descriptive validation only; unmatched road contexts; no controller mapping or user approval."}))
        result = {"run_id": prep["run_id"], "training_status": "completed", "evaluation_status": "completed",
            "source_kind": "real_driving", "split_counts": prep["split_counts"], "data_status_counts": manifest["status_counts"],
            "local_files": manifest["local_csv_files"], "path_bindings": len(manifest["path_bindings"]),
            "train_windows": len(batch.X), "validation_windows": len(valid.X),
            "original_validation_windows": int(mask.sum()), "added_validation_windows": int((~mask).sum()),
            "train_users": int(batch.metadata[["dataset_id", "driver_id"]].drop_duplicates().shape[0]),
            "validation_users": int(valid.metadata[["dataset_id", "driver_id"]].drop_duplicates().shape[0]),
            "validation_trips": int(valid.metadata.trip_key.nunique()), "selection": verdict(metrics, c),
            "reload_exact": True, "test_forecast_windows": 0, "test_source_quality_audited": True,
            "independent_test": "not_executed", "new_carla_runs": 0, "sqlite_modified": False,
            "reference_model": str(previous), "reference_model_hash": file_digest(previous/"model.json"),
            "elapsed_seconds": time.perf_counter()-started, "memory": memory_usage()}
        result["artifacts"] = {str(p.relative_to(folder)): file_digest(p) for p in folder.rglob("*") if p.is_file() and p != lock}
        write_once(folder/"evaluation.json", seal(result))
        from .report import render
        report = render(folder)
        status.update(status="completed", report=str(report))
        return result
    except BaseException as exc:
        status["error"] = repr(exc)
        raise
    finally:
        status.update(finished_at_utc=utc_now(), elapsed_seconds=time.perf_counter()-started)
        write_json(folder/"training_status.json", status)


def verify(folder):
    folder, prep, processed, manifest, split, c, task, _ = context(folder)
    result = load_sealed(folder/"evaluation.json")
    verify_files(folder, result["artifacts"])
    valid = read_batch(folder, "validation")
    with np.load(folder/"validation_predictions.npz", allow_pickle=False) as z:
        if not np.array_equal(z["sample_id"], valid.metadata.sample_id.to_numpy(str)) or not np.array_equal(z["y"], valid.y):
            raise ValueError("Stored forecast samples changed")
        forecasts = {k: z[k] for k in z.files if k not in ("sample_id", "y", "original_mask")}
        mask = z["original_mask"]
    residual = ResidualForecaster.load(folder/"residual")
    np.testing.assert_array_equal(forecasts["pooled_residual"], residual.predict(valid.X))
    np.testing.assert_array_equal(forecasts["pooled_ridge"], postprocess(RidgeModel.load(folder/"ridge.npz").predict(valid.X), task))
    metrics = score(valid, forecasts, task, mask)
    pd.testing.assert_frame_equal(metrics, pd.read_csv(folder/"metrics.csv"), check_dtype=False, rtol=1e-12, atol=1e-12)
    if verdict(metrics, c) != result["selection"]:
        raise ValueError("Replayed verdict differs")
    fit = load_sealed(folder/"model_frozen.json")
    if set(fit["fit_trips"]) != {r["trip_key"] for r in split["assignments"] if r["role"] == "train"}:
        raise ValueError("Unexpected training trip coverage")
    return {"run_id": prep["run_id"], "status": "passed", "reload_exact": True, "metric_rows": len(metrics),
            "test_forecast_windows": 0, "no_fitting_or_simulation": True, "historical_roles_preserved": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "train", "run", "verify"))
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.command in ("prepare", "run"):
        folder, result = prepare(args.config)
        print(json.dumps({"run_folder": str(folder), **{k: result[k] for k in ("status", "run_id")}, "reason": result.get("reason")}), flush=True)
        if result["status"] != "ready":
            raise SystemExit(2)
        if args.command == "run":
            result = train(folder)
    else:
        if args.run is None:
            parser.error("--run is required")
        result = train(args.run) if args.command == "train" else verify(args.run)
    print(json.dumps({k: v for k, v in result.items() if k not in ("code", "artifacts", "input_hashes", "processed_hashes")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
