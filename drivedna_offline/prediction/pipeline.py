"""Prepare -> fit train / select validation -> freeze -> open held-out targets."""
from pathlib import Path
from uuid import uuid4
import json

import numpy as np
import pandas as pd

from drivedna_offline.round5.data import discover, load_entry, quality_report, fixed_split
from .common import (ROOT, TASK, OUTPUT, REPORTS, METHODS, load_task, source_hashes, check_sources,
                     versions, check_raw, write_once, load_sealed, seal, read_json, write_json,
                     file_digest, digest, utc_now, require_inside)
from .windows import build_samples, feature_names
from .models import fit_grid, predictions, postprocess, RidgeModel
from .metrics import errors, evaluate_samples, select_cases, expectations


def prior_test_audit(config):
    study = require_inside(ROOT / config["reference_study"])
    opened = study / "independent_test.json"
    audit = ROOT / "reports/round6/delivery_audit.json"
    return {"classification": config["holdout_conclusion"],
            "prior_test_statistics_exposed": opened.is_file(),
            "round5_test_record": {"path":str(opened), "sha256":file_digest(opened)} if opened.is_file() else None,
            "round6_audit": {"path":str(audit), "sha256":file_digest(audit),
                "declared_test_reused_for_tuning": read_json(audit).get("independent_test_reused_for_tuning")} if audit.is_file() else None,
            "conclusion": "No recorded test-based tuning in rounds five/six; aggregate test results were already inspected. This is a reused, exploratory holdout, not a new blind independent test.",
            "current_rule": "No test windows/targets before model freeze; only train fits, validation selects alpha. New unbiased confirmation requires newly reserved trips."}


def prepare(config_path=TASK, output=OUTPUT):
    config = load_task(config_path)
    run_id = utc_now().replace(":", "").replace("-", "").replace("+0000", "Z") + "_" + uuid4().hex[:8]
    folder = require_inside(output) / run_id
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder/"task.json",seal(config))
    state = {"run_id":run_id, "prepared_at_utc":utc_now(), "training_status":"not_executed",
             "effect_status":"not_evaluated", "source_kind":"real"}
    try:
        data_protocol = read_json(ROOT/config["data_protocol"])
        if data_protocol["source_kind"] != "real":
            raise ValueError("Real training command cannot substitute synthetic fixtures")
        manifest = discover(data_protocol)
        write_json(folder/"source_manifest.json",seal(manifest))
        if manifest["missing_files"] or manifest["found_files"] != 4:
            raise ValueError("Incomplete real four-trip subset; see source_manifest.json")
        drives = [load_entry(e,data_protocol) for e in manifest["entries"]]
        quality = [quality_report(d,e,data_protocol) for d,e in zip(drives,manifest["entries"])]
        write_json(folder/"quality_report.json",seal({"trips":quality}))
        if any(q["status"] != "qualified" for q in quality):
            raise ValueError("Real input did not pass existing quality gates")
        split = fixed_split(drives,data_protocol["assignments"])
        # Bind the exact existing round-five partition and byte identities.
        reference = load_sealed(ROOT/config["reference_study"]/"split_manifest.json")
        reference_sources = load_sealed(ROOT/config["reference_study"]/"source_manifest.json")
        if split["assignments"] != reference["assignments"]:
            raise ValueError("Whole-trip split differs from round five")
        if {(e["session_id"],e["sha256"]) for e in manifest["entries"]} != {(e["session_id"],e["sha256"]) for e in reference_sources["entries"]}:
            raise ValueError("Raw content differs from the verified round-five input")
        write_json(folder/"split_manifest.json",split)
        write_json(folder/"test_exposure_audit.json",seal(prior_test_audit(config)))
        write_json(folder/"data_protocol.json",seal(data_protocol))
        write_json(folder/"dependencies.json",versions())
        state.update(preparation_status="ready", original_trip_roles=split["assignments"],
                     test_windows_materialized=False, code=source_hashes())
    except (OSError, ValueError, KeyError) as exc:
        state.update(preparation_status="blocked", reason=str(exc))
    write_json(folder/"preparation.json",seal(state))
    return folder, state


def context(folder):
    folder = require_inside(folder)
    prep = load_sealed(folder/"preparation.json")
    if prep["preparation_status"] != "ready":
        raise ValueError("Training not executed: " + prep.get("reason","preparation incomplete"))
    check_sources(prep["code"])
    config = load_sealed(folder/"task.json")
    manifest = load_sealed(folder/"source_manifest.json")
    split = load_sealed(folder/"split_manifest.json")
    data_protocol = load_sealed(folder/"data_protocol.json")
    check_raw(manifest)
    return folder, prep, config, manifest, split, data_protocol


def role_samples(manifest, split, data_protocol, config, role):
    ids = split["assignments"][role]
    drives = [load_entry(e,data_protocol) for e in manifest["entries"] if e["session_id"] in ids]
    if sorted(d.metadata["session_id"] for d in drives) != sorted(ids):
        raise ValueError("Missing source trip for role " + role)
    batch = build_samples(drives,config,role)
    if len(batch.X) == 0 or set(batch.metadata.trip_id) != set(ids):
        raise ValueError("Insufficient continuous windows in role " + role)
    return batch


def train(folder):
    folder=require_inside(folder)
    if (folder/'evaluation.json').exists():
        from .archive import completed
        return completed(folder)[1]  # Finished archive only; no code-change fitting exception.
    folder,prep,config,manifest,split,data_protocol = context(folder)
    if (folder/"frozen_model.json").exists():
        return verify_frozen(folder)
    if (folder/"model.npz").exists():
        raise ValueError("Partial training artifact exists; create a new run instead of overwriting history")
    training = role_samples(manifest,split,data_protocol,config,"train")
    validation = role_samples(manifest,split,data_protocol,config,"validation")
    names = feature_names(config)
    models = fit_grid(training.X, training.y, config["ridge"]["alphas"], names)
    selection = [{"alpha":m.alpha, **errors(validation.y,postprocess(m.predict(validation.X),config))} for m in models]
    chosen = min(range(len(models)), key=lambda i:(selection[i]["rmse_mps"], selection[i]["alpha"]))
    model = models[chosen]
    model.save(folder/"model.npz")
    reloaded = RidgeModel.load(folder/"model.npz")
    probe = training.X[[0,len(training.X)//2,-1]]
    np.testing.assert_array_equal(model.predict(probe),reloaded.predict(probe))
    np.savez_compressed(folder/"reload_probe.npz", X=probe, predictions=model.predict(probe))
    training.metadata.to_csv(folder/"train_samples.csv",index=False,encoding="utf-8",lineterminator="\n")
    validation.metadata.to_csv(folder/"validation_samples.csv",index=False,encoding="utf-8",lineterminator="\n")
    preprocessing = {"type":"per-feature standardization ddof=0; constant scale=1", "fit_role":"train",
        "fit_trips":split["assignments"]["train"], "fit_sample_count":len(training.X),
        "mean":model.mean.tolist(), "scale":model.scale.tolist(), "feature_order":names,
        "target_center":model.intercept.tolist(), "missing_policy":config["missing_policy"],
        "uses_validation_for_fit":False,"uses_test_for_fit":False}
    write_json(folder/"preprocessor.json",seal(preprocessing))
    write_json(folder/"selection.json",seal({"validation_trip_ids":split["assignments"]["validation"],
        "candidates":selection,"selected_alpha":model.alpha,"criterion":config["ridge"]["selection"],
        "training_windows":len(training.X),"validation_windows":len(validation.X),
        "window_diagnostics":training.diagnostics+validation.diagnostics,"refit_on_validation":False}))
    names_to_freeze = ("task.json","preparation.json","source_manifest.json","quality_report.json","split_manifest.json",
        "test_exposure_audit.json","data_protocol.json","dependencies.json","model.npz","preprocessor.json",
        "selection.json","train_samples.csv","validation_samples.csv","reload_probe.npz")
    frozen = seal({"run_id":prep["run_id"], "frozen_at_utc":utc_now(), "training_status":"completed",
        "source_kind":"real", "model_family":"Ridge multioutput speed regression", "selected_alpha":model.alpha,
        "test_targets_used":False,"test_windows_materialized":False,"code":prep["code"],
        "artifacts":{name:file_digest(folder/name) for name in names_to_freeze}, "reload_probe_exact_match":True})
    write_once(folder/"frozen_model.json",frozen)
    return frozen


def verify_frozen(folder):
    folder = require_inside(folder)
    frozen = load_sealed(folder/"frozen_model.json")
    check_sources(frozen["code"])
    for name, checksum in frozen["artifacts"].items():
        path = require_inside(folder/name,folder)
        if file_digest(path) != checksum:
            raise ValueError("Frozen model/preprocessing/config artifact changed: " + name)
    check_raw(load_sealed(folder/"source_manifest.json"))
    return frozen


def save_predictions(folder, role, batch, forecast, config):
    np.savez_compressed(folder/(role+"_predictions.npz"), X=batch.X, y=batch.y, history=batch.history,
                        sample_id=batch.metadata.sample_id.to_numpy(str), **forecast)
    sample_path = folder/(role+"_samples.csv")
    if sample_path.exists():
        if sample_path.read_text(encoding="utf-8") != batch.metadata.to_csv(index=False,lineterminator="\n"):
            raise ValueError("Sample manifest changed after freezing")
    else:
        batch.metadata.to_csv(sample_path,index=False,encoding="utf-8",lineterminator="\n")
    n, horizon = batch.y.shape
    frame = pd.DataFrame({"sample_id":np.repeat(batch.metadata.sample_id.to_numpy(),horizon),
                          "trip_id":np.repeat(batch.metadata.trip_id.to_numpy(),horizon),
                          "anchor_s":np.repeat(batch.metadata.anchor_s.to_numpy(),horizon),
                          "future_offset_s":np.tile(np.arange(1,horizon+1)*config["sample_step_seconds"],n),
                          "true_speed_mps":batch.y.ravel(), **{key:forecast[key].ravel() for key in METHODS}})
    frame.to_csv(folder/(role+"_predictions.csv.gz"),index=False,encoding="utf-8",compression={"method":"gzip","mtime":0})


def evaluate(folder):
    folder=require_inside(folder)
    if (folder/'evaluation.json').exists():
        from .archive import completed
        return completed(folder)[0]
    folder,prep,config,manifest,split,data_protocol = context(folder)
    frozen = verify_frozen(folder)
    if (folder/"evaluation.json").exists():
        result = load_sealed(folder/"evaluation.json")
        for name, checksum in result["prediction_artifacts"].items():
            if file_digest(folder/name) != checksum:
                raise ValueError("Saved evaluation output changed: " + name)
        return result
    if (folder/"test_opened.json").exists():
        raise ValueError("Interrupted test evaluation is retained; do not silently re-open/refit. Inspect its artifacts and start an explicitly documented reproduction if needed")
    write_once(folder/"test_opened.json",seal({"opened_at_utc":utc_now(),"frozen_model_hash":frozen["content_hash"],
        "classification":config["holdout_conclusion"],"test_trip_ids":split["assignments"]["test"],
        "test_used_for_parameter_selection":False}))
    model = RidgeModel.load(folder/"model.npz")
    metrics, cases, diagnostics, counts = [],[],[],{}
    for role in ("train","validation","test"):
        batch = role_samples(manifest,split,data_protocol,config,role)
        forecast = predictions(batch.X,model,config)
        save_predictions(folder,role,batch,forecast,config)
        metrics.extend(evaluate_samples(batch,forecast,config))
        cases.extend(select_cases(batch,forecast,config))
        diagnostics.extend(batch.diagnostics)
        counts[role] = {"windows":len(batch.X),"independent_trips":len(split["assignments"][role])}
    table = pd.DataFrame(metrics)
    table.to_csv(folder/"metrics.csv",index=False,encoding="utf-8")
    write_json(folder/"cases.json",seal({"cases":cases,"selection":config["cases"]}))
    targets = expectations(metrics,config)
    result = seal({"run_id":prep["run_id"],"frozen_model_hash":frozen["content_hash"],
        "training_status":"completed","evaluation_status":"completed","source_kind":"real",
        "effect_status":"exploratory_numeric_target_met" if all(t["numeric_target_met"] for t in targets) else "numeric_target_not_met",
        "task":config,"selected_alpha":frozen["selected_alpha"],"sample_counts":counts,
        "metrics":metrics,"expectations":targets,"window_diagnostics":diagnostics,
        "test_exposure":load_sealed(folder/"test_exposure_audit.json"),
        "test_opened":load_sealed(folder/"test_opened.json"),
        "prediction_artifacts":{p.name:file_digest(p) for p in sorted(folder.iterdir())
            if p.name.endswith(("_predictions.npz","_predictions.csv.gz","_samples.csv")) or p.name in ("metrics.csv","cases.json")},
        "limitations":["One Model X driver; train 2 / validation 1 / reused exploratory test 1 complete trip.",
            "Overlapping windows are correlated, not independent trips; no significance or population claims.",
            "Road, place and maneuver ground truth unknown; strata use input-only kinematics.",
            "No preferences, simulator traces or driver feedback used as labels; no driving policy replaced.",
            "Collect additional drivers in matched vehicle/scenario strata, multiple new train/validation/test trips per driver, and separate unseen-driver tests."]})
    write_once(folder/"evaluation.json",result)
    return result
