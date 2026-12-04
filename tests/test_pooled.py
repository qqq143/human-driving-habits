"""Synthetic engineering cases only; never used as real training evidence."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from drivedna_offline.pooled.data import scan_local, split_pooled, historical_roles
from drivedna_offline.pooled import habits
from drivedna_offline.pooled.evaluate import original_cohort, score, verdict
from drivedna_offline.pooled.pipeline import development_batch
from drivedna_offline.prediction.common import load_task, read_json, seal, write_json, file_digest
from drivedna_offline.development.forecast_model import train_candidates
from test_round8 import fixtures, fixture_drive, batch


def config():
    return read_json("configs/pooled_training.json")


def protocol():
    return read_json("configs/round5_protocol.json")


def local_fixture(root, rows=101):
    t = np.arange(rows)*.1
    folder = root/"Dataset"/"MISLABELLED_FOLDER"
    folder.mkdir(parents=True)
    source = folder/"drive_001.csv"
    pd.DataFrame({"time_s": t, "vEgo": 2+np.sin(t), "is_human": 1}).to_csv(source, index=False)
    entry = {"car_model": "INDEX_METADATA", "driver": "driver_explicit", "drive": "drive_001",
             "csv_schema": "drivedna_v1", "csv_rows": rows, "csv_cols": 3, "csv_s": t[-1], "csv_hz": 10}
    pd.DataFrame([entry]).to_csv(root/"index.csv", index=False)
    return source, entry


def test_noncanonical_path_resolves_only_unique_index_identity_and_keeps_bytes(tmp_path):
    source, entry = local_fixture(tmp_path)
    before = file_digest(source)
    manifest = scan_local(tmp_path, protocol())
    e = manifest["entries"][0]
    assert e["status"] == "found" and e["driver_id"] == entry["driver"]
    assert e["vehicle_id"] == entry["car_model"] and e["actual_path"] == str(source)
    assert len(manifest["path_bindings"]) == 1 and not manifest["unindexed_files"]
    assert file_digest(source) == before


def test_same_filename_and_structure_cannot_guess_driver(tmp_path):
    _, entry = local_fixture(tmp_path)
    pd.DataFrame([entry, {**entry, "driver": "another_explicit_driver"}]).to_csv(tmp_path/"index.csv", index=False)
    manifest = scan_local(tmp_path, protocol())
    assert all(e["status"] == "not_downloaded" for e in manifest["entries"])
    assert manifest["unresolved_local_files"][0]["reason"] == "no_unique_explicit_index_match"


def test_basename_alone_is_not_identity_proof(tmp_path):
    _, entry = local_fixture(tmp_path)
    entry["csv_rows"] += 1
    pd.DataFrame([entry]).to_csv(tmp_path/"index.csv", index=False)
    manifest = scan_local(tmp_path, protocol())
    assert manifest["entries"][0]["status"] == "not_downloaded"
    assert len(manifest["unindexed_files"]) == 1


def test_duplicate_canonical_and_noncanonical_file_is_ambiguous(tmp_path):
    source, entry = local_fixture(tmp_path)
    canonical = tmp_path/"Dataset"/entry["car_model"]/entry["driver"]/source.name
    canonical.parent.mkdir(parents=True)
    canonical.write_bytes(source.read_bytes())
    manifest = scan_local(tmp_path, protocol())
    assert manifest["entries"][0]["status"] == "ambiguous_locations"
    assert len(manifest["entries"][0]["copies"]) == 2


def test_split_independent_of_vehicle_labels_preserves_every_old_role():
    _, rows = fixtures()
    locked = {r["trip_key"]: r["role"] for r in rows[:4]}
    first = split_pooled(rows, locked, config())
    renamed = deepcopy(list(reversed(rows)))
    for i, r in enumerate(renamed):
        r["vehicle_id"] = "CHANGED_"+str(i)
    second = split_pooled(renamed, locked, config())
    assert {r["trip_key"]: r["role"] for r in first["assignments"]} == {r["trip_key"]: r["role"] for r in second["assignments"]}
    assert all(r["role"] == locked[r["trip_key"]] for r in first["assignments"] if r["inherited"])
    assert not first["vehicle_used_for_split"]


def test_historical_roles_are_sealed_and_raw_bytes_cannot_change(tmp_path):
    _, rows = fixtures()
    write_json(tmp_path/"splits.json", seal({"assignments": rows}))
    write_json(tmp_path/"preparation.json", seal({"status": "ready", "processed_folder": str(tmp_path),
        "processed_hashes": {"splits.json": file_digest(tmp_path/"splits.json")}}))
    locked, _ = historical_roles(rows, [tmp_path/"preparation.json"])
    assert locked == {r["trip_key"]: r["role"] for r in rows}
    changed = deepcopy(rows)
    changed[3]["sha256"] = "unexpected"
    with pytest.raises(ValueError, match="modified"):
        historical_roles(changed, [tmp_path/"preparation.json"])


def test_pooled_profiles_merge_vehicles_but_isolate_users_and_roles():
    ds, rows = fixtures()
    train = [d for d, r in zip(ds, rows) if r["role"] == "train"]
    cfg = habits.configuration(protocol())
    first = habits.freeze(train, rows, cfg)
    for i, d in enumerate(train):
        d.metadata["vehicle_id"] = "DIFFERENT_"+str(i)
    second = habits.freeze(train, rows, cfg)
    assert len(second["personal"]) == 2 and len(second["unified"]) == 1
    for a, b in zip(first["personal"], second["personal"]):
        assert a["observed_statistics"] == b["observed_statistics"]
        assert len(b["training_trips"]) == 2
        assert all(k[1] == b["driver_id"] for k in b["training_trips"])
    with pytest.raises(ValueError, match="training"):
        habits.freeze(ds, rows, cfg)


def test_no_valid_lead_samples_give_no_following_verdict():
    ds, rows = fixtures()
    cfg = habits.configuration(protocol())
    frozen = habits.freeze([d for d, r in zip(ds, rows) if r["role"] == "train"], rows, cfg)
    result = habits.compare([d for d, r in zip(ds, rows) if r["role"] == "validation"], frozen, cfg, set())
    for r in result:
        if r["metric"] == "headway_s":
            assert r["outcome"] == "not_evaluable" and r["holdout_value"] is None


def test_test_role_cannot_build_windows(tmp_path):
    with pytest.raises(ValueError, match="prohibited"):
        development_batch(tmp_path, {}, {}, {}, {}, "test")


def test_original_cohort_verifies_values_and_sample_identity():
    old = batch([fixture_drive()], "validation")
    new = deepcopy(old)
    assert original_cohort(new, old).all()
    new.y[0, 0] += .001
    with pytest.raises(ValueError, match="values changed"):
        original_cohort(new, old)
    new = deepcopy(old)
    new.metadata.loc[0, "sample_id"] = "different"
    with pytest.raises(ValueError, match="disappeared"):
        original_cohort(new, old)


def test_identical_forecast_samples_and_per_user_guardrails():
    valid = batch([fixture_drive("a"), fixture_drive("b", phase=1)], "validation")
    forecasts = {"previous_residual": valid.y+1, "pooled_residual": valid.y+.5}
    metrics = score(valid, forecasts, load_task(), np.ones(len(valid.X), bool))
    assert not metrics.scope.isin(["vehicle", "driver_vehicle"]).any()
    assert verdict(metrics, config())["status"] == "passed"
    forecasts["pooled_residual"][valid.metadata.driver_id.eq("b")] = valid.y[valid.metadata.driver_id.eq("b")]+1.06
    metrics = score(valid, forecasts, load_task(), np.ones(len(valid.X), bool))
    result = verdict(metrics, config())
    assert result["checks"]["original_cohort_gain"] and not result["checks"]["each_user"]
    assert result["status"] == "not_passed"
    forecasts["pooled_residual"] = forecasts["pooled_residual"][:-1]
    with pytest.raises((ValueError, IndexError)):
        score(valid, forecasts, load_task(), np.ones(len(valid.X), bool))


def test_vehicle_metadata_does_not_change_model_features_or_fit():
    train = batch([fixture_drive("a"), fixture_drive("b", phase=1)], "train")
    first = train_candidates(train, load_task(), config(), source_kind="synthetic_fixture")
    train.metadata["vehicle_id"] = np.where(np.arange(len(train.X)) % 2, "A", "B")
    second = train_candidates(train, load_task(), config(), source_kind="synthetic_fixture")
    for name in first:
        np.testing.assert_array_equal(first[name].predict(train.X), second[name].predict(train.X))


def test_pooled_page_empty_state_is_read_only(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from drivedna_offline.pooled import page
    monkeypatch.setattr(page, "REPORTS", tmp_path)
    app = AppTest.from_string("from drivedna_offline.pooled.page import render_pooled\nrender_pooled()", default_timeout=20).run()
    assert not app.exception and not app.error and app.info
    assert not app.button and not list(tmp_path.iterdir())
