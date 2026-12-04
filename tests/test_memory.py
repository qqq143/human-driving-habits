"""SQLite persistence and immutable offline-display version regressions.

All records come from the explicitly synthetic DriveDNA fixtures. No test
reads or writes the application's default database.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Barrier

import pytest

from drivedna_offline.memory.schema import MemoryStoreError, get_database_path
from drivedna_offline.memory.store import ProfileStore
from drivedna_offline.data.adapters.drivedna import load_drive
from drivedna_offline.data.schema import ImportConfig
from drivedna_offline.pipeline import PROJECT_ROOT, analyze_drives, load_demo


@pytest.fixture
def snapshots():
    """Three distinct, internally consistent results for one fictional driver."""
    drives = load_demo()
    results = [analyze_drives(drives[:1]), analyze_drives(drives[:2]), analyze_drives(drives[1:2])]
    payloads = []
    for result in results:
        payload = deepcopy(result.profiles)
        payload["analysis"]["algorithm_version"] = "offline-statistics-v1"
        payload["analysis"]["generated_at_utc"] = "2026-11-02T01:02:03+00:00"
        payloads.append(payload)
    return payloads


def save(store, payload):
    return store.save_profile(
        payload["drivers"][0], analysis=payload["analysis"],
        profile_schema_version=payload["schema_version"],
    )


def identity(payload):
    driver = payload["drivers"][0]
    return driver["dataset_id"], driver["driver_id"]


def test_candidate_save_preserves_view_is_idempotent_and_survives_restart(tmp_path, snapshots):
    path=tmp_path/'candidates.sqlite3'
    with ProfileStore(path) as store:
        save(store,snapshots[0])
        result=store.save_profile(snapshots[1]['drivers'][0],analysis=snapshots[1]['analysis'],select_current=False)
        assert result.record['version']==2 and not result.record['is_current']
        assert store.get_current(*identity(snapshots[0]))['version']==1
    with ProfileStore(path) as store:
        repeated=store.save_profile(snapshots[1]['drivers'][0],analysis=snapshots[1]['analysis'],select_current=False)
        assert not repeated.created and repeated.record['version']==2
        assert store.get_current(*identity(snapshots[0]))['version']==1
        assert save(store,snapshots[2]).record['version']==3


def test_candidate_transaction_failure_preserves_history(tmp_path,snapshots):
    path=tmp_path/'failure.sqlite3'
    with ProfileStore(path) as store:save(store,snapshots[0])
    sql(path,"CREATE TRIGGER fail_candidate BEFORE INSERT ON profile_versions BEGIN SELECT RAISE(ABORT, 'fixture'); END")
    with ProfileStore(path) as store:
        with pytest.raises(MemoryStoreError):store.save_profile(snapshots[1]['drivers'][0],analysis=snapshots[1]['analysis'],select_current=False)
        assert store.get_current(*identity(snapshots[0]))['version']==1
        assert len(store.list_versions(*identity(snapshots[0])))==1


def sql(path, statement):
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(statement)
        connection.commit()


def counts(path):
    with closing(sqlite3.connect(path)) as connection:
        return tuple(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                     for table in ("drivers", "profile_versions"))


def install_pointer_failure(path):
    sql(path, """
        CREATE TRIGGER injected_pointer_failure
        BEFORE UPDATE OF current_version ON drivers
        BEGIN SELECT RAISE(ABORT, 'synthetic transaction failure'); END
    """)


def test_save_close_reopen_recovers_complete_profile_and_provenance(tmp_path, snapshots):
    path = tmp_path / "nested" / "profiles.sqlite3"
    payload = snapshots[0]
    profile = payload["drivers"][0]
    with ProfileStore(path) as store:
        saved = save(store, payload)
        assert saved.created is True
        assert saved.record["version"] == 1
        assert saved.record["is_current"] is True
    with ProfileStore(path) as reopened:
        record = reopened.get_current(*identity(payload))
        assert record == saved.record
        assert record["profile"] == profile
        assert record["analysis"] == payload["analysis"]
        assert record["sample_count"] == profile["evidence"]["sample_count"]
        assert record["valid_seconds"] == profile["evidence"]["valid_seconds"]
        assert record["context"] == profile["context"]
        assert record["source_sessions"] == [session["session_id"] for session in profile["sessions"]]
        assert record["source_kinds"] == ["synthetic_fixture"]
        assert record["display_scope"] == "offline_only"
        assert record["profile_schema_version"] == payload["schema_version"]
        assert record["algorithm_version"] == "offline-statistics-v1"
        assert datetime.fromisoformat(record["saved_at_utc"]).tzinfo is not None
        assert datetime.fromisoformat(record["generated_at_utc"]).tzinfo is not None
        assert len(record["content_hash"]) == 64
        assert reopened.list_users()[0]["current_version"] == 1


def test_separate_python_process_restores_without_loading_csv(tmp_path, snapshots):
    path = tmp_path / "process.sqlite3"
    with ProfileStore(path) as store:
        saved = save(store, snapshots[0]).record
    child_code = """
import json, sys
from drivedna_offline.memory.store import ProfileStore
with ProfileStore(sys.argv[1]) as store:
    print(json.dumps(store.get_current(sys.argv[2], sys.argv[3]), allow_nan=False))
"""
    completed = subprocess.run(
        [sys.executable, "-c", child_code, str(path), *identity(snapshots[0])],
        cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"}, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == saved


def test_legacy_profile_preserves_zero_samples_nulls_and_missing_fields(tmp_path):
    drive = load_drive(
        PROJECT_ROOT / "fixtures/drivedna_sample/legacy/synthetic_legacy.csv",
        ImportConfig(dataset_id="synthetic-legacy", dataset_revision="fixture-v1",
                     driver_id="fixture-legacy-driver", session_id="fixture-legacy-trip",
                     source_kind="synthetic_fixture"),
    )
    payload = analyze_drives([drive]).profiles
    with ProfileStore(tmp_path / "legacy.sqlite3") as store:
        record = save(store, payload).record
        assert record["sample_count"] == 0
        assert record["profile"]["status"] == "no_valid_human_samples"
        assert record["profile"]["observed_statistics"]["speed_mps"]["p50"] is None
        assert "is_human" in record["profile"]["evidence"]["missing_fields"]
        assert record["source_kinds"] == ["synthetic_fixture"]
        encoded = json.dumps(store.get_current(*identity(payload)), allow_nan=False)
        assert '"p50": null' in encoded


def test_drivers_and_same_driver_id_in_distinct_datasets_are_isolated(tmp_path):
    first_drives = load_demo()
    original = analyze_drives(first_drives).profiles
    second_drives = load_demo()[:1]
    second_drives[0].metadata["dataset_id"] = "another-synthetic-source"
    second_source = analyze_drives(second_drives).profiles
    with ProfileStore(tmp_path / "isolated.sqlite3") as store:
        for payload in (original, second_source):
            for profile in payload["drivers"]:
                store.save_profile(profile, analysis=payload["analysis"])
        users = store.list_users()
        assert len(users) == 3
        assert len({(user["dataset_id"], user["driver_id"]) for user in users}) == 3
        for payload in (original, second_source):
            for profile in payload["drivers"]:
                record = store.get_current(profile["dataset_id"], profile["driver_id"])
                assert record["profile"] == profile
                assert record["version"] == 1
        assert store.get_current("missing-source", original["drivers"][0]["driver_id"]) is None


def test_repeated_save_ignores_dict_key_order_and_generation_time(tmp_path, snapshots):
    original = snapshots[0]
    repeated = deepcopy(original)
    repeated["drivers"][0] = dict(reversed(list(repeated["drivers"][0].items())))
    repeated["analysis"] = dict(reversed(list(repeated["analysis"].items())))
    repeated["analysis"]["generated_at_utc"] = "2026-11-02T05:06:07+00:00"
    with ProfileStore(tmp_path / "dedupe.sqlite3") as store:
        first = save(store, original)
        second = save(store, repeated)
        assert second.created is False
        assert second.record == first.record
        assert len(store.list_versions(*identity(original))) == 1
        assert store.list_users()[0]["version_count"] == 1


def test_reanalyzing_same_trips_in_different_import_order_is_deduplicated(tmp_path):
    drives = load_demo()[:2]
    forward = analyze_drives(drives).profiles
    reversed_order = analyze_drives(list(reversed(drives))).profiles
    with ProfileStore(tmp_path / "reordered-trips.sqlite3") as store:
        first = save(store, forward)
        repeated = save(store, reversed_order)
        assert repeated.created is False
        assert repeated.record["version"] == first.record["version"]
        assert repeated.record["content_hash"] == first.record["content_hash"]
        assert len(store.list_versions(*identity(forward))) == 1


def test_update_preserves_old_profile_and_returns_descending_history(tmp_path, snapshots):
    with ProfileStore(tmp_path / "history.sqlite3") as store:
        first = save(store, snapshots[0]).record
        second = save(store, snapshots[1]).record
        assert second["version"] == 2
        assert second["is_current"] is True
        old = store.get_version(*identity(snapshots[0]), 1)
        assert old["profile"] == first["profile"]
        assert old["analysis"] == first["analysis"]
        assert old["content_hash"] == first["content_hash"]
        assert old["is_current"] is False
        assert [record["version"] for record in store.list_versions(*identity(snapshots[0]))] == [2, 1]
        assert store.get_current(*identity(snapshots[0]))["profile"] == snapshots[1]["drivers"][0]


def test_rollback_survives_reopen_and_next_version_uses_historical_maximum(tmp_path, snapshots):
    path = tmp_path / "rollback.sqlite3"
    with ProfileStore(path) as store:
        save(store, snapshots[0])
        save(store, snapshots[1])
        rolled_back = store.set_current(*identity(snapshots[0]), 1)
        assert rolled_back["profile"] == snapshots[0]["drivers"][0]
        assert rolled_back["is_current"]
    with ProfileStore(path) as store:
        assert store.get_current(*identity(snapshots[0]))["version"] == 1
        created = save(store, snapshots[2])
        assert created.created is True
        assert created.record["version"] == 3
        assert store.get_current(*identity(snapshots[0]))["version"] == 3
        assert [record["version"] for record in store.list_versions(*identity(snapshots[0]))] == [3, 2, 1]
        assert store.get_version(*identity(snapshots[0]), 2)["profile"] == snapshots[1]["drivers"][0]


def test_duplicate_old_result_does_not_override_explicit_current_version(tmp_path, snapshots):
    with ProfileStore(tmp_path / "duplicate-current.sqlite3") as store:
        save(store, snapshots[0])
        save(store, snapshots[1])
        store.set_current(*identity(snapshots[0]), 1)
        repeated = save(store, snapshots[1])
        assert repeated.created is False
        assert repeated.record["version"] == 2
        assert repeated.record["is_current"] is False
        assert store.get_current(*identity(snapshots[0]))["version"] == 1


def test_missing_user_or_version_cannot_change_another_users_current(tmp_path, snapshots):
    with ProfileStore(tmp_path / "missing.sqlite3") as store:
        original = save(store, snapshots[0]).record
        for dataset, driver, version in [(*identity(snapshots[0]), 999),
                                         ("unknown", identity(snapshots[0])[1], 1),
                                         (identity(snapshots[0])[0], "unknown", 1)]:
            with pytest.raises(MemoryStoreError):
                store.set_current(dataset, driver, version)
        assert store.get_current(*identity(snapshots[0])) == original
        assert store.get_version(*identity(snapshots[0]), 999) is None
        assert store.list_versions("unknown", "unknown") == []


def test_failure_after_version_insert_leaves_no_orphan_new_user(tmp_path, snapshots):
    path = tmp_path / "atomic-new.sqlite3"
    with ProfileStore(path) as store:
        install_pointer_failure(path)
        with pytest.raises(MemoryStoreError):
            save(store, snapshots[0])
        assert store.list_users() == []
        assert store.get_current(*identity(snapshots[0])) is None
        assert counts(path) == (0, 0)
        sql(path, "DROP TRIGGER injected_pointer_failure")
        assert save(store, snapshots[0]).record["version"] == 1


def test_failure_after_version_insert_preserves_existing_record_and_pointer(tmp_path, snapshots):
    path = tmp_path / "atomic-existing.sqlite3"
    with ProfileStore(path) as store:
        original = save(store, snapshots[0]).record
        install_pointer_failure(path)
        with pytest.raises(MemoryStoreError):
            save(store, snapshots[1])
        assert counts(path) == (1, 1)
        assert store.get_current(*identity(snapshots[0])) == original
        assert store.get_version(*identity(snapshots[0]), 2) is None
        sql(path, "DROP TRIGGER injected_pointer_failure")
        assert save(store, snapshots[1]).record["version"] == 2


def test_failed_rollback_keeps_current_version(tmp_path, snapshots):
    path = tmp_path / "atomic-switch.sqlite3"
    with ProfileStore(path) as store:
        save(store, snapshots[0])
        current = save(store, snapshots[1]).record
        install_pointer_failure(path)
        with pytest.raises(MemoryStoreError):
            store.set_current(*identity(snapshots[0]), 1)
        assert store.get_current(*identity(snapshots[0])) == current
        assert counts(path) == (1, 2)


@pytest.mark.parametrize("statement", [
    "UPDATE profile_versions SET profile_json = '{}' WHERE version = 1",
    "DELETE FROM profile_versions WHERE version = 1",
])
def test_historical_snapshots_reject_direct_update_or_delete(tmp_path, snapshots, statement):
    path = tmp_path / "immutable.sqlite3"
    with ProfileStore(path) as store:
        original = save(store, snapshots[0]).record
        with pytest.raises(sqlite3.DatabaseError):
            sql(path, statement)
        assert store.get_current(*identity(snapshots[0])) == original


@pytest.mark.parametrize("bad_number", [float("nan"), float("inf"), float("-inf")])
def test_nonstandard_json_numbers_are_rejected_before_any_record(tmp_path, snapshots, bad_number):
    payload = deepcopy(snapshots[0])
    payload["drivers"][0]["observed_statistics"]["speed_mps"]["p50"] = bad_number
    path = tmp_path / "invalid-json.sqlite3"
    with ProfileStore(path) as store:
        with pytest.raises((MemoryStoreError, ValueError)):
            save(store, payload)
        assert counts(path) == (0, 0)


def test_source_identity_mismatch_is_rejected(tmp_path, snapshots):
    payload = deepcopy(snapshots[0])
    payload["drivers"][0]["evidence"]["sources"][0]["driver_id"] = "another-person"
    with ProfileStore(tmp_path / "bad-identity.sqlite3") as store:
        with pytest.raises((MemoryStoreError, ValueError)):
            save(store, payload)
        assert store.list_users() == []


@pytest.mark.parametrize("field,value", [
    ("driver_id", "another-person"),
    ("dataset_id", "another-source"),
    ("session_id", "another-trip"),
    ("source_kind", "real"),
])
def test_nested_session_provenance_mismatch_cannot_enter_history(tmp_path, snapshots, field, value):
    payload = deepcopy(snapshots[0])
    payload["drivers"][0]["sessions"][0]["evidence"]["sources"][0][field] = value
    path = tmp_path / "nested-provenance.sqlite3"
    with ProfileStore(path) as store:
        with pytest.raises(ValueError, match="嵌套来源"):
            save(store, payload)
        assert counts(path) == (0, 0)


def test_inconsistent_aggregate_sample_count_cannot_enter_history(tmp_path, snapshots):
    payload = deepcopy(snapshots[0])
    profile = payload["drivers"][0]
    profile["evidence"]["sample_count"] += 1
    profile["observed_statistics"]["speed_mps"]["n"] += 1
    path = tmp_path / "sample-count.sqlite3"
    with ProfileStore(path) as store:
        with pytest.raises(ValueError, match="来源行程之和"):
            save(store, payload)
        assert counts(path) == (0, 0)


def test_algorithm_version_change_creates_new_version_even_for_same_values(tmp_path, snapshots):
    updated = deepcopy(snapshots[0])
    updated["analysis"]["algorithm_version"] = "synthetic-algorithm-v2"
    with ProfileStore(tmp_path / "algorithm.sqlite3") as store:
        save(store, snapshots[0])
        result = save(store, updated)
        assert result.created
        assert result.record["version"] == 2
        assert result.record["algorithm_version"] == "synthetic-algorithm-v2"
        assert store.get_version(*identity(snapshots[0]), 1)["algorithm_version"] == "offline-statistics-v1"


def test_returned_python_objects_cannot_mutate_stored_history(tmp_path, snapshots):
    with ProfileStore(tmp_path / "copy.sqlite3") as store:
        result = save(store, snapshots[0])
        result.record["profile"]["context"]["road_type"] = "mutated-by-caller"
        fresh = store.get_current(*identity(snapshots[0]))
        assert fresh["profile"] == snapshots[0]["drivers"][0]


def test_multiple_connections_concurrently_save_same_result_once(tmp_path, snapshots):
    path = tmp_path / "concurrent.sqlite3"
    with ProfileStore(path):
        pass
    barrier = Barrier(4)

    def writer():
        with ProfileStore(path) as store:
            barrier.wait(timeout=10)
            result = save(store, snapshots[0])
            return result.created, result.record["version"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: writer(), range(4)))
    assert sum(created for created, _ in results) == 1
    assert {version for _, version in results} == {1}
    assert counts(path) == (1, 1)


def test_database_path_configuration_precedence(monkeypatch, tmp_path):
    monkeypatch.delenv("DRIVEDNA_DB_PATH", raising=False)
    assert get_database_path() == PROJECT_ROOT / "data/runtime/profiles.sqlite3"
    monkeypatch.setenv("DRIVEDNA_DB_PATH", str(tmp_path / "environment.sqlite3"))
    assert get_database_path() == tmp_path / "environment.sqlite3"
    assert get_database_path(tmp_path / "explicit.sqlite3") == tmp_path / "explicit.sqlite3"
    monkeypatch.setenv("DRIVEDNA_DB_PATH", "data/runtime/relative.sqlite3")
    assert get_database_path() == PROJECT_ROOT / "data/runtime/relative.sqlite3"


def test_future_schema_is_rejected_without_overwriting_existing_database(tmp_path):
    path = tmp_path / "future.sqlite3"
    sql(path, "PRAGMA user_version = 999")
    with pytest.raises(MemoryStoreError):
        ProfileStore(path)
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 999
