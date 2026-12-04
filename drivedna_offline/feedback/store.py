"""Atomic feedback, candidates, validation receipts and experiment boundaries.

The runtime uses only the standard library. Main-environment profile validation
is imported lazily when creating a candidate, never inside the CARLA loop.
"""
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

from drivedna_offline.simulation.common import ROOT, digest, dumps, file_digest, read_json, utc_now
from .policy import adjust, defaults, protocol, verify_code
from .schema import STATEMENTS


def strict_json_valid(value):
    """JSON1 compatibility for the bundled CARLA Python 3.8 SQLite build."""
    def reject_constant(value):
        raise ValueError("Non-JSON numeric constant: " + value)
    try:
        json.loads(value, parse_constant=reject_constant)
        return 1
    except (TypeError, ValueError, UnicodeError):
        return 0


class FeedbackStore:
    def __init__(self, path=None, *, initialize_profiles=True):
        self.path = Path(path or os.environ.get("DRIVEDNA_DB_PATH", ROOT / "data/runtime/profiles.sqlite3"))
        if not self.path.is_absolute():
            self.path = ROOT / self.path
        self.path = self.path.resolve()
        if initialize_profiles:
            from drivedna_offline.memory import ProfileStore
            with ProfileStore(self.path):
                pass
        if not self.path.is_file():
            raise ValueError("Initialize the profile database with the main Python environment first")
        self.conn = sqlite3.connect(str(self.path), isolation_level=None, timeout=10)
        self.conn.row_factory = sqlite3.Row
        try:
            self.conn.execute("SELECT json_valid('{}')")
        except sqlite3.OperationalError:
            self.conn.create_function("json_valid", 1, strict_json_valid, deterministic=True)
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA busy_timeout=10000")
        with self.transaction():
            for statement in STATEMENTS:
                self.conn.execute(statement)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.conn.close()

    @contextmanager
    def transaction(self):
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
            self.conn.commit()
        except BaseException:
            self.conn.rollback()
            raise

    def profile(self, dataset, driver, version):
        row = self.conn.execute("SELECT * FROM profile_versions WHERE dataset_id=? AND driver_id=? AND version=?",
                                (dataset, driver, version)).fetchone()
        if row is None:
            raise ValueError("Profile version not found for this source and user")
        result = dict(row)
        result["profile"] = json.loads(result["profile_json"])
        return result

    def root(self, dataset, driver):
        row = self.conn.execute("SELECT payload FROM feedback_roots WHERE dataset_id=? AND driver_id=?", (dataset, driver)).fetchone()
        if row is None:
            raise ValueError("No verified baseline associated with this user")
        return json.loads(row[0])

    def state(self, dataset, driver):
        row = self.conn.execute("SELECT * FROM feedback_state WHERE dataset_id=? AND driver_id=?", (dataset, driver)).fetchone()
        return dict(row) if row else None

    def history(self, dataset, driver):
        return [dict(r, payload=json.loads(r["payload"])) for r in self.conn.execute(
            "SELECT * FROM feedback_history WHERE dataset_id=? AND driver_id=? ORDER BY event_id", (dataset, driver))]

    def _event(self, dataset, driver, event, payload):
        self.conn.execute("INSERT INTO feedback_history(dataset_id,driver_id,at_utc,event,payload) VALUES(?,?,?,?,?)",
                          (dataset, driver, utc_now(), event, dumps(payload)))

    def bootstrap(self, study):
        """Register verified *archived* round-five evidence, without rerunning it.

        The old source hash need not equal current source: it identifies history.
        New evaluations freeze the current code independently.
        """
        from drivedna_offline.round5.common import load_sealed
        from drivedna_offline.simulation.report import load_run
        study = Path(study).resolve()
        frozen = load_sealed(study / "frozen_study.json")
        evidence = load_sealed(study / "report.json")
        identity = frozen["sqlite_candidate"]
        dataset, driver, version = identity["dataset_id"], identity["driver_id"], identity["version"]
        base = self.profile(dataset, driver, version)
        if base["content_hash"] != identity["content_hash"]:
            raise ValueError("SQLite profile does not match archived training-only profile")
        experiments = []
        for path in study.glob("simulation/*/runs/*/report.json"):
            report, rows, _ = load_run(path)
            context = report.get("study_context") or {}
            if (report["status"] == "passed" and report["source_kind"] == "carla_simulation" and rows
                and context.get("frozen_hash") == frozen["content_hash"]
                and context.get("sqlite_candidate") == identity):
                experiments.append((report["run_id"], dataset, driver, version, report["scenario"], str(path), file_digest(path)))
        if len(experiments) < 18 or {e[4] for e in experiments} != {"straight", "stop", "curve"}:
            raise ValueError("Missing verified round-five paired baseline evidence")
        # Baseline fallbacks are the executed policy, not unsupported observed statistics.
        policy = defaults(frozen["baseline_config"])
        for scene in policy:
            policy[scene].update(frozen["mapping"]["targets"])
        payload = {"version": version, "dataset_id": dataset, "driver_id": driver,
                   "profile_hash": base["content_hash"], "config": frozen["baseline_config"], "policy": policy,
                   "study_path": str(study), "study_hash": frozen["content_hash"], "report_hash": evidence["content_hash"],
                   "source_kind": "carla_simulation", "public_driver_endorsement": False}
        with self.transaction():
            old = self.conn.execute("SELECT payload FROM feedback_roots WHERE dataset_id=? AND driver_id=?", (dataset, driver)).fetchone()
            if old and json.loads(old[0]) != payload:
                raise ValueError("A different root is already registered; preserve lineage")
            self.conn.execute("INSERT OR IGNORE INTO feedback_roots VALUES(?,?,?,?)", (dataset, driver, version, dumps(payload)))
            self.conn.execute("INSERT OR IGNORE INTO feedback_state VALUES(?,?,?,NULL)", (dataset, driver, version))
            self.conn.executemany("INSERT OR IGNORE INTO feedback_experiments VALUES(?,?,?,?,?,?,?)", experiments)
        return payload

    def experiments(self, dataset, driver):
        return [dict(r) for r in self.conn.execute("SELECT * FROM feedback_experiments WHERE dataset_id=? AND driver_id=? ORDER BY run_id", (dataset, driver))]

    def candidate(self, candidate_id):
        row = self.conn.execute("SELECT * FROM feedback_candidates WHERE candidate_id=?", (candidate_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown feedback candidate")
        result = json.loads(row["payload"])
        result["version"] = row["version"]
        evaluation = self.conn.execute("SELECT * FROM feedback_evaluations WHERE candidate_id=? ORDER BY rowid DESC LIMIT 1", (candidate_id,)).fetchone()
        result["status"] = evaluation["status"] if evaluation else "pending_validation"
        result["evaluation"] = dict(evaluation) if evaluation else None
        return result

    def candidates(self, dataset, driver):
        return [self.candidate(r[0]) for r in self.conn.execute("SELECT candidate_id FROM feedback_candidates WHERE dataset_id=? AND driver_id=? ORDER BY rowid DESC", (dataset, driver))]

    def policy_for(self, dataset, driver, version):
        root = self.root(dataset, driver)
        if version == root["version"]:
            return deepcopy(root["policy"])
        row = self.conn.execute("SELECT candidate_id FROM feedback_candidates WHERE dataset_id=? AND driver_id=? AND version=?", (dataset, driver, version)).fetchone()
        if not row:
            raise ValueError("Version has no verified preference lineage")
        return deepcopy(self.candidate(row[0])["after"])

    def submit(self, *, dataset_id, driver_id, base_version, run_id, kind, scenario,
               scope, provider, source, idempotency_key, provider_role="operator", trip_id=None):
        for value in (dataset_id, driver_id, run_id, kind, scenario, scope, provider, source, idempotency_key):
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ValueError("Feedback metadata must contain nonempty trimmed strings")
        if scope not in ("temporary", "long_term") or provider_role not in ("operator", "demo"):
            raise ValueError("Use operator/demo attribution and explicit temporary/long_term scope")
        if isinstance(base_version, bool) or not isinstance(base_version, int):
            raise ValueError("base_version must be an integer")
        if scope == "temporary" and (not isinstance(trip_id, str) or not trip_id.strip()):
            raise ValueError("Temporary feedback requires a future experiment trip ID")
        if scope == "long_term" and trip_id is not None:
            raise ValueError("Long-term feedback cannot target a temporary trip")
        request = dict(dataset_id=dataset_id, driver_id=driver_id, base_version=base_version, run_id=run_id,
                       kind=kind, scenario=scenario, scope=scope, provider=provider, source=source,
                       provider_role=provider_role, trip_id=trip_id, idempotency_key=idempotency_key)
        request_hash = digest(request)
        with self.transaction():
            old = self.conn.execute("SELECT feedback_id,request_hash FROM feedback_records WHERE dataset_id=? AND driver_id=? AND idempotency_key=?", (dataset_id, driver_id, idempotency_key)).fetchone()
            if old:
                if old["request_hash"] != request_hash:
                    raise ValueError("Idempotency key reused with different feedback")
                return self.candidate(old["feedback_id"])
            root = self.root(dataset_id, driver_id)
            self._eligible(dataset_id, driver_id, base_version)
            base = self.profile(dataset_id, driver_id, base_version)
            experiment = self.conn.execute("SELECT * FROM feedback_experiments WHERE run_id=?", (run_id,)).fetchone()
            if not experiment or (experiment["dataset_id"], experiment["driver_id"], experiment["version"], experiment["scenario"]) != (dataset_id, driver_id, base_version, scenario):
                raise ValueError("Feedback experiment/profile/scenario association mismatch")
            if file_digest(experiment["path"]) != experiment["sha256"]:
                raise ValueError("Feedback experiment archive changed")
            if trip_id:
                if self.conn.execute("SELECT 1 FROM feedback_trips WHERE trip_id=?", (trip_id,)).fetchone():
                    raise ValueError("Temporary requests must precede the specified trip")
                for row in self.conn.execute("SELECT payload FROM feedback_records"):
                    if json.loads(row[0]).get("trip_id") == trip_id:
                        raise ValueError("A temporary feedback request already owns this trip ID")
            rules = protocol()
            before = self.policy_for(dataset_id, driver_id, base_version)
            after, changes = adjust(before, kind, scenario, rules)
            candidate_id, at = uuid4().hex, utc_now()
            expires = (datetime.now(timezone.utc) + timedelta(hours=rules["temporary_lifetime_hours"])).isoformat() if trip_id else None
            feedback = dict(request, feedback_id=candidate_id, created_at_utc=at, expires_at_utc=expires,
                            public_driver_endorsement=False, demo_feedback=provider_role == "demo")
            payload = dict(feedback, candidate_id=candidate_id, before=before, after=after, changes=changes,
                           protocol=rules, config=root["config"], base_profile_hash=base["content_hash"],
                           experiment_sha256=experiment["sha256"], source_kind=root["source_kind"])
            version = None
            if scope == "long_term":
                from drivedna_offline.memory.schema import prepare_snapshot
                profile = deepcopy(base["profile"])
                profile["preference_overrides"] = {"candidate_id": candidate_id, "base_version": base_version,
                    "feedback": feedback, "parameters_by_scene": after, "observations_unchanged": True}
                snapshot = prepare_snapshot(profile, json.loads(base["analysis_json"]), base["profile_schema_version"])
                version = self.conn.execute("SELECT MAX(version)+1 FROM profile_versions WHERE dataset_id=? AND driver_id=?", (dataset_id, driver_id)).fetchone()[0]
                snapshot.update(version=version, saved_at_utc=at)
                keys = list(snapshot)
                self.conn.execute("INSERT INTO profile_versions(" + ",".join(keys) + ") VALUES(" + ",".join("?" for _ in keys) + ")", [snapshot[k] for k in keys])
            payload["version"] = version
            self.conn.execute("INSERT INTO feedback_records VALUES(?,?,?,?,?,?,?)", (candidate_id, dataset_id, driver_id, base_version, idempotency_key, request_hash, dumps(feedback)))
            self.conn.execute("INSERT INTO feedback_candidates VALUES(?,?,?,?,?)", (candidate_id, dataset_id, driver_id, version, dumps(payload)))
            self._event(dataset_id, driver_id, "candidate_created", {"candidate_id": candidate_id, "version": version, "scope": scope})
        return self.candidate(candidate_id)

    def record_evaluation(self, folder):
        from .evaluate import evaluate
        result = evaluate(folder)
        path = Path(folder).resolve() / "evaluation.json"
        if read_json(path) != result:
            raise ValueError("Saved evaluation does not match recomputed log evidence")
        candidate = self.candidate(result["candidate_id"])
        if result["candidate_hash"] != digest(self.frozen_candidate(candidate["candidate_id"])):
            raise ValueError("Evaluation belongs to a different candidate snapshot")
        with self.transaction():
            self.conn.execute("INSERT OR IGNORE INTO feedback_evaluations VALUES(?,?,?,?,?,?,?)",
                (result["evaluation_id"], result["candidate_id"], result["status"], str(path), file_digest(path), utc_now(), dumps(result)))
            self._event(candidate["dataset_id"], candidate["driver_id"], "validation_recorded",
                        {"evaluation_id": result["evaluation_id"], "status": result["status"]})
        return result

    def frozen_candidate(self, candidate_id):
        row = self.conn.execute("SELECT payload FROM feedback_candidates WHERE candidate_id=?", (candidate_id,)).fetchone()
        if row is None:
            raise ValueError("Unknown candidate")
        return json.loads(row[0])

    def _validated(self, candidate):
        from .evaluate import verify_receipt
        if candidate["status"] != "passed":
            raise ValueError("Candidate is pending or failed; original version remains in use")
        receipt = candidate["evaluation"]
        if file_digest(receipt["path"]) != receipt["sha256"]:
            raise ValueError("Evaluation receipt changed")
        value = verify_receipt(Path(receipt["path"]).parent)
        if value["candidate_hash"] != digest(self.frozen_candidate(candidate["candidate_id"])):
            raise ValueError("Validation snapshot mismatch")
        verify_code(value["software_sources"])

    def _eligible(self, dataset, driver, version):
        root = self.root(dataset, driver)
        if version == root["version"]:
            if root["source_kind"] != "carla_simulation":
                raise ValueError("Synthetic records cannot authorize a simulation policy")
            return
        row = self.conn.execute("SELECT candidate_id FROM feedback_candidates WHERE dataset_id=? AND driver_id=? AND version=?", (dataset, driver, version)).fetchone()
        if row is None:
            raise ValueError("Version has no approved feedback lineage")
        self._validated(self.candidate(row[0]))

    def schedule(self, dataset, driver, version, provider):
        if not isinstance(provider, str) or not provider.strip():
            raise ValueError("Activation provider is required")
        with self.transaction():
            self._eligible(dataset, driver, version)
            self.conn.execute("UPDATE feedback_state SET scheduled_version=? WHERE dataset_id=? AND driver_id=?", (version, dataset, driver))
            self._event(dataset, driver, "activation_scheduled", {"version": version, "provider": provider,
                        "effective": "next_experiment_boundary"})
        return self.state(dataset, driver)

    def begin_trip(self, dataset, driver, scene, trip_id, context):
        """Apply queued activation and capture one immutable episode snapshot atomically."""
        if not trip_id or scene not in protocol()["scenarios"]:
            raise ValueError("Explicit trip ID and supported scenario required")
        with self.transaction():
            if self.conn.execute("SELECT 1 FROM feedback_trips WHERE trip_id=?", (trip_id,)).fetchone():
                raise ValueError("Trip ID is single use, including interrupted trips")
            for row in self.conn.execute("SELECT payload FROM feedback_records"):
                request = json.loads(row[0])
                if request.get("trip_id") == trip_id and (request["dataset_id"], request["driver_id"]) != (dataset, driver):
                    raise ValueError("Trip ID is reserved by another user")
            root = self.root(dataset, driver)
            if context != root["config"]:
                raise ValueError("Experiment conditions differ from the validated baseline")
            state = self.state(dataset, driver)
            version = state["scheduled_version"] or state["active_version"]
            self._eligible(dataset, driver, version)
            selected = self.policy_for(dataset, driver, version)
            before, after = deepcopy(selected), deepcopy(selected)
            temporary = None
            for candidate in self.candidates(dataset, driver):
                if candidate["scope"] == "temporary" and candidate["trip_id"] == trip_id:
                    if candidate["scenario"] != scene or candidate["base_version"] != version:
                        raise ValueError("Temporary preference is bound to a different scene or base version")
                    if datetime.fromisoformat(candidate["expires_at_utc"]) <= datetime.now(timezone.utc):
                        raise ValueError("Temporary preference expired")
                    self._validated(candidate)
                    temporary, before, after = candidate["candidate_id"], candidate["before"], candidate["after"]
            if temporary is None and version != root["version"]:
                row = self.conn.execute("SELECT candidate_id FROM feedback_candidates WHERE dataset_id=? AND driver_id=? AND version=?", (dataset, driver, version)).fetchone()
                before = self.candidate(row[0])["before"]
            snapshot = {"trip_id": trip_id, "dataset_id": dataset, "driver_id": driver, "scenario": scene,
                        "profile_version": version, "temporary_candidate_id": temporary, "before": before, "after": after,
                        "began_at_utc": utc_now(), "effective_at_s": protocol()["effective_at_s"],
                        "transition_seconds": protocol()["transition_seconds"], "expires": "trip_end",
                        "config": context}
            if state["scheduled_version"] is not None:
                self.conn.execute("UPDATE feedback_state SET active_version=?,scheduled_version=NULL WHERE dataset_id=? AND driver_id=?", (version, dataset, driver))
                self._event(dataset, driver, "activation_effective", {"previous_version": state["active_version"], "version": version, "trip_id": trip_id})
            self.conn.execute("INSERT INTO feedback_trips VALUES(?,?,?,?,?,?,NULL)", (trip_id, dataset, driver, scene, "running", dumps(snapshot)))
            self._event(dataset, driver, "trip_started", snapshot)
        return snapshot

    def end_trip(self, trip_id, status="completed"):
        if status not in ("completed", "failed", "interrupted", "abandoned"):
            raise ValueError("Invalid terminal trip status")
        with self.transaction():
            row = self.conn.execute("SELECT * FROM feedback_trips WHERE trip_id=?", (trip_id,)).fetchone()
            if row is None:
                raise ValueError("Unknown trip")
            if row["status"] != "running":
                return
            self.conn.execute("UPDATE feedback_trips SET status=?,ended_at=? WHERE trip_id=?", (status, utc_now(), trip_id))
            self._event(row["dataset_id"], row["driver_id"], "trip_ended_preferences_expired", {"trip_id": trip_id, "status": status})

    def get_trip(self, trip_id):
        row = self.conn.execute("SELECT * FROM feedback_trips WHERE trip_id=?", (trip_id,)).fetchone()
        return dict(row, payload=json.loads(row["payload"])) if row else None
