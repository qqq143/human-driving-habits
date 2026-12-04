"""Additive feedback tables in the existing profile database; stdlib only."""
STATEMENTS = [
    """CREATE TABLE IF NOT EXISTS feedback_roots (
      dataset_id TEXT, driver_id TEXT, version INTEGER NOT NULL, payload TEXT NOT NULL CHECK(json_valid(payload)),
      PRIMARY KEY(dataset_id,driver_id), FOREIGN KEY(dataset_id,driver_id,version) REFERENCES profile_versions(dataset_id,driver_id,version))""",
    """CREATE TABLE IF NOT EXISTS feedback_experiments (
      run_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, driver_id TEXT NOT NULL, version INTEGER NOT NULL,
      scenario TEXT NOT NULL, path TEXT NOT NULL, sha256 TEXT NOT NULL,
      FOREIGN KEY(dataset_id,driver_id,version) REFERENCES profile_versions(dataset_id,driver_id,version))""",
    """CREATE TABLE IF NOT EXISTS feedback_records (
      feedback_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, driver_id TEXT NOT NULL, base_version INTEGER NOT NULL,
      idempotency_key TEXT NOT NULL, request_hash TEXT NOT NULL, payload TEXT NOT NULL CHECK(json_valid(payload)),
      UNIQUE(dataset_id,driver_id,idempotency_key),
      FOREIGN KEY(dataset_id,driver_id,base_version) REFERENCES profile_versions(dataset_id,driver_id,version))""",
    """CREATE TABLE IF NOT EXISTS feedback_candidates (
      candidate_id TEXT PRIMARY KEY REFERENCES feedback_records(feedback_id), dataset_id TEXT NOT NULL, driver_id TEXT NOT NULL,
      version INTEGER, payload TEXT NOT NULL CHECK(json_valid(payload)),
      FOREIGN KEY(dataset_id,driver_id,version) REFERENCES profile_versions(dataset_id,driver_id,version))""",
    """CREATE TABLE IF NOT EXISTS feedback_evaluations (
      evaluation_id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL REFERENCES feedback_candidates(candidate_id),
      status TEXT NOT NULL CHECK(status IN ('passed','failed','pending_validation')), path TEXT NOT NULL,
      sha256 TEXT NOT NULL, created_at TEXT NOT NULL, payload TEXT NOT NULL CHECK(json_valid(payload)))""",
    """CREATE TABLE IF NOT EXISTS feedback_state (
      dataset_id TEXT, driver_id TEXT, active_version INTEGER NOT NULL, scheduled_version INTEGER,
      PRIMARY KEY(dataset_id,driver_id),
      FOREIGN KEY(dataset_id,driver_id,active_version) REFERENCES profile_versions(dataset_id,driver_id,version),
      FOREIGN KEY(dataset_id,driver_id,scheduled_version) REFERENCES profile_versions(dataset_id,driver_id,version))""",
    """CREATE TABLE IF NOT EXISTS feedback_history (
      event_id INTEGER PRIMARY KEY AUTOINCREMENT, dataset_id TEXT NOT NULL, driver_id TEXT NOT NULL,
      at_utc TEXT NOT NULL, event TEXT NOT NULL, payload TEXT NOT NULL CHECK(json_valid(payload)))""",
    """CREATE TABLE IF NOT EXISTS feedback_trips (
      trip_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL, driver_id TEXT NOT NULL, scenario TEXT NOT NULL,
      status TEXT NOT NULL, payload TEXT NOT NULL CHECK(json_valid(payload)), ended_at TEXT,
      FOREIGN KEY(dataset_id,driver_id) REFERENCES feedback_state(dataset_id,driver_id))""",
]
for table in ("feedback_roots", "feedback_experiments", "feedback_records", "feedback_candidates", "feedback_evaluations", "feedback_history"):
    for operation in ("UPDATE", "DELETE"):
        STATEMENTS.append("CREATE TRIGGER IF NOT EXISTS immutable_%s_%s BEFORE %s ON %s BEGIN SELECT RAISE(ABORT,'Feedback history is immutable'); END" % (table, operation.lower(), operation, table))
