"""Resolve local files against explicit index metadata; never guess a driver."""
from collections import Counter, defaultdict
import math
from pathlib import Path

import numpy as np
import pandas as pd

from drivedna_offline.round8.data import scan, validate_assignment
from drivedna_offline.round8.common import ROOT, digest, file_digest, load_sealed, require_inside


def file_structure(path):
    """Only structural clock fields, not behavior, resolve noncanonical paths."""
    header = pd.read_csv(path, nrows=0).columns.tolist()
    time_column = "time_s" if "time_s" in header else "t" if "t" in header else None
    if time_column is None:
        return None
    clock = pd.to_numeric(pd.read_csv(path, usecols=[time_column])[time_column], errors="coerce")
    finite = clock[np.isfinite(clock)]
    dt = clock.diff()
    positive = dt[dt > 0]
    return {"rows": len(clock), "columns": len(header),
        "schema": "drivedna_v1" if time_column == "time_s" else "legacy_gnss_removed",
        "duration_s": float(finite.max()-finite.min()) if len(finite) else None,
        "median_step_s": float(positive.median()) if len(positive) else None}


def matches_index(structure, row):
    return bool(structure and structure["rows"] == int(row["csv_rows"]) and structure["columns"] == int(row["csv_cols"])
        and structure["schema"] == row["csv_schema"] and structure["duration_s"] is not None
        and abs(structure["duration_s"]-float(row["csv_s"])) <= 1.
        and structure["median_step_s"] is not None
        and np.isclose(structure["median_step_s"], 1/float(row["csv_hz"]), atol=1e-6, rtol=0))


def scan_local(root, protocol):
    """Index identity + unique trip/shape/clock match, without trusting folders.

Resolve all unmatched files, even for an already found trip, so an alternate
copy cannot silently disappear. Ambiguous candidates are excluded explicitly.
"""
    root = require_inside(root)
    manifest = scan(root, protocol)
    extras = [require_inside(Path(p), root) for p in manifest["unindexed_files"]]
    matches = defaultdict(list)
    unresolved = []
    for path in extras:
        candidates = [e for e in manifest["entries"] if path.name == e["session_id"]+".csv"]
        try:
            structure = file_structure(path) if candidates else None
            accepted = [e for e in candidates if matches_index(structure, e["index_row"])]
        except (ValueError, OSError) as exc:
            structure, accepted = None, []
            unresolved.append({"path": str(path), "reason": "structure_read_failed", "detail": str(exc)})
            continue
        if len(accepted) != 1:
            unresolved.append({"path": str(path), "reason": "no_unique_explicit_index_match", "structure": structure,
                "matching_index_keys": [e["trip_key"] for e in accepted]})
            continue
        matches[accepted[0]["trip_key"]].append((path, structure))
    bindings = []
    for entry in manifest["entries"]:
        additions = matches.get(entry["trip_key"], [])
        if not additions:
            continue
        paths = ([Path(entry["actual_path"])] if entry["actual_path"] else [])+[p for p, _ in additions]
        if len(paths) != 1 or entry["status"] == "ambiguous_locations":
            entry.update(status="ambiguous_locations", reason="Multiple local files match this index identity",
                copies=[{"path": str(p), "sha256": file_digest(p)} for p in paths])
            continue
        path, structure = additions[0]
        entry.update(actual_path=str(path), sha256=file_digest(path), bytes=path.stat().st_size, status="found",
            layout_override=True, identity_basis="unique explicit index record; trip identifier plus shape/schema/clock verified")
        bindings.append({"trip_key": entry["trip_key"], "path": str(path), "indexed_driver": entry["driver_id"],
            "indexed_vehicle_metadata": entry["vehicle_id"], "local_directory": str(path.parent.relative_to(root)),
            "structure": structure, "sha256": entry["sha256"], "raw_file_modified": False})
    manifest.update(path_bindings=bindings, unresolved_local_files=unresolved,
        unindexed_files=[r["path"] for r in unresolved], local_csv_files=len(list(root.rglob("*.csv")))-1,
        status_counts=dict(Counter(e["status"] for e in manifest["entries"])),
        vehicle_policy="metadata only; no filename or vehicle used as driver identity")
    return manifest


def historical_roles(entries, preparations):
    current = {e["trip_key"]: e for e in entries}
    locked, evidence = {}, []
    for path in sorted(set(Path(p).resolve() for p in preparations)):
        prep = load_sealed(path)
        if prep["status"] != "ready":
            continue
        split_path = Path(prep["processed_folder"])/"splits.json"
        if file_digest(split_path) != prep["processed_hashes"]["splits.json"]:
            raise ValueError("Historical split changed")
        for row in load_sealed(split_path)["assignments"]:
            key = row["trip_key"]
            if key not in current or current[key]["sha256"] != row["sha256"] or current[key]["status"] != "usable":
                raise ValueError("Historical source missing, modified or rejected: "+key)
            if key in locked and locked[key] != row["role"]:
                raise ValueError("Historical roles conflict")
            locked[key] = row["role"]
        evidence.append({"path": str(split_path), "sha256": file_digest(split_path)})
    return locked, evidence


def split_pooled(entries, locked, config):
    """Whole-trip split by source/driver only. Vehicle labels have no influence."""
    usable = {e["trip_key"]: e for e in entries if e["status"] == "usable"}
    if set(locked)-set(usable):
        raise ValueError("Historical trips cannot disappear")
    groups, roles = defaultdict(list), dict(locked)
    for key, e in usable.items():
        groups[(e["dataset_id"], e["driver_id"])].append(key)
    for _, keys in sorted(groups.items()):
        ordered = sorted(keys, key=lambda k: digest([config["seed"], k]))
        if len(keys) >= 4:
            for role in ("validation", "test"):
                desired = max(1, math.floor(len(keys)*config["split"][role+"_fraction"]))
                deficit = max(0, desired-sum(roles.get(k) == role for k in keys))
                for key in [k for k in ordered if k not in roles][:deficit]:
                    roles[key] = role
        for key in ordered:
            roles.setdefault(key, "train")
    assignments = [{**{k: e[k] for k in ("trip_key", "dataset_id", "driver_id", "vehicle_id", "session_id", "sha256", "valid_human_seconds")},
        "role": roles[key], "inherited": key in locked,
        "test_exposure": "historical_test_locked" if key in locked and roles[key] == "test" else
            "reserved_not_scored_external_exposure_unknown" if roles[key] == "test" else "development"}
        for key, e in sorted(usable.items())]
    validate_assignment(assignments, locked)
    return {"assignments": assignments, "seed": config["seed"], "grouping": ["dataset_id", "driver_id"],
        "vehicle_used_for_split": False, "historical_roles_preserved": True,
        "test_policy": config["test_policy"], "fractions": config["split"]}
