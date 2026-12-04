"""Bound Round 18 sources, native binary64 inputs and independent evidence directories."""
from datetime import datetime, timezone
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from round17_archive import RAW, checked, load_freeze
from drivedna_offline.personal_driving.low_speed.receipts import verify_capture
from drivedna_offline.round5.common import load_sealed
from drivedna_offline.simulation.common import read_json, file_digest

CONFIG = ROOT / "configs/round18.json"
OUT = ROOT / "reports/round18"


def new_dir(kind):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = OUT / (kind + "_" + stamp + "_" + uuid4().hex[:8])
    folder.mkdir(parents=True, exist_ok=False)
    print(folder, flush=True)
    return folder


def sources():
    cfg = read_json(CONFIG)
    if cfg["schema"] != "round18-low-speed-v1":
        raise ValueError("Wrong protocol")
    parent = ROOT / cfg["source_freeze"]
    opened = ROOT / cfg["opened_evaluation"]
    checked(parent / "freeze.json", cfg["source_sha256"])
    checked(opened / "manifest.json", cfg["opened_sha256"])
    result = load_sealed(opened / "manifest.json")
    if not result["evaluation_complete"] or result["freeze_sha256"] != cfg["source_sha256"]:
        raise ValueError("Wrong opened evaluation")
    r17, previous, limits, _, baseline = load_freeze(parent)
    r16_path = ROOT / previous["previous_freeze"] / "freeze.json"
    checked(r16_path, previous["previous_freeze_sha256"])
    r16 = read_json(r16_path)
    reference = r16["reference_simulation"]
    training = []
    cached = {}
    for row in r16["roles"]:
        if row["role"] != "train":
            continue
        raw = RAW / row["capture"]
        if raw not in cached:
            cached[raw] = verify_capture(raw)
        batch = cached[raw]
        if (batch["status"] != "passed" or batch["suite"]["vehicle"] != cfg["vehicle"] or
                any(batch["suite"][k] != reference[k] for k in ("map_hash", "route", "versions")) or
                batch["base_config"]["fixed_delta_seconds"] != limits["model"]["dt"]):
            raise ValueError("Wrong historical simulation configuration")
        log = next(a for a in batch["results"] if a["id"] == row["id"])
        if log["role"] != "train" or log["status"] != "passed":
            raise ValueError("Wrong original source role")
        source = raw / "runs" / row["id"]
        checked(source / "steps.csv", row["steps_sha256"])
        training.append(dict(id=row["id"], role="train", raw=raw.name, steps_sha256=row["steps_sha256"],
                             dynamics_sha256=file_digest(source / "dynamics.jsonl")))
    dev = []
    for name in cfg["development"]:
        row = next(r for r in r17["roles"] if r["id"] == name)
        if row["binding"]["physics_sha256"] != cfg["physics_sha256"] or row["role"] not in ("development", "confirmation"):
            raise ValueError("Invalid opened development source")
        dev.append(dict(id=name, role="development", historical_role=row["role"], raw=row["raw"],
                        steps_sha256=row["steps_sha256"], dynamics_sha256=row["dynamics_sha256"]))
    if {r["id"] for r in training} != set(r16["training"]):
        raise ValueError("Unequal R16 training cohorts")
    unique(training + dev)
    return cfg, limits, reference, training, dev, baseline


def unique(rows):
    for key in ("id", "steps_sha256", "dynamics_sha256"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError("Duplicate whole-run source: " + key)


def frame_for(row):
    import numpy as np
    import pandas as pd
    from audit_round13 import check_telemetry
    from drivedna_offline.personal_driving.low_speed.evaluate import causal_frame

    source = RAW / row["raw"] / "runs" / row["id"]
    checked(source / "steps.csv", row["steps_sha256"])
    checked(source / "dynamics.jsonl", row["dynamics_sha256"])
    # round_trip agrees with CPython float() from the original decimal CSV.
    # json.loads likewise uses the round-trip representation of telemetry.
    import json
    raw = pd.read_csv(source / "steps.csv", float_precision="round_trip")
    with (source / "dynamics.jsonl").open(encoding="utf8") as stream:
        dyn = pd.DataFrame(json.loads(line) for line in stream)
    frame, _ = causal_frame(raw, dyn, .05, "speed_norm")
    fields = ("actual_throttle", "actual_brake", "actual_gear", "forward_speed_mps",
              "forward_api_acceleration_mps2", "phase_applied")
    frame[list(fields)] = dyn[list(fields)]
    check_telemetry(frame, .05)
    if np.any(np.diff(frame.frame) != 1):
        raise ValueError("Noncontiguous original frames")
    return frame
