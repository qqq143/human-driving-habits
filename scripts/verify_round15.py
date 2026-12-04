"""Replay the three sealed models against raw records, without pandas, on Python 3.8+."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verify_round13 import checked
from verify_round14 import csv_rows
from drivedna_offline.personal_driving.extensions.hybrid import regime
from drivedna_offline.personal_driving.launch_response import pedal_history
from drivedna_offline.personal_driving.low_speed.receipts import verify_capture
from drivedna_offline.personal_driving.low_speed_transitions import frozen_models
from drivedna_offline.simulation.common import read_json


def group_rows(path):
    result = defaultdict(list)
    for row in csv_rows(path):
        result[row["run"], row["model"]].append(row)
    return result


def difference(prediction, observed, columns):
    errors = [abs(prediction[k] - float(observed[col])) for k, col in columns]
    if not all(math.isfinite(v) and v <= 1e-8 for v in errors):
        raise ValueError("Numerical disagreement at " + str(observed))
    return max(errors)


def replay(source, run, models, cfg, singles, windows, counts):
    raw = csv_rows(source/"steps.csv")
    with (source/"dynamics.jsonl").open(encoding="utf8") as stream:
        dynamics = [json.loads(line) for line in stream]
    frames = np.array([int(r["frame"]) for r in raw])
    if not np.array_equal(frames, [r["frame"] for r in dynamics]) or np.any(np.diff(frames) != 1):
        raise ValueError("Frame grid mismatch in " + run)
    speed, throttle, brake = [np.array([float(r[key]) for r in raw]) for key in ("speed_mps", "throttle", "brake")]
    gear = [int(r["actual_gear"]) for r in dynamics]
    dt = cfg["model"]["dt"]
    acceleration = np.r_[np.nan, np.diff(speed) / dt]
    clock = pedal_history(throttle, brake, dt, cfg["round14_policy"]["pedal_exposure_s"])
    prior = [None] * len(raw)
    for j in range(1, len(raw)-1):
        prior[j+1] = regime(speed[j], throttle[j+1], brake[j+1], prior[j], cfg["model"]["hysteresis_mps"])
    for label, model in models.items():
        rows = singles.pop((run, label))
        if [int(r["frame"]) for r in rows] != list(frames[2:]):
            raise ValueError("Missing or repeated single-step frames")
        stat = counts[label]
        for j, row in enumerate(rows, 1):
            p = model.step(speed[j], acceleration[j], throttle[j+1], brake[j+1], throttle[j], brake[j],
                           prior[j], gear[j], clock[j+1], False)
            if (p["mode"], p["rule"]) != (row["mode"], row["rule"]):
                raise ValueError("Single-step branch mismatch")
            err = difference(p, row, (("raw", "raw"), ("speed", "prediction")))
            stat["max_delta_mps"] = max(stat["max_delta_mps"], err)
        stat["singles"] += len(rows)
        planned = {(float(h), j) for h in cfg["rollout"]["horizons_seconds"]
                   for j in range(2, len(raw)-round(h/dt), round(cfg["rollout"]["stride_seconds"]/dt))}
        for row in windows.pop((run, label)):
            start = int(row["start"]) - int(frames[0])
            h = float(row["horizon"])
            planned.remove((h, start))
            end = start + round(h/dt)
            if int(row["end"]) != frames[end]:
                raise ValueError("Window horizon mismatch")
            v, a, mode, g = speed[start], acceleration[start], prior[start], gear[start]
            for j in range(start, end):
                p = model.step(v, a, throttle[j+1], brake[j+1], throttle[j], brake[j], mode, g, clock[j+1], True)
                stat["recursive_steps"] += 1
                if p["reason"]:
                    break
                v, a, mode = p["speed"], p["acceleration"], p["mode"]
                if g == 0 and v > .05:
                    g = 1
            observed_step = int(float(row["first_failure_step"])) if row["first_failure_step"] else None
            if ((p["reason"], p["outside"], p["mode"], p["rule"]) !=
                    (row["reason"], row["outside"], row["mode"], row["rule"]) or int(row["target_frame"]) != frames[j+1]
                    or observed_step != (j+1-start if p["reason"] else None)):
                raise ValueError("First failure or final state disagrees at " + str((run, label, start, h)))
            err = difference(p, row, (("speed", "speed"), ("raw", "raw")))
            stat["max_delta_mps"] = max(stat["max_delta_mps"], err)
            stat["windows"] += 1
        if planned:
            raise ValueError("Missing planned windows")


def verify(folder):
    result = read_json(folder/"manifest.json")
    frozen = Path(result["freeze"])
    checked(folder, {"report.md": result["report_sha256"]})
    checked(frozen, {"freeze.json": result["freeze_sha256"]})
    receipt = read_json(frozen/"freeze.json")
    checked(ROOT, receipt["code"])
    checked(frozen, receipt["files"])
    checked(folder/"paired", result["artifacts"])
    for path, sha in ((receipt["primary_freeze"], receipt["primary_sha256"]),
                      (receipt["round13_freeze"], receipt["round13_sha256"])):
        checked(Path(path), {"freeze.json": sha})
    cfg = read_json(frozen/"config.json")
    _, models = frozen_models(frozen, receipt, cfg)
    capture = Path(receipt["capture"])
    checked(capture, {"manifest.json": receipt["capture_sha256"]})
    sources = {}
    for group in read_json(capture/"manifest.json")["groups"]:
        raw = ROOT/"reports/low_speed"/group["capture"]
        checked(raw, {"manifest.json": group["manifest_sha256"]})
        for entry in verify_capture(raw)["results"]:
            if entry["role"] != "validation" or entry["id"] in sources:
                raise ValueError("Invalid independent confirmation role")
            sources[entry["id"]] = raw/"runs"/entry["id"]
    if (result["confirmation"] != receipt["confirmation"] or set(sources) != set(result["runs"])
            or set(sources) != {r["id"] for r in receipt["confirmation"]}):
        raise ValueError("Receipt split mismatch")
    singles = group_rows(folder/"paired/steps.csv")
    windows = group_rows(folder/"paired/windows.csv")
    counts = {name: dict(singles=0, windows=0, recursive_steps=0, max_delta_mps=0.) for name in models}
    for run, source in sources.items():
        replay(source, run, models, cfg, singles, windows, counts)
    if singles or windows:
        raise ValueError("Unexpected evaluation rows")
    return dict(python=sys.version.split()[0], evaluation=folder.name, selected=receipt["selected"],
                confirmation_runs=len(sources), tolerance_mps=1e-8, replay=counts)


def verify_development(folder):
    receipt = read_json(folder/"manifest.json")
    if receipt.get("schema") != "round15-development-v1":
        raise ValueError("Expected a round 15 development archive")
    checked(ROOT, receipt["code"])
    checked(folder, receipt["files"])
    checked(Path(receipt["primary"]), {"freeze.json": receipt["primary_sha256"]})
    cfg = read_json(folder/"config.json")
    _, models = frozen_models(folder, receipt, cfg)
    selected = receipt["selected"]
    models[selected] = models.pop("candidate")
    singles = group_rows(folder/"development/steps.csv")
    windows = group_rows(folder/"development/windows.csv")
    counts = {name: dict(singles=0, windows=0, recursive_steps=0, max_delta_mps=0.) for name in models}
    sources = {r["id"]: r for r in receipt["roles"] if r.get("historical_role")=="validation"}
    if set(sources) != set(receipt["development"]) or set(sources) & set(receipt["training"]):
        raise ValueError("Development source mismatch")
    for run, role in sources.items():
        raw = ROOT/"reports/low_speed"/role["capture"]
        verify_capture(raw)
        source = raw/"runs"/run
        checked(source, {"steps.csv": role["steps_sha256"]})
        replay(source, run, models, cfg, singles, windows, counts)
    return dict(python=sys.version.split()[0], development=folder.name, selected=selected,
                opened_development_runs=len(sources), tolerance_mps=1e-8, replay=counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--evaluation", type=Path)
    source.add_argument("--development", type=Path)
    args = parser.parse_args()
    result = verify(args.evaluation) if args.evaluation else verify_development(args.development)
    print(json.dumps(result, indent=2))

