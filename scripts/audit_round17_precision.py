"""Audit native CSV parsing and replay identical, source-checked numeric inputs on Python 3.8."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from round17_archive import RAW, checked, load_freeze, models_for
from verify_round15 import group_rows, replay
from drivedna_offline.round5.common import load_sealed
from drivedna_offline.simulation.common import file_digest

COLUMNS = ("speed_mps", "throttle", "brake")


def export_inputs(frozen, dest):
    import pandas as pd

    receipt = load_sealed(frozen / "freeze.json")
    for entry in receipt["roles"]:
        if entry["role"] != "confirmation":
            continue
        run = entry["id"]
        source = RAW / entry["raw"] / "runs" / run
        checked(source / "steps.csv", entry["steps_sha256"])
        # Reproduce the read_csv call of audit_round12.load_run. Only numeric
        # motion inputs are exported. No model or evaluation records are read.
        measured = pd.read_csv(source / "steps.csv")
        output = dest / run
        output.mkdir()
        measured.to_csv(output / "steps.csv", columns=("frame",) + COLUMNS, index=False,
                        float_format=lambda value: repr(float(value)))


def compare_inputs(source, normalized):
    maxima = dict.fromkeys(COLUMNS, 0.)
    with source.open(encoding="utf8", newline="") as left, normalized.open(encoding="utf8", newline="") as right:
        lhs, rhs = list(csv.DictReader(left)), list(csv.DictReader(right))
    if not lhs or len(lhs) != len(rhs):
        raise ValueError("Frame count differs from original")
    for raw, parsed in zip(lhs, rhs):
        if int(raw["frame"]) != int(parsed["frame"]):
            raise ValueError("Frame IDs differ from original")
        for field in COLUMNS:
            a, b = float(raw[field]), float(parsed[field])
            if not math.isfinite(a) or not math.isfinite(b) or not math.isclose(a, b, rel_tol=1e-14, abs_tol=2e-15):
                raise ValueError("Input changed beyond CSV parsing precision")
            maxima[field] = max(maxima[field], abs(a-b))
    return maxima


def replay_inputs(evaluation, reader, temp):
    result = load_sealed(evaluation / "manifest.json")
    if not result["evaluation_complete"] or result["schema"] != "round17-confirm-v1":
        raise ValueError("Incomplete Round 17 archive")
    for name, expected in result["files"].items():
        checked(evaluation / name, expected)
    frozen = Path(result["freeze"])
    checked(frozen / "freeze.json", result["freeze_sha256"])
    receipt, cfg, limits, weights, primary = load_freeze(frozen)
    if receipt["confirmation"] != result["confirmation"]:
        raise ValueError("Changed confirmation split")
    subprocess.run([str(reader.resolve()), str(Path(__file__).resolve()), "export",
                    "--freeze", str(frozen), "--dest", str(temp)], check=True)
    checks, native_failures, input_deltas = [], [], {}
    for car, record in result["vehicles"].items():
        entries = [item for item in receipt["roles"] if item["vehicle"] == car and item["role"] == "confirmation"]
        models = models_for(car, entries[0]["binding"], weights, primary, cfg)
        if (set(models) != set(record["checks"]) or receipt["selected"].get(car) != record["selected"]
                or entries[0]["binding"]["physics_sha256"] != record["physics_sha256"]):
            raise ValueError("Wrong model or vehicle")
        single = group_rows(evaluation / car / "steps.csv")
        windows = group_rows(evaluation / car / "windows.csv")
        for entry in entries:
            run = entry["id"]
            raw = RAW / entry["raw"] / "runs" / run
            exported = temp / run
            input_deltas[run] = compare_inputs(raw / "steps.csv", exported / "steps.csv")
            checked(raw / "dynamics.jsonl", entry["dynamics_sha256"])
            shutil.copyfile(raw / "dynamics.jsonl", exported / "dynamics.jsonl")
            for name, model in models.items():
                key = (run, name)
                one, many = single.pop(key), windows.pop(key)
                for parser, source in (("native", raw), ("frozen_reader", exported)):
                    counts = {name: dict(singles=0, windows=0, recursive_steps=0, max_delta_mps=0.)}
                    try:
                        replay(source, run, {name: model}, limits, {key: one}, {key: many}, counts)
                    except ValueError as error:
                        if parser == "frozen_reader":
                            raise
                        native_failures.append(dict(run=run, model=name, first_error=str(error)))
                    else:
                        checks.append(dict(run=run, model=name, input_reader=parser, **counts[name]))
        if single or windows:
            raise ValueError("Unaccounted scored frames or windows")
    return dict(python=sys.version.split()[0], evaluation=evaluation.name, freeze_sha256=result["freeze_sha256"],
                audit_sha256=file_digest(Path(__file__)), tolerance_mps=1e-8, checks=checks,
                max_input_delta=input_deltas, native_failures=native_failures)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    p = sub.add_parser("export")
    p.add_argument("--freeze", required=True, type=Path)
    p.add_argument("--dest", required=True, type=Path)
    p = sub.add_parser("check")
    p.add_argument("--evaluation", type=Path, required=True)
    p.add_argument("--reader", type=Path, required=True, help="Frozen scoring environment with pandas")
    p.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.command == "export":
        export_inputs(args.freeze, args.dest)
    else:
        with tempfile.TemporaryDirectory() as work:
            audit = replay_inputs(args.evaluation, args.reader, Path(work))
        with args.output.open("x", encoding="utf8") as stream:
            json.dump(audit, stream, indent=2, allow_nan=False)
        for parser in ("native", "frozen_reader"):
            passed = [row for row in audit["checks"] if row["input_reader"] == parser]
            print(parser, "model/run pairs", len(passed), "singles", sum(r["singles"] for r in passed),
                  "windows", sum(r["windows"] for r in passed), "max delta", max(r["max_delta_mps"] for r in passed))
        print("Native parser disagreements:", len(audit["native_failures"]), "report", args.output)
