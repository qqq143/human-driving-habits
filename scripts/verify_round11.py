"""Replay archived numerical diagnostics in the isolated CARLA Python environment."""
import argparse
import csv
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from drivedna_offline.simulation.common import read_json
from drivedna_offline.personal_driving.extensions.hybrid import predict_hybrid
from drivedna_offline.personal_driving.low_speed.integration import require_acceptance
from drivedna_offline.personal_driving.low_speed.receipts import verify_capture


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    evaluation = read_json(args.evaluation / "manifest.json")
    model = read_json(Path(evaluation["model_directory"]) / "model.json")
    capture = Path(evaluation["capture"])
    provenance = read_json(args.audit / "provenance.json")
    assert Path(provenance["selected_evaluation"]) == args.evaluation.resolve()
    receipt = verify_capture(capture)
    predictions = read_csv(args.audit / "one_step.csv")
    run_ids = [p["id"] for p in receipt["config"]["plans"] if p["role"] == "validation"]
    dt = model["dt"]
    checked = 0
    modes = set()
    for name in run_ids:
        telemetry = {int(row["frame"]): row for row in read_csv(capture / "runs" / name / "steps.csv")}
        for row in predictions:
            if row["model"] != "selected" or row["run"] != name or row["actual_outside_features"]:
                continue
            state, command, target = (int(row[k]) for k in ("state_frame", "command_frame", "target_frame"))
            speed = float(telemetry[state]["speed_mps"])
            acc = (speed - float(telemetry[state-1]["speed_mps"])) / dt
            pedals = [float(telemetry[i][k]) for i in (command, command-1) for k in ("throttle", "brake")]
            value = predict_hybrid(model, speed, acc, *pedals, previous_mode=row["transition_from"] or None)
            if value["speed_mps"] is None:
                continue
            assert value["mode"] == row["mode"]
            error = value["speed_mps"] - float(telemetry[target]["speed_mps"])
            assert math.isclose(error, float(row["error_mps"]), abs_tol=1e-8, rel_tol=0)
            checked += 1
            modes.add(value["mode"])
    assert modes == set(model["modes"])
    try:
        require_acceptance(args.evaluation)
    except ValueError as exc:
        if evaluation["status"] != "failed" or "Full-domain and recursive gates not passed" not in str(exc):
            raise
        gate = "rejected_at_model_gate"
    else:
        assert evaluation["status"] == "passed"
        gate = "eligible_for_development_only"
    print("python={} predictions={} states={} tolerance_mps=1e-8 gate={}".format(
        sys.version.split()[0], checked, ",".join(sorted(modes)), gate))


if __name__ == "__main__":
    main()
