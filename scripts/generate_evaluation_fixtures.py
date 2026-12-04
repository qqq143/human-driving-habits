"""Deterministic fictional trips for cross-trip evaluation; no real data downloads."""

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "fixtures/evaluation_sample"


def generate():
    ROOT.mkdir(parents=True, exist_ok=True)
    specifications = [
        ("eval_driver_a", "trip_001", 10.0, 1.6),
        ("eval_driver_a", "trip_002", 10.4, 1.8),
        ("eval_driver_a", "trip_003", 10.2, 2.4),
        ("eval_driver_b", "trip_001", 13.0, 3.0),
        ("eval_driver_b", "trip_002", 13.4, 3.2),
        ("eval_driver_b", "trip_003", 13.2, 3.1),
        ("eval_driver_c", "trip_001", 8.0, None),
    ]
    index = []
    for driver, trip, base, headway in specifications:
        folder = ROOT / "Dataset" / "SYNTHETIC_SEDAN" / driver / trip
        folder.mkdir(parents=True, exist_ok=True)
        fields = ["time_s", "vEgo", "is_human"]
        if headway is not None:
            fields += ["leadOne_status", "leadOne_dRel", "leadOne_vRel"]
        with (folder / f"{trip}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for i in range(180):
                speed = round(base + 1.2 * math.sin(i / 20), 6)
                row = {"time_s": round(i / 10 + (1 if i >= 120 else 0), 1),
                       "vEgo": "" if i == 95 else speed, "is_human": 0 if 50 <= i < 60 else 1}
                if headway is not None:
                    row.update(leadOne_status=0 if 80 <= i < 85 else 1,
                               leadOne_dRel="" if i == 25 else round(speed * headway, 6), leadOne_vRel=0)
                writer.writerow(row)
        index.append({
            "car_model": "SYNTHETIC_SEDAN", "driver": driver, "drive": trip,
            "csv_schema": "drivedna_v1", "csv_hz": 10, "csv_rows": 180,
            "road_type": "synthetic_highway", "weather": "synthetic_dry",
            "maneuver": "synthetic_following", "context_source": "local_test_generator",
            "original_drive": trip,
        })
    with (ROOT / "index.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(index[0]))
        writer.writeheader()
        writer.writerows(index)
    manifest = {
        "dataset_id": "synthetic-evaluation-fixture", "dataset_revision": "evaluation-fixture-v1",
        "source_kind": "synthetic_fixture", "real_data_conclusion": "pending_validation",
        "generator": "scripts/generate_evaluation_fixtures.py",
        "units": {"speed": "m/s", "time": "s", "distance": "m"},
        "description": "Seven independently generated fictional whole trips. Not real DriveDNA records.",
        "expected": "A and B have two training trips and one holdout. A's headway personalization degrades; B improves. C has one trip and no lead channels and is excluded.",
        "trips": [{"driver_id": d, "session_id": t, "base_speed_mps": b, "headway_s": h} for d, t, b, h in specifications],
    }
    (ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(index)} synthetic evaluation trips in {ROOT}")


if __name__ == "__main__":
    generate()
