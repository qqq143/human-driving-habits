"""Create deterministic, visibly synthetic DriveDNA-shaped CSV fixtures.

This is not a downloader and does not reproduce any actual driver's records.
Run from the project root: python scripts/generate_fixtures.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "fixtures" / "drivedna_sample"
CAR_MODEL = "SYNTHETIC_CAR"
FIELDS = [
    "time_s", "vEgo", "aEgo", "is_human", "leadOne_status",
    "leadOne_dRel", "leadOne_vRel", "cruiseState_enabled", "cs_enabled",
    "steeringAngleDeg",
]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    """Write UTF-8 fixtures strictly below this project's fixture directory."""
    path = path.resolve()
    if not path.is_relative_to(DESTINATION.resolve()):
        raise ValueError("Fixture output must remain within fixtures/drivedna_sample")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def make_rows(base_speed: float, headway: float) -> list[dict]:
    """120 samples, with fixed gaps/masks/missing values at known positions."""
    rows = []
    previous_speed = None
    for i in range(120):
        # Preserve the two-second acquisition gap, instead of renumbering time.
        timestamp = round(i / 10 + (2.0 if i >= 80 else 0.0), 1)
        if i < 30:
            speed = base_speed + i * 0.1
        elif i < 60:
            speed = base_speed + 3.0
        elif i < 90:
            speed = max(0.0, base_speed + 3.0 - (i - 60) * 0.15)
        elif i < 100:
            speed = max(0.0, (base_speed - 1.5) * (100 - i) / 10)
        else:
            speed = 0.0
        speed = round(speed, 6)
        acceleration = 0.0 if previous_speed is None else round((speed - previous_speed) / 0.1, 6)
        previous_speed = speed
        human = 0 if 40 <= i <= 49 else ("" if i == 70 else 1)
        lead_status = 0 if 55 <= i <= 59 else 1
        distance = round(speed * headway, 6) if speed > 0 else 4.0
        rows.append({
            "time_s": timestamp,
            "vEgo": "" if i == 95 else speed,
            # Original sensor channel is intentionally kept separate from the
            # acceleration calculated by the analysis from speed differences.
            "aEgo": acceleration,
            "is_human": human,
            "leadOne_status": lead_status,
            "leadOne_dRel": "" if i == 25 else distance,
            "leadOne_vRel": 0.0,
            "cruiseState_enabled": 1 if human == 0 else 0,
            "cs_enabled": 0,
            "steeringAngleDeg": 0.0,
        })
    return rows


def generate() -> dict:
    specifications = [
        ("fixture_driver_a", "fixture_drive_001", 8.0, 1.8),
        ("fixture_driver_a", "fixture_drive_002", 9.0, 2.0),
        ("fixture_driver_b", "fixture_drive_001", 12.0, 2.5),
    ]
    index_rows = []
    manifest_rows = []
    for driver, drive, base_speed, headway in specifications:
        relative_path = Path("Dataset") / CAR_MODEL / driver / drive / f"{drive}.csv"
        rows = make_rows(base_speed, headway)
        write_csv(DESTINATION / relative_path, FIELDS, rows)
        index_rows.append({
            "group": "synthetic_software_fixture", "car_model": CAR_MODEL,
            "driver": driver, "drive": drive, "n_video_segments": 0,
            "video_s": "", "csv_rows": len(rows), "csv_cols": len(FIELDS),
            "csv_s": rows[-1]["time_s"], "csv_hz": 10,
            "csv_schema": "drivedna_v1", "mp4_MB": 0, "csv_MB": "",
        })
        manifest_rows.append({
            "path": relative_path.as_posix(), "driver_id": driver,
            "session_id": drive, "vehicle_id": CAR_MODEL,
            "csv_schema": "drivedna_v1", "rows": len(rows),
            "source_kind": "synthetic_fixture", "headway_when_valid_s": headway,
        })

    # Keep legacy data separate from the primary index so the default demo has
    # two people and three trips. It is usable as a separate upload/regression.
    legacy_relative = Path("legacy") / "synthetic_legacy.csv"
    legacy_rows = [{"t": round(i / 20, 2), "yaw_ned": 0, "vEgo": 8.0} for i in range(40)]
    write_csv(DESTINATION / legacy_relative, ["t", "yaw_ned", "vEgo"], legacy_rows)
    index_fields = [
        "group", "car_model", "driver", "drive", "n_video_segments", "video_s",
        "csv_rows", "csv_cols", "csv_s", "csv_hz", "csv_schema", "mp4_MB", "csv_MB",
    ]
    write_csv(DESTINATION / "index.csv", index_fields, index_rows)
    manifest = {
        "source_kind": "synthetic_fixture",
        "dataset_id": "synthetic-drivedna-fixture",
        "dataset_revision": "fixture-v1",
        "description": "Deterministically generated fictional records for software verification only; not real DriveDNA records.",
        "provenance": "Created locally by scripts/generate_fixtures.py; no real records downloaded or copied.",
        "license": "CC0-1.0 (synthetic fixture data only)",
        "units": {"speed_unit": "m/s", "time_unit": "s", "distance_unit": "m"},
        "files": manifest_rows,
        "additional_fixtures": [{
            "path": legacy_relative.as_posix(), "driver_id": "fixture_legacy_driver",
            "session_id": "fixture_legacy_trip", "vehicle_id": CAR_MODEL,
            "csv_schema": "legacy_gnss_removed", "rows": len(legacy_rows),
            "source_kind": "synthetic_fixture",
            "expected": "Raw speed can be displayed, but no samples qualify as confirmed human driving.",
        }],
        "video_available": False,
        "real_data_acceptance": "pending",
    }
    (DESTINATION / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    result = generate()
    print(f"Generated {len(result['files'])} synthetic trips and one legacy fixture under {DESTINATION}")
