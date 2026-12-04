"""End-to-end checks on explicitly synthetic fixtures and exported evidence."""

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from drivedna_offline.pipeline import PROJECT_ROOT, analyze_drives, export_analysis, json_text, load_demo
from drivedna_offline.cli import main
from drivedna_offline.data.schema import DataValidationError


def test_demo_exports_are_consistent_and_traceable(tmp_path):
    result = analyze_drives(load_demo())
    assert len(result.drives) == 3
    assert len(result.profiles["drivers"]) == 2
    for drive in result.drives:
        assert drive.report["total_rows"] == 120
        assert drive.report["valid_rows"] == 108
        assert drive.report["segment_count"] == 5
        assert drive.report["valid_seconds"] == pytest.approx(10.3)
        assert drive.report["feature_valid_rows"]["accel_mps2"] == 103
        assert drive.report["feature_valid_rows"]["jerk_mps3"] == 98
        assert drive.metadata["source_kind"] == "synthetic_fixture"
    driver = result.profiles["drivers"][0]
    assert driver["evidence"]["contains_synthetic_fixture"]
    assert driver["sessions"][0]["observed_statistics"]["headway_s"]["p50"] == pytest.approx(1.8)
    assert driver["sessions"][1]["observed_statistics"]["headway_s"]["p50"] == pytest.approx(2.0)
    export_analysis(result, tmp_path)
    parsed = json.loads((tmp_path / "profiles.json").read_text(encoding="utf-8"),
                        parse_constant=lambda value: pytest.fail(f"Non-standard JSON: {value}"))
    assert parsed == result.profiles
    manifest = json.loads((tmp_path / "source_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest) == 3
    table = pd.read_csv(tmp_path / manifest[0]["feature_table"])
    assert len(table) == 120
    assert table.loc[80, "time_s"] == 10.0  # Gap has not been compressed.
    assert pd.isna(table.loc[80, "accel_mps2"])
    assert table.loc[95, "quality_flags"].find("missing_or_invalid_speed") >= 0
    assert len(manifest[0]["metadata"]["sha256"]) == 64


def test_cli_demo_runs_from_project(tmp_path):
    completed = subprocess.run(
        [sys.executable, "-m", "drivedna_offline.cli", "--demo", "--output", str(tmp_path)],
        cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8",
        env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert completed.returncode == 0, completed.stderr
    assert "合成测试夹具" in completed.stdout
    assert (tmp_path / "profiles.json").exists()


def test_cli_requires_driver_identity_before_export(tmp_path):
    source = Path(load_demo()[0].metadata["source_ref"])
    output = tmp_path / "should_not_exist"
    completed = subprocess.run(
        [sys.executable, "-m", "drivedna_offline.cli", "--csv", str(source), "--output", str(output)],
        cwd=PROJECT_ROOT, capture_output=True,
    )
    assert completed.returncode == 2
    assert not output.exists()


def test_json_writer_rejects_nan():
    with pytest.raises(ValueError):
        json_text({"bad": float("nan")})


@pytest.mark.parametrize("option,value,metric,config_key", [
    ("--gap-threshold-s", "0.05", "accel_mps2", "gap_threshold_s"),
    ("--min-headway-speed-mps", "89", "headway_s", "min_headway_speed_mps"),
])
def test_demo_cli_thresholds_change_calculation_and_exported_provenance(tmp_path, option, value, metric, config_key):
    assert main(["--demo", option, value, "--output", str(tmp_path)]) == 0
    quality = json.loads((tmp_path / "quality_report.json").read_text(encoding="utf-8"))
    assert all(report["feature_valid_rows"][metric] == 0 for report in quality)
    sources = json.loads((tmp_path / "source_manifest.json").read_text(encoding="utf-8"))
    assert all(source["metadata"][config_key] == float(value) for source in sources)
    assert all(source["metadata"]["source_kind"] == "synthetic_fixture" for source in sources)


def test_demo_cli_rejects_invalid_threshold_before_export(tmp_path):
    output = tmp_path / "invalid"
    assert main(["--demo", "--gap-threshold-s", "0", "--output", str(output)]) == 2
    assert not output.exists()


def test_empty_analysis_has_actionable_error():
    with pytest.raises(DataValidationError, match="至少导入一个 CSV"):
        analyze_drives([])
