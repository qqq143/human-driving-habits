"""Shared orchestration for the local CLI and Streamlit app."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from drivedna_offline.data.adapters.drivedna import load_index_drives
from drivedna_offline.data.schema import DataValidationError, LoadedDrive
from drivedna_offline.features.extract import extract_features
from drivedna_offline.profiles.estimate import estimate_profiles

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_INDEX = PROJECT_ROOT / "fixtures" / "drivedna_sample" / "index.csv"


@dataclass
class AnalysisResult:
    drives: list[LoadedDrive]
    profiles: dict


def json_text(value: object) -> str:
    """Reject non-standard JSON numbers instead of silently exporting NaN."""
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def analyze_drives(drives: list[LoadedDrive]) -> AnalysisResult:
    if not drives:
        raise DataValidationError("没有可分析的行程，请至少导入一个 CSV。")
    featured = [extract_features(drive) for drive in drives]
    return AnalysisResult(featured, estimate_profiles(featured))


def load_demo(*, gap_threshold_s: float = 0.5, min_headway_speed_mps: float = 1.0) -> list[LoadedDrive]:
    return load_index_drives(
        DEMO_INDEX,
        dataset_id="synthetic-drivedna-fixture",
        dataset_revision="fixture-v1",
        source_kind="synthetic_fixture",
        gap_threshold_s=gap_threshold_s,
        min_headway_speed_mps=min_headway_speed_mps,
    )


def export_analysis(result: AnalysisResult, directory: Path | str) -> dict[str, str]:
    """Write profiles, quality, provenance and auditable per-row feature tables."""
    target = Path(directory).resolve()
    # Validate JSON before creating any output files.
    profiles = json_text(result.profiles)
    quality = json_text([drive.report for drive in result.drives])
    manifest = []
    for number, drive in enumerate(result.drives, start=1):
        manifest.append({
            "metadata": drive.metadata,
            "quality_report_index": number - 1,
            "feature_table": f"drive_{number:03d}_features.csv",
        })
    sources = json_text(manifest)
    target.mkdir(parents=True, exist_ok=True)
    for filename, content in [
        ("profiles.json", profiles),
        ("quality_report.json", quality),
        ("source_manifest.json", sources),
    ]:
        (target / filename).write_text(content + "\n", encoding="utf-8")
    for entry, drive in zip(manifest, result.drives, strict=True):
        drive.frame.to_csv(target / entry["feature_table"], index=False, encoding="utf-8")
    return {name: str(target / name) for name in (
        "profiles.json", "quality_report.json", "source_manifest.json"
    )}
