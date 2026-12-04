"""Command line entry point for offline CSV analysis."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from drivedna_offline.data.adapters.drivedna import load_drive, load_index_drives
from drivedna_offline.data.schema import DataValidationError, ImportConfig
from drivedna_offline.pipeline import analyze_drives, export_analysis, load_demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="离线驾驶 CSV → 特征 → 画像 JSON")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="使用明确标注的合成测试夹具")
    source.add_argument("--index", type=Path, help="DriveDNA index.csv，行程路径相对于其目录")
    source.add_argument("--csv", type=Path, help="单个 DriveDNA 行程 CSV")
    parser.add_argument("--driver-id", help="单 CSV 必填，来源提供的驾驶员身份")
    parser.add_argument("--session-id", help="单 CSV 必填，来源提供的行程身份")
    parser.add_argument("--vehicle-id", default="unknown")
    parser.add_argument("--dataset-id", default="DriveDNA-Sample")
    parser.add_argument("--dataset-revision", default="unverified")
    parser.add_argument("--source-kind", choices=["real", "synthetic_fixture"], default="real")
    parser.add_argument("--speed-unit", choices=["m/s", "km/h"], default="m/s")
    parser.add_argument("--time-unit", choices=["s", "ms"], default="s")
    parser.add_argument("--distance-unit", choices=["m", "cm"], default="m")
    parser.add_argument("--gap-threshold-s", type=float, default=0.5)
    parser.add_argument("--min-headway-speed-mps", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=Path("outputs/latest"))
    args = parser.parse_args(argv)
    options = {key: getattr(args, key) for key in (
        "dataset_id", "dataset_revision", "source_kind", "speed_unit", "time_unit",
        "distance_unit", "gap_threshold_s", "min_headway_speed_mps",
    )}
    try:
        if args.demo:
            drives = load_demo(
                gap_threshold_s=args.gap_threshold_s,
                min_headway_speed_mps=args.min_headway_speed_mps,
            )
        elif args.index:
            drives = load_index_drives(args.index, **options)
        else:
            if not args.driver_id or not args.session_id:
                parser.error("--csv 需要 --driver-id 和 --session-id；不能从车辆或文件名推测身份")
            config = ImportConfig(
                driver_id=args.driver_id, session_id=args.session_id,
                vehicle_id=args.vehicle_id, **options,
            )
            drives = [load_drive(args.csv, config)]
        result = analyze_drives(drives)
        files = export_analysis(result, args.output)
    except (DataValidationError, OSError, ValueError) as exc:
        print(f"分析失败：{exc}", file=sys.stderr)
        return 2
    print(f"完成：{len(result.drives)} 个行程，{len(result.profiles['drivers'])} 位驾驶员。")
    if any(d.metadata["source_kind"] == "synthetic_fixture" for d in result.drives):
        print("包含合成测试夹具；真实数据验收仍待完成。")
    for drive in result.drives:
        print(f"  {drive.metadata['driver_id']} / {drive.metadata['session_id']}: "
              f"{drive.report['valid_rows']}/{drive.report['total_rows']} 行进入人工驾驶统计")
    print(f"画像：{files['profiles.json']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
