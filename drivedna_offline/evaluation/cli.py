"""CLI: inspect, freeze whole-trip splits, evaluate, and replay a saved split."""

import argparse
from pathlib import Path
import sys

from drivedna_offline.data.schema import DataValidationError
from drivedna_offline.pipeline import json_text
from .compare_profiles import evaluate
from .report import export_report
from .schema import EvaluationConfig, load_evaluation_demo, load_evaluation_index
from .splits import inventory, read_split


def main(argv=None):
    parser = argparse.ArgumentParser(description="整趟行程留出验证：个人画像与统一平均画像")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--index", type=Path)
    parser.add_argument("--dataset-id", default="DriveDNA-Sample")
    parser.add_argument("--dataset-revision", default="unverified")
    parser.add_argument("--source-kind", choices=["real", "synthetic_fixture"], default="real")
    parser.add_argument("--speed-unit", choices=["m/s", "km/h"], default="m/s")
    parser.add_argument("--time-unit", choices=["s", "ms"], default="s")
    parser.add_argument("--distance-unit", choices=["m", "cm"], default="m")
    parser.add_argument("--gap-threshold-s", type=float, default=0.5)
    parser.add_argument("--min-headway-speed-mps", type=float, default=1.0)
    parser.add_argument("--holdout-trips", type=int)
    parser.add_argument("--min-metric-samples", type=int)
    parser.add_argument("--regular-accel-max-mps2", type=float)
    parser.add_argument("--regular-decel-max-mps2", type=float)
    parser.add_argument("--matching", choices=["vehicle_context", "pooled"])
    parser.add_argument("--split-manifest", type=Path, help="复用已冻结划分，要求文件/单位/配置一致")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("outputs/evaluation"))
    args = parser.parse_args(argv)
    try:
        if args.demo:
            if args.gap_threshold_s != 0.5 or args.min_headway_speed_mps != 1.0 or (args.speed_unit, args.time_unit, args.distance_unit) != ("m/s", "s", "m"):
                parser.error("专用合成夹具使用固定单位与特征规则；需要自定义导入时请使用 --index。")
            drives = load_evaluation_demo()
        else:
            options = {key: getattr(args, key) for key in ("dataset_id", "dataset_revision", "source_kind", "speed_unit", "time_unit", "distance_unit", "gap_threshold_s", "min_headway_speed_mps")}
            drives = load_evaluation_index(args.index, **options)
        split = read_split(args.split_manifest) if args.split_manifest else None
        values = dict(split["config"]) if split else EvaluationConfig().to_dict()
        for key in EvaluationConfig.__dataclass_fields__:
            if getattr(args, key) is not None:
                values[key] = getattr(args, key)
        config = EvaluationConfig(**values)
        if args.inventory_only:
            data = inventory(drives, config)
            args.output.mkdir(parents=True, exist_ok=True)
            path = args.output / "inventory.json"
            path.write_text(json_text(data) + "\n", encoding="utf-8")
            print(f"数据盘点：{path.resolve()}")
        else:
            report = evaluate(drives, config, split_manifest=split)
            artifacts = export_report(report, args.output)
            data = report["inventory"]
            print(f"评估状态：{report['status']}；留出行程：{len(report['trip_results'])}")
            print(f"报告：{artifacts['report.md']}")
            print(f"重放划分：{artifacts['split_manifest.json']}")
        for user in data["users"]:
            print(f"  {user['dataset_id']} / {user['driver_id']}: {user['independent_trips']} 趟，{user['valid_human_seconds']:.2f} 有效人工秒，可跨行程验证={user['cross_trip_candidate']}")
        print("真实数据结论：待验证。测试夹具仅验证程序；各单位分别报告改善、持平或退化。")
        return 0
    except (DataValidationError, OSError, KeyError, TypeError, ValueError) as exc:
        print(f"评估失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
