"""Explicit CLI execution only; Streamlit never imports or invokes this module."""

import argparse
from copy import deepcopy
from pathlib import Path
import sys
from uuid import uuid4

from .common import DEFAULT_CONFIG, DEFAULT_OUTPUT, STATUS_LABELS, digest, load_config, read_json, utc_now, write_json
from .metrics import repeat_summary
from .runner import connect, run_one, software_provenance
from .scenarios import discover_routes
from .session import TickLease


def prepare_suite(config, output, scenarios, repeats, phase, *, plans=None):
    suite_id = utc_now().replace(":", "").replace("-", "").replace("+0000", "Z") + "_" + uuid4().hex[:10]
    suite = {"schema_version": "1.0", "suite_id": suite_id, "created_at_utc": utc_now(),
             "phase": phase, "source_kind": "carla_simulation", "ground_truth": "使用仿真真值",
             "config": deepcopy(config), "config_hash": digest(config), "routes": {},
             "map": None, "vehicle": None, "software": None,
             "plans": deepcopy(plans) if plans is not None else [
                 {"scenario": s, "repeat": n, "run_id": s + "_" + str(n) + "_" + uuid4().hex}
                 for s in scenarios for n in range(1, repeats + 1)]}
    folder = Path(output).resolve() / suite_id
    folder.mkdir(parents=True, exist_ok=False)
    try:
        client, _, versions = connect(config)
        suite["versions"] = versions
        suite["available_maps"] = sorted(client.get_available_maps())
        world = client.get_world()
        suite["map"] = world.get_map().name
        if suite["map"].rsplit("/", 1)[-1] not in {m.rsplit("/", 1)[-1] for m in suite["available_maps"]}:
            raise RuntimeError("Current map was not advertised by the server")
        if config["map"] and config["map"].rsplit("/", 1)[-1] != suite["map"].rsplit("/", 1)[-1]:
            raise RuntimeError("Requested map is not the loaded map; load it explicitly before preparing routes")
        blueprint_ids = {b.id for b in world.get_blueprint_library().filter("vehicle.*")}
        if config["vehicle"] not in blueprint_ids:
            raise RuntimeError("Configured vehicle is absent from the server: " + config["vehicle"])
        suite["vehicle"] = config["vehicle"]
        suite["software"] = software_provenance(config)
        suite["routes"] = discover_routes(world, config)
    except Exception as exc:
        suite["preparation_error"] = str(exc)
    suite["manifest_hash"] = digest(suite)
    write_json(folder / "suite.json", suite)
    for plan in suite["plans"]:
        write_json(folder / "runs" / plan["run_id"] / "report.json", {
            **plan, "suite_id": suite_id, "phase": phase, "source_kind": "carla_simulation",
            "ground_truth": "使用仿真真值", "status": "not_executed", "config": config,
            "map": suite["map"], "vehicle": suite["vehicle"], "metrics": {},
            "end_reason": "preparation_failed" if suite.get("preparation_error") else "scheduled",
            "error": suite.get("preparation_error"),
        })
    summarize_suite(folder)
    return folder, suite


def summarize_suite(folder):
    folder = Path(folder)
    suite = read_json(folder / "suite.json")
    reports = [read_json(folder / "runs" / plan["run_id"] / "report.json") for plan in suite["plans"]]
    summary = {"suite_id": suite["suite_id"], "phase": suite["phase"], "source_kind": "carla_simulation",
               "ground_truth": "使用仿真真值", "manifest_hash": suite["manifest_hash"],
               "runs": [{key: r.get(key) for key in ("run_id", "scenario", "repeat", "status", "end_reason", "metrics", "error", "failed_checks")}
                        for r in reports], "by_scenario": repeat_summary(reports)}
    summary["status"] = "passed" if all(r["status"] == "passed" for r in reports) else (
        "not_executed" if all(r["status"] == "not_executed" for r in reports) else "failed")
    write_json(folder / "summary.json", summary)
    personalized = suite["phase"].startswith(("round5", "round6"))
    lines = ["# CARLA 场景运行汇总" if personalized else "# CARLA 默认驾驶基线", "",
             "使用仿真真值；模式、画像与偏好快照见各次 report.json。" if personalized else "使用仿真真值；本报告不使用个人画像。", "",
             "实验：`" + suite["suite_id"] + "`；阶段：`" + suite["phase"] + "`。", "",
             "| 场景 | 次数 | 状态 | 结束原因 | 完成率 | 最大横向误差 m | 停车误差 m | 碰撞事件 |", "|---|---:|---|---|---:|---:|---:|---:|"]
    for r in reports:
        m = r.get("metrics", {})
        values = [r["scenario"], r["repeat"], STATUS_LABELS.get(r["status"], r["status"]), r.get("end_reason"),
                  m.get("route_completion"), m.get("lateral_max_abs_m"), m.get("stop_position_error_m"), m.get("collision_event_count")]
        lines.append("| " + " | ".join("缺失" if v is None else str(round(v, 6) if isinstance(v, float) else v) for v in values) + " |")
    lines += ["", "逐次配置、阈值、日志、失败原因和清理结果见 runs/<run_id>/report.json；各次差异见 summary.json。", "",
              "图表可在 Streamlit 的“仿真实验”查看，或用主 Python 环境运行 drivedna_offline.simulation.report 导出独立 HTML。", ""]
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def execute_suite(folder, suite, interrupt_after_steps=None):
    expected = digest({k: v for k, v in suite.items() if k != "manifest_hash"})
    if suite["manifest_hash"] != expected:
        raise ValueError("Frozen suite manifest has been modified")
    config = suite["config"]
    with TickLease(config["host"], config["port"]):
        for plan in suite["plans"]:
            run_folder = Path(folder) / "runs" / plan["run_id"]
            if (run_folder / "steps.csv").exists():
                continue
            result = run_one(suite, plan, run_folder, interrupt_after_steps=interrupt_after_steps)
            print(plan["scenario"], plan["repeat"], result["status"], result["end_reason"], flush=True)
            summarize_suite(folder)
            if result.get("interrupted") or result.get("cleanup", {}).get("success") is not True:
                break
    return summarize_suite(folder)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a frozen CARLA default driving baseline")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--scenario", choices=["all", "straight", "stop", "curve"], default="all")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--phase", choices=["baseline", "development", "verification_fault"], default="baseline")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--suite", type=Path, help="Execute remaining runs from an immutable prepared suite.json")
    parser.add_argument("--interrupt-after-steps", type=int, help="Explicit interruption probe; marks the suite verification_fault")
    args = parser.parse_args(argv)
    try:
        if args.suite:
            if args.interrupt_after_steps is not None:
                raise ValueError("Create a separate fault-probe suite instead of altering a frozen suite")
            folder, suite = args.suite.resolve().parent, read_json(args.suite)
        else:
            config = load_config(args.config)
            repeats = args.repeats if args.repeats is not None else config["repeats"]
            if repeats < 1:
                raise ValueError("repeats must be positive")
            config["repeats"] = repeats
            if args.interrupt_after_steps is not None and args.interrupt_after_steps < 1:
                raise ValueError("Interruption probe needs at least one driven step")
            phase = "verification_fault" if args.interrupt_after_steps is not None else args.phase
            scenarios = ["straight", "stop", "curve"] if args.scenario == "all" else [args.scenario]
            folder, suite = prepare_suite(config, args.output, scenarios, repeats, phase)
        print("Suite:", str(folder / "suite.json"), flush=True)
        if args.prepare_only:
            print("Routes frozen; simulation 未执行", flush=True)
            return 2 if suite.get("preparation_error") else 0
        summary = execute_suite(folder, suite, args.interrupt_after_steps)
        print("Summary:", str(folder / "summary.json"), flush=True)
        return 0 if summary["status"] == "passed" else 2
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        print("Simulation command failed:", exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
