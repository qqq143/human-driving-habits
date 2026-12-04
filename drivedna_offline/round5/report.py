"""Read frozen studies, unlock held-out statistics, and export complete reports."""
from collections import defaultdict
import csv
import html
import os
from pathlib import Path

from drivedna_offline.simulation.report import load_run
from .common import ROOT, digest, file_digest, load_sealed, read_json, seal, utc_now, verify_sources, write_json
from .data import load_entry, regular_profile
from .metrics import compare_pair, simulation_statistics


def evaluate_test(study, frozen, manifest, split):
    path = study / "independent_test.json"
    if path.exists():
        result = load_sealed(path)
        if result["frozen_study_hash"] != frozen["content_hash"]:
            raise ValueError("Test result belongs to a different frozen model")
        return result
    test_ids = split["assignments"]["test"]
    entries = [e for e in manifest["entries"] if e["session_id"] in test_ids]
    drives = [load_entry(e, frozen["protocol"]) for e in entries]
    profile = regular_profile(drives, frozen["protocol"])["drivers"][0]
    result = seal({"frozen_study_hash": frozen["content_hash"], "opened_after_freeze_at_utc": utc_now(),
        "freeze_time_utc": frozen["frozen_at_utc"], "session_ids": test_ids,
        "statistics": profile["observed_statistics"], "evidence": profile["evidence"],
        "road_type": "unknown", "location": "unknown", "source_vehicle": frozen["protocol"]["source_vehicle"],
        "used_to_fit_profile_or_mapping": False})
    write_json(path, result)
    return result


def plot_pair(default, personalized, destination):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for mode, item, color in (("Default", default, "#64849a"), ("Personalized", personalized, "#db762f")):
        rows = item["rows"]
        if not rows:
            continue
        axes[0, 0].plot([r["x_m"] for r in rows], [r["y_m"] for r in rows], label=mode, color=color)
        for ax, key, unit in ((axes[0, 1], "speed_mps", "Speed (m/s)"), (axes[1, 0], "acceleration_mps2", "Acceleration (m/s2)"), (axes[1, 1], "jerk_mps3", "Jerk (m/s3)")):
            ax.plot([r["elapsed_s"] for r in rows], [r[key] for r in rows], label=mode, color=color, alpha=0.8)
            ax.set(xlabel="Episode simulation time (s)", ylabel=unit)
            ax.grid(alpha=0.2)
    route = default["route"] or personalized["route"]
    if route:
        axes[0, 0].plot([r["x"] for r in route["points"]], [r["y"] for r in route["points"]], "k--", label="Frozen route", linewidth=0.7)
    axes[0, 0].set(xlabel="World X (m)", ylabel="World Y (m)")
    axes[0, 0].set_aspect("equal", adjustable="datalim")
    for ax in axes.flat:
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend()
    fig.suptitle(default["report"]["pair_id"] + " / simulation ground truth / native 0.05 s derivatives")
    fig.savefig(destination, format="svg")
    plt.close(fig)


def _table(rows, columns):
    result = "<table><thead><tr>" + "".join("<th>" + html.escape(label) + "</th>" for _, label in columns) + "</tr></thead><tbody>"
    for row in rows:
        result += "<tr>"
        for key, _ in columns:
            value = row.get(key)
            value = "缺失／不适用" if value is None else (str(round(value, 6)) if isinstance(value, float) else str(value))
            result += "<td>" + html.escape(value) + "</td>"
        result += "</tr>"
    return result + "</tbody></table>"


def create_report(path):
    study = Path(path).resolve()
    frozen = load_sealed(study / "frozen_study.json")
    verify_sources(frozen["software_sources"])
    manifest, split = load_sealed(study / "source_manifest.json"), load_sealed(study / "split_manifest.json")
    candidate = load_sealed(study / "candidate_profile.json")
    mapping = load_sealed(study / "parameter_mapping.json")
    for actual, key in ((manifest, "source_manifest_hash"), (split, "split_hash"), (candidate, "candidate_profile_hash"), (mapping, "mapping_hash")):
        if actual["content_hash"] != frozen[key]:
            raise ValueError("Study artifact does not match freeze: " + key)
    if file_digest(manifest["index_path"]) != manifest["index_sha256"]:
        raise ValueError("Source index changed after freezing")
    for entry in manifest["entries"]:
        if file_digest(entry["actual_path"]) != entry["sha256"]:
            raise ValueError("Raw source file changed after freezing: " + entry["session_id"])
    # All preprocessing, mapping, source and code hashes are checked first.
    test = evaluate_test(study, frozen, manifest, split)
    quality = read_json(study / "quality_report.json")
    runs, pairs, plots, pair_csv = [], [], [], []
    for suite_path in sorted((study / "simulation").glob("*/suite.json")):
        suite = read_json(suite_path)
        if suite["manifest_hash"] != digest({k: v for k, v in suite.items() if k != "manifest_hash"}):
            raise ValueError("Simulation manifest was modified")
        if suite["study_context"]["frozen_hash"] != frozen["content_hash"]:
            raise ValueError("Simulation does not use this frozen profile")
        grouped = defaultdict(dict)
        for plan in suite["plans"]:
            report_path = suite_path.parent / "runs" / plan["run_id"] / "report.json"
            report, rows, route = load_run(report_path)
            comparison = simulation_statistics(rows, frozen["protocol"], suite["config"]["fixed_delta_seconds"])
            item = {"report": report, "rows": rows, "route": route, "comparison": comparison}
            grouped[plan["pair_id"]][plan["mode"]] = item
            runs.append({"suite_id": suite["suite_id"], "run_id": plan["run_id"], "pair_id": plan["pair_id"],
                "scenario": plan["scenario"], "repeat": plan["repeat"], "mode": plan["mode"], "status": report["status"],
                "end_reason": report.get("end_reason"), "error": report.get("error"), "failed_checks": report.get("failed_checks", []),
                "metrics": report.get("metrics", {}), "runtime_wall_seconds": report.get("runtime_wall_seconds"),
                "cleanup": report.get("cleanup"), "report_path": str(report_path),
                "comparison": comparison, "emergency_steps": sum(bool(r.get("emergency_reason")) for r in rows)})
        for pair_id, items in grouped.items():
            pair = compare_pair(items["default"], items["personalized"], test["statistics"], frozen["protocol"])
            pair["suite_id"] = suite["suite_id"]
            pairs.append(pair)
            for metric in pair["metrics"]:
                pair_csv.append(dict(metric, suite_id=suite["suite_id"], pair_id=pair_id, scenario=pair["scenario"], repeat=pair["repeat"]))
            plot_file = study / "figures" / (suite["suite_id"] + "_" + pair_id + ".svg")
            plot_file.parent.mkdir(parents=True, exist_ok=True)
            plot_pair(items["default"], items["personalized"], plot_file)
            plots.append((pair, plot_file))
    counts = {state: sum(r["status"] == state for r in runs) for state in ("passed", "failed", "not_executed", "running")}
    changed = [p for p in pairs if any(m["behavior_changed"] for m in p["metrics"])]
    result = seal({"study_id": frozen["study_id"], "source_kind": frozen["source_kind"], "frozen_study_hash": frozen["content_hash"], "generated_at_utc": utc_now(),
        "data_qualification": {"status": "qualified" if all(q["status"] == "qualified" for q in quality) else "not_qualified", "trips": quality},
        "source_manifest": manifest, "split": split, "parameter_mapping": mapping, "sqlite_candidate": frozen["sqlite_candidate"],
        "baseline_preflight": frozen["baseline_preflight"],
        "independent_test": test, "runs": runs, "pairs": pairs, "simulation_counts": counts,
        "planned_minimum_runs": 18, "simulation_execution": "not_executed" if not runs or all(r["status"] == "not_executed" for r in runs) else "executed",
        "behavior_effect": {"changed_pairs": len(changed), "evaluated_pairs": sum(p["comparable_simulation_conditions"] for p in pairs)},
        "independent_test_conclusion": "pending_validation",
        "limitations": ["真实来源是 Tesla Model X，仿真是 Model 3，跨车型迁移尚未验证。",
            "真实道路类型、地点、天气与事件条件为 unknown；独立测试误差仅为探索性数值，不构成匹配条件下的改善结论。",
            "仅一位驾驶员；没有多人个性化或乘坐满意度结论。",
            "加减速采用 (0,3] m/s² 幅值代理，不是经标注的正常事件。",
            "jerk 参数控制参考速度计划；实际车辆 jerk 仍受 PID、物理和停车覆盖影响。",
            "训练及测试 10 Hz；仿真原日志 20 Hz，对照统计固定抽取每第二帧到 10 Hz，无学习或插值。",
            "上游下载提交未知；本地原文件和索引 SHA-256 已固定，单位按已声明的 openpilot SI 信号约定。"]})
    write_json(study / "report.json", result)
    if pair_csv:
        with (study / "comparisons.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(pair_csv[0]))
            writer.writeheader()
            writer.writerows(pair_csv)
    headings = [("scenario", "场景"), ("repeat", "次数"), ("mode", "模式"), ("status", "状态"),
                ("route_completion", "完成率"), ("lateral_max_abs_m", "最大横向误差 m"),
                ("stop_position_error_m", "停车误差 m"), ("collision_event_count", "碰撞事件"),
                ("runtime_simulation_s", "仿真时长 s"), ("jerk_p95_abs_mps3", "原始 jerk P95 m/s³"), ("end_reason", "结束原因")]
    rows = [dict(r, **r["metrics"]) for r in runs]
    document = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>第五轮个性化驾驶对照</title><style>body{font:15px system-ui;max-width:1280px;margin:24px auto;padding:16px;color:#203640}table{border-collapse:collapse;width:100%;margin:16px 0;font-size:13px}td,th{border:1px solid #cbd7dc;padding:8px;text-align:left}th{background:#e7f1f4}section{margin:26px 0;padding:20px;border:1px solid #cbd7dc}svg{width:100%;height:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>'
    document += '<h1>第五轮：Model X 数据 → Model 3 仿真</h1><p>使用仿真真值；固定训练／验证／独立测试；仅一名驾驶员。</p>'
    if frozen["source_kind"] != "real":
        document += '<p><strong>合成测试夹具，不能当作真实数据或实际 CARLA 实跑验收。</strong></p>'
    document += '<p>实验 ' + html.escape(frozen["study_id"]) + '；运行计数 ' + html.escape(str(counts)) + '</p>'
    document += '<h2>数据与隔离</h2>' + _table(quality, [("session_id", "行程"), ("status", "验收"), ("total_rows", "总采样"), ("valid_rows", "人工有效采样"), ("valid_seconds", "人工有效秒"), ("segment_count", "片段数"), ("negative_speed_excluded_rows", "负速排除")])
    document += '<pre>' + html.escape(str(split["assignments"])) + '</pre><p>原始字节校验和见 source_manifest.json；索引其余车型不属于缺失。独立测试在 frozen_study.json 冻结后打开。</p>'
    document += '<h2>统计值到参考计划参数</h2>' + _table(mapping["decisions"], [("parameter", "参数"), ("training_statistic", "训练统计"), ("unit", "单位"), ("training_samples", "样本数"), ("validation_statistic", "验证统计"), ("bounds", "约束"), ("target", "目标值"), ("clipped", "裁剪"), ("fallback_reason", "回退原因")])
    document += '<p>弯道映射未启用：' + html.escape(mapping["cornering"]["reason"]) + ' 跟车时距未启用：' + html.escape(mapping["following"]["reason"]) + '</p>'
    document += '<h2>全部运行，包括失败和未执行</h2>' + _table(rows, headings)
    for pair, figure in plots:
        document += '<section><h2>' + html.escape(pair["suite_id"] + ' / ' + pair["pair_id"]) + '</h2>'
        document += '<p>成对条件核对：' + html.escape(str(pair["comparable_simulation_conditions"])) + '；独立测试可比性：待验证（车型／道路条件未匹配）。</p>'
        svg = figure.read_text(encoding="utf-8")
        document += svg[svg.index('<svg'):]
        document += _table(pair["metrics"], [("metric", "指标"), ("statistic", "统计量"), ("unit", "单位"), ("default", "默认"), ("personalized", "个性化"), ("independent_test", "独立测试"), ("personalized_minus_default", "个性化−默认"), ("behavior_changed", "行为改变"), ("exploratory_direction", "未匹配探索性方向")])
        document += '</section>'
    document += '<h2>结论边界</h2><ul>' + ''.join('<li>' + html.escape(x) + '</li>' for x in result["limitations"]) + '</ul></html>'
    (study / "report.html").write_text(document, encoding="utf-8")
    lines = ["# 第五轮真实数据与个性化仿真对照", "", "使用仿真真值；Model X 真实来源 → Model 3 仿真。", "",
             "实验：`" + frozen["study_id"] + "`", "", "划分：`" + str(split["assignments"]) + "`", "",
             "运行计数：`" + str(counts) + "`；条件可比配对数：" + str(result["behavior_effect"]["evaluated_pairs"]) + "；行为统计发生变化的配对数：" + str(len(changed)), "",
             "独立测试特征更接近的结论：**待验证**。车型与道路场景条件不匹配；探索性误差见 comparisons.csv。", "",
             "完整逐次曲线、参数与质量：打开同目录 report.html；原始报告与清理结果见 simulation/。", "",
             "| 场景 | 次数 | 模式 | 状态 | 完成率 | 停车误差 m | 碰撞数 | 仿真秒 |", "|---|---:|---|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(k)) if r.get(k) is not None else "缺失／不适用" for k in ("scenario", "repeat", "mode", "status", "route_completion", "stop_position_error_m", "collision_event_count", "runtime_simulation_s")) + " |")
    lines += ["", *["- " + x for x in result["limitations"]]]
    (study / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return study / "report.html"
