"""Human-readable, machine-readable and separately stored evaluation artifacts."""

import csv
from io import StringIO
from pathlib import Path

from drivedna_offline.data.schema import DataValidationError
from drivedna_offline.pipeline import json_text
from .schema import digest

OUTCOMES = {"improved": "改善", "degraded": "退化", "tied": "持平", "not_evaluable": "无法评估"}


def comparison_rows(report):
    rows = []
    for trip in report["trip_results"]:
        for metric in trip["metrics"]:
            p = metric["personal_evidence"] or {}
            b = metric["unified_evidence"] or {}
            rows.append({
                "dataset_id": trip["dataset_id"], "driver_id": trip["driver_id"],
                "original_session_id": trip["original_session_id"], "vehicle_id": trip["vehicle_id"],
                "metric": metric["metric"], "label": metric["label"], "unit": metric["unit"],
                **{field: metric[field] for field in ("personal_value", "unified_value", "holdout_value",
                   "personal_signed_error", "unified_signed_error", "personal_absolute_error",
                   "unified_absolute_error", "absolute_error_gain", "outcome")},
                "personal_n": p.get("n", 0), "unified_n": b.get("n", 0),
                "holdout_n": metric["holdout_evidence"]["n"], "baseline_users": b.get("user_count", 0),
                "reasons": ";".join(metric["reasons"]), "limitations": ";".join(trip["limitations"]),
                "missing_fields": ";".join(trip["missing_fields"]),
                "personal_profile_version": trip["personal_profile_version"],
                "unified_profile_version": trip["unified_profile_version"],
            })
    return rows


def csv_text(report):
    rows = comparison_rows(report)
    stream = StringIO(newline="")
    if rows:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return stream.getvalue()


def _cell(value):
    if value is None:
        return "缺失"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown_report(report):
    lines = ["# 跨行程画像验证报告", "", f"实验 ID：`{report['run_id']}`", "",
             "真实数据结论：**待验证**。" + ("本实验包含明确标注的合成测试夹具。" if report["contains_synthetic_fixture"] else "本报告仅描述本次输入数据。"), "",
             "## 数据与划分", "", "| 来源 / 驾驶员 | 独立行程 | 有效人工秒数 | 可进行跨行程验证 | 车辆 |", "|---|---:|---:|---|---|"]
    for user in report["inventory"]["users"]:
        lines.append("| " + " | ".join(_cell(value) for value in (
            f"{user['dataset_id']} / {user['driver_id']}", user["independent_trips"],
            user["valid_human_seconds"], user["cross_trip_candidate"], ", ".join(user["vehicles"]))) + " |")
    lines += ["", "| 原始行程 [来源, 用户, 行程] | 用途 |", "|---|---|"]
    for item in report["split_manifest"]["assignments"]:
        lines.append(f"| {_cell(item['trip_key'])} | {item['side']} |")
    lines += ["", "## 分用户、分行程结果", "", "| 用户 | 留出行程 | 指标 | 单位 | 个人 | 统一 | 实际 | 个人绝对误差 | 统一绝对误差 | 结果 | 有效样本（个人/统一/留出） |", "|---|---|---|---|---:|---:|---:|---:|---:|---|---|"]
    notes = []
    for row in comparison_rows(report):
        lines.append("| " + " | ".join(_cell(value) for value in (
            f"{row['dataset_id']} / {row['driver_id']}", row["original_session_id"], row["label"], row["unit"],
            row["personal_value"], row["unified_value"], row["holdout_value"],
            row["personal_absolute_error"], row["unified_absolute_error"], OUTCOMES[row["outcome"]],
            f"{row['personal_n']}/{row['unified_n']}/{row['holdout_n']}")) + " |")
        if row["reasons"] or row["limitations"]:
            notes.append(f"- 限制（{_cell(row['driver_id'])} / {_cell(row['original_session_id'])} / {row['metric']}）：{_cell(row['reasons'])} {_cell(row['limitations'])}")
    lines += [""] + notes
    lines += ["", "## 可追溯配置", "", f"算法：`{report['algorithm_version']}`；评估：`{report['evaluation_version']}`。",
              f"冻结画像：`{report['frozen_profiles']['frozen_version']}`。当前 SQLite 画像未参与评估。", "",
              "```json", json_text(report["config"]), "```", "", "## 局限", ""]
    lines.extend(f"- {item}" for item in report["limitations"])
    lines += ["", "详细字段缺失、来源文件哈希、场景、版本和各指标有效时长见 report.json、inventory.json 和 frozen_profiles.json。", ""]
    return "\n".join(lines)


def export_report(report, output_root: str | Path) -> dict:
    """Content-addressed run directory; a repeated run never rewrites different data."""
    expected = digest({key: value for key, value in report.items() if key != "run_id"})
    if report.get("run_id") != expected:
        raise DataValidationError("报告内容与实验 ID 不一致，拒绝导出被修改的报告。")
    target = Path(output_root).resolve() / report["run_id"]
    artifacts = {
        "report.json": json_text(report) + "\n",
        "split_manifest.json": json_text(report["split_manifest"]) + "\n",
        "frozen_profiles.json": json_text(report["frozen_profiles"]) + "\n",
        "inventory.json": json_text(report["inventory"]) + "\n",
        "config.json": json_text(report["config"]) + "\n",
        "comparisons.csv": csv_text(report), "report.md": markdown_report(report),
    }
    target.mkdir(parents=True, exist_ok=True)
    for name, content in artifacts.items():
        path = target / name
        if path.exists() and path.read_text(encoding="utf-8") != content.replace("\r\n", "\n"):
            raise DataValidationError(f"已有实验产物内容不一致，保留原文件：{path}")
    # Publish the aggregate report last; it serves as the completion marker.
    for name in [name for name in artifacts if name != "report.json"] + ["report.json"]:
        path = target / name
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".tmp")
            temporary.write_text(artifacts[name], encoding="utf-8", newline="")
            temporary.replace(path)
    return {name: str(target / name) for name in artifacts}
