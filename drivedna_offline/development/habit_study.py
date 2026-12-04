"""Explicit offline training/validation CLI; no test-label or activation command."""
import argparse
from collections import Counter
import html
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd

from drivedna_offline.prediction.common import (ROOT, digest, file_digest, load_sealed,
    read_json, require_inside, seal, utc_now, versions, write_json)
from drivedna_offline.round8.common import verify_files
from .habit import choose, evaluate, fit, predict, validate_events


CONFIG = ROOT / "configs/habit_model.json"


def load_inputs(config):
    audit_path = require_inside(ROOT / config["source_audit"])
    audit = read_json(audit_path / "audit.json")
    if audit["status"] != "passed" or audit["source_kind"] != "real_driving" or audit["test_trips_content_read"] != 0:
        raise ValueError("Source audit has no eligible development evidence")
    verify_files(audit_path, audit["artifacts"])
    source_config = read_json(audit_path / "config.json")
    source = require_inside(ROOT / source_config["source_run"])
    if file_digest(source / "preparation.json") != audit["source_preparation_hash"]:
        raise ValueError("Original preparation changed")
    splits = load_sealed(audit_path / "frozen_splits.json")
    if digest(splits) != audit["split_hash"]:
        raise ValueError("Frozen assignments changed")
    quality = read_json(audit_path / "data_quality.json")
    roles = {a["trip_key"]: a for a in splits["assignments"]}
    # Only train/validation contents are read. Test hashes remain metadata only.
    for row in quality:
        assignment = roles[row["trip_key"]]
        if any(row[k] != assignment[k] for k in ("role", "sha256", "dataset_id", "driver_id", "vehicle_id")):
            raise ValueError("Quality inventory disagrees with frozen roles")
        if row["role"] == "test":
            if row["content_read"]:
                raise ValueError("Source audit opened test content")
            continue
        if file_digest(require_inside(Path(row["source_ref"]))) != row["sha256"]:
            raise ValueError("Development source checksum changed")
    events = read_json(audit_path / "events.json")
    validate_events(events, splits["assignments"])
    return events, splits, {"audit_path": str(audit_path), "audit_sha256": file_digest(audit_path / "audit.json"),
        "event_sha256": file_digest(audit_path / "events.json"), "source_preparation_sha256": audit["source_preparation_hash"],
        "frozen_split_sha256": file_digest(audit_path / "frozen_splits.json"), "source_kind": "real_driving",
        "test_content_reads": 0, "roles": dict(Counter(a["role"] for a in splits["assignments"]))}


def diagnose_control_archives():
    """Exploratory re-reading of known CARLA logs, never used to train the model."""
    roots = [ROOT / "reports/round10" / name for name in (
        "20261112T222924.374979Z_91b913837c", "20261113T045325.510619Z_fd88d1ef0d")]
    results = []
    for root in roots:
        for path in sorted((root / "runs").glob("*/steps.csv")):
            frame = pd.read_csv(path)
            valid = frame.quality.eq("valid") & frame.jerk_mps3.notna()
            spikes = valid & frame.jerk_mps3.abs().gt(100)
            peak = frame.jerk_mps3.abs().idxmax() if valid.any() else None
            if peak is None:
                continue
            previous_brake = frame.brake.shift(1).gt(0)
            resumed_throttle = frame.throttle.gt(.1) & previous_brake & frame.reference_acceleration_mps2.lt(-.1)
            phases = np.select([frame.target_speed_mps.le(.01), frame.reference_acceleration_mps2.lt(-.1),
                frame.reference_acceleration_mps2.gt(.1)], ["stop_hold", "planned_deceleration", "acceleration"], default="other")
            phase_stats = []
            for phase in sorted(set(phases)):
                mask = valid & (phases == phase)
                values = frame.loc[mask, "jerk_mps3"].abs()
                phase_stats.append({"phase": phase, "frames": int(mask.sum()),
                    "jerk_p95_mps3": float(values.quantile(.95)) if len(values) else None,
                    "jerk_max_mps3": float(values.max()) if len(values) else None})
            results.append({"run_id": path.parent.name, "source": str(path), "sha256": file_digest(path),
                "jerk_p95_mps3": float(frame.loc[valid, "jerk_mps3"].abs().quantile(.95)),
                "jerk_max_mps3": float(frame.loc[peak, "jerk_mps3"]),
                "peak_elapsed_s": float(frame.loc[peak, "elapsed_s"]),
                "peak_speed_mps": float(frame.loc[peak, "speed_mps"]),
                "spike_abs_over_100_frames": int(spikes.sum()),
                "spike_max_speed_mps": float(frame.loc[spikes, "speed_mps"].max()) if spikes.any() else None,
                "brake_to_throttle_during_deceleration": int(resumed_throttle.sum()), "phases": phase_stats})
    return {"status": "completed" if results else "not_executed_missing_archives", "new_carla_runs": 0,
        "scope": "previously exposed logs; diagnostic associations do not establish a physical root cause",
        "raw_peaks_retained": True, "diagnostic_threshold_is_acceptance_threshold": False, "runs": results}


def render(report, models_path, folder):
    rows = []
    for name, score in report["results"].items():
        rows.append({"模型": name, "MAE (m/s²)": score["mae_mps2"], "条件组": score["scored_cells"],
            "验证行程": score["independent_trips"], "驾驶员": score["users"]})
    table = pd.DataFrame(rows)
    selection = report["selection"]
    selected = selection["selected"] or "无候选达到开发门槛"
    text = f"""# 驾驶习惯模型增强：开发验证

运行：`{report['run_id']}`。真实数据统计模型训练完成；选择结果：**{selected}**。
本模型估计常规加减速事件的典型幅度，单位 m/s²，不是未来车速预测或车辆控制器。

- 仅使用冻结训练／验证事件；独立测试内容读取 0，测试评价未执行。
- 按数据来源、车型、速度区间、加／减速分组；同驾驶员训练行程等权，群体先驾驶员等权。
- 候选按独立训练行程数向同车型群体均值收缩；训练行程不足、时长不足或跨行程不稳定时回退。
- 输出观测值、估计值、个人权重、支持行程和回退原因。行程最小／最大值不是置信区间。
- 小网格仅由验证集选取；验证已多次查看，结果只能作为开发证据。新模型没有替换 SQLite 画像或驾驶策略。
- 比较方法使用完全相同的条件组；详情保留排除项、每用户和每行程误差，不把事件数量当作独立用户数量。
- 完整行程覆盖见 `trip_coverage.json`；没有合格事件的行程仍保留状态，不计为有效评价行程。

模型／配置：`{models_path}`。逐组结果 `comparison.csv`；完整证据 `evaluation.json`；旧控制问题诊断 `control_diagnostics.json`。

当前仍需先修复低速起停的实际控制尖峰，再做参数响应校准。历史日志诊断不代表新控制器实跑通过。
跟车、个人弯道、真实地理情境和用户满意度均未验证；本模型不能据此启用这些能力。
"""
    (folder / "report.md").write_text(text, encoding="utf-8")
    details = []
    for name, result in report["results"].items():
        details.append(f"<h2>{html.escape(name)}</h2>"+pd.DataFrame([
            {"行程": r["trip_key"], "车型": r["vehicle_id"], "动作": r["maneuver"], "速度区间 m/s": str(r["speed_band_mps"]),
             "事件数": r["event_count"], "有效秒数": r["support_seconds"], "实际 m/s²": r["observed_mps2"],
             "估计 m/s²": r["prediction"]["value_mps2"], "绝对误差 m/s²": r["absolute_error_mps2"],
             "原因": r["exclusion_reason"] or r["prediction"]["reason"]} for r in result["rows"]]).to_html(index=False, escape=True))
    document = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>驾驶习惯模型开发报告</title>'
    document += '<style>body{font:16px sans-serif;margin:32px;line-height:1.5}table{border-collapse:collapse;font-size:13px}th,td{padding:6px;border:1px solid #ddd}pre{white-space:pre-wrap}</style>'
    document += '<h1>驾驶习惯模型增强</h1><pre>'+html.escape(text)+'</pre>'+table.to_html(index=False, escape=True)+''.join(details)+'</html>'
    (folder / "report.html").write_text(document, encoding="utf-8")


def run(config_path=CONFIG):
    config = read_json(config_path)
    if config["protocol"] != "conditional-habit-development-v1" or config["allowed_roles"] != ["train", "validation"]:
        raise ValueError("Only offline development roles are supported")
    strengths = config["prior_strengths"]
    if not 1 <= len(strengths) <= 4 or len(set(strengths)) != len(strengths) or any(not np.isfinite(x) or x <= 0 for x in strengths):
        raise ValueError("Require a small predeclared positive grid")
    if config["minimum_personal_trips"] < 2 or config["minimum_events_per_trip"] < 3 or config["minimum_personal_seconds"] < 30:
        raise ValueError("Insufficient evidence requirements")
    run_id = utc_now().replace(":", "").replace("-", "").replace("+0000", "Z")+"_"+uuid4().hex[:8]
    model_folder, folder = ROOT / "models/habit_development" / run_id, ROOT / "reports/habit_development" / run_id
    model_folder.mkdir(parents=True, exist_ok=False)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(model_folder / "config.json", seal(config))
    manifest = {"run_id": run_id, "status": "running", "created_at_utc": utc_now(), "config_hash": digest(config),
        "sources": {str(p.relative_to(ROOT)): file_digest(p) for p in (Path(__file__), Path(__file__).with_name("habit.py"))},
        "dependencies": versions(), "test_content_reads": 0, "new_carla_runs": 0, "strategy_activation": "not_requested"}
    write_json(folder / "manifest.json", manifest)
    try:
        events, splits, provenance = load_inputs(config)
        event_counts = Counter(e["trip_key"] for e in events)
        coverage = [{**r, "events": event_counts[r["trip_key"]] if r["role"] != "test" else None,
            "status": "locked_test_not_read" if r["role"] == "test" else
                "available_events" if event_counts[r["trip_key"]] else "no_eligible_regular_events"}
            for r in splits["assignments"]]
        write_json(folder / "trip_coverage.json", coverage)
        write_json(model_folder / "sources.json", provenance)
        write_json(model_folder / "frozen_splits.json", splits)
        training = [e for e in events if e["role"] == "train"]
        validation = [e for e in events if e["role"] == "validation"]
        original = fit(training, config, 0.)
        models = {"personal_unshrunk": original}
        results = {"same_vehicle_population": evaluate(original, validation, population_only=True),
                   "personal_unshrunk": evaluate(original, validation)}
        for strength in strengths:
            name = "partial_pool_"+format(strength, "g")
            models[name] = fit(training, config, strength)
            results[name] = evaluate(models[name], validation)
        verification = []
        for name, model in models.items():
            path = model_folder / (name+".json")
            write_json(path, model)
            restored = load_sealed(path)
            equal = all(predict(model, row) == predict(restored, row) for row in results[name]["rows"])
            if not equal:
                raise RuntimeError("Reload changed predictions")
            verification.append({"model": name, "reload_identical": equal, "sha256": file_digest(path)})
        report = {"run_id": run_id, "source_kind": "real_driving", "training_status": "completed",
            "selection": choose(results, config), "results": results, "provenance": provenance,
            "events": dict(Counter(e["role"] for e in events)), "model_reload": verification,
            "trip_coverage": coverage,
            "independent_test": "not_executed", "simulation": "not_executed", "activation": "not_requested"}
        write_json(folder / "evaluation.json", report)
        write_json(folder / "control_diagnostics.json", diagnose_control_archives())
        flattened = []
        for name, result in results.items():
            for row in result["rows"]:
                flattened.append({"method": name, **{k: v for k, v in row.items() if k != "prediction"}, **row["prediction"]})
        pd.DataFrame(flattened).to_csv(folder / "comparison.csv", index=False, encoding="utf-8")
        write_json(model_folder / "selection.json", seal(report["selection"]))
        render(report, model_folder, folder)
        manifest.update(status="completed", model_directory=str(model_folder), source=provenance,
            model_artifacts={p.name: file_digest(p) for p in model_folder.iterdir()},
            report_artifacts={p.name: file_digest(p) for p in folder.iterdir() if p.name != "manifest.json"})
    except Exception as exc:
        manifest.update(status="failed", error=repr(exc))
        raise
    finally:
        manifest["finished_at_utc"] = utc_now()
        write_json(folder / "manifest.json", manifest)
        print(folder, flush=True)
    print(json.dumps({"selection": report["selection"], "scores": {n: r["mae_mps2"] for n, r in results.items()}}, ensure_ascii=False), flush=True)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
