"""Frozen per-pair feedback gates and traceable reports (stdlib runtime gate)."""
import html
import math
from pathlib import Path

from drivedna_offline.simulation.common import digest, dumps, file_digest, read_json, write_json
from drivedna_offline.simulation.metrics import _percentile
from drivedna_offline.simulation.report import load_run


def statistics(rows, route, dt):
    good = [r for r in rows if r.get("quality") != "frame_or_time_gap" and not r.get("emergency_reason")]
    start = [r["acceleration_mps2"] for r in good if 1 <= r["elapsed_s"] <= 5
             and r.get("acceleration_mps2") is not None and r["acceleration_mps2"] > 0]
    decel = [abs(r["jerk_mps3"]) for r in good if r.get("jerk_mps3") is not None
             and r.get("acceleration_mps2") is not None and r["acceleration_mps2"] < -0.1 and r["speed_mps"] > 0.5]
    curve = [r["speed_mps"] for r in good if route and r["elapsed_s"] >= 5
             and 0.2 <= r["route_station_m"] / route["goal_station_m"] <= 0.85]
    return {key: {"value": _percentile(values, q), "n": len(values), "valid_seconds": len(values) * dt, "unit": unit}
            for key, values, q, unit in (("start_acceleration_p90_mps2", start, 0.9, "m/s^2"),
                ("deceleration_jerk_abs_p90_mps3", decel, 0.9, "m/s^3"), ("curve_speed_p50_mps", curve, 0.5, "m/s"))}


def conditions(a, b):
    keys = ("map", "vehicle", "seed", "route_id", "config", "software", "shared_safety", "feedback_context")
    mismatch = [k for k in keys if a.get(k) is None or a.get(k) != b.get(k)]
    for key in ("x_m", "y_m", "z_m", "yaw_deg", "vx_mps", "vy_mps", "vz_mps", "speed_mps"):
        av, bv = a.get("initial_state", {}).get(key), b.get("initial_state", {}).get(key)
        if av is None or bv is None or not math.isclose(av, bv, abs_tol=1e-6, rel_tol=0):
            mismatch.append("initial_state." + key)
    return mismatch


def pair_result(before, after, candidate):
    a, ar, route = before
    b, br, _ = after
    rules = candidate["protocol"]
    dt = candidate["config"]["fixed_delta_seconds"]
    sa, sb = statistics(ar, route, dt), statistics(br, route, dt)
    metric = rules["rules"][candidate["kind"]]["metric"]
    x, y = sa[metric], sb[metric]
    improvement = None if x["value"] is None or y["value"] is None or x["value"] <= 0 else (x["value"] - y["value"]) / x["value"]
    mismatches = conditions(a, b)
    failures = []
    if a["status"] != "passed" or b["status"] != "passed":
        failures.append("functional_or_cleanup_gate")
    if mismatches:
        failures.append("incomparable_conditions")
    if any(r.get("emergency_reason") for r in ar + br):
        failures.append("emergency_override_triggered")
    is_target = a["scenario"] == candidate["scenario"]
    if is_target and (min(x["n"], y["n"]) < rules["minimum_metric_samples"] or improvement is None or improvement < rules["minimum_relative_improvement"]):
        failures.append("requested_metric_not_improved_by_predeclared_threshold")
    ma, mb = a.get("metrics", {}), b.get("metrics", {})
    for field, absolute, ratio in (("runtime_simulation_s", 0, rules["maximum_runtime_ratio"]),
                                  ("lateral_max_abs_m", rules["maximum_lateral_increase_m"], 1),
                                  ("stop_position_error_m", rules["maximum_stop_error_increase_m"], 1)):
        av, bv = ma.get(field), mb.get(field)
        if av is not None and (bv is None or bv > av * ratio + absolute + 1e-6):
            failures.append("regression_" + field)
    if not is_target:
        av, bv = ma.get("jerk_p95_abs_mps3"), mb.get("jerk_p95_abs_mps3")
        if av is not None and (bv is None or bv > av * rules["maximum_other_scene_jerk_ratio"] + 1e-6):
            failures.append("other_scene_jerk_regression")
    return {"pair_id": a.get("pair_id"), "scenario": a["scenario"], "repeat": a["repeat"],
            "before_run_id": a["run_id"], "after_run_id": b["run_id"], "before_status": a["status"], "after_status": b["status"],
            "target_scene": is_target, "target_metric": metric, "relative_improvement": improvement if is_target else None,
            "before_statistics": sa, "after_statistics": sb, "before_metrics": ma, "after_metrics": mb,
            "mismatches": mismatches, "failed_checks": failures, "passed": not failures}


def evaluate(folder):
    """Recompute from actual logs; never reads independent drive_211 or current profile."""
    folder = Path(folder).resolve()
    suite = read_json(folder / "suite.json")
    if suite.get("manifest_hash") != digest({k: v for k, v in suite.items() if k != "manifest_hash"}):
        raise ValueError("Frozen validation manifest mismatch")
    candidate = suite["feedback_candidate"]
    if digest(candidate) != suite["candidate_hash"]:
        raise ValueError("Candidate snapshot mismatch")
    groups, runs, files = {}, [], {"suite.json": file_digest(folder / "suite.json")}
    for plan in suite["plans"]:
        path = folder / "runs" / plan["run_id"] / "report.json"
        report, rows, route = load_run(path)
        if (report["run_id"], report["scenario"], report["repeat"]) != (plan["run_id"], plan["scenario"], plan["repeat"]):
            raise ValueError("Run identity differs from frozen plan")
        if rows and (report.get("feedback_context") != suite["feedback_context"] or
                     report.get("feedback_policy") != suite["feedback_controls"][plan["mode"]]):
            raise ValueError("Actual run used a different preference snapshot")
        groups.setdefault(plan["pair_id"], {})[plan["mode"]] = (report, rows, route)
        runs.append({"run_id": report["run_id"], "mode": plan["mode"], "scenario": report["scenario"],
                     "status": report["status"], "end_reason": report.get("end_reason"), "metrics": report.get("metrics", {}),
                     "error": report.get("error"), "cleanup": report.get("cleanup"), "source_kind": report.get("source_kind")})
        files[str(path.relative_to(folder))] = file_digest(path)
        for name, checksum in report.get("artifact_sha256", {}).items():
            files[str((path.parent / name).relative_to(folder))] = checksum
    rules = candidate["protocol"]
    expected = {(s, r, m) for s in rules["scenarios"] for r in range(1, rules["repeats"] + 1) for m in ("before", "after")}
    actual = {(p["scenario"], p["repeat"], p["mode"]) for p in suite["plans"]}
    if actual != expected or len(suite["plans"]) != len(expected) or len({p["run_id"] for p in suite["plans"]}) != len(expected):
        raise ValueError("Validation must retain all frozen scenario pairs and unique run IDs")
    pairs = [pair_result(g["before"], g["after"], candidate) for g in groups.values()]
    incomplete = any(r["status"] in ("not_executed", "running") for r in runs)
    real = suite["source_kind"] == "carla_simulation" and all(r["source_kind"] == "carla_simulation" for r in runs)
    status = "pending_validation" if incomplete or not real else "passed" if all(p["passed"] for p in pairs) else "failed"
    result = {"evaluation_id": suite["suite_id"], "candidate_id": candidate["candidate_id"], "candidate_hash": suite["candidate_hash"],
              "status": status, "source_kind": suite["source_kind"], "ground_truth": "使用仿真真值", "runs": runs, "pairs": pairs,
              "protocol": rules, "software_sources": suite["feedback_sources"], "artifact_sha256": files,
              "validated_context": {k: suite[k] for k in ("map", "vehicle", "routes", "config", "software")},
              "candidate": candidate, "independent_test_used": False,
              "limitations": ["操作者／演示反馈，不代表公开数据驾驶员本人偏好。", "仅验证所列固定 Model 3 仿真场景；不证明用户满意度或实车安全。",
                              "参考参数平滑不保证实际车辆 jerk；以逐帧日志和冻结门槛判定。", "第五轮独立测试行程不参与本轮规则调整。"]}
    result["content_hash"] = digest(result)
    return result


def verify_receipt(folder):
    folder = Path(folder).resolve()
    result = read_json(folder / "evaluation.json")
    if result.get("content_hash") != digest({k: v for k, v in result.items() if k != "content_hash"}):
        raise ValueError("Evaluation content hash mismatch")
    if result["status"] != "passed" or result["source_kind"] != "carla_simulation":
        raise ValueError("Actual CARLA validation has not passed")
    for name, checksum in result["artifact_sha256"].items():
        path = (folder / name).resolve()
        if folder not in path.parents or file_digest(path) != checksum:
            raise ValueError("Evaluation evidence changed: " + name)
    return result


def render(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = Path(folder).resolve()
    result = evaluate(folder)
    # The receipt is deterministic, independent of rendering time or UI state.
    write_json(folder / "evaluation.json", result)
    labels = {"passed": "通过", "failed": "未通过", "pending_validation": "待验证"}
    blocks = ["<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>反馈偏好验证</title>",
              "<style>body{max-width:1100px;margin:30px auto;font:16px system-ui}pre{white-space:pre-wrap}svg{width:100%}section{border-top:1px solid #aaa;padding:20px}</style>",
              "<h1>第六轮：反馈偏好验证 · " + labels[result["status"]] + "</h1>",
              "<p>使用仿真真值；操作者演示反馈，不代表原驾驶员本人认可。</p>",
              "<pre>" + html.escape(dumps({k: result["candidate"][k] for k in ("candidate_id", "version", "kind", "scope", "provider", "demo_feedback", "changes")})) + "</pre>"]
    for pair in result["pairs"]:
        blocks.append("<section><h2>" + pair["pair_id"] + "</h2><pre>" + html.escape(dumps(pair)) + "</pre>")
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
        for mode in ("before", "after"):
            report, rows, route = load_run(folder / "runs" / pair[mode + "_run_id"] / "report.json")
            if rows:
                axes[0, 0].plot([r["x_m"] for r in rows], [r["y_m"] for r in rows], label=mode)
                for ax, field, unit in ((axes[0, 1], "speed_mps", "m/s"), (axes[1, 0], "acceleration_mps2", "m/s^2"), (axes[1, 1], "jerk_mps3", "m/s^3")):
                    ax.plot([r["elapsed_s"] for r in rows], [r[field] for r in rows], label=mode)
                    ax.set(xlabel="Simulation time (s)", ylabel=unit)
        axes[0, 0].set(xlabel="World X (m)", ylabel="World Y (m)", aspect="equal")
        for ax in axes.flat:
            if ax.lines:
                ax.legend()
            ax.grid(alpha=0.2)
        destination = folder / (pair["pair_id"] + ".svg")
        fig.savefig(destination)
        plt.close(fig)
        svg = destination.read_text(encoding="utf-8")
        blocks.append(svg[svg.index("<svg"): ] + "</section>")
    blocks.append("<pre>" + html.escape(dumps(result["limitations"])) + "</pre></html>")
    (folder / "report.html").write_text("\n".join(blocks), encoding="utf-8")
    (folder / "report.md").write_text("# 反馈验证：" + labels[result["status"]] + "\n\n使用仿真真值；操作者演示反馈，独立测试行程未使用。\n\n```json\n" + dumps(result["pairs"]) + "\n```\n", encoding="utf-8")
    return result
