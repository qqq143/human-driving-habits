"""Read-only archived-run reports; standalone Matplotlib figures and HTML."""

import argparse
import html
from pathlib import Path

from .common import DEFAULT_OUTPUT, STATUS_LABELS, dumps, file_digest, read_json
from .logging import read_steps


def list_runs(root=DEFAULT_OUTPUT):
    result = []
    for path in sorted(Path(root).glob("*/runs/*/report.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            report = read_json(path)
            report["report_path"] = str(path.resolve())
            result.append(report)
        except (OSError, ValueError, KeyError):
            continue
    return result


def load_run(path):
    path = Path(path)
    report = read_json(path)
    for name, expected in report.get("artifact_sha256", {}).items():
        if name not in {"steps.csv", "events.jsonl", "route.json", "field_schema.json"}:
            raise ValueError("Unexpected artifact filename")
        if file_digest(path.parent / name) != expected:
            raise ValueError("Archived artifact hash mismatch: " + name)
    rows = read_steps(path.parent / "steps.csv") if (path.parent / "steps.csv").exists() else []
    route = read_json(path.parent / "route.json") if (path.parent / "route.json").exists() else None
    if report["status"] == "running":
        report["display_warning"] = "运行尚未结束或进程已中断；最终清理和评价尚未确认，不能视为通过。"
    return report, rows, route


def _format(value):
    if value is None:
        return "缺失"
    return str(round(value, 6) if isinstance(value, float) else value)


def plot_run(report, rows, route, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    trajectory, speed_ax, acc_ax, jerk_ax = axes.flat
    if route:
        trajectory.plot([p["x"] for p in route["points"]], [p["y"] for p in route["points"]], "--", label="Frozen reference")
    trajectory.plot([r["x_m"] for r in rows], [r["y_m"] for r in rows], label="Simulation ground truth")
    trajectory.set(xlabel="World X (m)", ylabel="World Y (m)", title="Trajectory")
    trajectory.set_aspect("equal", adjustable="datalim")
    trajectory.legend()
    elapsed = [r["elapsed_s"] for r in rows]
    for ax, field, label in ((speed_ax, "speed_mps", "Speed (m/s)"),
                             (acc_ax, "acceleration_mps2", "Acceleration (m/s^2)"),
                             (jerk_ax, "jerk_mps3", "Jerk (m/s^3)")):
        # None becomes a gap; a missing derivative is not plotted as zero.
        ax.plot(elapsed, [r[field] for r in rows], linewidth=1.1)
        ax.set(xlabel="Episode simulation time (s)", ylabel=label)
        ax.grid(alpha=0.3)
    speed_ax.plot(elapsed, [r["target_speed_mps"] for r in rows], "--", label="Reference speed")
    speed_ax.legend()
    fig.suptitle("{} / repeat {} / {} / simulation ground truth".format(report["scenario"], report["repeat"], report["status"]))
    fig.savefig(output, format="svg")
    plt.close(fig)


def render_suite(folder):
    folder = Path(folder)
    suite = read_json(folder / "suite.json")
    summary = read_json(folder / "summary.json")
    blocks = []
    for plan in suite["plans"]:
        path = folder / "runs" / plan["run_id"] / "report.json"
        report, rows, route = load_run(path)
        label = html.escape(STATUS_LABELS.get(report["status"], report["status"]))
        blocks.append("<section><h2>{} · 第 {} 次 · {}</h2>".format(html.escape(plan["scenario"]), plan["repeat"], label))
        blocks.append("<p>run_id: <code>{}</code></p>".format(html.escape(plan["run_id"])))
        blocks.append("<p>结束原因：{}；错误：{}</p>".format(html.escape(report.get("end_reason", "")), html.escape(report.get("error") or "无")))
        if rows:
            plot_path = path.parent / "curves.svg"
            plot_run(report, rows, route, plot_path)
            svg = plot_path.read_text(encoding="utf-8")
            blocks.append(svg[svg.index("<svg"):])
        else:
            blocks.append("<p>没有仿真采样，状态为未执行；不生成零值曲线。</p>")
        blocks.append("<pre>{}</pre>".format(html.escape(dumps({k: report.get(k) for k in ("metrics", "failed_checks", "cleanup", "versions")}))))
        blocks.append("</section>")
    document = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>CARLA 默认驾驶基线报告</title>
<style>body{font:16px system-ui,sans-serif;max-width:1180px;margin:30px auto;padding:0 20px;color:#24323c;background:#f5f7f9}section{background:white;padding:24px;margin:24px 0;border:1px solid #d9e1e6;border-radius:10px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;background:#edf2f4;padding:16px}svg{width:100%;height:auto}h1,h2{color:#126965}</style>
<h1>CARLA 默认驾驶基线</h1><p>使用仿真真值。单车、固定路线与默认参数；未加载个人驾驶画像。</p>"""
    if suite.get("source_kind") != "carla_simulation":
        document += "<p><strong>合成测试记录，不是实际 CARLA 实跑证据。</strong></p>"
    document += "<p>实验：{}；阶段：{}；状态：{}</p>".format(html.escape(suite["suite_id"]), html.escape(suite["phase"]), STATUS_LABELS[summary["status"]])
    document += "<h2>各场景重复结果与差异</h2><pre>" + html.escape(dumps(summary["by_scenario"])) + "</pre>"
    document += "".join(blocks)
    document += "<h2>冻结配置</h2><pre>" + html.escape(dumps(suite["config"])) + "</pre>"
    document += "<p>单元测试或合成数据不能代替实际仿真；仅这些归档日志支持本次场景结论。场景通过不证明道路安全或个性化收益。</p></html>"
    destination = folder / "report.html"
    destination.write_text(document, encoding="utf-8")
    return destination


def main(argv=None):
    parser = argparse.ArgumentParser(description="Render archived CARLA runs as offline HTML/SVG; never starts simulation")
    parser.add_argument("--suite", type=Path, required=True, help="Path to suite.json or its directory")
    args = parser.parse_args(argv)
    folder = args.suite if args.suite.is_dir() else args.suite.parent
    print(render_suite(folder).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
