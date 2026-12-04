"""Standalone read-only reports for pooled local experiments."""
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from drivedna_offline.round8.common import file_digest, load_sealed, read_json, seal, verify_files, write_json

LIMITATIONS = [
    "车型只保留作来源信息：不按车型筛选、划分、建模或路由；道路与区域为 unknown，混合工况的差异不能归因于个人偏好。",
    "仅完整训练行程拟合画像、预处理器和系数；驾驶员等权训练。验证集用于报告，没有重新搜索超参数。",
    "原验证集已参与过开发。独立测试本次未执行；测试源文件只作固定质量与重复检查，没有生成预测窗口或用于拟合、评分。",
    "重叠窗口不等于独立行程。新增数据是否增加驾驶员覆盖，以实际来源身份为准。",
    "未修改 SQLite 查看／活动版本、旧模型或影子模型；未运行 CARLA。习惯统计接近与预测改善不等于控制改善或驾驶员认可。",
]


def habit_table(result):
    rows = []
    for model, values in result["results"].items():
        for r in values:
            row = {k: r[k] for k in ("trip_key", "driver_id", "cohort", "metric", "unit", "personal_value",
                "unified_value", "holdout_value", "personal_absolute_error", "unified_absolute_error", "outcome")}
            row.update(model=model, reasons="; ".join(r["reasons"]),
                training_samples=r["personal_evidence"]["n"] if r["personal_evidence"] else 0,
                validation_samples=r["holdout_evidence"]["n"])
            rows.append(row)
    return pd.DataFrame(rows)


def render(folder):
    from .pipeline import REPORTS
    folder = Path(folder)
    result = load_sealed(folder/"evaluation.json")
    verify_files(folder, result["artifacts"])
    prep = load_sealed(folder/"preparation.json")
    processed = Path(prep["processed_folder"])
    manifest = load_sealed(processed/"manifest.json")
    split = load_sealed(processed/"splits.json")
    out = REPORTS/result["run_id"]
    out.mkdir(parents=True, exist_ok=False)
    summary = {k: v for k, v in result.items() if k not in ("artifacts", "content_hash")}
    summary.update(model_directory=str(folder), processed_directory=str(processed), limitations=LIMITATIONS)
    write_json(out/"summary.json", summary)
    inventory = pd.DataFrame([{k: e.get(k) for k in ("trip_key", "driver_id", "vehicle_id", "status", "reason",
        "actual_path", "sha256", "valid_human_seconds")} for e in manifest["entries"]])
    inventory.to_csv(out/"inventory.csv", index=False, encoding="utf-8")
    pd.DataFrame(split["assignments"]).to_csv(out/"splits.csv", index=False, encoding="utf-8")
    write_json(out/"path_bindings.json", manifest["path_bindings"])
    write_json(out/"quality.json", [{"trip_key": e["trip_key"], "status": e["status"],
        "quality": e.get("quality"), "reason": e.get("reason")} for e in manifest["entries"]])
    metrics = pd.read_csv(folder/"metrics.csv")
    metrics.to_csv(out/"metrics.csv", index=False, encoding="utf-8")
    habits = habit_table(load_sealed(folder/"habit_comparison.json"))
    habits.to_csv(out/"habit_metrics.csv", index=False, encoding="utf-8")
    cases = read_json(folder/"cases.json")["cases"]
    write_json(out/"cases.json", {"cases": cases})
    style = "<style>body{max-width:1200px;margin:30px auto;padding:0 20px;font:16px/1.6 system-ui}section{margin:24px 0;overflow:auto}table{border-collapse:collapse;font-size:13px}td,th{padding:6px;border:1px solid #ddd}img{max-width:100%}pre{white-space:pre-wrap}</style>"
    header = "<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"+style
    limits = "<ul>"+"".join("<li>"+html.escape(s)+"</li>" for s in LIMITATIONS)+"</ul>"
    selected = metrics[(metrics.scope == "driver_equal") & (metrics.stratum == "all") & (metrics.horizon == "sequence")]
    details = metrics[(metrics.scope.isin(["driver", "trip"])) & (metrics.stratum == "all") & (metrics.horizon == "sequence")]
    verdict = "通过开发门槛" if result["selection"]["status"] == "passed" else "未通过开发门槛"
    body = [header, "<h1>本地数据合并训练</h1><p>真实训练完成；"+verdict+"；独立测试与新增仿真未执行。</p>", limits,
        "<p>固定原验证行程用于增样前后公平比较；新增验证行程单列。完整时距／情境／样本量见 metrics.csv。</p>",
        "<section><h2>驾驶员等权序列误差（m/s）</h2>"+selected.to_html(index=False, float_format=lambda x: f"{x:.6f}")+"</section>",
        "<section><h2>逐用户／行程误差</h2>"+details.to_html(index=False, float_format=lambda x: f"{x:.6f}")+"</section>",
        "<section><h2>合并习惯画像：统计与验证差异</h2><p>不同量纲分别报告，不合成总分；正常加减速是固定幅度阈值代理。</p>"+habits.to_html(index=False, na_rep="缺失")+"</section>",
        "<section><h2>完整行程划分</h2>"+pd.DataFrame(split["assignments"]).drop(columns=["vehicle_id"]).to_html(index=False)+"</section>",
        "<section><h2>数据来源与排除项</h2>"+inventory.to_html(index=False, na_rep="unknown")+"</section>",
        "<section><h2>运行配置与状态</h2><pre>"+html.escape(json.dumps(summary, ensure_ascii=False, indent=2))+"</pre></section>",
        '<p><a href="cases.html">全部固定与最差案例曲线</a> · <a href="metrics.csv">预测指标</a> · <a href="habit_metrics.csv">习惯指标</a> · <a href="quality.json">逐行程质量</a></p></html>']
    (out/"report.html").write_text("\n".join(body), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pieces = [header, "<h1>固定与最差验证案例</h1>", limits]
    for i, case in enumerate(cases):
        s = case["sample"]
        fig, ax = plt.subplots(figsize=(9, 3.6), layout="constrained")
        ax.plot(np.arange(-50, 1)/10, case["history_speed_mps"], label="History", color="gray")
        ax.plot(np.arange(1, 31)/10, case["true_future_speed_mps"], label="Observed future", color="black")
        for method, values in case["predictions_mps"].items():
            ax.plot(np.arange(1, 31)/10, values, label=method)
        ax.axvline(0, color="gray", linestyle="--")
        ax.set(xlabel="Relative time (s)", ylabel="Speed (m/s)", title=f"{s['driver_id']} / {s['trip_id']} / t={s['anchor_s']:.1f}s")
        ax.grid(alpha=.2)
        ax.legend(fontsize=7, ncol=2)
        name = f"case_{i:03d}.svg"
        fig.savefig(out/name)
        plt.close(fig)
        pieces.append("<section><p>"+html.escape(str(s))+"</p><p>"+html.escape(", ".join(case["selection_reasons"]))+f'</p><img src="{name}" alt="Validation forecast curves"></section>')
    (out/"cases.html").write_text("\n".join(pieces)+"</html>", encoding="utf-8")
    write_json(out/"receipt.json", seal({"run_id": result["run_id"], "model_directory": str(folder),
        "evaluation_sha256": file_digest(folder/"evaluation.json"),
        "artifacts": {p.name: file_digest(p) for p in out.iterdir() if p.is_file()}}))
    return out


def load_report(folder):
    folder = Path(folder)
    receipt = load_sealed(folder/"receipt.json")
    verify_files(folder, receipt["artifacts"])
    if file_digest(Path(receipt["model_directory"])/"evaluation.json") != receipt["evaluation_sha256"]:
        raise ValueError("Evaluation receipt changed")
    return read_json(folder/"summary.json")
