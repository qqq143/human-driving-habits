"""Read-only report renderer; no fitting, inference, SQLite writes or simulation."""
from html import escape
import json
from pathlib import Path
from drivedna_offline.simulation.common import ROOT, read_json, file_digest


def load_report(folder):
    folder = Path(folder).resolve()
    folder.relative_to((ROOT/"reports/personal_driving").resolve())
    manifest = read_json(folder/"manifest.json")
    if manifest["status"] == "running":
        raise ValueError("该归档仍在运行，尚未生成完整结果。")
    for name, checksum in manifest["artifacts"].items():
        p = (ROOT/name).resolve(); p.relative_to(ROOT.resolve())
        if file_digest(p) != checksum:
            raise ValueError("Archive artifact changed: "+name)
    return manifest


def render_report(folder):
    folder = Path(folder)
    m = load_report(folder)
    body = ["<h1>个人驾驶路线 v2：实际开发结果</h1>",
        "<p>原始数据、旧模型、冻结测试及 SQLite 历史保持独立。新算法通过工程测试不等于驾驶验证通过。</p>"]
    labels = [("status", "离线执行"), ("training_anchors", "训练锚点"), ("validation_anchors", "验证锚点"),
        ("plant_status", "车辆响应辨识门槛"), ("carla_new_runs", "新增 CARLA 实跑"), ("carla_reason", "实跑状态依据"),
        ("idm", "跟车 IDM"), ("irl", "MaxEnt IRL")]
    body.append("<ul>"+"".join("<li>"+escape(label)+"："+escape(str(m.get(key, "未执行")))+"</li>" for key, label in labels)+"</ul>")
    if m.get("error"):
        body.append("<pre>"+escape(m["error"])+"</pre>")
    if (folder/"style_comparison.json").exists():
        cells = read_json(folder/"style_comparison.json")["cells"]
        body.append("<h2>逐行程、逐速度／动作条件结果</h2><p>MAE 单位 m/s²；两组使用同一验证锚点；零差异可能来自共同回退。此处不代表闭环风格收益。</p><table border=1><tr><th>行程</th><th>动作</th><th>速度 m/s</th><th>样本</th><th>个人 MAE</th><th>统一 MAE</th></tr>")
        for row in cells:
            values = [row["trip_key"], row["action"], row["speed_band_mps"], row["samples"],
                row["quantile_median_mae"].get("personal"), row["quantile_median_mae"].get("uniform")]
            body.append("<tr>"+"".join("<td>"+escape(str(round(v, 6) if isinstance(v, float) else v))+"</td>" for v in values)+"</tr>")
        body.append("</table>")
    for name, title in [("signal_quality.json", "信号与有效更新率"), ("style_comparison.json", "逐行程条件对照"),
                        ("telemetry_diagnostics.json", "历史真实仿真多通道诊断"), ("forecast_gate.json", "预测多维退化审查")]:
        path = folder/name
        if path.exists():
            content = read_json(path)
            body.append("<details><summary>"+escape(title)+"</summary><pre>"+escape(json.dumps(content, ensure_ascii=False, indent=2))+"</pre></details>")
    body.append("<p>条件分位数范围不是置信区间。公开数据未包含驾驶员认可反馈；道路和区域保持 unknown。新增控制未通过前不能启用个人策略。</p>")
    html = '<!doctype html><html lang="zh"><meta charset="utf-8"><title>个人驾驶开发</title><style>body{font:16px system-ui;margin:32px;max-width:1200px}pre{white-space:pre-wrap}summary{cursor:pointer;padding:12px}</style>'+"\n".join(body)+"</html>"
    (folder/"report.html").write_text(html, encoding="utf-8")

