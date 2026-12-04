"""Read-only plots and standalone reports from frozen forecast results."""
import html
from pathlib import Path
import numpy as np
import pandas as pd

from .common import METHODS, REPORTS, load_sealed, file_digest, require_inside, dumps, write_json


def load_result(folder):
    folder = require_inside(folder)
    result = load_sealed(folder/"evaluation.json")
    for name, checksum in result["prediction_artifacts"].items():
        if file_digest(require_inside(folder/name,folder)) != checksum:
            raise ValueError("Archived prediction artifact changed: " + name)
    frozen = load_sealed(folder/"frozen_model.json")
    if frozen["content_hash"] != result["frozen_model_hash"]:
        raise ValueError("Evaluation model snapshot mismatch")
    for name, checksum in frozen["artifacts"].items():
        if file_digest(require_inside(folder/name,folder)) != checksum:
            raise ValueError("Archived model/config artifact changed: " + name)
    return result


def render(folder, report_root=REPORTS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = require_inside(folder)
    result = load_result(folder)
    destination = require_inside(report_root)/result["run_id"]
    destination.mkdir(parents=True,exist_ok=True)
    metrics = pd.DataFrame(result["metrics"])
    metrics.to_csv(destination/"metrics.csv",index=False,encoding="utf-8")
    cases = load_sealed(folder/"cases.json")["cases"]
    title = "第七轮：未来车速预测 · 真实数据训练已完成"
    expectations = "达到预先数值目标（仅探索性）" if result["effect_status"] == "exploratory_numeric_target_met" else "未达到预先数值目标"
    blocks = ["<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>驾驶行为预测基线</title>",
        "<style>body{max-width:1200px;margin:30px auto;padding:0 20px;font:16px/1.6 system-ui;color:#243740;background:#f4f7f8}section{background:white;margin:20px 0;padding:24px;border:1px solid #dce5e7}table{border-collapse:collapse;width:100%}td,th{padding:7px;border-bottom:1px solid #ddd;text-align:right}pre{white-space:pre-wrap;overflow-wrap:anywhere}svg{width:100%;height:auto}</style>",
        "<h1>"+title+"</h1><p>模型效果：<b>"+expectations+"</b>。完成训练不代表已证明泛化能力。</p>",
        "<p>driver_078 / TESLA_MODEL_X；204/206 训练、210 验证、211 留出。211 的统计已在第五轮查看，本轮标为此前已暴露的探索性留出评估，不能声称全新的独立盲测。</p>",
        "<p>输入 −5～0 秒，输出 +0.1～+3 秒，单位 m/s。无插值、无平滑、标准化只拟合训练集；三种方法使用完全相同样本及 [0,90] m/s 输出裁剪。</p>",
        "<p>每秒取一个窗口；重叠窗口不是独立行程。原始观测与第六轮偏好保持分离，本模型未接入控制器。</p>",
        "<pre>"+html.escape(dumps({k:result[k] for k in ("run_id","selected_alpha","sample_counts","expectations")}))+"</pre>"]
    for role in ("train","validation","test"):
        title_role = {"train":"训练集（样本内）","validation":"验证集（用于选择 alpha）","test":"探索性留出集（单行程）"}[role]
        blocks.append("<section><h2>"+title_role+"</h2>")
        for trip in sorted(metrics.loc[metrics.role.eq(role),"trip_id"].unique()):
            chosen = metrics[metrics.trip_id.eq(trip)]
            blocks.append("<h3>"+trip+" · 完整行程数 1</h3>")
            blocks.append(chosen[["stratum","method","horizon","sample_windows","forecast_points","mae_mps","rmse_mps"]].to_html(index=False,na_rep="缺失",float_format=lambda v:f"{v:.6f}"))
        blocks.append("</section>")
    blocks.append("<section><h2>固定案例与最差案例</h2><p>每趟固定选择首／中／末窗口；另按每个模型整段 RMSE 选择前两个最差窗口。不会只展示成功片段。分类取预测时刻之前 1 秒的运动状态，不是经过人工标注的道路动作。</p></section>")
    for number, case in enumerate(cases,1):
        sample = case["sample"]
        fig, ax = plt.subplots(figsize=(10,4),layout="constrained")
        history_t = np.arange(-50,1)*.1
        future_t = np.arange(1,31)*.1
        ax.plot(history_t,case["history_speed_mps"],color="#233845",label="Observed history")
        ax.plot(np.r_[0,future_t],np.r_[case["history_speed_mps"][-1],case["true_future_speed_mps"]],color="black",linewidth=2,label="True future")
        for method in METHODS:
            ax.plot(future_t,case["predictions_mps"][method],label=method)
        ax.axvline(0,color="gray",linestyle="--")
        ax.set(xlabel="Seconds relative to forecast origin",ylabel="Speed (m/s)",
               title=f"{sample['role']} / {sample['trip_id']} / t={sample['anchor_s']:.1f}s / segment {sample['segment_id']}")
        ax.legend(); ax.grid(alpha=.2)
        figure = destination/f"case_{number:03d}.svg"
        fig.savefig(figure); plt.close(fig)
        svg = figure.read_text(encoding="utf-8")
        blocks.append("<section><h3>案例 "+str(number)+" · "+sample["trip_id"]+"</h3><pre>"+
                      html.escape(dumps({"sample":sample,"selection_reasons":case["selection_reasons"],"errors":case["sequence_errors"]}))+"</pre>"+svg[svg.index("<svg"):]+"</section>")
    blocks += ["<section><h2>局限与下一阶段数据缺口</h2><p>当前只有 1 名驾驶员、1 个来源车型、4 趟行程，不能证明多人个性化收益。下一步需要多名驾驶员在同车型、相似场景下各有多趟训练、验证及全新测试行程；另保留未参与开发的新驾驶员测试。跨车型研究还需要多驾驶员×多车型交叉覆盖、明确道路和天气标签，避免把车辆识别当作个人差异。</p>",
               "<p>当前未进行未来预测闭环控制、部署或新的神经网络训练。</p><pre>"+html.escape(dumps(result["test_exposure"]))+"</pre></section></html>"]
    (destination/"report.html").write_text("\n".join(blocks),encoding="utf-8")
    (destination/"report.md").write_text("# "+title+"\n\n模型效果："+expectations+"。\n\n此前已暴露的探索性留出，单驾驶员、单测试行程，不证明多人收益。\n\n```json\n"+
        dumps({k:result[k] for k in ("run_id","selected_alpha","sample_counts","expectations","limitations")})+"\n```\n\n完整逐行程／类别指标见 metrics.csv，全部固定和最差案例见 report.html。\n",encoding="utf-8")
    write_json(destination/"report.json",result)
    write_json(destination/"artifact_location.json",{"run_folder":str(folder),"run_id":result["run_id"]})
    return destination
