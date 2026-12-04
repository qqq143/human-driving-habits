"""Read-only pooled-model results; refreshing never fits or activates a model."""
import numpy as np
import pandas as pd
import streamlit as st

from drivedna_offline.simulation.common import ROOT, read_json
from .report import load_report

REPORTS = ROOT/"reports/pooled"


def render_pooled():
    st.subheader("本地数据合并训练")
    st.caption("所有合格车型共同训练；车型仅用于来源追溯。个人画像按驾驶员区分。")
    runs = sorted((p.parent for p in REPORTS.glob("*/receipt.json")), reverse=True)
    if not runs:
        st.info("尚无已完成的合并训练报告。")
        st.code(r".\.venv\Scripts\python.exe -m drivedna_offline.pooled.pipeline run", language="powershell")
        return
    folder = st.selectbox("合并训练归档", runs, format_func=lambda p: p.name, key="pooled_run")
    try:
        summary = load_report(folder)
    except (ValueError, OSError) as exc:
        st.error("归档校验失败："+str(exc))
        return
    st.success("真实数据训练与开发验证已完成；模型重载一致。")
    if summary["selection"]["status"] == "passed":
        st.info("通过本次增样开发门槛；独立测试和新模型仿真未执行。")
    else:
        st.warning("增样候选未通过开发门槛。完整负结果保留，未启用新驾驶策略。")
    a, b, c = st.columns(3)
    a.metric("训练行程", summary["split_counts"]["train"])
    b.metric("验证行程", summary["split_counts"]["validation"])
    c.metric("保留测试行程（未评分）", summary["split_counts"]["test"])
    st.write(f"训练 {summary['train_windows']:,} 个窗口；验证 {summary['validation_windows']:,} 个窗口。训练驾驶员 {summary['train_users']} 名，验证驾驶员 {summary['validation_users']} 名。")
    metrics = pd.read_csv(folder/"metrics.csv")
    cohorts = {"原验证行程（公平比较增样效果）": "original_validation", "全部验证行程": "all_validation", "新增验证行程": "added_validation"}
    cohort = cohorts[st.radio("评价范围", list(cohorts), horizontal=True, key="pooled_cohort")]
    rows = metrics[metrics.experiment.eq(cohort) & metrics.stratum.eq("all") & metrics.horizon.eq("sequence")]
    st.dataframe(rows[rows.scope.eq("driver_equal")][["method", "sample_windows", "independent_trips", "mae_mps", "rmse_mps"]], hide_index=True)
    with st.expander("逐驾驶员／行程与全部指标"):
        st.dataframe(metrics[metrics.experiment.eq(cohort)], hide_index=True)
    st.subheader("习惯画像与验证统计")
    habits = pd.read_csv(folder/"habit_metrics.csv")
    st.dataframe(habits if cohort == "all_validation" else habits[habits.cohort.eq(cohort)], hide_index=True)
    st.caption("单位分别为 m/s、m/s²、m/s³、s；缺少证据显示缺失，不作零值结论。道路和区域未知，暂不转换为车辆控制参数。")
    cases = read_json(folder/"cases.json")["cases"]
    if cases:
        i = st.selectbox("固定与最差案例", range(len(cases)), format_func=lambda i: f"{cases[i]['sample']['driver_id']} / {cases[i]['sample']['trip_id']} / {cases[i]['sample']['anchor_s']:.1f}s", key="pooled_case")
        case = cases[i]
        data = {"真实车速": case["history_speed_mps"]+case["true_future_speed_mps"]}
        for name, future in case["predictions_mps"].items():
            data[name] = [None]*51+future
        st.line_chart(pd.DataFrame(data, index=np.arange(-50, 31)/10), x_label="相对预测时刻（s）", y_label="速度（m/s）")
        st.caption("案例规则："+", ".join(case["selection_reasons"]))
    with st.expander("划分、来源核验与限制"):
        st.dataframe(pd.read_csv(folder/"splits.csv").drop(columns=["vehicle_id"]), hide_index=True)
        st.dataframe(pd.read_csv(folder/"inventory.csv"), hide_index=True)
        for limit in summary["limitations"]:
            st.write(limit)
        st.json(summary)
    st.caption("完整报告："+str(folder/"report.html"))
    st.download_button("下载完整预测指标", (folder/"metrics.csv").read_bytes(), "pooled_metrics.csv", "text/csv")
