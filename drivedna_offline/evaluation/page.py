"""Streamlit evaluation workspace; never saves or activates SQLite profiles."""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from drivedna_offline.data.schema import DataValidationError
from drivedna_offline.pipeline import PROJECT_ROOT, json_text
from .compare_profiles import evaluate
from .report import OUTCOMES, comparison_rows, csv_text, export_report, markdown_report
from .schema import EvaluationConfig, digest, load_evaluation_demo, load_evaluation_index
from .splits import inventory, read_split


def _project_path(value):
    path = Path(value)
    path = (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise DataValidationError("数据、划分清单及报告请保存在 项目根目录 内。")
    return path


def render_report(report):
    st.caption(f"实验 ID：{report['run_id']} · 画像算法：{report['algorithm_version']}")
    st.caption(f"冻结画像版本：{report['frozen_profiles']['frozen_version']}")
    split_tab, result_tab, detail_tab = st.tabs(["整趟行程划分", "逐用户、逐行程对比", "来源、配置与局限"])
    with split_tab:
        rows = [{"数据来源": item["trip_key"][0], "驾驶员": item["trip_key"][1],
                 "原始行程": item["trip_key"][2], "用途": item["side"]}
                for item in report["split_manifest"]["assignments"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("train 用于建模；holdout 仅用于评估；excluded 不进入任何画像。编号排序不代表日期顺序。")
    with result_tab:
        rows = comparison_rows(report)
        if not rows:
            st.info("独立行程不足，未产生对比结论。请补充具有明确原始身份的行程。")
        else:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            trips = report["trip_results"]
            index = st.selectbox("选择用户与留出行程", range(len(trips)), key="evaluation_trip",
                                 format_func=lambda i: " / ".join(str(trips[i][key]) for key in (
                                     "dataset_id", "driver_id", "original_session_id")))
            trip = trips[index]
            st.write("车辆：", trip["vehicle_id"], "适用场景：", trip["context"])
            metric_name = st.selectbox("对比指标（每次仅展示同一单位）",
                                       [m["metric"] for m in trip["metrics"]], key="evaluation_metric",
                                       format_func=lambda name: next(m["label"] for m in trip["metrics"] if m["metric"] == name))
            metric = next(m for m in trip["metrics"] if m["metric"] == metric_name)
            st.write(f"结果：**{OUTCOMES[metric['outcome']]}** · 单位：{metric['unit']}")
            values = pd.DataFrame({"组别": ["个人画像", "统一画像", "留出实际"],
                                   "数值": [metric[key] for key in ("personal_value", "unified_value", "holdout_value")]})
            if values["数值"].notna().any():
                chart = alt.Chart(values.dropna()).mark_bar().encode(
                    x=alt.X("组别:N", sort=["个人画像", "统一画像", "留出实际"]),
                    y=alt.Y("数值:Q", title=f"{metric['label']} ({metric['unit']})"),
                    color=alt.Color("组别:N", legend=None), tooltip=["组别:N", "数值:Q"],
                ).properties(height=280)
                st.altair_chart(chart, width="stretch")
            if metric["reasons"]:
                st.warning("证据不足，不生成结论：" + "；".join(metric["reasons"]))
            if trip["limitations"]:
                st.warning("条件限制：" + "；".join(trip["limitations"]))
            st.caption("误差 = 画像值 − 留出实际值；增益 = 统一绝对误差 − 个人绝对误差。正值表示个人更接近，负值表示退化。")
            st.json({"metric": metric, "missing_fields": trip["missing_fields"],
                     "personal_profile_version": trip["personal_profile_version"],
                     "unified_profile_version": trip["unified_profile_version"]}, expanded=False)
            with st.expander("逐用户汇总（各行程等权，不合并不同单位）"):
                st.json(report["user_results"])
    with detail_tab:
        st.write("真实数据结论：**待验证**。当前结果只描述本次输入与条件，不能证明个性化普遍有效。")
        for item in report["limitations"]:
            st.write("• " + item)
        st.json({"config": report["config"], "inventory": report["inventory"],
                 "frozen_profiles": report["frozen_profiles"]}, expanded=False)
    st.download_button("下载评估 JSON", json_text(report), file_name="evaluation_report.json", mime="application/json")
    st.download_button("下载对比 CSV", csv_text(report).encode("utf-8-sig"), file_name="comparisons.csv", mime="text/csv")
    st.download_button("下载冻结划分", json_text(report["split_manifest"]), file_name="split_manifest.json", mime="application/json")
    st.download_button("下载报告 Markdown", markdown_report(report), file_name="report.md", mime="text/markdown")
    output = st.text_input("评估报告保存目录", "outputs/evaluation", key="evaluation_output")
    if st.button("保存独立评估报告", key="save_evaluation"):
        artifacts = export_report(report, _project_path(output))
        st.success(f"已保存：{artifacts['report.md']}")
        st.caption("报告、划分、冻结画像、清单及 CSV 已分别保存；SQLite 当前版本未改变。")


def render_evaluation(import_controls):
    st.subheader("跨行程验证")
    st.caption("独立建模行程 → 冻结个人与统一画像 → 留出行程对比。已有 SQLite 画像不参与实验。")
    source = st.radio("评估数据来源", ["专用合成测试夹具", "本地评估 index.csv"], key="evaluation_source")
    options = {}
    path = None
    if source == "本地评估 index.csv":
        with st.expander("导入身份、单位及有效样本规则", expanded=True):
            options = import_controls()
            path = st.text_input("评估 index.csv 路径", "data/local/index.csv", key="evaluation_index")
        st.info("片段须在索引填写相同 original_drive，保留原始时间轴；场景填写 road_type/weather/maneuver 和 context_source。")
    manifest_path = st.text_input("重放已有划分清单路径（可留空）", key="evaluation_manifest")
    with st.expander("预先固定的评估配置", expanded=True):
        if manifest_path:
            manifest = read_split(_project_path(manifest_path))
            try:
                config = EvaluationConfig(**manifest["config"])
            except (KeyError, TypeError) as exc:
                raise DataValidationError("划分清单缺少有效配置。") from exc
            st.json(config.to_dict())
        else:
            manifest = None
            config = EvaluationConfig(
                holdout_trips=int(st.number_input("每人留出原始行程数", min_value=1, value=1, step=1, key="evaluation_holdouts")),
                min_metric_samples=int(st.number_input("每个指标最低有效样本量", min_value=1, value=5, step=1, key="evaluation_min_samples")),
                regular_accel_max_mps2=st.number_input("常规范围加速度上限（m/s²）", min_value=0.01, value=3.0, key="evaluation_accel"),
                regular_decel_max_mps2=st.number_input("常规范围减速度幅值上限（m/s²）", min_value=0.01, value=3.0, key="evaluation_decel"),
                matching=st.selectbox("车型与场景条件", ["vehicle_context", "pooled"], key="evaluation_matching",
                                      format_func=lambda v: "同来源、同车型及相同场景标注" if v == "vehicle_context" else "探索性混合（不匹配车型及场景）"),
            )
        st.caption("阈值是事先固定的工程规则，不是正常／紧急事件标签。看过留出结果后调整参数，需另选未见过的行程再验收。")
    # Invalidate results before loading: a failed import must not display stale success.
    saved = st.session_state.pop("evaluation_result", None)
    drives = load_evaluation_demo() if path is None else load_evaluation_index(_project_path(path), **options)
    data = inventory(drives, config)
    if any("synthetic_fixture" in user["source_kinds"] for user in data["users"]):
        st.warning("包含合成测试夹具，仅验证评估程序；真实数据结论：待验证。")
    table = [{"数据来源": u["dataset_id"], "驾驶员": u["driver_id"], "独立行程": u["independent_trips"],
              "车辆": ", ".join(u["vehicles"]), "有效人工时长（秒）": u["valid_human_seconds"],
              "可跨行程验证": u["cross_trip_candidate"], "可用字段": ", ".join(u["available_fields"])} for u in data["users"]]
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    with st.expander("逐行程字段、缺失与来源清单"):
        st.json(data, expanded=False)
    signature = digest({"sources": data["sources"], "config": config.to_dict(), "manifest": manifest})
    if st.button("冻结划分并评估", key="run_evaluation"):
        saved = (signature, evaluate(drives, config, split_manifest=manifest))
    if saved and saved[0] == signature:
        st.session_state["evaluation_result"] = saved
        render_report(saved[1])
    else:
        st.info("配置确认后点击“冻结划分并评估”。修改输入或配置会清除旧结果。")
