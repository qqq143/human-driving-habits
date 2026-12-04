"""Read-only study viewer; no importing or launching simulation runtime."""
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st

from drivedna_offline.simulation.report import load_run
from .common import OUTPUT, load_sealed


def render_round5():
    st.subheader("第五轮：真实数据与个性化对照")
    st.caption("Model X 真实来源 → CARLA Model 3；仅查看已归档报告，刷新不启动仿真。使用仿真真值。")
    paths = sorted(OUTPUT.glob("*/report.json"), reverse=True)
    if not paths:
        st.info("尚无第五轮完整报告。先执行数据准备、成对仿真和报告命令；仿真状态：未执行。")
        return
    selected = st.selectbox("选择第五轮实验", paths, format_func=lambda p: p.parent.name, key="round5_study")
    try:
        report = load_sealed(selected)
    except (OSError, ValueError) as exc:
        st.error("报告校验失败：" + str(exc))
        return
    st.write("数据验收：", report["data_qualification"]["status"], " · 仿真计数：", report["simulation_counts"])
    if report.get("source_kind") != "real":
        st.warning("合成测试夹具：不属于真实驾驶数据验收。")
    st.write("固定划分：", report["split"]["assignments"])
    st.info("独立测试改善结论：待验证。车型与道路条件尚未匹配；下方误差只作探索性对照。")
    st.dataframe(pd.DataFrame([{k: r.get(k) for k in ("session_id", "status", "total_rows", "valid_rows", "valid_seconds", "segment_count", "negative_speed_excluded_rows")} for r in report["data_qualification"]["trips"]]), hide_index=True, width="stretch")
    st.dataframe(pd.DataFrame([{k: r.get(k) for k in ("parameter", "training_statistic", "unit", "training_samples", "validation_statistic", "target", "clipped", "fallback_reason")} for r in report["parameter_mapping"]["decisions"]]), hide_index=True, width="stretch")
    st.caption("弯道参数与跟车时距均未启用；回退依据见参数详情。")
    st.dataframe(pd.DataFrame([dict(scenario=r["scenario"], repeat=r["repeat"], mode=r["mode"], status=r["status"], end_reason=r["end_reason"], **r["metrics"]) for r in report["runs"]]), hide_index=True, width="stretch")
    pairs = report["pairs"]
    if pairs:
        keys = list(range(len(pairs)))
        number = st.selectbox("选择成对实验", keys, format_func=lambda i: pairs[i]["suite_id"] + " / " + pairs[i]["pair_id"], key="round5_pair")
        pair = pairs[number]
        rows, reference = [], None
        for mode in ("default", "personalized"):
            run = next(r for r in report["runs"] if r["run_id"] == pair[mode + "_run_id"])
            try:
                detail, telemetry, route = load_run(run["report_path"])
            except (OSError, ValueError) as exc:
                st.error("运行日志校验失败：" + str(exc))
                return
            rows.extend(dict(row, mode=mode) for row in telemetry)
            reference = reference or route
            if detail.get("error") or detail.get("failed_checks"):
                st.warning(mode + ": " + str(detail.get("error") or detail.get("failed_checks")))
        st.write("成对初始条件一致：", pair["comparable_simulation_conditions"])
        st.dataframe(pd.DataFrame(pair["metrics"]), hide_index=True, width="stretch")
        if rows:
            frame = pd.DataFrame(rows)
            track = alt.Chart(frame).mark_line().encode(x=alt.X("x_m:Q", title="世界 X (m)"), y=alt.Y("y_m:Q", title="世界 Y (m)"), color="mode:N", order="sample_index:Q")
            if reference:
                ref = alt.Chart(pd.DataFrame(reference["points"]).reset_index()).mark_line(strokeDash=[5, 4], color="gray").encode(x="x:Q", y="y:Q", order="index:Q")
                track = track + ref
            st.altair_chart(track.properties(height=300).interactive(), width="stretch")
            for field, label in (("speed_mps", "速度 m/s"), ("acceleration_mps2", "加速度 m/s²"), ("jerk_mps3", "jerk m/s³")):
                chart = alt.Chart(frame).mark_line().encode(x=alt.X("elapsed_s:Q", title="仿真秒"), y=alt.Y(field + ":Q", title=label), color="mode:N").properties(height=210)
                st.altair_chart(chart.interactive(), width="stretch")
    with st.expander("来源、质量、参数、版本和局限"):
        st.json({k: report[k] for k in ("source_manifest", "parameter_mapping", "sqlite_candidate", "independent_test", "limitations")}, expanded=False)
    html = Path(selected).with_name("report.html")
    if html.exists():
        st.download_button("下载第五轮 HTML 报告", html.read_bytes(), file_name="round5-report.html", mime="text/html")
