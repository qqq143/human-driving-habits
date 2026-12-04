"""Read-only Streamlit experiment viewer. No CARLA dependency or execution controls."""

import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from .common import DEFAULT_OUTPUT, ROOT, STATUS_LABELS, dumps, read_json
from .report import list_runs, load_run


def render_simulation():
    st.subheader("仿真实验")
    st.caption("查看已经保存的 CARLA 默认驾驶基线。使用仿真真值；页面读取本地报告，刷新不会启动仿真。")
    root_text = st.text_input("实验归档目录", os.environ.get("DRIVEDNA_SIMULATION_DIR", str(DEFAULT_OUTPUT)), key="simulation_directory")
    root = Path(root_text)
    root = (ROOT / root).resolve() if not root.is_absolute() else root.resolve()
    if ROOT not in root.parents and root != ROOT:
        st.error("请选择 项目根目录 内的实验归档目录。")
        return
    runs = list_runs(root)
    if not runs:
        st.info("尚无实验记录。请先在独立 CARLA Python 环境运行场景命令，再刷新此页面。仿真实跑状态：未执行。")
        return
    phases = sorted({r.get("phase", "unknown") for r in runs}, key=lambda p: (p != "baseline", p))
    phase = st.selectbox("实验阶段", phases + ["all"], key="simulation_phase",
                         format_func=lambda p: {"baseline": "正式基线", "development": "开发试跑", "verification_fault": "故障验证", "all": "全部记录"}.get(p, p))
    runs = [r for r in runs if phase == "all" or r.get("phase", "unknown") == phase]
    overview = [{"实验": r["suite_id"], "场景": r["scenario"], "次数": r["repeat"],
                 "阶段": r.get("phase"), "状态": STATUS_LABELS.get(r["status"], r["status"]),
                 "结束原因": r.get("end_reason"), "来源": r.get("source_kind")} for r in runs]
    st.dataframe(pd.DataFrame(overview), hide_index=True, width="stretch")
    paths = [r["report_path"] for r in runs]
    lookup = {r["report_path"]: r for r in runs}
    selection = st.selectbox("选择已归档运行", paths, key="simulation_run",
                              format_func=lambda p: "{} / {} #{} / {}".format(lookup[p]["suite_id"], lookup[p]["scenario"], lookup[p]["repeat"], STATUS_LABELS.get(lookup[p]["status"], lookup[p]["status"])))
    try:
        report, rows, route = load_run(selection)
    except (OSError, ValueError) as exc:
        st.error("归档校验失败：" + str(exc))
        return
    if report.get("source_kind") != "carla_simulation":
        st.warning("该记录不是实际 CARLA 仿真；测试夹具不能代替实跑验收。")
    st.write("状态：**{}** · 地图：{} · 车辆：{}".format(STATUS_LABELS.get(report["status"], report["status"]), report.get("map"), report.get("vehicle")))
    st.caption("run_id: " + report["run_id"] + " · 使用仿真真值")
    if report.get("error") or report.get("failed_checks") or report.get("display_warning"):
        st.warning(report.get("display_warning") or (str(report.get("error") or "") + "；" + ", ".join(report.get("failed_checks", []))))
    metrics = report.get("metrics", {})
    st.dataframe(pd.DataFrame([{"指标": k, "值": str(v) if v is not None else "缺失"} for k, v in metrics.items()]), hide_index=True, width="stretch")
    if rows:
        frame = pd.DataFrame(rows)
        if route:
            reference = pd.DataFrame(route["points"])
            track = alt.Chart(frame).mark_line(color="#168B87").encode(x=alt.X("x_m:Q", title="世界 X (m)"), y=alt.Y("y_m:Q", title="世界 Y (m)"), order="sample_index:Q", tooltip=["frame:Q", "x_m:Q", "y_m:Q"])
            ref = alt.Chart(reference.reset_index()).mark_line(color="#E69F43", strokeDash=[4, 4]).encode(x="x:Q", y="y:Q", order="index:Q")
            st.altair_chart((track + ref).properties(title="实际轨迹与冻结参考路线", height=330).interactive(), width="stretch")
        for field, title in (("speed_mps", "速度 (m/s)"), ("acceleration_mps2", "加速度 (m/s²)"), ("jerk_mps3", "jerk (m/s³)"), ("lateral_error_m", "横向误差 (m)")):
            chart = alt.Chart(frame).mark_line().encode(x=alt.X("elapsed_s:Q", title="本次仿真时间 (s)"), y=alt.Y(field + ":Q", title=title), tooltip=["frame:Q", "elapsed_s:Q", field + ":Q"]).properties(height=200)
            st.altair_chart(chart.interactive(), width="stretch")
        st.download_button("下载逐帧日志 CSV", Path(selection).with_name("steps.csv").read_bytes(), file_name=report["run_id"] + ".csv", mime="text/csv")
    else:
        st.info("没有实际仿真采样，无法生成曲线。")
    with st.expander("完整配置、版本、资源清理与失败原因"):
        st.json(report, expanded=False)
    summary_path = Path(selection).parents[2] / "summary.json"
    if summary_path.exists():
        with st.expander("同批次各次结果与差异"):
            st.json(read_json(summary_path), expanded=False)
    html_path = Path(selection).parents[2] / "report.html"
    if html_path.exists():
        st.download_button("下载独立 HTML 图表报告", html_path.read_bytes(), file_name="simulation_report.html", mime="text/html")
    st.download_button("下载运行 JSON", dumps(report), file_name=report["run_id"] + ".json", mime="application/json")
