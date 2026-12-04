"""Read archived offline results; never train, evaluate test or load SQLite."""
import pandas as pd
import streamlit as st
from pathlib import Path
from .common import REPORTS, load_sealed, read_json
from .report import load_result


def render_prediction():
    st.header("驾驶行为预测基线")
    st.caption("过去 5 秒 → 未来 3 秒车速 · 恒速／恒加速度／Ridge · 离线评估")
    archives = sorted(REPORTS.glob("*/artifact_location.json"),reverse=True)
    if not archives:
        st.info("尚无预测报告；训练未执行或未完成。页面刷新不会开始训练。")
        return
    path = st.selectbox("预测实验",archives,format_func=lambda p:p.parent.name,key="prediction_run")
    info = read_json(path)
    result = load_result(info["run_folder"])
    st.warning("driver_078 的单驾驶员实验。测试行程统计此前已查看，当前是探索性留出评估，不证明多人个性化或新的独立盲测效果。")
    st.write("训练流程：",result["training_status"],"模型效果：",result["effect_status"],"所选 alpha：",result["selected_alpha"])
    st.json(result["sample_counts"])
    data = pd.DataFrame(result["metrics"])
    trip = st.selectbox("查看原始行程",sorted(data.trip_id.unique()),key="prediction_trip")
    st.dataframe(data[data.trip_id.eq(trip)],hide_index=True)
    cases = load_sealed(Path(info["run_folder"])/"cases.json")["cases"]
    chosen = [c for c in cases if c["sample"]["trip_id"]==trip]
    index = st.selectbox("固定／最差案例",range(len(chosen)),format_func=lambda i:f"t={chosen[i]['sample']['anchor_s']}s · {', '.join(chosen[i]['selection_reasons'])}",key="prediction_case")
    case = chosen[index]
    st.json(case["sample"],expanded=False)
    curve = pd.DataFrame({"true_speed_mps":case["true_future_speed_mps"],**case["predictions_mps"]},index=[round((i+1)*.1,1) for i in range(30)])
    curve.index.name = "future_seconds"
    st.line_chart(curve)
    st.download_button("下载完整 HTML 报告（含历史曲线）",(path.parent/"report.html").read_bytes(),"prediction_report.html","text/html")
    st.caption("画像、人工偏好和驾驶启用版本均未被这个实验替换。")
