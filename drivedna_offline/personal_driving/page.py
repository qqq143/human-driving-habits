"""Archive-only Streamlit page. Refreshing never starts development."""
import pandas as pd
import numpy as np
import streamlit as st
from drivedna_offline.simulation.common import ROOT, read_json
from .report import load_report


def render_personal_driving():
    st.subheader("个人驾驶算法开发")
    from .extensions.page import render_extensions
    from .low_speed.page import render_low_speed
    render_low_speed()
    render_extensions()
    st.caption("冻结路线：条件习惯模型 → 车辆响应与受约束 MPC → 有证据的 IDM／IRL。这里仅查看归档。")
    folders = sorted((p.parent for p in (ROOT/"reports/personal_driving").glob("*/manifest.json")), reverse=True)
    if not folders:
        st.info("尚无本轮执行归档。")
        return
    folder = st.selectbox("算法开发归档", folders, format_func=lambda p: p.name, key="personal_driving_run")
    try:
        m = load_report(folder)
    except (ValueError, OSError) as exc:
        st.error(str(exc)); return
    st.write("离线执行："+m["status"])
    st.warning("新策略未启用。新增 CARLA："+m.get("carla_new_runs", "not_executed")+"；"+m.get("carla_reason", ""))
    st.json({key: m.get(key) for key in ("split_counts", "training_anchors", "validation_anchors", "plant_status", "idm", "irl")})
    path = folder/"style_comparison.json"
    if path.exists():
        comparison = read_json(path)
        cells = comparison["cells"]
        if cells:
            user = st.selectbox("驾驶员（数据来源／匿名 ID）", sorted({r["user"] for r in cells}), key="personal_driving_user")
            rows = [r for r in cells if r["user"] == user]
            table = [{"行程": r["trip_key"], "动作": r["action"], "速度区间 m/s": str(r["speed_band_mps"]), "样本量": r["samples"],
                "个人 MAE m/s²": r["quantile_median_mae"].get("personal"), "统一 MAE m/s²": r["quantile_median_mae"].get("uniform")} for r in rows]
            st.dataframe(pd.DataFrame(table), hide_index=True)
            st.bar_chart(pd.DataFrame(table)[["个人 MAE m/s²", "统一 MAE m/s²"]])
            models = read_json(ROOT/"models/personal_driving"/folder.name/"profiles.json")
            action = st.selectbox("条件曲线动作", ["acceleration", "deceleration"], key="personal_driving_action")
            curve = models["models"].get(user, {}).get(action, {})
            if "coefficients" in curve:
                speeds = np.arange(0, min(40., curve["speed_support_mps"][1])+.01, .5)
                support = []
                for v in speeds:
                    band = int(np.searchsorted(curve["knots_mps"], v, side="right")-1)
                    cell = curve["conditional_support"][band] if 0 <= band < len(curve["conditional_support"]) else {}
                    support.append(cell.get("trips", 0) >= models["settings"]["min_trips"] and cell.get("samples", 0) >= models["settings"]["min_samples"]
                                   and curve["speed_support_mps"][0] <= v <= curve["speed_support_mps"][1])
                chart = {"q"+str(q): np.where(support, np.interp(speeds, curve["knots_mps"], coefficients), np.nan)
                         for q, coefficients in zip(curve["quantiles"], curve["coefficients"])}
                st.line_chart(pd.DataFrame(chart, index=speeds), x_label="车速 m/s", y_label="常规加／减速度幅值 m/s²")
                st.caption("q0.1／q0.5／q0.9 是条件观测分位数，不是置信区间；证据不足区间留空。")
            proposals = read_json(ROOT/"models/personal_driving"/folder.name/"parameter_proposals.json") if (ROOT/"models/personal_driving"/folder.name/"parameter_proposals.json").exists() else []
            with st.expander("候选参数、转换规则和回退依据（未启用）"):
                st.json([r for r in proposals if r["dataset_id"]+"/"+r["driver_id"] == user])
            with st.expander("不同单位的分布距离及错配用户诊断"):
                st.json(rows)
        st.caption(comparison["limitation"])
    with st.expander("车辆响应、信号质量、冻结配置与退化检查"):
        for name in ("signal_quality.json", "telemetry_diagnostics.json", "forecast_gate.json"):
            if (folder/name).exists():
                st.write(name); st.json(read_json(folder/name))
        st.json(m)
    st.caption("报告："+str(folder/"report.html"))
    if (folder/"report.html").exists():
        st.download_button("下载开发报告", (folder/"report.html").read_bytes(), "personal_driving_report.html", "text/html")
