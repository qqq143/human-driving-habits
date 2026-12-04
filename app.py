"""Local Streamlit workspace for auditable driving profiles."""

from __future__ import annotations

from io import BytesIO
from importlib import import_module
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from drivedna_offline.data.adapters.drivedna import load_drive, load_index_drives
from drivedna_offline.data.schema import DataValidationError, ImportConfig
from drivedna_offline.pipeline import PROJECT_ROOT, analyze_drives, json_text, load_demo
from drivedna_offline.memory.schema import MemoryStoreError, get_database_path
from drivedna_offline.memory.store import ProfileStore
from drivedna_offline.ui.navigation import PRIMARY, PROFILE_VIEWS, REPORT_GROUPS, migrate_state


def signal_chart(frame: pd.DataFrame, column: str, title: str, gap: float) -> alt.Chart | None:
    """Build separate lines at gaps, missing values and control transitions."""
    values = pd.to_numeric(frame[column], errors="coerce")
    valid = np.isfinite(values) & np.isfinite(frame["t_rel_s"])
    delta = frame["t_rel_s"].diff()
    breaks = (
        ~valid | ~valid.shift(fill_value=False)
        | delta.le(0) | delta.gt(gap + 1e-9)
        | frame["control_source"].ne(frame["control_source"].shift())
        | frame["valid_for_profile"].ne(frame["valid_for_profile"].shift())
        | frame["source_row"].diff().ne(1)
    )
    view = pd.DataFrame({
        "t_rel_s": frame["t_rel_s"], "value": values,
        "control_source": frame["control_source"],
        "source_row": frame["source_row"], "line_segment": breaks.cumsum(),
        "quality_flags": frame["quality_flags"],
    }).loc[valid]
    if view.empty:
        return None
    return alt.Chart(view).mark_line(point=True).encode(
        x=alt.X("t_rel_s:Q", title="原始行程时间（秒）"),
        y=alt.Y("value:Q", title=title),
        color=alt.Color("control_source:N", title="控制来源", scale=alt.Scale(
            domain=["human", "automated", "unknown"],
            range=["#168B87", "#E69F43", "#8C8C98"],
        )),
        detail="line_segment:N", order="source_row:Q",
        tooltip=["source_row:Q", "t_rel_s:Q", "value:Q", "control_source:N", "quality_flags:N"],
    ).properties(height=225).interactive()


def import_controls() -> dict:
    st.caption("单位依据数据来源显式指定；程序不会仅凭数值猜测单位。")
    return {
        "dataset_id": st.text_input("数据集标识", "DriveDNA-Sample"),
        "dataset_revision": st.text_input("数据版本 / 提交号", "unverified"),
        "source_kind": "synthetic_fixture" if st.checkbox("这些数据是合成测试夹具") else "real",
        "speed_unit": st.selectbox("速度原始单位", ["m/s", "km/h"]),
        "time_unit": st.selectbox("时间原始单位", ["s", "ms"]),
        "distance_unit": st.selectbox("前车距离原始单位", ["m", "cm"]),
        "gap_threshold_s": st.number_input("连续片段最大采样间隔（秒）", min_value=0.01, value=0.5),
        "min_headway_speed_mps": st.number_input("跟车统计速度下限（m/s，严格大于）", min_value=0.01, value=1.0),
    }


def get_result():
    if st.session_state.get("input_mode") not in ("本地 index.csv", "上传 CSV"):
        st.session_state["input_mode"] = "本地 index.csv"
    mode = st.radio("导入方式", ["本地 index.csv", "上传 CSV"], key="input_mode", horizontal=True)
    st.subheader("导入驾驶记录")
    with st.expander("来源与单位配置", expanded=True):
        options = import_controls()
    drives = None
    if mode == "上传 CSV":
        uploads = st.file_uploader("选择一个或多个行程 CSV", type=["csv"], accept_multiple_files=True)
        metadata = []
        for number, upload in enumerate(uploads):
            with st.expander(f"身份信息：{upload.name}", expanded=True):
                driver = st.text_input("驾驶员 ID（必填）", key=f"driver_{number}_{upload.name}")
                session = st.text_input("行程 ID（必填）", key=f"session_{number}_{upload.name}")
                vehicle = st.text_input("车辆 ID", "unknown", key=f"vehicle_{number}_{upload.name}")
                metadata.append((driver, session, vehicle))
        if st.button("分析上传文件", disabled=not uploads):
            # Clear old results before validation, so a failed import cannot display stale success.
            st.session_state.pop("imported_result", None)
            drives = [load_drive(
                BytesIO(upload.getvalue()),
                ImportConfig(driver_id=ids[0], session_id=ids[1], vehicle_id=ids[2], **options),
                source_name=upload.name,
            ) for upload, ids in zip(uploads, metadata, strict=True)]
    else:
        index_name = st.text_input("index.csv 路径（当前项目内）", "data/raw/drivedna_sample/index.csv", key="index_path")
        st.caption("目录：Dataset/车型/驾驶员/行程.csv。驾驶员身份取自索引元数据。")
        if st.button("读取并分析索引"):
            st.session_state.pop("imported_result", None)
            path = Path(index_name)
            path = (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()
            if not path.is_relative_to(PROJECT_ROOT):
                raise DataValidationError("请将数据放在 项目目录 内，例如 data/raw/drivedna_sample/。")
            drives = load_index_drives(path, **options)
    if drives is not None:
        st.session_state["imported_result"] = (mode, analyze_drives(drives))
    stored = st.session_state.get("imported_result")
    if stored is None or stored[0] != mode:
        st.info("导入后将展示原始曲线、排除原因、驾驶员画像及行程对比。")
        st.stop()
    st.caption("下方是上次成功分析的结果；修改文件或配置后，请再次点击分析。")
    return stored[1]


def stats_table(profile: dict) -> pd.DataFrame:
    rows = []
    for name, stat in profile["observed_statistics"].items():
        rows.append({"指标": name, **stat})
    return pd.DataFrame(rows)


def driver_key(dataset_id: str, driver_id: str) -> str:
    """An unambiguous selection value, even when IDs contain separators."""
    return json.dumps([dataset_id, driver_id], ensure_ascii=False)


def profile_details(profile: dict) -> None:
    st.write(f"画像状态：`{profile['status']}`")
    st.caption("这里是观察统计，不推断性格或乘坐偏好；相邻采样并非独立证据。")
    st.dataframe(stats_table(profile), hide_index=True, width="stretch")
    comparison = []
    for session in profile["sessions"]:
        row = {"行程": session["session_id"], "状态": session["status"]}
        for name, stat in session["observed_statistics"].items():
            row[f"{name} · p50"] = stat["p50"]
            row[f"{name} · n"] = stat["n"]
        comparison.append(row)
    st.markdown("**同一驾驶员各行程比较**")
    st.dataframe(pd.DataFrame(comparison), hide_index=True, width="stretch")
    with st.expander("画像技术详情与完整 JSON"):
        st.json(profile, expanded=False)


def save_profile_controls(result, profile: dict, store: ProfileStore | None) -> None:
    st.markdown("**保存画像与历史版本**")
    st.caption("保存当前驾驶员的全部已导入行程。新结果生成新版本；当前版本仅用于离线展示，尚未通过驾驶验证。")
    if store is None:
        st.info("数据库暂不可用；请检查侧栏中的数据库路径后保存。")
        return
    if st.button("保存当前驾驶员画像", key="save_profile"):
        try:
            saved = store.save_profile(
                profile, analysis=result.profiles["analysis"],
                profile_schema_version=result.profiles["schema_version"],
            )
            if saved.created:
                st.success(f"已保存版本 v{saved.record['version']}，并设为当前查看版本。")
            else:
                st.info(f"相同结果已保存为 v{saved.record['version']}；未新增版本，当前查看版本保持不变。")
        except MemoryStoreError as exc:
            st.error(f"保存失败：{exc}")
    current = store.get_current(profile["dataset_id"], profile["driver_id"])
    if current:
        st.write(f"数据库中的当前查看版本：**v{current['version']}** · 有效样本：{current['sample_count']}")
        st.caption("进入“驾驶画像 → 已保存画像”，可查看历史、切换版本，或在重启后直接恢复。")


def render_result(result, store: ProfileStore | None = None) -> None:
    if any(d.metadata["source_kind"] == "synthetic_fixture" for d in result.drives):
        st.warning("包含合成测试夹具：仅验证程序功能，不能视为真实驾驶习惯或真实数据验收。")
    drivers = result.profiles["drivers"]
    labels = [driver_key(d["dataset_id"], d["driver_id"]) for d in drivers]
    selected = st.selectbox("驾驶员", labels, key="selected_driver")
    st.caption("用户以 [数据来源, 匿名驾驶员 ID] 唯一标识。")
    profile = drivers[labels.index(selected)]
    drives = [d for d in result.drives if (
        d.metadata["dataset_id"] == profile["dataset_id"]
        and d.metadata["driver_id"] == profile["driver_id"]
    )]
    session_ids = [d.metadata["session_id"] for d in drives]
    session_id = st.selectbox("查看行程", session_ids, key="selected_session")
    drive = drives[session_ids.index(session_id)]
    report = drive.report
    columns = st.columns(4)
    for column, label, value in zip(columns, ["原始采样", "有效人工采样", "排除采样", "连续人工片段"],
                                   [report["total_rows"], report["valid_rows"], report["excluded_rows"], report["segment_count"]], strict=True):
        column.metric(label, value)
    charts, profiles, quality = st.tabs(["原始与计算曲线", "驾驶画像与行程对比", "数据质量与来源"])
    with charts:
        st.caption("自动驾驶和未知控制采样保留在原始曲线中；导数和画像只使用有效人工片段。")
        start = int(st.number_input("曲线起始采样（从 0 计数）", min_value=0,
                                    max_value=max(0, len(drive.frame) - 1), value=0))
        count = st.slider("曲线窗口采样数", min_value=100, max_value=5000, value=1000, step=100)
        window = drive.frame.iloc[start:start + count]
        st.caption(f"曲线显示第 {start + 1}–{min(start + count, len(drive.frame))} 条采样；画像始终基于完整导入数据。")
        for name, title in [
            ("raw_speed", f"原始速度（{drive.metadata['speed_unit']}）"),
            ("accel_mps2", "差分加速度（m/s²）"),
            ("jerk_mps3", "jerk（m/s³）"),
            ("headway_s", "有效前车跟车时间间隔（秒）"),
        ]:
            st.markdown(f"**{title}**")
            chart = signal_chart(window, name, title, drive.metadata["gap_threshold_s"])
            if chart is None:
                st.info("当前窗口没有可用采样，请查看质量报告。")
            else:
                st.altair_chart(chart, width="stretch")
        st.markdown("**逐行核查：原始字段、有效片段和排除原因**")
        st.dataframe(window, hide_index=True, width="stretch")
        st.download_button("下载当前行程完整特征 CSV", drive.frame.to_csv(index=False).encode("utf-8-sig"),
                           file_name="drive_features.csv", mime="text/csv")
    with profiles:
        profile_details(profile)
        st.download_button("下载全部驾驶员画像 JSON", json_text(result.profiles),
                           file_name="profiles.json", mime="application/json")
        save_profile_controls(result, profile, store)
    with quality:
        for warning in report.get("warnings", []):
            st.warning(str(warning))
        st.markdown("**当前行程质量报告**")
        st.json(report, expanded=True)
        st.markdown("**来源、单位和字段映射**")
        st.json(drive.metadata, expanded=False)
        st.download_button("下载全部质量与来源 JSON", json_text([
            {"metadata": item.metadata, "quality_report": item.report} for item in result.drives
        ]), file_name="quality_and_sources.json", mime="application/json")


def render_saved_profiles(store: ProfileStore | None) -> None:
    st.subheader("已保存画像与版本历史")
    st.caption("当前版本仅用于离线展示，不代表已经通过驾驶验证。切换版本会保留全部历史记录。")
    if store is None:
        st.info("请先在侧栏设置可用的数据库路径。")
        return
    users = store.list_users()
    if not users:
        st.info("数据库中尚无画像。进入“导入驾驶记录”读取真实数据后保存；合成数据演示位于“实验报告 → 演示与测试”。")
        return
    keys = [driver_key(user["dataset_id"], user["driver_id"]) for user in users]
    selected = st.selectbox("已保存用户 [数据来源, 匿名驾驶员 ID]", keys, key="saved_user")
    dataset_id, driver_id = json.loads(selected)
    current = store.get_current(dataset_id, driver_id)
    if current is None:
        st.error("该用户没有可读取的当前版本，请检查数据库。")
        return
    versions = store.list_versions(dataset_id, driver_id)
    st.write(f"当前用户：**{driver_id}** · 数据来源：**{dataset_id}**")
    counters = st.columns(4)
    for column, label, value in zip(counters,
                                   ["当前查看版本", "当前有效样本", "当前有效行程", "历史版本数"],
                                   [f"v{current['version']}", current["sample_count"],
                                    current["profile"]["evidence"]["valid_sessions"], len(versions)], strict=True):
        column.metric(label, value)
    rows = [{
        "版本": record["version"], "当前查看": record["is_current"],
        "有效样本": record["sample_count"], "有效时长（秒）": record["valid_seconds"],
        "生成时间（UTC）": record["generated_at_utc"], "保存时间（UTC）": record["saved_at_utc"],
        "算法版本": record["algorithm_version"], "数据标记": ", ".join(record["source_kinds"]),
    } for record in versions]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    version_numbers = [record["version"] for record in versions]
    selection_identity = (str(get_database_path(st.session_state["database_path"])), dataset_id, driver_id)
    if st.session_state.get("history_identity") != selection_identity:
        st.session_state["history_identity"] = selection_identity
        st.session_state["history_version"] = current["version"]
    if st.session_state.get("history_version") not in version_numbers:
        st.session_state["history_version"] = current["version"]
    version = st.selectbox("查看历史版本", version_numbers, key="history_version", format_func=lambda number: f"v{number}")
    record = store.get_version(dataset_id, driver_id, version)
    if record is None:
        st.error("所选版本不存在，请重新选择。")
        return
    if st.button("切换为当前查看版本", key="switch_version", disabled=version == current["version"]):
        store.set_current(dataset_id, driver_id, version)
        st.session_state["version_notice"] = f"已切换至 v{version}；全部历史版本保留。"
        st.rerun()
    notice = st.session_state.pop("version_notice", None)
    if notice:
        st.success(notice)
    st.markdown(f"**正在查看版本 v{version} 的详情**")
    if "synthetic_fixture" in record["source_kinds"]:
        st.warning("此历史版本包含合成测试夹具，仅用于程序验证；真实数据验收仍待完成。")
    st.write(f"有效样本：{record['sample_count']} · 算法版本：{record['algorithm_version']} · 生成时间（UTC）：{record['generated_at_utc']}")
    st.write("适用场景：", record["context"])
    st.write("来源行程：", record["source_sessions"])
    profile_details(record["profile"])
    with st.expander("版本元数据与完整来源"):
        st.json(record, expanded=False)
    st.download_button("下载所选版本 JSON", json_text(record),
                       file_name=f"profile_v{version}.json", mime="application/json")
    st.caption("数据库保存画像与来源证据。若需重看原始逐行曲线，可在“CSV 分析”中导入对应 CSV。")


def render_reports(store):
    st.header("实验报告")
    st.caption("研发归档与历史对照；使用仿真真值的记录不代表真实驾驶员认可。")
    group = st.radio("实验分类", list(REPORT_GROUPS), key="report_group", horizontal=True)
    pages = REPORT_GROUPS[group]
    if st.session_state.get("report_view") not in pages:
        st.session_state["report_view"] = next(iter(pages))
    view = st.selectbox("查看内容", list(pages), key="report_view")
    if pages[view] is None:
        st.subheader("合成数据演示")
        render_result(analyze_drives(load_demo()), store)
    else:
        package, renderer = pages[view]
        render = getattr(import_module(f"drivedna_offline.{package}.page"), renderer)
        render(import_controls) if package == "evaluation" else render()


def main() -> None:
    st.set_page_config(page_title="个性化驾驶智能体", page_icon="🚗", layout="wide")
    st.title("个性化驾驶智能体")
    st.caption("驾驶画像 · 情境驾驶 · 反馈与成长 · 实验报告")
    store = None
    try:
        navigation = st.sidebar.container()
        with st.sidebar.expander("高级设置"):
            database_path = st.text_input("SQLite 数据库路径", str(get_database_path()), key="database_path")
            st.caption("相对路径以项目目录为基准；重启时使用相同路径即可恢复。")
        try:
            store = ProfileStore(database_path)
            has_saved_profiles = bool(store.list_users())
        except (MemoryStoreError, OSError, ValueError) as exc:
            st.sidebar.error(f"数据库不可用：{exc}")
            has_saved_profiles = False
        migrate_state(st.session_state, has_saved_profiles)
        mode = navigation.radio("功能导航", PRIMARY, key="workspace_mode")
        st.sidebar.caption("本地研发 · 查看版本与驾驶活动版本独立")
        if mode == "驾驶画像":
            view = st.radio("画像操作", PROFILE_VIEWS, key="profile_view", horizontal=True)
            if view == "已保存画像":
                render_saved_profiles(store)
            else:
                render_result(get_result(), store)
        elif mode == "情境驾驶":
            from drivedna_offline.contextual.page import render_contextual
            render_contextual()
        elif mode == "反馈与成长":
            from drivedna_offline.ui.feedback import render_feedback
            import sqlite3
            try:
                render_feedback(database_path)
            except (ValueError, OSError, sqlite3.Error) as exc:
                st.error(f"反馈操作未完成：{exc}")
                st.info("请核对反馈选项、关联场景、版本和验证状态；失败提交不会启用新偏好。")
        else:
            render_reports(store)
    except MemoryStoreError as exc:
        st.error(f"数据库操作失败：{exc}")
    except (DataValidationError, OSError, ValueError) as exc:
        st.error(f"无法分析这些数据：{exc}")
        st.info("请检查文件格式、身份元数据和显式单位配置；详细要求见 README.md。")
    finally:
        if store is not None:
            store.close()


if __name__ == "__main__":
    main()
