"""Explicit forms mutate local memory; archive views never start CARLA."""
import json
from pathlib import Path
from uuid import uuid4
import pandas as pd
import streamlit as st

from drivedna_offline.simulation.report import load_run
from .cli import DEFAULT_STUDY
from .policy import LABELS, protocol
from .store import FeedbackStore

STATUS = {"passed": "通过", "failed": "未通过", "pending_validation": "待验证"}


def render_feedback(database_path):
    st.header("用户反馈与可控成长")
    st.caption("结构化操作者反馈 · 原始统计保留 · 候选先验证 · 下次实验生效 · 可回滚")
    st.info("公开数据驾驶员没有提供本页面反馈。操作者调整与演示反馈均单独标注，不能表述为该驾驶员本人认可。页面刷新不会启动仿真。")
    with FeedbackStore(database_path, initialize_profiles=False) as store:
        if st.button("关联第五轮已验证归档", key="feedback_bootstrap"):
            store.bootstrap(DEFAULT_STUDY)
            st.success("已关联训练画像和实际实验；历史归档未修改。")
        roots = [dict(r) for r in store.conn.execute("SELECT dataset_id,driver_id FROM feedback_roots ORDER BY dataset_id,driver_id")]
        if not roots:
            st.info("尚无关联的仿真画像。先关联第五轮归档；无实际验证的候选始终保持待验证。")
            return
        identity = st.selectbox("反馈目标用户 [来源, ID]", [json.dumps([r["dataset_id"], r["driver_id"]]) for r in roots], key="feedback_user")
        dataset, driver = json.loads(identity)
        state = store.state(dataset, driver)
        st.write(f"当前仿真画像：{dataset} / {driver} / v{state['active_version']}；下次实验计划：{state['scheduled_version'] or '无'}")
        st.caption("此指针与“已保存画像”的离线查看版本独立；正在运行的实验使用开始时冻结的快照。")
        st.json(store.policy_for(dataset, driver, state["active_version"]), expanded=False)
        experiments = store.experiments(dataset, driver)
        if experiments:
            selected = st.selectbox("关联实验（确定基础版本和场景）", [e["run_id"] for e in experiments],
                format_func=lambda key: next(f"{e['scenario']} · v{e['version']} · {key}" for e in experiments if e["run_id"] == key), key="feedback_experiment")
            experiment = next(e for e in experiments if e["run_id"] == selected)
            st.caption("仅在下一次指定行程开始时接入临时偏好；不在行驶中读取表单或改变长期版本。")
            if st.button("开始一条新的反馈", key="feedback_new"):
                st.session_state["feedback_request_key"] = uuid4().hex
            if "feedback_request_key" not in st.session_state:
                st.session_state["feedback_request_key"] = uuid4().hex
            with st.form("structured_feedback"):
                kind = st.selectbox("反馈选项", list(LABELS), format_func=LABELS.get, key="feedback_kind")
                scope = st.radio("作用范围", ["long_term", "temporary"], format_func=lambda s: "作为长期偏好的候选更新" if s == "long_term" else "仅本次行程", key="feedback_scope")
                provider = st.text_input("反馈提供者（操作者标识）", "local_operator", key="feedback_provider")
                demo = st.checkbox("这是演示反馈", value=True, key="feedback_demo")
                trip_id = st.text_input("仅本次行程：指定未来实验 trip_id（长期留空）", key="feedback_trip")
                st.caption("同一提交标识重复提交会去重。新反馈请使用上方按钮；不支持自由文本自动解释。")
                submitted = st.form_submit_button("保存反馈并创建候选")
            if submitted:
                result = store.submit(dataset_id=dataset, driver_id=driver, base_version=experiment["version"], run_id=selected,
                    kind=kind, scenario=experiment["scenario"], scope=scope, provider=provider, source="streamlit_form",
                    provider_role="demo" if demo else "operator", idempotency_key=st.session_state["feedback_request_key"],
                    trip_id=trip_id or None)
                st.success(f"已保存候选 {result['candidate_id']}：{STATUS[result['status']]}。")
        candidates = store.candidates(dataset, driver)
        if candidates:
            st.dataframe(pd.DataFrame([{k: c[k] for k in ("candidate_id", "version", "base_version", "kind", "scenario", "scope", "provider", "demo_feedback", "status", "trip_id")} for c in candidates]), hide_index=True)
            selected_id = st.selectbox("查看候选与验证结果", [c["candidate_id"] for c in candidates], key="feedback_candidate")
            c = store.candidate(selected_id)
            st.write("状态：" + STATUS[c["status"]])
            st.dataframe(pd.DataFrame(c["changes"]), hide_index=True)
            if c["scope"] == "temporary":
                st.write(f"仅行程 {c['trip_id']} / {c['scenario']}；最晚开始时间 UTC {c['expires_at_utc']}，行程结束失效。")
                st.write("行程记录：", store.get_trip(c["trip_id"]))
            st.code('.\\.venv-carla-0915\\Scripts\\python.exe -m drivedna_offline.feedback.experiment --database "' + str(store.path) + '" validate --candidate ' + selected_id, language="powershell")
            st.caption("以上命令才会实际启动对照运行。待验证或未通过的临时请求不允许接入驾驶。")
            if c["evaluation"]:
                folder = Path(c["evaluation"]["path"]).parent
                result = json.loads(c["evaluation"]["payload"])
                st.dataframe(pd.DataFrame([{k: p[k] for k in ("pair_id", "target_scene", "relative_improvement", "passed", "failed_checks")} for p in result["pairs"]]), hide_index=True)
                pair_id = st.selectbox("前后曲线", [p["pair_id"] for p in result["pairs"]], key="feedback_pair")
                pair = next(p for p in result["pairs"] if p["pair_id"] == pair_id)
                for mode in ("before", "after"):
                    report, rows, _ = load_run(folder / "runs" / pair[mode + "_run_id"] / "report.json")
                    st.write(mode, report["status"], report.get("end_reason"))
                    if rows:
                        frame = pd.DataFrame(rows).set_index("elapsed_s")
                        for column in ("speed_mps", "acceleration_mps2", "jerk_mps3"):
                            st.line_chart(frame[[column]])
                    st.json(report.get("metrics", {}), expanded=False)
                st.json(result["limitations"])
                if (folder / "report.html").is_file():
                    st.download_button("下载前后对照 HTML", (folder / "report.html").read_bytes(), "feedback_report.html", "text/html")
            if c["scope"] == "long_term" and st.button("安排启用此通过版本（下次实验）", disabled=c["status"] != "passed", key="feedback_activate"):
                store.schedule(dataset, driver, c["version"], provider if experiments else "local_operator")
                st.success("已安排；当前运行的快照不变。下次实验开始后生效。")
        root = store.root(dataset, driver)
        versions = [root["version"]] + [c["version"] for c in candidates if c["version"] is not None and c["status"] == "passed"]
        rollback = st.selectbox("恢复历史仿真版本", versions, key="feedback_rollback_version")
        if st.button("安排恢复历史版本（下次实验）", key="feedback_rollback"):
            store.schedule(dataset, driver, rollback, "streamlit_operator")
            st.success("恢复请求已持久保存，全部历史保留。")
        with st.expander("启用／过期／回滚历史"):
            st.json(store.history(dataset, driver), expanded=False)
