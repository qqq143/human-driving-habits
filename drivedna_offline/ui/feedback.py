"""Current feedback view using the original validated store and policy.

The historical feedback.page remains part of frozen software receipts. This
presentation does not change validation, activation, trip or rollback rules.
"""
import json
from pathlib import Path
from uuid import uuid4
import pandas as pd
import streamlit as st

from drivedna_offline.simulation.report import load_run
from drivedna_offline.feedback.cli import DEFAULT_STUDY
from drivedna_offline.feedback.policy import LABELS
from drivedna_offline.feedback.store import FeedbackStore

STATUS = {"passed": "通过", "failed": "未通过", "pending_validation": "待验证"}


def render_feedback(database_path):
    st.header("反馈与成长")
    st.caption("结构化操作者反馈 · 原始统计保留 · 候选先验证 · 下次实验生效 · 可回滚")
    st.info("对公开数据画像的调整记为操作者或演示反馈，不代表原驾驶员认可。候选通过实际验证后才可安排启用。")
    with FeedbackStore(database_path, initialize_profiles=False) as store:
        roots = [dict(r) for r in store.conn.execute("SELECT dataset_id,driver_id FROM feedback_roots ORDER BY dataset_id,driver_id")]
        if not roots:
            st.info("尚无关联的仿真画像。关联已验证归档后可提交反馈。")
            if st.button("关联已验证归档", key="feedback_bootstrap"):
                store.bootstrap(DEFAULT_STUDY)
                st.rerun()
            return
        identity = st.selectbox("反馈目标用户 [来源, ID]", [json.dumps([r["dataset_id"], r["driver_id"]]) for r in roots], key="feedback_user")
        dataset, driver = json.loads(identity)
        state = store.state(dataset, driver)
        st.write(f"当前仿真画像：{dataset} / {driver} / v{state['active_version']}；下次实验计划：{state['scheduled_version'] or '无'}")
        st.caption("此指针与“已保存画像”的离线查看版本独立；正在运行的实验使用开始时冻结的快照。")
        with st.expander("当前驾驶参数详情"):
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
            # Scope is outside the form so temporary fields update immediately.
            scope = st.radio("作用范围", ["long_term", "temporary"], format_func=lambda s: "作为长期偏好的候选更新" if s == "long_term" else "仅本次行程", key="feedback_scope")
            with st.form("structured_feedback"):
                kind = st.selectbox("反馈选项", list(LABELS), format_func=LABELS.get, key="feedback_kind")
                provider = st.text_input("反馈提供者（操作者标识）", "local_operator", key="feedback_provider")
                demo = st.checkbox("这是演示反馈", value=True, key="feedback_demo")
                trip_id = st.text_input("指定未来实验行程", key="feedback_trip") if scope == "temporary" else None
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
            st.dataframe(pd.DataFrame([{"版本":c['version'],"基础版本":c['base_version'],"反馈":LABELS[c['kind']],
                "场景":c['scenario'],"范围":"长期候选" if c['scope']=='long_term' else "本次行程","状态":STATUS[c['status']]} for c in candidates]), hide_index=True)
            selected_id = st.selectbox("查看候选与验证结果", [c["candidate_id"] for c in candidates], key="feedback_candidate")
            c = store.candidate(selected_id)
            st.write("状态：" + STATUS[c["status"]])
            st.dataframe(pd.DataFrame(c["changes"]), hide_index=True)
            if c["scope"] == "temporary":
                st.write(f"仅行程 {c['trip_id']} / {c['scenario']}；最晚开始时间 UTC {c['expires_at_utc']}，行程结束失效。")
                st.write("行程记录：", store.get_trip(c["trip_id"]))
            with st.expander("验证命令与候选技术详情"):
                st.code('.\\.venv-carla-0915\\Scripts\\python.exe -m drivedna_offline.feedback.experiment --database "' + str(store.path) + '" validate --candidate ' + selected_id, language="powershell")
                st.json({k:c[k] for k in ('candidate_id','base_version','provider','demo_feedback','trip_id')})
                st.caption("此命令实际启动对照实验；待验证或未通过的请求不能用于驾驶。")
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
                    with st.expander(mode + " 指标详情"):
                        st.json(report.get("metrics", {}), expanded=False)
                with st.expander("评价范围与局限"):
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
