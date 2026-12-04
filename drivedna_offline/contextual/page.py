"""Read-only contextual experiment browser; no simulation, training or activation imports."""
import json
import pandas as pd
import streamlit as st
from drivedna_offline.simulation.common import ROOT, read_json

REPORTS=ROOT/'reports/round10'
STATUS={'passed':'已通过','failed':'未通过','not_executed':'未执行'}
CASES={'curve_stop':'弯道后停车','low_speed_zone':'低速区域进出','curve_zone_overlap':'弯道与区域重叠'}


def render_contextual():
    st.header('情境驾驶')
    st.caption('查看场景切换、区域约束与实际驾驶结果。此处展示使用仿真真值的研发归档。')
    archives={path:read_json(path) for path in sorted(REPORTS.glob('*/evaluation.json'),reverse=True)}
    has_personal_run=any(r.get('stage')=='personal' and r.get('phase')=='formal' and r.get('actual_runs',0)>0 for r in archives.values())
    if not has_personal_run and (REPORTS/'personal_not_executed.json').exists():
        personal=read_json(REPORTS/'personal_not_executed.json')
        if personal['status']=='not_executed':
            st.warning('个人正式对照未执行：参数校准未通过，候选证据保留，驾驶活动版本未改变。')
    audits=sorted(REPORTS.glob('audit_*/audit.json'),reverse=True)
    if audits:
        with st.expander('真实数据证据与锁定划分'):
            audit=read_json(audits[0]);st.json(audit,expanded=False)
            evidence=read_json(audits[0].parent/'evidence.json')
            st.dataframe(pd.DataFrame([{k:e[k] for k in ('driver_id','vehicle_id','speed_band_mps','maneuver','observed_train_trip_equal_mps2','validation_events','evidence_status')} for e in evidence]),hide_index=True)
    if not archives:
        st.info('尚无评价归档。数据不足、未运行与失败分别保留。');return
    preferred=next((i for i,r in enumerate(archives.values()) if (r['stage'],r['phase'],r['status'])==('uniform','formal','passed')),0)
    path=st.selectbox('情境实验归档',list(archives),index=preferred,format_func=lambda p:p.parent.name,key='context_archive')
    folder=path.parent;result=archives[path]
    manifest=read_json(folder/'context_manifest.json') if (folder/'context_manifest.json').exists() else {}
    mapping=manifest.get('mapping') or {}
    st.write('本次画像：',mapping.get('profile_version') or '统一工程参数；此归档未启用长期画像')
    if (folder/'candidate_receipt.json').exists():
        with st.expander('候选版本和参数映射结果'):
            st.json(read_json(folder/'candidate_receipt.json'),expanded=False)
            st.json(read_json(folder/'mapping.json'),expanded=False)
    left,right=st.columns(2)
    left.metric('本批状态',STATUS.get(result['status'],result['status']))
    right.metric('实际／计划运行',f"{result['actual_runs']} / {result['planned_runs']}")
    st.caption('实验区域仅适用于本次地图与配置；个人习惯相似性和用户认可仍需独立证据。')
    st.dataframe(pd.DataFrame([{'场景':CASES.get(r['case_id'],r['case_id']),'次数':r['repeat'],
        '模式':r['mode'],'状态':STATUS.get(r['status'],r['status']),'结束原因':r['end_reason']} for r in result['reports']]),hide_index=True)
    chosen=st.selectbox('单次情境运行',result['reports'],
        format_func=lambda r:f"{CASES.get(r['case_id'],r['case_id'])} · 第{r['repeat']}次 · {r['mode']} · {STATUS.get(r['status'],r['status'])}",key='context_run')
    failed=[name for name,passed in chosen['checks'].items() if not passed]
    if chosen['status']=='failed':st.error('本次运行未通过：'+(str(chosen['end_reason']) if not failed else '、'.join(failed)))
    m=chosen['metrics'];columns=st.columns(3)
    columns[0].metric('路线完成率',f"{m['route_completion']:.1%}" if m.get('route_completion') is not None else '缺失')
    columns[1].metric('停车误差（m）',f"{m['stop_position_error_m']:.2f}" if m.get('stop_position_error_m') is not None else '缺失')
    columns[2].metric('碰撞事件',str(m['collision_event_count']) if m.get('collision_event_count') is not None else '缺失')
    rf=folder/'runs'/chosen['run_id']
    if (rf/'steps.csv').exists():
        data=pd.read_csv(rf/'steps.csv')
        st.line_chart(data.set_index('elapsed_s')[['speed_mps','target_speed_mps']])
        st.line_chart(data.set_index('elapsed_s')[['acceleration_mps2']])
        st.line_chart(data.set_index('elapsed_s')[['jerk_mps3']])
    if (rf/'context.jsonl').exists():
        cs=[json.loads(x) for x in (rf/'context.jsonl').read_text(encoding='utf-8').splitlines()]
        with st.expander('逐帧模式与约束'):
            st.dataframe(pd.DataFrame([{k:c.get(k) for k in ('elapsed_s','station_m','mode','raw_mode','effective_cap_mps','region_ids','parameter_reasons')} for c in cs]),hide_index=True)
    with st.expander('指标、判定与运行编号'):
        st.json({'run_id':chosen['run_id'],'metrics':m,'behavior':chosen['behavior'],
            'context_metrics':chosen.get('context_metrics'),'checks':chosen['checks'],'pairs':result['pairs'],
            'stage':result['stage'],'phase':result['phase'],'activation':result['activation']},expanded=False)
    with st.expander('冻结配置、来源与限制'):
        if (rf/'context_config.json').exists():st.json(read_json(rf/'context_config.json'),expanded=False)
        else:st.info('本次尚未进入情境初始化。')
    st.download_button('下载本次评价 JSON',path.read_bytes(),file_name='round10_evaluation.json',mime='application/json')
