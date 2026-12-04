"""Read-only completed shadow archives; no runtime or training import."""
from pathlib import Path
import pandas as pd
import streamlit as st
from drivedna_offline.simulation.common import ROOT, read_json

REPORTS=ROOT/'reports/round9'


def render_shadow():
    st.header('影子预测 · 模型只观察，原控制器驾驶')
    st.caption('使用仿真真值。预测未用于目标速度、油门、制动或转向，也未激活个人偏好。')
    archives=sorted(REPORTS.glob('*/shadow_summary.json'),reverse=True)
    if not archives:
        st.info('尚无完成评价的影子实验。请从命令行执行；页面不会启动仿真。'); return
    path=st.selectbox('已完成影子归档',archives,format_func=lambda p:p.parent.name,key='shadow_run')
    folder=Path(path).parent; summary=read_json(path)
    st.write({k:summary[k] for k in ('phase','actual_runs','planned_runs','driving_passed','driving_failed','not_executed','non_interference_status')})
    st.dataframe(pd.DataFrame(summary['effects']),hide_index=True)
    st.warning('仿真标签来自原控制器；这不是驾驶员风格、满意度或闭环能力验证。重复与重叠窗口不增加独立驾驶员数。')
    scenario=st.selectbox('场景',sorted({r['scenario'] for r in summary['runs']}),key='shadow_scenario')
    runs=[r for r in summary['runs'] if r['scenario']==scenario]
    st.dataframe(pd.DataFrame([{k:r[k] for k in ('run_id','mode','status','end_reason','simulation_seconds','runtime_wall_seconds')} for r in runs]),hide_index=True)
    st.dataframe(pd.read_csv(folder/'forecast_metrics.csv').query('scenario == @scenario'),hide_index=True)
    st.json({'coverage':[c for c in summary['coverage'] if c['scenario']==scenario],'latency':summary['latency']},expanded=False)
    cases=[c for c in read_json(folder/'cases.json') if c['scenario']==scenario]
    if cases:
        case=cases[st.selectbox('固定／最差案例',list(range(len(cases))),format_func=lambda i:cases[i]['task_id'],key='shadow_case')]
        chart=pd.DataFrame({'未来偏移秒':[(i+1)*.1 for i in range(30)],'实际速度':case['true_future_speed_mps'],**case['predictions']}).set_index('未来偏移秒')
        st.line_chart(chart); st.caption('速度单位 m/s；选择原因：'+', '.join(case['selection_reasons']))
        st.line_chart(chart.drop(columns='实际速度').subtract(chart['实际速度'],axis=0))
        st.caption('预测减实际速度，误差单位 m/s。')
    run_id=st.selectbox('原始行驶记录',[r['run_id'] for r in runs],key='shadow_driving_run')
    steps=folder/'runs'/run_id/'steps.csv'
    if steps.exists():
        frame=pd.read_csv(steps).set_index('elapsed_s')
        st.line_chart(frame[['speed_mps','target_speed_mps']]); st.line_chart(frame[['acceleration_mps2']]); st.line_chart(frame[['jerk_mps3']])
    with st.expander('配置、失败原因和清理'):
        st.json(read_json(folder/'resolved_config.json'))
        st.json([r for r in runs if r['run_id']==run_id]); st.json(read_json(folder/'failure_cases.json'))
    st.download_button('下载总结', (folder/'summary.md').read_text(encoding='utf-8'),file_name=folder.name+'_summary.md')
