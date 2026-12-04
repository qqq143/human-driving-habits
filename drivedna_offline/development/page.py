"""Read-only development reports; never open held-out labels or start training."""
from pathlib import Path
import pandas as pd
import streamlit as st
from drivedna_offline.round8.common import ROOT,read_json,load_sealed,verify_files

REPORTS=ROOT/'reports/round8_development'


def render_development():
    st.header('改进候选 · 开发验证')
    st.warning('这里只使用训练／验证行程。验证结果参与候选选择，独立测试未执行，候选未启用。')
    paths=sorted(REPORTS.glob('*/artifact_location.json'),reverse=True)
    if not paths: st.info('尚无开发候选报告。');return
    path=st.selectbox('开发实验',paths,format_func=lambda p:p.parent.name,key='development_run')
    folder=Path(read_json(path)['run_folder']);summary=load_sealed(folder/'summary.json')
    verify_files(folder,summary['artifacts'])
    st.write('停车候选：',summary['stop']['development_status'],'画像交互候选：',summary['profile']['development_status'])
    st.json({'stop':summary['stop'],'profile':summary['profile']},expanded=False)
    metrics=pd.read_csv(folder/'metrics.csv')
    experiment=st.selectbox('候选范围',sorted(metrics.experiment.unique()),key='development_experiment')
    view=metrics[metrics.experiment.eq(experiment)&metrics.role.eq('validation')]
    st.dataframe(view,hide_index=True)
    cases=[c for c in load_sealed(folder/'cases.json')['cases'] if c['experiment']==experiment]
    if cases:
        selected=st.selectbox('验证集固定／最差案例',range(len(cases)),format_func=lambda i:f"{cases[i]['sample']['driver_id']} / {cases[i]['sample']['trip_id']} / {cases[i]['sample']['anchor_s']} s",key='development_case')
        case=cases[selected]
        st.json(case['sample'],expanded=False)
        st.line_chart(pd.DataFrame({'true_speed_mps':case['true_future_speed_mps'],**case['predictions_mps']},index=[round((i+1)*.1,1) for i in range(30)]))
    st.download_button('下载开发验证报告',(path.parent/'report.html').read_bytes(),'development_report.html','text/html')
    st.caption('原第八轮测试结论保持不变；只有新增确认行程才能检验候选的独立效果。')
