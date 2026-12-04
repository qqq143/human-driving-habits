"""Read-only view of already archived training results."""
from pathlib import Path
import pandas as pd
import streamlit as st
from .common import REPORTS, load_sealed, read_json
from .report import load_result


def render_round8():
    st.header('训练结果 · 第八轮')
    st.caption('共享预测与匹配历史画像对照；刷新、筛选不会训练或启用驾驶策略。')
    archives=sorted(REPORTS.glob('*/artifact_location.json'),reverse=True)
    if not archives: st.info('尚无第八轮报告。'); return
    path=st.selectbox('第八轮实验',archives,format_func=lambda p:p.parent.name,key='round8_run')
    folder=Path(read_json(path)['run_folder']); result=load_result(folder)
    st.write('数据覆盖：',result.get('coverage','unknown'),'共享流程：',result.get('training_status','未执行'),'画像对照：',result.get('profile_status','未执行'))
    st.warning('部分 Sample；drive_211 为已暴露探索性留出。车型／道路与驾驶员存在混杂，不能据此证明个人风格的因果收益。')
    st.dataframe(pd.read_csv(path.parent/'data_inventory.csv'),hide_index=True)
    if result.get('evaluation_status')!='completed': st.json(result); return
    data=pd.read_csv(folder/'metrics.csv')
    experiment=st.selectbox('实验范围',sorted(data.experiment.unique()),key='round8_experiment')
    scope=st.selectbox('分组视角',['driver_equal','window_all','driver','vehicle','driver_vehicle','trip','scene','test_exposure'],key='round8_scope')
    selected=data[data.experiment.eq(experiment)&data.scope.eq(scope)]
    group=st.selectbox('用户／车型／行程',sorted(selected.group.unique()),key='round8_group')
    methods=st.multiselect('查看模型',sorted(selected.method.unique()),default=sorted(selected.method.unique()),key='round8_methods')
    st.dataframe(selected[selected.group.eq(group)&selected.method.isin(methods)],hide_index=True)
    st.json(result['effects'],expanded=False)
    cases=[c for c in load_sealed(folder/'cases.json')['cases'] if c['experiment']==experiment]
    if cases:
        case=st.selectbox('固定及最差案例',range(len(cases)),format_func=lambda i:f"{cases[i]['sample']['driver_id']} / {cases[i]['sample']['trip_id']} / {cases[i]['sample']['role']} / {cases[i]['sample']['anchor_s']} s",key='round8_case')
        c=cases[case]; st.json({'sample':c['sample'],'selection':c['selection_reasons']},expanded=False)
        curve=pd.DataFrame({'true_speed_mps':c['true_future_speed_mps'],**{k:v for k,v in c['predictions_mps'].items() if k in methods}},index=[round((i+1)*.1,1) for i in range(30)])
        st.line_chart(curve)
    st.download_button('下载完整实验报告', (path.parent/(experiment+'_report.html')).read_bytes(),experiment+'_report.html','text/html')
