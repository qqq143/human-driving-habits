"""Read-only acquisition and validation archives; no control/training imports."""
from pathlib import Path
import pandas as pd
import streamlit as st
from drivedna_offline.simulation.common import ROOT,read_json,file_digest


def render_low_speed():
    choices=sorted((ROOT/'reports/low_speed').glob('evaluation_*/manifest.json'),reverse=True)
    if not choices:return
    with st.expander('低速动力学与控制接入',expanded=True):
        selected=st.selectbox('低速评估归档',choices,format_func=lambda p:p.parent.name,key='low_speed_archive')
        m=read_json(selected)
        if m['status']=='running':st.info('评估运行中');return
        try:
            for name,value in m['artifacts'].items():
                p=(ROOT/name).resolve();p.relative_to(ROOT.resolve())
                if file_digest(p)!=value:raise ValueError('评估产物校验失败')
            source=Path(m['capture']).resolve();source.relative_to((ROOT/'reports/low_speed').resolve())
            if file_digest(source/'manifest.json')!=m['capture_sha256']:raise ValueError('采集清单发生变化')
            capture=read_json(source/'manifest.json')
            for name,value in capture['artifacts'].items():
                p=(source/name).resolve();p.relative_to(source)
                if file_digest(p)!=value:raise ValueError('采集数据发生变化')
        except (ValueError,OSError) as exc:st.error(str(exc));return
        st.write('动力学验收：'+m['status']+'；固定踏板采集：'+str(capture['actual_runs'])+' 次。评估和页面刷新均不启动 MPC。')
        st.json(m.get('checks',{'error':m.get('error')}))
        if (selected.parent/'rollout.json').exists():
            st.dataframe(pd.DataFrame(read_json(selected.parent/'rollout.json')['runs']),hide_index=True)
        plan=st.selectbox('查看采集行程',capture['config']['plans'],format_func=lambda p:p['id']+' / '+p['role'],key='low_speed_run')
        folder=source/'runs'/plan['id'];result=read_json(folder/'report.json');st.caption(result['status']+' / '+result['end_reason'])
        if (folder/'steps.csv').exists():
            d=pd.read_csv(folder/'steps.csv')
            if not d.empty:
                st.line_chart(d,x='elapsed_s',y=['speed_mps'])
                st.line_chart(d,x='elapsed_s',y=['acceleration_mps2'])
                st.line_chart(d,x='elapsed_s',y=['jerk_mps3'])
        if (selected.parent/'report.html').exists():st.download_button('下载低速验证报告',(selected.parent/'report.html').read_bytes(),'low_speed.html','text/html')
