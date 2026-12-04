"""Archive-only panel for algorithm extensions; no execution imports."""
from pathlib import Path
import pandas as pd
import streamlit as st
from drivedna_offline.simulation.common import ROOT,read_json,file_digest
from .report import kalman_table,hybrid_table


def render_extensions():
    paths=sorted((ROOT/'reports/algorithm_extensions').glob('*/manifest.json'),reverse=True)
    if not paths:return
    with st.expander('新增算法与适用范围验证',expanded=True):
        path=st.selectbox('扩展算法归档',paths,format_func=lambda p:p.parent.name,key='extension_archive')
        m=read_json(path)
        if m['status']=='running':st.info('离线任务运行中。');return
        try:
            for name,expected in m['artifacts'].items():
                p=(ROOT/name).resolve();p.relative_to(ROOT.resolve())
                if file_digest(p)!=expected:raise ValueError('归档校验失败：'+name)
        except (ValueError,OSError) as exc:st.error(str(exc));return
        st.write('离线执行：'+m['status']+'；新 CARLA 运行：'+str(m['new_carla_runs']))
        st.dataframe(pd.DataFrame([{'算法':k,'实际状态':v} for k,v in m.get('algorithms',{}).items()]),hide_index=True)
        model=ROOT/'models/algorithm_extensions'/m['run_id']
        if (model/'kalman.json').exists():
            st.caption('相同锚点的一步速度创新；不是未来 3 秒预测模型对照。')
            st.dataframe(kalman_table(read_json(model/'kalman.json')),hide_index=True)
        if (model/'hybrid.json').exists():
            st.caption('历史日志单步动力学验证；不能代替完整闭环验证。')
            st.dataframe(hybrid_table(read_json(model/'hybrid.json')),hide_index=True)
        st.json(read_json(path.parent/'uncertainty.json') if (path.parent/'uncertainty.json').exists() else {})
        for line in m.get('limitations',[]):st.caption(line)
        st.caption(str(path.parent/'report.html'))
        if (path.parent/'report.html').exists():st.download_button('下载算法补齐报告',(path.parent/'report.html').read_bytes(),'algorithm_extensions.html','text/html')
