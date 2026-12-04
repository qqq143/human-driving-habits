"""Standalone charts of all captured runs, including failed and stopped cases."""
from html import escape
import json
import numpy as np
import pandas as pd
from drivedna_offline.simulation.common import read_json


def render(folder,manifest):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from pathlib import Path
    body='<!doctype html><html lang="zh"><meta charset="utf-8"><title>低速动力学验证</title><style>body{font:16px system-ui;max-width:1100px;margin:30px auto;padding:0 15px}pre{white-space:pre-wrap}svg{width:100%;height:auto}td,th{padding:8px;border:1px solid #ccd}table{border-collapse:collapse}</style><h1>低速动力学与控制接入</h1><p>固定踏板辨识不是 MPC 或个人策略通过。使用仿真真值；全部失败和中断保留。</p>'
    body+='<p>本次评估：'+escape(folder.name)+'；状态：'+escape(manifest['status'])+'</p>'
    capture=Path(manifest['capture']);source=read_json(capture/'manifest.json');model=Path(manifest['model_directory'])/'model.json'
    if model.exists():
        body+='<h2>各状态域单步检查</h2>'+pd.DataFrame([{'状态域':k,'训练样本':v['train_samples'],'验证样本':v['validation_samples'],'结果':v['status']} for k,v in read_json(model)['modes'].items()]).to_html(index=False)
    if (folder/'rollout.json').exists():
        body+='<h2>递推验证</h2><p>误差只在完成的窗口可计算；未支持或非物理窗口保留在分母。RMSE 较小不能覆盖支持率失败。</p>'+pd.DataFrame(read_json(folder/'rollout.json')['runs']).drop(columns=['failures','checks']).to_html(index=False,na_rep='缺失')
    body+='<h2>所有采集行程</h2><p>图中 raw norm 为原速度模长；forward 为有符号车身前向投影。未删除尖峰，未平滑真实曲线。</p>'
    charts=folder/'curves';charts.mkdir(exist_ok=True)
    for p in source['config']['plans']:
        run=capture/'runs'/p['id'];status=read_json(run/'report.json')
        body+='<h3>'+escape(p['id']+' / '+p['role']+' / '+status['status'])+'</h3>'
        if not (run/'steps.csv').exists():continue
        d=pd.read_csv(run/'steps.csv')
        if d.empty:continue
        f=pd.read_json(run/'dynamics.jsonl',lines=True)
        fig,axs=plt.subplots(4,1,figsize=(11,8),sharex=True)
        x=d.elapsed_s
        axs[0].plot(x,d.speed_mps,label='raw norm');axs[0].plot(x,f.forward_speed_mps,label='signed forward',alpha=.7);axs[0].set_ylabel('speed m/s')
        axs[1].plot(x,d.acceleration_mps2,label='raw difference');axs[1].plot(x,f.forward_api_acceleration_mps2,label='CARLA forward API',alpha=.7);axs[1].set_ylabel('acceleration m/s2')
        axs[2].plot(x,d.jerk_mps3,label='raw jerk');axs[2].set_ylabel('jerk m/s3')
        axs[3].plot(x,d.throttle,label='throttle');axs[3].plot(x,d.brake,label='brake');axs[3].set_ylabel('command');axs[3].set_xlabel('simulation elapsed seconds')
        for a in axs:a.grid(alpha=.25);a.legend(loc='upper right')
        fig.suptitle(p['id']+' / '+p['role']);fig.tight_layout()
        path=charts/(p['id']+'.svg');fig.savefig(path,format='svg');plt.close(fig)
        svg=path.read_text(encoding='utf-8');body+=svg[svg.index('<svg'):]
    for path in [folder/'manifest.json',folder/'quality.json',folder/'delay_selection.json',folder/'rollout.json',model]:
        if path.exists():body+='<details><summary>'+escape(path.name)+'</summary><pre>'+escape(json.dumps(read_json(path),ensure_ascii=False,indent=2))+'</pre></details>'
    (folder/'report.html').write_text(body+'</html>',encoding='utf-8')
