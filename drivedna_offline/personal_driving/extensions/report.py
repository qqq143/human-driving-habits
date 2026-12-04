"""Readable archived results; no training or runtime control imports."""
from html import escape
import json
import pandas as pd
from drivedna_offline.simulation.common import read_json


def kalman_table(model):
    return pd.DataFrame([
        {'行程':trip, '有效一步样本':cell['samples'],
         'Kalman RMSE (m/s)':cell['innovation_rmse_mps'],
         '恒速 RMSE (m/s)':cell['constant_speed_rmse_mps'],
         '结果': ('样本不足' if cell['innovation_rmse_mps'] is None else
                  '改善' if cell['innovation_rmse_mps']<cell['constant_speed_rmse_mps'] else '未改善')}
        for trip,cell in model.get('validation',{}).items()])


def hybrid_table(model):
    names={'hold':'停车保持','launch':'起步','creep':'蠕行','braking':'制动','moving':'行驶'}
    return pd.DataFrame([
        {'状态域':names.get(mode,mode),'训练样本':cell['train_samples'],
         '验证样本':cell['validation_samples'],'状态':cell['status'],
         '最大单步误差 (m/s)':max((r['peak_mps'] for r in cell.get('validation',[])),default=None)}
        for mode,cell in model.get('modes',{}).items()])


def render_report(folder,model,manifest):
    body='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>算法补齐结果</title>
    <style>body{font:16px system-ui,sans-serif;max-width:1100px;margin:32px auto;padding:0 20px;color:#213047}
    table{border-collapse:collapse;width:100%;margin:20px 0}td,th{border:1px solid #cdd7e0;padding:9px;text-align:left}
    pre{white-space:pre-wrap;overflow-wrap:anywhere}summary{cursor:pointer;padding:10px;background:#edf2f6}</style>
    <h1>算法补齐实际报告</h1><p>离线开发验证；新 CARLA 运行 0 次，驾驶策略未启用。</p>'''
    body+='<p>运行：'+escape(manifest['run_id'])+'；流程状态：'+escape(manifest['status'])+'</p>'
    body+='<h2>算法执行情况</h2>'+pd.DataFrame([
        {'算法':k,'实际状态':v} for k,v in manifest.get('algorithms',{}).items()]).to_html(index=False,border=0)
    for name,label,build in [('kalman.json','Kalman：相同锚点的一步速度创新',kalman_table),
                             ('hybrid.json','分状态动力学：历史日志单步验证',hybrid_table)]:
        if (model/name).exists():
            body+='<h2>'+label+'</h2>'+build(read_json(model/name)).to_html(index=False,border=0,na_rep='缺失',float_format=lambda x:f'{x:.6f}')
    body+='<p>Kalman 结果不是未来 3 秒预测模型对照。动力学单步误差通过，也不代表闭环或完整轨迹通过。</p>'
    body+='<h2>局限</h2><ul>'+''.join('<li>'+escape(x)+'</li>' for x in manifest.get('limitations',[]))+'</ul>'
    body+='<h2>参数、样本与来源详情</h2>'
    for name,value in [('执行清单',manifest)]+[(p.name,read_json(p)) for p in list(model.glob('*.json'))+list(folder.glob('*.json')) if p.name not in ('manifest.json','config.json')]:
        body+='<details><summary>'+escape(name)+'</summary><pre>'+escape(json.dumps(value,ensure_ascii=False,indent=2))+'</pre></details>'
    (folder/'report.html').write_text(body+'</html>',encoding='utf-8')
