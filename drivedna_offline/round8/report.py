"""Standalone local reports and integrity-checked read-only archives."""
from pathlib import Path
import html
import json
import pandas as pd
import numpy as np
from .common import REPORTS, load_sealed, read_json, write_json, verify_files, require_inside


def load_result(folder):
    folder=require_inside(folder); prep=load_sealed(folder/'preparation.json')
    if prep['status']!='ready': return prep
    verify_files(folder,prep['input_hashes'])
    verify_files(prep['processed_folder'],prep['processed_hashes'])
    if not (folder/'evaluation.json').exists():
        return {'run_id':prep['run_id'],'training_status':'not_evaluated','coverage':prep['coverage']}
    result=load_sealed(folder/'evaluation.json'); verify_files(folder,result['artifacts'])
    for name in ('shared','personal'):
        frozen=load_sealed(folder/(name+'_frozen.json')); verify_files(folder,frozen['artifacts'])
        if frozen['content_hash']!=result[name+'_frozen_hash']: raise ValueError('Frozen model snapshot mismatch')
    return result


def render(folder):
    folder=require_inside(folder); prep=load_sealed(folder/'preparation.json'); c=read_json(folder/'config.json')
    destination=require_inside(Path(c['report_root'])/prep['run_id']); destination.mkdir(parents=True,exist_ok=True)
    processed=Path(prep['processed_folder']); result=load_result(folder)
    manifest=load_sealed(processed/'manifest.json') if (processed/'manifest.json').exists() else {'entries':[]}
    columns=['trip_key','driver_id','vehicle_id','session_id','status','reason','actual_path','sha256','valid_human_seconds']
    inventory=pd.DataFrame([{k:e.get(k) for k in columns} for e in manifest['entries']],columns=columns)
    inventory.to_csv(destination/'data_inventory.csv',index=False,encoding='utf-8')
    summary={'run_id':prep['run_id'],'data_coverage':manifest.get('coverage','blocked'),'indexed_trips':manifest.get('index_rows'),
        'found_files':manifest.get('found_files'),'status_counts':manifest.get('status_counts'),
        'training_status':result.get('training_status','not_executed'),'profile_status':result.get('profile_status','not_executed'),
        'effects':result.get('effects',[]),'reason':result.get('reason'),'timing_and_memory':{k:result.get(k) for k in ('evaluation_seconds','prediction_seconds','memory')},
        'preparation_seconds':prep.get('prepare_seconds'),'memory_before_windows':prep.get('memory_before_windows'),
        'training':{name:{k:load_sealed(folder/(name+'_frozen.json')).get(k) for k in ('training_status','training_seconds','memory','selected_alpha')}
                    for name in ('shared','personal') if (folder/(name+'_frozen.json')).exists()}}
    write_json(destination/'summary.json',summary)
    (destination/'summary.md').write_text('# 第八轮真实数据结果\n\n数据覆盖：'+summary['data_coverage']+'；训练状态：'+summary['training_status']+
        '；画像对照：'+summary['profile_status']+'。\n\n详细结果与限制见 report.html、shared_report.html、personal_report.html 和 metrics.csv。\n\n```json\n'+
        json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False)+'\n```\n',encoding='utf-8')
    (destination/'data_audit.md').write_text('# 数据验收\n\n本地部分文件不代表 Sample 全量。见 data_inventory.csv 的逐索引状态及缺失清单。\n\n'+
        f"索引 {manifest.get('index_rows')}；找到 {manifest.get('found_files')}；状态 {manifest.get('status_counts')}。\n\n"+
        '身份来自索引；原始文件不修改。旧格式缺少人工标记，排除学习；未知地点／道路／天气保留 unknown。规范表及逐字段质量、排除原因见 '+str(processed)+'。\n',encoding='utf-8')
    style="<style>body{max-width:1250px;margin:30px auto;padding:0 20px;font:16px/1.6 system-ui;background:#f5f7fa;color:#203540}table{border-collapse:collapse;font-size:13px}td,th{padding:6px;border:1px solid #ddd}section{background:white;margin:20px 0;padding:20px;overflow:auto}svg{max-width:100%;height:auto}pre{white-space:pre-wrap}</style>"
    header="<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"+style
    intro='<h1>第八轮：共享预测与历史画像对照</h1><p>5 秒因果输入 → 3 秒车速，单位 m/s。数据覆盖：'+html.escape(summary['data_coverage'])+'</p>'
    limits='<p>旧 drive_211 已暴露，仅探索性；新留出在本轮模型冻结后评价，外部曝光未知。车型与驾驶员混杂，道路场景 unknown。重叠窗口不是独立行程。不证明陌生驾驶员适应或个人风格因果效应。未替换驾驶策略。</p>'
    body=[header,intro,limits,'<section><h2>数据覆盖及缺失文件</h2>'+inventory.to_html(index=False,na_rep='unknown')+'</section>']
    if (processed/'profile_plan.json').exists():
        plan=load_sealed(processed/'profile_plan.json')
        body.append('<section><h2>画像资格与缺口</h2><pre>'+html.escape(json.dumps({k:plan[k] for k in ('status','eligible_users','gaps','wrong_mapping')},ensure_ascii=False,indent=2))+'</pre></section>')
    if (processed/'splits.json').exists():
        splits=pd.DataFrame(load_sealed(processed/'splits.json')['assignments'])
        splits.to_csv(destination/'splits.csv',index=False,encoding='utf-8')
        body.append('<section><h2>完整行程固定划分</h2>'+splits.to_html(index=False)+'</section>')
    if result.get('evaluation_status')=='completed':
        metrics=pd.read_csv(folder/'metrics.csv'); metrics.to_csv(destination/'metrics.csv',index=False,encoding='utf-8')
        effects=pd.DataFrame(result['effects']); body.append('<section><h2>实际效果（负收益保留）</h2>'+effects.to_html(index=False)+'</section>')
        body.append('<section><h2>运行与资源测量</h2><pre>'+html.escape((destination/'summary.md').read_text(encoding='utf-8'))+'</pre></section>')
        cases=load_sealed(folder/'cases.json')['cases']
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        for experiment,label in [('shared','共享模型'),('personal','匹配子集画像对照')]:
            pieces=[header,'<h1>'+label+'</h1>',limits]
            chosen=metrics[metrics.experiment.eq(experiment)]
            if chosen.empty: pieces.append('<p>数据不足，未执行；个性化效果待验证。</p>')
            else:
                pieces.append('<p>所有方法使用相同样本；训练／验证／测试分开报告。等权 RMSE 为各用户 MSE 等权平均后开方。unknown 是缺少道路标签，不是已确认的驾驶场景。</p>')
                for role in ('train','validation','test'):
                    pieces.append('<section><h2>'+role+'</h2>'+chosen[chosen.role.eq(role)].to_html(index=False,na_rep='缺失',float_format=lambda x:f'{x:.5f}')+'</section>')
                for number,case in enumerate(c for c in cases if c['experiment']==experiment):
                    sample=case['sample']; fig,ax=plt.subplots(figsize=(9,3.4),layout='constrained')
                    ax.plot(np.arange(-50,1)*.1,case['history_speed_mps'],label='Observed history',color='gray')
                    ax.plot(np.arange(1,31)*.1,case['true_future_speed_mps'],label='True future',color='black')
                    for name,values in case['predictions_mps'].items(): ax.plot(np.arange(1,31)*.1,values,label=name)
                    ax.axvline(0,color='gray',linestyle='--'); ax.set(xlabel='Relative seconds',ylabel='Speed (m/s)',title=f"{sample['driver_id']} / {sample['trip_id']} / {sample['role']} / t={sample['anchor_s']:.1f}s")
                    ax.grid(alpha=.2); ax.legend(fontsize=8)
                    path=destination/f'{experiment}_case_{number:03d}.svg'; fig.savefig(path); plt.close(fig)
                    svg=path.read_text(encoding='utf-8'); pieces.append('<section><p>'+html.escape(str(sample))+'</p><p>'+html.escape(', '.join(case['selection_reasons']))+'</p>'+svg[svg.index('<svg'):]+'</section>')
            (destination/(experiment+'_report.html')).write_text('\n'.join(pieces)+ '</html>',encoding='utf-8')
        body.append('<p><a href="shared_report.html">共享模型完整指标与固定／最差案例</a> · <a href="personal_report.html">画像对照完整指标与案例</a></p>')
    else: body.append('<p>训练／评价未完成：'+html.escape(str(result))+'</p>')
    (destination/'report.html').write_text('\n'.join(body)+'</html>',encoding='utf-8')
    write_json(destination/'artifact_location.json',{'run_folder':str(folder),'run_id':prep['run_id']})
    return destination
