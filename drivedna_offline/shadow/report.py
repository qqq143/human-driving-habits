"""Offline scoring of immutable predictions against subsequently observed states."""
import argparse
from collections import Counter
import html
import json
from pathlib import Path
import numpy as np
import pandas as pd
from drivedna_offline.simulation.common import ROOT, read_json, write_json, file_digest, digest
from drivedna_offline.simulation.logging import read_steps
from .history import adapt_state

METHODS=('constant_speed','constant_acceleration','ridge')


def read_events(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()] if Path(path).exists() else []


def score_run(folder, plan, config, contract, world_step=.05):
    rows=read_steps(folder/'steps.csv') if (folder/'steps.csv').exists() else []
    events=read_events(folder/'shadow_events.jsonl')
    triggers=[e for e in events if e['kind']=='trigger']
    completions={e['task_id']:e for e in events if e['kind']=='completion'}
    statuses=Counter(); forecasts=[]; latency=[]
    t=np.array([r['simulation_time_s'] for r in rows]); offsets=contract['output_offsets_seconds']
    for trigger in triggers:
        completion=completions.get(trigger['task_id'],{})
        status=completion.get('status','missing_completion') if trigger['status']=='submitted' else trigger['status']
        statuses[status]+=1
        if completion:
            timing={k:completion.get(k) for k in ('queue_seconds','inference_seconds','total_seconds')}
            timing['valid_cross_process_clock']=(timing['queue_seconds'] is None or
                (timing['total_seconds'] is not None and 0 <= timing['queue_seconds'] <= timing['total_seconds']+1e-6))
            latency.append(timing)
        if status!='success':
            forecasts.append({'task_id':trigger['task_id'],'status':status,'reason':completion.get('reason',trigger.get('reason')),
                              'anchor_elapsed_s':trigger['anchor_elapsed_s'],'scorable':False}); continue
        if completion['episode_id']!=plan['run_id']: raise ValueError('Cross-episode result cannot be scored')
        predicted=completion['predictions']
        if set(predicted)!=set(METHODS) or any(np.asarray(v).shape!=(30,) or not np.isfinite(v).all() for v in predicted.values()):
            raise ValueError('Invalid successful prediction must not be scored')
        truth=[]; reasons=[]
        anchor_indices=np.flatnonzero(np.abs(t-trigger['cutoff_sim_time_s'])<=config['sampling_tolerance_seconds'])
        anchor=int(anchor_indices[0]) if len(anchor_indices)==1 else None
        for offset in offsets:
            indices=np.flatnonzero(np.abs(t-trigger['cutoff_sim_time_s']-offset)<=config['sampling_tolerance_seconds'])
            reason=None; value=None
            if anchor is None or len(indices)!=1: reason='future_label_unavailable'
            else:
                index=int(indices[0]); span=rows[anchor:index+1]
                if any(span[i]['frame']!=span[i-1]['frame']+1 for i in range(1,len(span))): reason='future_frame_gap'
                elif any(abs(span[i]['simulation_time_s']-span[i-1]['simulation_time_s']-world_step)>config['sampling_tolerance_seconds'] for i in range(1,len(span))): reason='future_clock_gap'
                elif any(adapt_state(r,config)[0] is None for r in span): reason='future_invalid_state'
                else: value=rows[index]['speed_mps']
            truth.append(value); reasons.append(reason)
        forecasts.append({'task_id':trigger['task_id'],'status':'success','anchor_elapsed_s':trigger['anchor_elapsed_s'],
            'cutoff_sim_time_s':trigger['cutoff_sim_time_s'],'input_start_sim_time_s':trigger['input_start_sim_time_s'],
            'frame_id':trigger['frame_id'],'history_speed_mps':trigger['features'][:51],
            'predictions':predicted,'true_future_speed_mps':truth,'label_exclusion_reasons':reasons,
            'scorable':all(v is not None for v in truth),'outside_train_range_features':completion.get('outside_train_range_features'),
            'max_abs_training_z':completion.get('max_abs_training_z')})
    metric=[]
    for horizon,indices in [('1s',[9]),('2s',[19]),('3s',[29]),('sequence',list(range(30)))]:
        common=[f for f in forecasts if f['status']=='success' and all(f['true_future_speed_mps'][i] is not None for i in indices)]
        for method in METHODS:
            error=np.array([[f['predictions'][method][i]-f['true_future_speed_mps'][i] for i in indices] for f in common])
            metric.append({'run_id':plan['run_id'],'scenario':plan['scenario'],'method':method,'horizon':horizon,
                           'sample_windows':len(common),'forecast_points':len(common)*len(indices),
                           'mae_mps':float(np.mean(np.abs(error))) if error.size else None,
                           'mse_mps2':float(np.mean(error**2)) if error.size else None,
                           'rmse_mps':float(np.sqrt(np.mean(error**2))) if error.size else None})
    successful=[f for f in forecasts if f['status']=='success']; scoreable=[f for f in successful if f['scorable']]
    ready=sum(t['status'] not in ('warming_up','invalid_input','missed_anchor') for t in triggers)
    coverage={'run_id':plan['run_id'],'scenario':plan['scenario'],'planned':len(triggers),'valid_history':ready,
              'submitted':sum(t['status']=='submitted' for t in triggers),'successful':len(successful),'full_sequence_scorable':len(scoreable),
              'success_over_planned':len(successful)/len(triggers) if triggers else None,
              'success_over_valid_history':len(successful)/ready if ready else None,
              'status_counts':dict(statuses),'incomplete_future_labels':len(successful)-len(scoreable),
              'outside_train_range_windows':sum(f['outside_train_range_features']>0 for f in successful),
              'z_over_threshold_windows':sum(f['max_abs_training_z']>config['out_of_distribution_z'] for f in successful)}
    chosen={}
    for label,index in [('first',0),('middle',len(scoreable)//2),('last',len(scoreable)-1)]:
        if scoreable: chosen.setdefault(scoreable[index]['task_id'],[]).append(label)
    for method in METHODS:
        worst=sorted(scoreable,key=lambda f:(-np.mean((np.array(f['predictions'][method])-f['true_future_speed_mps'])**2),f['task_id']))[:2]
        for f in worst: chosen.setdefault(f['task_id'],[]).append('worst_'+method)
    cases=[dict(f,selection_reasons=chosen[f['task_id']],scenario=plan['scenario'],run_id=plan['run_id']) for f in scoreable if f['task_id'] in chosen]
    return metric,coverage,latency,forecasts,cases


def compare_pair(a,b,report_a,report_b,config):
    if not a or not b: return {'status':'not_verified','reason':'missing_actual_steps'}
    thresholds=config['non_interference']; differences={}; checks={}
    checks['same_steps']=len(a)==len(b)
    checks['consecutive_frames']=all(rows[i]['frame']==rows[i-1]['frame']+1 for rows in (a,b) for i in range(1,len(rows)))
    for group,fields,limit in [('position',['x_m','y_m','z_m'],thresholds['position_m']),
                              ('speed',['speed_mps','target_speed_mps'],thresholds['speed_mps']),
                              ('control',['throttle','brake','steer'],thresholds['control']),('time',['elapsed_s'],thresholds['time_s'])]:
        delta=max(abs(x[field]-y[field]) for x,y in zip(a,b) for field in fields)
        differences[group]=delta; checks[group]=delta<=limit
    for field in ('route_id','map','vehicle','seed','config_hash','software','end_reason','status'):
        checks[field]=report_a.get(field)==report_b.get(field)
    checks['driving_passed']=report_a['status']=='passed' and report_b['status']=='passed'
    checks['cleanup']=all(r.get('cleanup',{}).get('success') is True for r in (report_a,report_b))
    return {'status':'passed' if all(checks.values()) else 'failed','checks':checks,'max_abs_difference':differences,
            'default_steps':len(a),'shadow_steps':len(b),'frame_comparison':'relative frame count; absolute episode frame IDs are not compared'}


def percentiles(values):
    clean=[float(v) for v in values if v is not None and np.isfinite(v)]
    return {'n':len(clean),'p50_ms':float(np.percentile(clean,50)*1000) if clean else None,
            'p95_ms':float(np.percentile(clean,95)*1000) if clean else None,'max_ms':max(clean)*1000 if clean else None}


def evaluate(folder):
    folder=Path(folder).resolve(); manifest=read_json(folder/'run_manifest.json')
    if manifest['status']!='finished': raise ValueError('Only finished archives can be evaluated')
    for name,checksum in manifest['artifacts'].items():
        if file_digest(folder/name)!=checksum: raise ValueError('Runtime artifact changed: '+name)
    config=read_json(folder/'resolved_config.json'); contract=read_json(folder/'model_contract.json'); suite=read_json(folder/'suite.json')
    if digest(config)!=manifest['config_hash'] or suite['manifest_hash']!=manifest['suite_hash'] or digest({k:v for k,v in suite.items() if k!='manifest_hash'})!=suite['manifest_hash']:
        raise ValueError('Frozen configuration changed')
    if contract['contract_hash']!=manifest['contract_hash'] or digest({k:v for k,v in contract.items() if k!='contract_hash'})!=manifest['contract_hash']:
        raise ValueError('Frozen contract changed')
    metrics=[]; coverages=[]; latencies=[]; cases=[]; all_forecasts=[]; runs=[]; pairs={}; per_run_latency=[]
    for plan in suite['plans']:
        run_folder=folder/'runs'/plan['run_id']; report=read_json(run_folder/'report.json')
        rows=read_steps(run_folder/'steps.csv') if (run_folder/'steps.csv').exists() else []
        pairs.setdefault(plan['pair_id'],{})[plan['mode']]=(rows,report)
        run_info={k:report.get(k) for k in ('run_id','scenario','mode','status','end_reason','metrics','error','cleanup','runtime_wall_seconds')}
        run_info['simulation_seconds']=rows[-1]['elapsed_s'] if rows else None
        run_info['sim_seconds_per_wall_second']=run_info['simulation_seconds']/report['runtime_wall_seconds'] if rows and report.get('runtime_wall_seconds') else None
        if plan['mode']=='shadow':
            m,c,l,f,cs=score_run(run_folder,plan,config,contract,suite['config']['fixed_delta_seconds'])
            metrics.extend(m); coverages.append(c); latencies.extend(l); cases.extend(cs)
            all_forecasts.extend([dict(row,run_id=plan['run_id'],scenario=plan['scenario']) for row in f])
            run_info['worker_cleanup']=read_json(run_folder/'shadow_cleanup.json') if (run_folder/'shadow_cleanup.json').exists() else None
            per_run_latency.append({'run_id':plan['run_id'],'invalid_cross_process_clock':sum(not v['valid_cross_process_clock'] for v in l),
                                    **{k:percentiles([v[k] for v in l if k!='queue_seconds' or v['valid_cross_process_clock']]) for k in ('queue_seconds','inference_seconds','total_seconds')}})
        runs.append(run_info)
    non_interference=[]
    for pair,modes in pairs.items():
        if set(modes)!= {'default','shadow'}: result={'status':'not_verified','reason':'pair_missing'}
        else:
            a,ra=modes['default']; b,rb=modes['shadow']; result=compare_pair(a,b,ra,rb,config)
        non_interference.append(dict(result,pair_id=pair))
    aggregates=[]
    for scope,group in [('all','all')]+[('scenario',s) for s in sorted({r['scenario'] for r in runs})]:
        subset=[m for m in metrics if scope=='all' or m['scenario']==group]
        for method in METHODS:
            for horizon in ('1s','2s','3s','sequence'):
                selected=[m for m in subset if m['method']==method and m['horizon']==horizon and m['sample_windows']]
                aggregates.append({'scope':scope,'group':group,'method':method,'horizon':horizon,
                    'runs':len(selected),'windows':sum(m['sample_windows'] for m in selected),
                    'mae_mps':float(np.mean([m['mae_mps'] for m in selected])) if selected else None,
                    'rmse_mps':float(np.sqrt(np.mean([m['mse_mps2'] for m in selected]))) if selected else None,
                    'aggregation':'equal run MSE then sqrt; equal run MAE, not window-weighted'})
    effects=[]
    for group in sorted({a['group'] for a in aggregates}):
        a={m['method']:m for m in aggregates if m['group']==group and m['horizon']=='sequence'}
        if a['ridge']['rmse_mps'] is None: effects.append({'group':group,'status':'insufficient_evidence'}); continue
        simple=min(a[k]['rmse_mps'] for k in METHODS[:2]); model=a['ridge']['rmse_mps']
        effects.append({'group':group,'status':'improved' if model<simple else 'degraded' if model>simple else 'unchanged',
                        'best_simple_rmse_mps':simple,'ridge_rmse_mps':model,'relative_gain':(simple-model)/simple if simple else None})
    actual=sum(r['simulation_seconds'] is not None for r in runs)
    result={'run_id':folder.name,'phase':manifest['phase'],'source_kind':'actual_carla_simulation','ground_truth':'使用仿真真值',
        'planned_runs':len(runs),'actual_runs':actual,'driving_passed':sum(r['status']=='passed' for r in runs),
        'driving_failed':sum(r['status']=='failed' for r in runs),'not_executed':sum(r['status']=='not_executed' for r in runs),
        'non_interference_status':'passed' if non_interference and all(p['status']=='passed' for p in non_interference) else 'failed' if actual else 'not_verified',
        'effects':effects,'coverage':coverages,'runs':runs,'aggregate_metrics':aggregates,
        'latency_integrity_status':'failed' if any(not v['valid_cross_process_clock'] for v in latencies) else 'passed' if latencies else 'not_measured',
        'invalid_cross_process_clock_count':sum(not v['valid_cross_process_clock'] for v in latencies),
        'latency':{k:percentiles([v[k] for v in latencies if k!='queue_seconds' or v['valid_cross_process_clock']]) for k in ('queue_seconds','inference_seconds','total_seconds')},
        'counts':dict(sum((Counter(c['status_counts']) for c in coverages),Counter())),
        'model_run':contract['source_run_id'],'model_contract_hash':contract['contract_hash'],'fault':manifest['fault'],
        'limits':['Labels are actual default-controller simulation speeds, not human preference or real driver style.',
                  'No prediction enters control; no model fitting or profile activation; original real-data tests stay frozen.',
                  'Overlapping windows are not independent runs; three deterministic repeats do not prove broader generalization.',
                  'Synchronous simulation speed and wall latency are measured separately; no real-time guarantee.',
                  'Only common successful windows are scored; all planned triggers and missing future labels separately reported.']}
    pd.DataFrame(metrics).to_csv(folder/'forecast_metrics.csv',index=False,encoding='utf-8')
    pd.DataFrame(aggregates).to_csv(folder/'aggregate_metrics.csv',index=False,encoding='utf-8')
    write_json(folder/'non_interference.json',non_interference); write_json(folder/'latency.json',{'overall':result['latency'],'by_run':per_run_latency})
    write_json(folder/'forecast_results.json',all_forecasts); write_json(folder/'cases.json',cases)
    write_json(folder/'failure_cases.json',[f for f in all_forecasts if f['status']!='success' or not f['scorable']])
    result['report_code_sha256']=file_digest(Path(__file__))
    write_json(folder/'shadow_summary.json',result)
    return result


def render(folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from io import StringIO
    folder=Path(folder); result=evaluate(folder); cases=read_json(folder/'cases.json')
    lines=['# 第九轮：影子预测实测','',f"运行 `{folder.name}`；阶段 {result['phase']}。",
        '',f"实际运行 {result['actual_runs']}/{result['planned_runs']}，行驶通过 {result['driving_passed']}，失败 {result['driving_failed']}，未执行 {result['not_executed']}。",
        '',f"非干扰：{result['non_interference_status']}。模型仅观察，车辆由原控制器驾驶。",
        '', '预测效果（按运行等权，单位 m/s）：', '', '```json',json.dumps(result['effects'],ensure_ascii=False,indent=2),'```',
        '', '时限与覆盖：', '', '```json',json.dumps({'latency_integrity':result['latency_integrity_status'],
            'invalid_clock_count':result['invalid_cross_process_clock_count'],'latency':result['latency'],'trigger_status_counts':result['counts']},ensure_ascii=False,indent=2),'```',
        '', '局限：'+' '.join(result['limits']), '',
        '逐运行／场景／1、2、3 秒和完整序列指标见 forecast_metrics.csv、aggregate_metrics.csv；全部计划触发见各运行 shadow_events.jsonl。',
        '预测提交日志不回写标签；离线 forecast_results.json 才关联随后到达的同 episode 实际状态。',
        '个人画像效果未追加验证；闭环驾驶、真实车辆、满意度和独立真人测试均未执行。']
    (folder/'summary.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    blocks=["<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>CARLA 影子预测</title><style>body{max-width:1200px;margin:30px auto;font:16px/1.6 system-ui}table{border-collapse:collapse;font-size:13px}td,th{padding:7px;border:1px solid #ddd}pre{white-space:pre-wrap}svg{max-width:100%}section{margin:24px 0;padding:16px;background:#f5f7fa}</style>",
            '<h1>第九轮：CARLA 影子预测</h1><p>使用仿真真值。学习模型不参与驾驶；此处评价原控制器行为的预测误差。</p>',
            '<pre>'+html.escape('\n'.join(lines))+'</pre>', '<h2>各次运行</h2>'+pd.DataFrame([{k:r[k] for k in ('scenario','mode','status','end_reason','simulation_seconds','runtime_wall_seconds','sim_seconds_per_wall_second')} for r in result['runs']]).to_html(index=False),
            '<h2>非干扰</h2><pre>'+html.escape(json.dumps(read_json(folder/'non_interference.json'),indent=2))+'</pre>',
            '<h2>逐运行指标</h2>'+pd.read_csv(folder/'forecast_metrics.csv').to_html(index=False,na_rep='缺失'),
            '<h2>覆盖与失败</h2><pre>'+html.escape(json.dumps(result['coverage'],indent=2))+'</pre>']
    for scenario in sorted({r['scenario'] for r in result['runs']}):
        fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
        for run in [r for r in result['runs'] if r['scenario']==scenario]:
            path=folder/'runs'/run['run_id']/'steps.csv'
            if not path.exists(): continue
            frame=pd.read_csv(path); label=run['run_id'].split('_')[1]+' '+run['mode']
            axes[0,0].plot(frame.x_m,frame.y_m,label=label)
            for ax,field in zip([axes[0,1],axes[1,0],axes[1,1]],['speed_mps','acceleration_mps2','jerk_mps3']):
                ax.plot(frame.elapsed_s,frame[field],label=label)
        for ax,xlabel,ylabel in [(axes[0,0],'World X (m)','World Y (m)'),(axes[0,1],'Episode seconds','Speed (m/s)'),
                                  (axes[1,0],'Episode seconds','Acceleration (m/s²)'),(axes[1,1],'Episode seconds','Jerk (m/s³)')]:
            ax.set(xlabel=xlabel,ylabel=ylabel); ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=7); fig.suptitle(scenario+' - all actual repeats')
        stream=StringIO(); fig.savefig(stream,format='svg'); plt.close(fig)
        svg=stream.getvalue(); blocks.append('<section><h2>'+scenario+' 全部运行曲线</h2>'+svg[svg.index('<svg'): ]+'</section>')
    for case in cases:
        fig,ax=plt.subplots(figsize=(9,3),layout='constrained')
        ax.plot(np.arange(-50,1)*.1,case['history_speed_mps'],label='Observed history')
        ax.plot(np.arange(1,31)*.1,case['true_future_speed_mps'],label='Actual future',color='black')
        for method in METHODS: ax.plot(np.arange(1,31)*.1,case['predictions'][method],label=method)
        ax.set(xlabel='Seconds relative to cutoff',ylabel='Speed (m/s)',title=case['scenario']+' t='+str(case['anchor_elapsed_s']))
        ax.legend(); ax.grid(alpha=.2); stream=StringIO(); fig.savefig(stream,format='svg'); plt.close(fig)
        svg=stream.getvalue(); blocks.append('<section><h3>'+html.escape(case['task_id'])+'</h3><p>'+html.escape(', '.join(case['selection_reasons']))+'</p>'+svg[svg.index('<svg'): ]+'</section>')
    blocks.append('</html>'); (folder/'report.html').write_text('\n'.join(blocks),encoding='utf-8')
    return result


def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',required=True,type=Path); a=p.parse_args()
    r=render(a.run); print(json.dumps({k:r[k] for k in ('run_id','actual_runs','driving_passed','non_interference_status','effects','counts')},ensure_ascii=False))


if __name__=='__main__': main()
