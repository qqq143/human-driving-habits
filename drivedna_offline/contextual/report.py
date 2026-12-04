"""Offline evaluation. Every threshold was frozen before the suite; no test labels."""
import argparse
import html
import json
from pathlib import Path
import numpy as np
import pandas as pd
from drivedna_offline.simulation.common import ROOT, read_json, write_json, file_digest, digest
from drivedna_offline.simulation.logging import read_steps
from drivedna_offline.shadow.report import compare_pair
from .events import extract_events


def write_versioned(path, value):
    """Keep exact previous bytes so downstream gate hashes remain resolvable."""
    path=Path(path)
    if path.exists() and read_json(path)!=value:
        checksum=file_digest(path);historical=path.with_name(path.stem+'_'+checksum+path.suffix)
        if historical.exists():
            if file_digest(historical)!=checksum:raise ValueError('Historical evaluation checksum mismatch')
        else:
            with historical.open('xb') as stream:stream.write(path.read_bytes())
    write_json(path,value)


def context_rows(folder):
    path=Path(folder)/'context.jsonl'
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []


def behavior(rows, rules):
    if len(rows)<5:return {'acceleration_mps2':None,'deceleration_mps2':None,'event_count':0}
    # Exact 20Hz -> 10Hz decimation, no interpolation or smoothing. Keep full raw peaks separately.
    native_t=np.array([r['elapsed_s'] for r in rows]);native_v=np.array([r['speed_mps'] for r in rows])
    native_frames=np.array([r.get('frame',np.nan) for r in rows])
    valid=np.isfinite(native_t)&np.isfinite(native_v)&(native_v>=0)&np.isfinite(native_frames)
    valid &= np.array([r.get('quality') in ('valid','initial_observation') for r in rows])
    continuous=np.zeros(len(rows),dtype=bool)
    continuous[1:]=valid[1:]&valid[:-1]&np.isclose(np.diff(native_t),.05,rtol=0,atol=1e-6)&(np.diff(native_frames)==1)
    segments=np.cumsum(~continuous)[::2];valid=valid[::2];t=native_t[::2];v=native_v[::2]
    dt=np.r_[np.nan,np.diff(t)];safe=np.r_[False,valid[1:]&valid[:-1]&(np.diff(segments)==0)]
    dt=np.where(safe,dt,np.nan);a=np.r_[np.nan,np.diff(v)]/dt;j=np.r_[np.nan,np.diff(a)]/dt
    frame=pd.DataFrame({'t_rel_s':t,'speed_mps':v,'dt_s':dt,'accel_mps2':a,'jerk_mps3':j,
                        'valid_for_profile':valid,'segment_id':np.where(valid,segments,np.nan)})
    events,_=extract_events(frame,{},rules)
    result={'event_count':len(events),'sample_hz':10,'unit':'m/s^2','speed_band_mps':[0,5]}
    for key in ('acceleration','deceleration'):
        chosen=[e for e in events if e['maneuver']=='regular_'+key+'_proxy' and e['speed_band_mps']==[0,5]]
        result[key+'_mps2']=float(np.median([e['magnitude_p50_mps2'] for e in chosen])) if chosen else None
        result[key+'_events']=len(chosen)
    return result


def evaluate(folder, render=True):
    folder=Path(folder).resolve();manifest=read_json(folder/'context_manifest.json');suite=read_json(folder/'suite.json')
    for name,expected in manifest['artifacts'].items():
        if file_digest(folder/name)!=expected:raise ValueError('Actual artifact changed: '+name)
    reports=[];pairs=[];lookup={};config=manifest['config'];stage=manifest['stage']
    for plan in suite['plans']:
        rf=folder/'runs'/plan['run_id'];original=read_json(rf/'report.json')
        rows=read_steps(rf/'steps.csv') if (rf/'steps.csv').exists() else []
        contexts=context_rows(rf);lookup[plan['run_id']]=(rows,original)
        item=dict(plan,driving_status=original['status'],end_reason=original.get('end_reason'),
                  metrics=original.get('metrics',{}),cleanup=original.get('cleanup'),behavior=behavior(rows,config['events']))
        item['contextual_profile_applied']=stage=='personal' and plan['mode']=='context_personal'
        item['profile_version']=(manifest.get('mapping') or {}).get('profile_version') if item['contextual_profile_applied'] else None
        checks={'actual_driving':original['status']=='passed','cleanup':original.get('cleanup',{}).get('success') is True}
        if stage!='observe' and rows:
            cby={c['frame']:c for c in contexts};overshoots=[max(0.,r['speed_mps']-cby[r['frame']]['active_cap_mps']) for r in rows if r['frame'] in cby]
            jerks=[abs(r['jerk_mps3']) for r in rows if r['jerk_mps3'] is not None]
            item['context_metrics']={'maximum_active_cap_overshoot_mps':max(overshoots) if overshoots else None,
                'jerk_abs_p95_mps3':float(np.quantile(jerks,.95)) if jerks else None,'jerk_abs_max_mps3':max(jerks) if jerks else None,
                'mode_sequence':[c['mode'] for i,c in enumerate(contexts) if i==0 or c['mode']!=contexts[i-1]['mode']],
                'mode_transitions':sum(a['mode']!=b['mode'] for a,b in zip(contexts,contexts[1:])),
                'region_seen':any(c['region_ids'] for c in contexts),
                'anticipation_seen':any(c.get('upcoming_constraint_ids') for c in contexts),
                'personal_parameter_steps':sum(any(v=='bounded_personal_candidate' for v in c.get('parameter_reasons',{}).values()) for c in contexts),
                'invalid_context_steps':sum(c['quality']=='invalid' for c in contexts)}
            cm=item['context_metrics']
            checks.update(context_coverage=len(contexts)==len(rows),valid_context=cm['invalid_context_steps']==0,
                cap_overshoot=cm['maximum_active_cap_overshoot_mps'] is not None and cm['maximum_active_cap_overshoot_mps']<=config['continuous']['max_speed_overshoot_mps'],
                comfort_p95=cm['jerk_abs_p95_mps3'] is not None and cm['jerk_abs_p95_mps3']<=config['continuous']['max_jerk_p95_mps3'],
                anticipation=cm['anticipation_seen'],curve_detected=any('curve' in c['mode'] for c in contexts),
                region_detected=plan['case_id']=='curve_stop' or cm['region_seen'],
                normal_recovery=any(c['mode']=='normal' and c.get('station_m',-1)>max((x['end_m'] for x in contexts[0]['constraints']),default=0) for c in contexts))
        elif stage=='observe' and plan['mode']=='context_shadow':
            checks.update(context_coverage=len(contexts)==len(rows),valid_context=all(c['quality']!='invalid' for c in contexts))
        item['checks']=checks;item['status']='not_executed' if not rows else 'passed' if all(checks.values()) else 'failed'
        reports.append(item)
    for pair in sorted({p.get('pair_id') for p in suite['plans'] if p.get('pair_id')}):
        plans=[p for p in suite['plans'] if p.get('pair_id')==pair]
        if len(plans)!=2:continue
        a,b=plans;ar,ao=lookup[a['run_id']];br,bo=lookup[b['run_id']]
        if stage=='observe':result=compare_pair(ar,br,ao,bo,config)
        else:
            comparable=all(ao.get(k)==bo.get(k) for k in ('route_id','map','vehicle','seed','config_hash','software'))
            init=['x_m','y_m','z_m','speed_mps','yaw_deg']
            comparable &= bool(ar and br and all(abs(ar[0][k]-br[0][k])<=1e-4 for k in init))
            am=next(r['behavior'] for r in reports if r['run_id']==a['run_id']);bm=next(r['behavior'] for r in reports if r['run_id']==b['run_id'])
            changes={k:(bm[k]-am[k])/max(abs(am[k]),.1) if am[k] is not None and bm[k] is not None else None for k in ('acceleration_mps2','deceleration_mps2')}
            result={'status':'passed' if comparable else 'failed','conditions_comparable':comparable,'behavior_relative_changes':changes,
                    'behavior_changed_5pct':any(abs(x)>=.05 for x in changes.values() if x is not None),
                    'independent_style_similarity':'pending_no_new_comparable_independent_test'}
        pairs.append(dict(pair_id=pair,**result))
    passed=bool(reports) and all(r['status']=='passed' for r in reports) and all(p['status']=='passed' for p in pairs) and not manifest.get('execution_error')
    result={'stage':stage,'phase':manifest['phase'],'status':'passed' if passed else 'failed','source_kind':'carla_simulation',
        'manifest_hash':file_digest(folder/'context_manifest.json'),'reports':reports,'pairs':pairs,
        'actual_runs':sum(bool(lookup[p['run_id']][0]) for p in suite['plans']),'planned_runs':len(suite['plans']),
        'artifact_hashes':manifest['artifacts'],'evaluation_code_hash':file_digest(__file__),
        'thresholds':config['continuous'],'independent_test_read':False,
        'scope':'Engineering conditions and observed behavior; not public-road safety, user approval or multi-user benefit',
        'activation':'none; main active/offline version pointers preserved'}
    write_versioned(folder/'evaluation.json',result)
    if stage=='calibrate':select_calibration(folder,result,manifest)
    if render:render_report(folder,result)
    print(str(folder),result['status'],'actual',result['actual_runs'],flush=True)
    return result


def select_calibration(folder,result,manifest):
    targets={};decisions=[]
    for key in ('acceleration_mps2','deceleration_mps2'):
        candidates=[r for r in result['reports'] if r.get('calibration',{}).get('parameter')==key]
        eligible=[r for r in candidates if r['status']=='passed' and r['behavior'][key] is not None]
        ordered=sorted(eligible,key=lambda r:r['calibration']['value'])
        monotonic=len(ordered)==3 and all(a['behavior'][key]<b['behavior'][key] for a,b in zip(ordered,ordered[1:]))
        # The measured response must have the expected direction. No choosing a favorable non-monotonic point.
        chosen=min(eligible,key=lambda r:abs(r['behavior'][key]-r['calibration']['evidence']['observed_train_trip_equal_mps2'])) if eligible and monotonic else None
        if chosen:targets[key]=chosen['calibration']['value']
        decisions.append({'parameter':key,'expected_response_monotonic':monotonic,'requested':chosen['calibration']['evidence']['observed_train_trip_equal_mps2'] if chosen else None,
            'adopted':targets.get(key),'unit':'m/s^2','reason':'closest_training_event_statistic_among_three_monotonic_development_points' if chosen else 'fallback_unstable_or_failed_development_response',
            'calibration_runs':[r['run_id'] for r in candidates], 'source_evidence':candidates[0]['calibration']['evidence'] if candidates else None})
    write_versioned(Path(folder)/'mapping.json',{'status':'ready_for_confirmation' if targets else 'not_ready','targets':targets,'decisions':decisions,
        'policy_hash':digest(manifest['config']),'calibration_folder':str(folder),'artifact_hashes':result['artifact_hashes'],
        'development_route_id':manifest['geometry']['development']['route_id'],'source_kind':'real_driving_statistics_and_actual_carla_calibration',
        'validation_scope':'candidate only; no current policy activation; all old test labels locked'})


def render_report(folder,result):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lines=['# 第十轮：情境画像与模式切换','',f"阶段：{result['stage']} / {result['phase']}；状态：{result['status']}；真实运行 {result['actual_runs']}/{result['planned_runs']}。",'',
        '使用仿真真值。区域为实验规则；未启用跟车、个人弯道、预测闭环或画像活动版本。旧测试标签未打开。', '',
        '| 运行 | 状态 | 完成率 | 横向误差 m | 停车误差 m | 碰撞 | 结束原因 |','|---|---|---:|---:|---:|---:|---|']
    images=[]
    for r in result['reports']:
        m=r['metrics'];lines.append('| '+' | '.join(str(x) for x in [r['run_id'],r['status'],m.get('route_completion'),m.get('lateral_max_abs_m'),m.get('stop_position_error_m'),m.get('collision_event_count'),r['end_reason']])+' |')
        rf=folder/'runs'/r['run_id']
        if not (rf/'steps.csv').exists():continue
        data=pd.read_csv(rf/'steps.csv');fig,axes=plt.subplots(2,2,figsize=(11,7))
        axes[0,0].plot(data.x_m,data.y_m);axes[0,0].set_title('Trajectory (CARLA world, m)');axes[0,0].axis('equal')
        for ax,name,title in [(axes[0,1],'speed_mps','Speed (m/s)'),(axes[1,0],'acceleration_mps2','Acceleration (m/s^2)'),(axes[1,1],'jerk_mps3','Jerk (m/s^3)')]:
            ax.plot(data.elapsed_s,data[name]);ax.set_title(title);ax.set_xlabel('Time (s)');ax.grid(True)
        axes[0,1].plot(data.elapsed_s,data.target_speed_mps,label='reference',alpha=.7);axes[0,1].legend()
        cs=context_rows(rf)
        if cs:axes[0,1].plot([c['elapsed_s'] for c in cs],[c['active_cap_mps'] for c in cs],label='active cap',alpha=.7)
        fig.tight_layout();image_name=r['run_id']+'.png';fig.savefig(folder/image_name,dpi=100);plt.close(fig);images.append(image_name)
    lines+=['','逐帧情境、参数、约束与因果输入见 context.jsonl；原始20Hz曲线保留全部尖峰，10Hz事件比较单独报告。',
        '同种子重复不代表独立道路或用户；参数影响不等于更像用户，独立相似性和满意度均待验证。']
    (folder/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (folder/'report.html').write_text('<meta charset="utf-8"><title>第十轮情境驾驶</title><h1>第十轮情境驾驶</h1><pre>'+html.escape('\n'.join(lines))+'</pre>'+''.join('<h3>'+html.escape(n)+'</h3><img style="max-width:100%" src="'+n+'">' for n in images)+'<details><summary>逐次指标与判定</summary><pre>'+html.escape(json.dumps(result,ensure_ascii=False,indent=2))+'</pre></details>',encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);p.add_argument('--no-plots',action='store_true');a=p.parse_args();evaluate(a.run,not a.no_plots)
