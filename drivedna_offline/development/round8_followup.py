"""Bounded train/validation work on parking errors and profile interactions.

There is deliberately no test evaluation entry point in this module.
"""
from pathlib import Path
import argparse
import html
import json
import time
import uuid
import numpy as np
import pandas as pd

from drivedna_offline.round8.common import (ROOT, read_json, write_json, file_digest, load_sealed, seal,
    require_inside, utc_now, verify_files, memory_usage, versions)
from drivedna_offline.round8.pipeline import read_batch
from drivedna_offline.round8.learning import (matched_samples, profile_matrix, choose_model, balanced_weights,
    user_keys, macro_rmse)
from drivedna_offline.round8.metrics import grouped_metrics, cases_for
from drivedna_offline.prediction.models import RidgeModel, predictions, postprocess
from drivedna_offline.prediction.windows import feature_names

CONFIG=ROOT/'configs/round8_followup.json'


def development_batch(source,role):
    if role not in ('train','validation'):
        raise ValueError('Development reader forbids test labels')
    frozen=load_sealed(source/'shared_frozen.json')
    for suffix in ('_windows.npz','_window_index.parquet','_window_diagnostics.json'):
        name=role+suffix
        if file_digest(source/name)!=frozen['artifacts'][name]: raise ValueError('Frozen development tensors changed')
    result=read_batch(source,role)
    if not result.metadata.role.eq(role).all(): raise ValueError('Unexpected role in development tensors')
    return result


def stop_predict(X,ridge,threshold,task):
    """Gate uses only the observed last second; output is still an offline forecast."""
    past=round(task['history_seconds']/task['sample_step_seconds'])
    tail=round(1/task['sample_step_seconds'])
    gate=np.max(X[:,past-tail:past+1],axis=1)<=threshold
    values=np.array(ridge,copy=True)
    values[gate]=X[gate,past,None]
    return postprocess(values,task),gate


def weighted_mae(y,pred,metadata):
    if not len(y): return None
    return float(np.average(np.mean(np.abs(pred-y),axis=1),weights=balanced_weights(metadata)))


def per_user_rmse(batch,forecast):
    users=user_keys(batch.metadata)
    return {u:float(np.sqrt(np.mean((forecast[users==u]-batch.y[users==u])**2))) for u in sorted(set(users))}


def select_stop(validation,forecasts,config,task):
    base=forecasts['ridge']; rules=config['stop_gate']; mask=validation.metadata.stratum.eq('stopped').to_numpy()
    if not mask.any(): return None,[],{}
    base_mae=weighted_mae(validation.y[mask],base[mask],validation.metadata.loc[mask])
    simple=min(weighted_mae(validation.y[mask],forecasts[k][mask],validation.metadata.loc[mask]) for k in ('constant_speed','constant_acceleration'))
    base_rmse=macro_rmse(validation.y,base,validation.metadata); users=per_user_rmse(validation,base)
    scores=[]; values={}
    for threshold in rules['thresholds_mps']:
        pred,gate=stop_predict(validation.X,base,threshold,task)
        stopped=weighted_mae(validation.y[mask],pred[mask],validation.metadata.loc[mask])
        overall=macro_rmse(validation.y,pred,validation.metadata)
        individual=per_user_rmse(validation,pred)
        checks={'stopped_gain':base_mae>0 and stopped<=base_mae*(1-rules['minimum_stopped_mae_gain']),
            'sequence_rmse':overall<=base_rmse*(1+rules['maximum_sequence_rmse_regression']),
            'each_user_rmse':all(individual[u]<=v*(1+rules['maximum_user_rmse_regression']) for u,v in users.items()),
            'best_simple_stopped':stopped<=simple*(1+rules['maximum_stopped_mae_vs_best_simple'])}
        scores.append({'threshold_mps':threshold,'stopped_mae_mps':stopped,'sequence_rmse_mps':overall,
            'gated_windows':int(gate.sum()),'checks':checks,'eligible':all(checks.values()),'per_user_rmse':individual})
        values[threshold]=pred
    eligible=[s for s in scores if s['eligible']]
    chosen=min(eligible,key=lambda s:(s['stopped_mae_mps'],s['threshold_mps']))['threshold_mps'] if eligible else None
    return chosen,scores,{'base_stopped_mae_mps':base_mae,'best_simple_stopped_mae_mps':simple,'base_sequence_rmse_mps':base_rmse,
        'stopped_windows':int(mask.sum()),'base_per_user_rmse':users}


def interaction_inputs(X,profile,task):
    """Fixed order: base, 3 profile values, 3 x current speed, 3 x past acceleration."""
    X=np.asarray(X,float); profile=np.asarray(profile,float)
    if X.ndim!=2 or X.shape[1]!=101 or profile.shape!=(len(X),3): raise ValueError('Wrong interaction input shape')
    past=round(task['history_seconds']/task['sample_step_seconds']); tail=round(1/task['sample_step_seconds'])
    speed=X[:,past,None]; acceleration=(X[:,past,None]-X[:,past-tail,None])/1.0
    return np.column_stack([X,profile,profile*speed,profile*acceleration])


def run(config_path=CONFIG):
    started=time.perf_counter(); config=read_json(config_path)
    if config['protocol']!='round8-development-followup-v1' or config['allowed_roles']!=['train','validation']:
        raise ValueError('Only development roles are supported')
    if config['profile_candidate']['interactions']!=['current_speed_mps','last_1s_endpoint_acceleration_mps2']:
        raise ValueError('Unsupported predeclared interactions')
    thresholds=config['stop_gate']['thresholds_mps']
    if len(thresholds)>4 or any(not np.isfinite(t) or not 0<=t<=.5 for t in thresholds): raise ValueError('Invalid bounded gate grid')
    source=require_inside(ROOT/config['source_run'])
    run_id=utc_now().replace('-','').replace(':','').replace('+0000','Z')+'_'+uuid.uuid4().hex[:8]
    folder=require_inside(ROOT/config['model_root']/run_id); folder.mkdir(parents=True,exist_ok=False)
    # Persist rules before loading even development labels.
    write_json(folder/'config.json',seal(config))
    prep=load_sealed(source/'preparation.json'); task=read_json(source/'task.json')
    shared=load_sealed(source/'shared_frozen.json'); personal=load_sealed(source/'personal_frozen.json')
    verify_files(source,shared['artifacts']); verify_files(source,personal['artifacts'])
    processed=Path(prep['processed_folder']); verify_files(processed,prep['processed_hashes'])
    split=load_sealed(processed/'splits.json'); plan=load_sealed(processed/'profile_plan.json')
    # Drop test TARGET metadata too; supporting observations remain train-only.
    plan['snapshots']={k:p for k,p in plan['snapshots'].items() if p['target']['role'] in ('train','validation')}
    plan['eligible_trips']=[k for k in plan['eligible_trips'] if k in plan['snapshots']]
    for target,p in plan['snapshots'].items():
        if target in p['support_trips'] or p['support_role']!='train': raise ValueError('Profile leakage')
        if any(next(r['role'] for r in split['assignments'] if r['trip_key']==s)!='train' for s in p['support_trips']):
            raise ValueError('Profile support contains non-training trip')
    dependencies=versions(); write_json(folder/'dependencies.json',dependencies)
    code={str(p.relative_to(ROOT)):file_digest(p) for p in [Path(__file__),ROOT/'drivedna_offline/round8/learning.py',ROOT/'drivedna_offline/prediction/models.py',ROOT/'drivedna_offline/round8/metrics.py']}
    write_json(folder/'before_development_labels.json',seal({'at_utc':utc_now(),'code':code,'config_sha256':file_digest(folder/'config.json'),
        'source_shared_hash':shared['content_hash'],'source_personal_hash':personal['content_hash'],'test_access_permitted':False}))
    batches={role:development_batch(source,role) for role in config['allowed_roles']}
    model=RidgeModel.load(source/'shared_model.npz')
    forecasts={role:predictions(b.X,model,task) for role,b in batches.items()}
    threshold,gate_scores,gate_reference=select_stop(batches['validation'],forecasts['validation'],config,task)
    metrics=[]; cases=[]
    for role,b in batches.items():
        f=forecasts[role]
        if threshold is not None: f['stop_candidate']=stop_predict(b.X,f['ridge'],threshold,task)[0]
        np.savez_compressed(folder/('stop_'+role+'_predictions.npz'),sample_id=b.metadata.sample_id.to_numpy(str),y=b.y,**f)
        b.metadata.to_parquet(folder/(role+'_window_index.parquet'),index=False)
        metrics.extend(grouped_metrics(b,f,task,'stop_development'))
        if role=='validation': cases.extend(cases_for(b,f,task,'stop_development'))
    write_json(folder/'stop_candidate.json',seal({'threshold_mps':threshold,'selected_by':'validation only','scores':gate_scores,
        'reference':gate_reference,'development_status':'passed' if threshold is not None else 'not_passed',
        'independent_test_status':'not_executed','enabled':False}))
    profile_result={'development_status':'insufficient_data','independent_test_status':'not_executed','enabled':False}
    if plan['status']=='ready':
        matched={role:matched_samples(b,plan) for role,b in batches.items()}
        pv={role:profile_matrix(b.metadata,plan) for role,b in matched.items()}
        names=feature_names(task); fields=config['profile_candidate']['profile_fields']
        profile_names=names+fields+[f'{p}*current_speed_mps' for p in fields]+[f'{p}*last_1s_endpoint_acceleration_mps2' for p in fields]
        profile_task=dict(task); profile_task['ridge']={**task['ridge'],'alphas':config['profile_candidate']['alphas']}
        output={}; searches={}; arrays={}
        for name,interact in [('matched_ridge',False),('interaction_ridge',True)]:
            arrays[name]={role:interaction_inputs(b.X,pv[role],task) if interact else b.X for role,b in matched.items()}
            chosen,search,weights=choose_model(matched['train'],matched['validation'],arrays[name]['train'],arrays[name]['validation'],profile_names if interact else names,profile_task)
            chosen.save(folder/(name+'.npz')); restored=RidgeModel.load(folder/(name+'.npz'))
            probe=arrays[name]['train'][:16]
            np.testing.assert_array_equal(chosen.predict(probe),restored.predict(probe))
            np.savez_compressed(folder/(name+'_reload_probe.npz'),X=probe,predictions=chosen.predict(probe))
            output[name]={role:postprocess(chosen.predict(arrays[name][role]),task) for role in matched}
            searches[name]={'selected_alpha':chosen.alpha,'candidates':search,'feature_order':chosen.feature_order,
                'mean':chosen.mean.tolist(),'scale':chosen.scale.tolist(),'training_windows':len(weights),'fit_role':'train'}
        validation=matched['validation']; base=output['matched_ridge']['validation']; new=output['interaction_ridge']['validation']
        rmse_base=macro_rmse(validation.y,base,validation.metadata); rmse_new=macro_rmse(validation.y,new,validation.metadata)
        per_base=per_user_rmse(validation,base); per_new=per_user_rmse(validation,new)
        rules=config['profile_candidate']
        checks={'rmse_gain':rmse_base>0 and rmse_new<=rmse_base*(1-rules['minimum_validation_rmse_gain']),
            'each_user_rmse':all(per_new[u]<=v*(1+rules['maximum_user_rmse_regression']) for u,v in per_base.items())}
        prof_model=RidgeModel.load(folder/'interaction_ridge.npz')
        wrong=profile_matrix(validation.metadata,plan,wrong=True)
        wrong_prediction=postprocess(prof_model.predict(interaction_inputs(validation.X,wrong,task)),task)
        profile_result={'development_status':'passed' if all(checks.values()) else 'not_passed','checks':checks,
            'base_rmse_mps':rmse_base,'interaction_rmse_mps':rmse_new,'relative_gain':(rmse_base-rmse_new)/rmse_base,
            'per_user_base':per_base,'per_user_interaction':per_new,'wrong_validation_rmse_mps':macro_rmse(validation.y,wrong_prediction,validation.metadata),
            'training_windows':len(matched['train'].X),'validation_windows':len(validation.X),'validation_users':sorted(per_base),
            'independent_test_status':'not_executed','enabled':False}
        for role,b in matched.items():
            f={name:output[name][role] for name in output}
            if role=='validation': f['wrong_profile_diagnostic']=wrong_prediction
            np.savez_compressed(folder/('profile_'+role+'_predictions.npz'),sample_id=b.metadata.sample_id.to_numpy(str),y=b.y,**f)
            metrics.extend(grouped_metrics(b,f,task,'profile_development'))
            if role=='validation': cases.extend(cases_for(b,f,task,'profile_development'))
        write_json(folder/'profile_preprocessing.json',seal(searches))
        write_json(folder/'profile_support.json',seal(plan))
    write_json(folder/'profile_candidate.json',seal(profile_result))
    pd.DataFrame(metrics).to_csv(folder/'metrics.csv',index=False,encoding='utf-8')
    write_json(folder/'cases.json',seal({'cases':cases}))
    summary={'run_id':run_id,'source_run':str(source),'status':'development_completed','test_status':'not_executed',
        'old_test_labels_loaded':False,'deployment_enabled':False,'stop':load_sealed(folder/'stop_candidate.json'),
        'profile':profile_result,'elapsed_seconds':time.perf_counter()-started,'memory':memory_usage(),
        'limitations':['Validation was used to choose candidates; scores are development evidence, not independent confirmation.',
            'All old test trips stay frozen; reserve new trips before confirming any candidate.',
            'Two eligible users and vehicle/road confounding persist; no causal personalization claim.']}
    summary['artifacts']={p.name:file_digest(p) for p in folder.iterdir() if p.is_file()}
    write_json(folder/'summary.json',seal(summary))
    destination=render(folder,ROOT/config['report_root'])
    return folder,destination,summary


def render(folder,root):
    result=load_sealed(folder/'summary.json'); verify_files(folder,result['artifacts'])
    dest=require_inside(root/result['run_id']);dest.mkdir(parents=True,exist_ok=True)
    table=pd.read_csv(folder/'metrics.csv');table.to_csv(dest/'metrics.csv',index=False,encoding='utf-8')
    title='第八轮剩余问题：仅训练／验证集候选研究'
    blocks=[f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{title}</title>',
        '<style>body{max-width:1200px;margin:30px auto;font:16px/1.6 system-ui}table{border-collapse:collapse}td,th{padding:6px;border:1px solid #ddd}section{margin:24px 0;overflow:auto}svg{max-width:100%;height:auto}pre{white-space:pre-wrap}</style>',
        '<h1>'+title+'</h1><p><b>独立测试未执行，候选未启用。</b>验证集用于选择规则，不能宣称泛化改善。旧冻结结果未修改。</p>',
        '<pre>'+html.escape(json.dumps(result,ensure_ascii=False,indent=2))+'</pre>']
    for experiment in sorted(table.experiment.unique()):
        chosen=table[table.experiment.eq(experiment)&table.role.eq('validation')]
        blocks.append('<section><h2>'+experiment+'</h2>'+chosen.to_html(index=False,na_rep='缺失',float_format=lambda x:f'{x:.6f}')+'</section>')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for i,case in enumerate(load_sealed(folder/'cases.json')['cases']):
        s=case['sample'];fig,ax=plt.subplots(figsize=(8,3),layout='constrained')
        ax.plot(np.arange(-50,1)*.1,case['history_speed_mps'],label='history',color='gray')
        ax.plot(np.arange(1,31)*.1,case['true_future_speed_mps'],label='true future',color='black')
        for name,values in case['predictions_mps'].items(): ax.plot(np.arange(1,31)*.1,values,label=name)
        ax.set(xlabel='Relative seconds',ylabel='Speed (m/s)',title=f"VALIDATION {s['driver_id']} / {s['trip_id']} / t={s['anchor_s']}");ax.legend(fontsize=7);ax.grid(alpha=.2)
        p=dest/f'case_{i:03d}.svg';fig.savefig(p);plt.close(fig);svg=p.read_text(encoding='utf-8')
        blocks.append('<section><p>'+html.escape(str(s))+'</p><p>'+html.escape(', '.join(case['selection_reasons']))+'</p>'+svg[svg.index('<svg'):]+'</section>')
    (dest/'report.html').write_text('\n'.join(blocks)+'</html>',encoding='utf-8')
    write_json(dest/'summary.json',result);write_json(dest/'artifact_location.json',{'run_folder':str(folder)})
    return dest


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,default=CONFIG);args=parser.parse_args()
    folder,report,result=run(args.config)
    print({'run_folder':str(folder),'report':str(report),'stop':result['stop']['development_status'],
        'profile':result['profile']['development_status'],'independent_test':'not_executed'})


if __name__=='__main__':main()
