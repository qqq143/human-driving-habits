"""Stage-separated real-data preparation, fitting, freezing and evaluation."""
from collections import Counter
from pathlib import Path
import importlib.metadata
import time
import uuid
import numpy as np
import pandas as pd

from drivedna_offline.prediction.windows import build_samples, Samples, feature_names
from drivedna_offline.prediction.models import RidgeModel, predictions, postprocess
from drivedna_offline.prediction.report import load_result as old_result
from drivedna_offline.round5.data import load_entry
from .common import (ROOT, CONFIG, config_load, code_hashes, check_sources, memory_usage, verify_files,
    key_of, require_inside, file_digest, digest, read_json, write_json, write_once, load_sealed, seal, utc_now, load_task, versions)
from .data import scan, inspect, inherited, make_split, validate_assignment, archived_source_path
from .learning import profile_plan, choose_model, profile_matrix, matched_samples


def prepare(config_path=CONFIG):
    started=time.perf_counter(); config=config_load(config_path)
    run_id=utc_now().replace('-','').replace(':','').replace('+0000','Z')+'_'+uuid.uuid4().hex[:8]
    folder=require_inside(ROOT/config['model_root']/run_id); folder.mkdir(parents=True,exist_ok=False)
    processed=require_inside(ROOT/config['processed_root']/run_id); processed.mkdir(parents=True)
    write_once(folder/'config.json',config)
    write_once(folder/'task.json',load_task(ROOT/config['task']))
    protocol=read_json(ROOT/config['data_protocol']); protocol['data_root']=config['data_root']
    write_once(folder/'data_protocol.json',protocol)
    deps=versions(); deps['pyarrow']=importlib.metadata.version('pyarrow')
    deps['ridge_implementation']='NumPy weighted SVD; no scikit-learn installed or required'
    write_once(folder/'dependencies.json',deps)
    manifest=None
    try:
        # Old archives are read and verified, never rewritten (including their old paths).
        previous=require_inside(ROOT/config['previous_run'])
        previous_result=old_result(previous)
        manifest=scan(ROOT/config['data_root'],protocol)
        drives=inspect(manifest,protocol,processed/'normalized')
        previous_split=load_sealed(previous/'split_manifest.json')
        locked,relocation=inherited(previous_split,manifest['entries'])
        # Every successful prior round-eight split is also permanent on later runs.
        older_splits=[]
        for p in sorted((ROOT/config['model_root']).glob('*/preparation.json')):
            prior=load_sealed(p)
            if prior.get('status')!='ready': continue
            sp=Path(prior['processed_folder'])/'splits.json'
            if file_digest(sp)!=prior['processed_hashes']['splits.json']: raise ValueError('Prior split changed')
            rows=load_sealed(sp)['assignments']
            for row in rows:
                key=row['trip_key']
                if key in locked and locked[key]!=row['role']: raise ValueError('Conflicting historical frozen roles')
                current=next((e for e in manifest['entries'] if e['trip_key']==key),None)
                if current is None or current['sha256']!=row['sha256']: raise ValueError('Prior round8 source missing/changed')
                locked[key]=row['role']
            older_splits.append({'path':str(sp),'sha256':file_digest(sp)})
        split=make_split(manifest['entries'],locked,config)
        write_json(processed/'manifest.json',seal(manifest))
        write_json(processed/'splits.json',seal(split))
        write_json(processed/'relocation_audit.json',seal({'old_files':relocation,'previous_evaluation':previous_result['content_hash'],
            'previous_split_sha256':file_digest(previous/'split_manifest.json'),'prior_round8_splits':older_splits}))
        roles={r['trip_key']:r['role'] for r in split['assignments']}
        by_key={'/'.join((d.metadata['dataset_id'],d.metadata['driver_id'],d.metadata['session_id'])):d for d in drives}
        train_drives=[by_key[k] for k in sorted(roles) if roles[k]=='train']
        plan=profile_plan(manifest['entries'],split['assignments'],train_drives,protocol,config)
        write_json(processed/'profile_plan.json',seal(plan))
        if any(not any(r==side for r in roles.values()) for side in ('train','validation','test')):
            raise ValueError('No complete train/validation/test experiment available')
        estimated_windows=sum(int(e.get('valid_human_seconds',0))+1 for e in manifest['entries'] if e['status']=='usable')
        memory_estimate=estimated_windows*(101+30+51)*8
        if memory_estimate>config['max_window_array_bytes']:
            raise ValueError('Window array budget exceeded before materialization; reduce scope in a new protocol or implement streaming')
        result=seal({'run_id':run_id,'status':'ready','prepared_at_utc':utc_now(),'processed_folder':str(processed),
            'source_kind':'real','coverage':manifest['coverage'],'code':code_hashes(),
            'processed_hashes':{p.name:file_digest(p) for p in processed.glob('*.json')},
            'input_hashes':{p.name:file_digest(p) for p in folder.glob('*.json')},
            'memory_before_windows':memory_usage(),'estimated_window_tensor_bytes':memory_estimate,
            'prepare_seconds':time.perf_counter()-started,'profile_status':plan['status'],
            'previous_test_policy':'drive_211 remains exploratory; no old test is returned to train'})
    except (ValueError,OSError,TypeError,KeyError) as exc:
        if manifest is not None: write_json(processed/'manifest.json',seal(manifest))
        result=seal({'run_id':run_id,'status':'blocked','training_status':'not_executed','processed_folder':str(processed),
            'reason':str(exc),'coverage':manifest.get('coverage','unknown') if manifest else 'blocked',
            'prepared_at_utc':utc_now(),'code':code_hashes()})
    write_once(folder/'preparation.json',result)
    return folder,result


def context(folder,require_code=True):
    folder=require_inside(folder); prep=load_sealed(folder/'preparation.json')
    if prep['status']!='ready': raise ValueError('Preparation blocked: '+prep['reason'])
    if require_code: check_sources(prep['code'])
    verify_files(folder,prep['input_hashes'])
    processed=Path(prep['processed_folder']); verify_files(processed,prep['processed_hashes'])
    manifest=load_sealed(processed/'manifest.json')
    if file_digest(manifest['index_path'])!=manifest['index_sha256']: raise ValueError('Source index changed')
    for e in manifest['entries']:
        if e['actual_path']:
            archived_source_path(e,Path(manifest['index_path']).parent)
    split=load_sealed(processed/'splits.json'); validate_assignment(split['assignments'])
    return folder,prep,read_json(folder/'config.json'),read_json(folder/'task.json'),manifest,split,read_json(folder/'data_protocol.json')


def save_batch(folder,role,batch):
    np.savez_compressed(folder/(role+'_windows.npz'),X=batch.X,y=batch.y,history=batch.history,
                        sample_id=batch.metadata.sample_id.to_numpy(str))
    batch.metadata.to_parquet(folder/(role+'_window_index.parquet'),index=False)
    write_json(folder/(role+'_window_diagnostics.json'),batch.diagnostics)


def read_batch(folder,role):
    meta=pd.read_parquet(folder/(role+'_window_index.parquet'))
    with np.load(folder/(role+'_windows.npz'),allow_pickle=False) as z:
        if not np.array_equal(meta.sample_id.to_numpy(str),z['sample_id']): raise ValueError('Sample IDs do not match tensors')
        return Samples(z['X'],z['y'],z['history'],meta,read_json(folder/(role+'_window_diagnostics.json')))


def role_batch(folder,manifest,split,protocol,task,role):
    if (folder/(role+'_windows.npz')).exists(): return read_batch(folder,role)
    rows=[r for r in split['assignments'] if r['role']==role]
    selected={r['trip_key'] for r in rows}
    drives=[load_entry(e,protocol) for e in manifest['entries'] if e['trip_key'] in selected]
    batch=build_samples(drives,task,role)
    if batch.metadata.empty: raise ValueError('No usable prediction windows: '+role)
    m=batch.metadata
    m['trip_key']=m.dataset_id+'/'+m.driver_id+'/'+m.trip_id
    m['scene']='unknown'
    exposure={r['trip_key']:r['test_exposure'] for r in rows}
    m['test_exposure']=m.trip_key.map(exposure)
    save_batch(folder,role,batch)
    return batch


def _freeze(folder,name,value,files):
    value.update(artifacts={p.name:file_digest(p) for p in files},frozen_at_utc=utc_now(),test_labels_used=False)
    write_once(folder/name,seal(value))
    return load_sealed(folder/name)


def _save_fit(folder,name,model,X,weights,selection,training,fit_trips):
    model.save(folder/(name+'.npz'))
    restored=RidgeModel.load(folder/(name+'.npz'))
    probe=X[np.linspace(0,len(X)-1,min(16,len(X)),dtype=int)]
    if not np.array_equal(model.predict(probe),restored.predict(probe)): raise AssertionError('Model reload predictions changed')
    np.savez_compressed(folder/(name+'_probe.npz'),X=probe,predictions=model.predict(probe))
    write_once(folder/(name+'_preprocessor.json'),seal({'fit_role':'train','fit_trips':fit_trips,
        'feature_order':model.feature_order,'mean':model.mean.tolist(),'scale':model.scale.tolist(),
        'intercept':model.intercept.tolist(),'selected_alpha':model.alpha,'validation_selection':selection,
        'train_windows':len(training.X),'weights_sum':float(weights.sum()),
        'driver_weight_totals':{u:float(weights[training.metadata.driver_id.eq(u)].sum()) for u in sorted(training.metadata.driver_id.unique())},
        'formula':'weighted mean/variance; weighted SVD objective sum_i w_i ||y_i-z_i W-b||² + alpha ||W||²; unpenalized b',
        'test_fit':False,'validation_fit':False,'reload_exact':True}))


def train_shared(folder):
    folder=require_inside(folder)
    if (folder/'shared_frozen.json').exists():
        context(folder,require_code=False)  # Read-only cache; no fitting under changed code.
        frozen=load_sealed(folder/'shared_frozen.json'); verify_files(folder,frozen['artifacts']); return frozen
    folder,prep,c,task,manifest,split,protocol=context(folder)
    if (folder/'test_opened.json').exists(): raise ValueError('Cannot refit after test opened')
    start=time.perf_counter()
    train=role_batch(folder,manifest,split,protocol,task,'train')
    val=role_batch(folder,manifest,split,protocol,task,'validation')
    model,scores,weights=choose_model(train,val,train.X,val.X,feature_names(task),task)
    _save_fit(folder,'shared_model',model,train.X,weights,scores,train,sorted(train.metadata.trip_key.unique()))
    return _freeze(folder,'shared_frozen.json',{'training_status':'completed','selected_alpha':model.alpha,
        'training_seconds':time.perf_counter()-start,'memory':memory_usage(),'code':prep['code']},
        [p for p in folder.iterdir() if p.name.startswith(('shared_model','train_','validation_'))]+[folder/'preparation.json'])


def train_personal(folder):
    folder=require_inside(folder)
    if (folder/'personal_frozen.json').exists():
        context(folder,require_code=False)
        frozen=load_sealed(folder/'personal_frozen.json'); verify_files(folder,frozen['artifacts']); return frozen
    folder,prep,c,task,manifest,split,protocol=context(folder)
    if (folder/'test_opened.json').exists(): raise ValueError('Cannot change personal experiment after test opened')
    # A common, already-frozen window set is required for both arms.
    shared=load_sealed(folder/'shared_frozen.json'); verify_files(folder,shared['artifacts'])
    plan=load_sealed(Path(prep['processed_folder'])/'profile_plan.json')
    if plan['status']!='ready':
        return _freeze(folder,'personal_frozen.json',{'training_status':'insufficient_data','effect':'pending_validation','gaps':plan['gaps']},[folder/'preparation.json'])
    start=time.perf_counter()
    train=matched_samples(read_batch(folder,'train'),plan); val=matched_samples(read_batch(folder,'validation'),plan)
    present=set(train.metadata.dataset_id+'/'+train.metadata.driver_id)&set(val.metadata.dataset_id+'/'+val.metadata.driver_id)
    if present!=set(plan['eligible_users']): raise ValueError('Eligible profile user has no training/validation windows')
    for name,add_profile in [('matched_model',False),('profile_model',True)]:
        x=np.column_stack([train.X,profile_matrix(train.metadata,plan)]) if add_profile else train.X
        v=np.column_stack([val.X,profile_matrix(val.metadata,plan)]) if add_profile else val.X
        names=feature_names(task)+(c['profiles']['features'] if add_profile else [])
        model,scores,weights=choose_model(train,val,x,v,names,task)
        _save_fit(folder,name,model,x,weights,scores,train,sorted(train.metadata.trip_key.unique()))
    write_once(folder/'personal_samples.json',seal({'train_sample_ids':train.metadata.sample_id.tolist(),
        'validation_sample_ids':val.metadata.sample_id.tolist(),'eligible_users':plan['eligible_users'],
        'arms_share_exact_samples_and_weights':True,'wrong_mapping':plan['wrong_mapping']}))
    return _freeze(folder,'personal_frozen.json',{'training_status':'completed','training_seconds':time.perf_counter()-start,
        'memory':memory_usage(),'eligible_users':plan['eligible_users'],'code':prep['code']},
        [p for p in folder.iterdir() if p.name.startswith(('matched_model','profile_model','personal_samples'))]+[folder/'shared_frozen.json'])


def evaluate(folder):
    from .metrics import grouped_metrics, cases_for, effect_summary
    folder=require_inside(folder)
    if (folder/'evaluation.json').exists():
        context(folder,require_code=False)
        from .report import load_result
        return load_result(folder)  # Validate every frozen artifact; never reopen labels.
    folder,prep,c,task,manifest,split,protocol=context(folder)
    shared=load_sealed(folder/'shared_frozen.json'); personal=load_sealed(folder/'personal_frozen.json')
    verify_files(folder,shared['artifacts']); verify_files(folder,personal['artifacts'])
    if (folder/'test_opened.json').exists(): raise ValueError('Interrupted test evaluation retained; no silent refit/reopen')
    write_once(folder/'test_opened.json',seal({'opened_at_utc':utc_now(),'shared_hash':shared['content_hash'],
        'personal_hash':personal['content_hash'],'policy':c['conclusion'],'test_tuning':False}))
    start=time.perf_counter(); model=RidgeModel.load(folder/'shared_model.npz')
    plan=load_sealed(Path(prep['processed_folder'])/'profile_plan.json')
    metric_rows=[]; cases=[]; counts={}; timing={}; diagnostics=[]
    for role in ('train','validation','test'):
        batch=role_batch(folder,manifest,split,protocol,task,role)
        tick=time.perf_counter(); forecast=predictions(batch.X,model,task)
        timing['shared_'+role]=time.perf_counter()-tick
        counts[role]={'windows':len(batch.X),'trips':batch.metadata.trip_key.nunique(),'users':batch.metadata.driver_id.nunique()}
        diagnostics.append({'role':role,'current_acceleration_zero_fraction':float(np.mean(batch.X[:,-1]==0)),
            'cv_ca_equal_fraction':float(np.mean(np.all(forecast['constant_speed']==forecast['constant_acceleration'],axis=1))),
            'by_trip':[{ 'trip_key':key,'windows':len(indices),'current_acceleration_zero_fraction':float(np.mean(batch.X[indices,-1]==0))}
                       for key,indices in batch.metadata.groupby('trip_key').indices.items()]})
        for experiment,b,fs in [('shared',batch,forecast)]:
            _save_forecasts(folder,experiment,role,b,fs)
            metric_rows.extend(grouped_metrics(b,fs,task,experiment)); cases.extend(cases_for(b,fs,task,experiment))
        if personal['training_status']=='completed':
            b=matched_samples(batch,plan)
            if len(b.X)==0: raise ValueError('Matched evaluation has no windows')
            tick=time.perf_counter()
            plain=RidgeModel.load(folder/'matched_model.npz'); prof=RidgeModel.load(folder/'profile_model.npz')
            fs={'matched_ridge':postprocess(plain.predict(b.X),task),
                'profile_ridge':postprocess(prof.predict(np.column_stack([b.X,profile_matrix(b.metadata,plan)])),task)}
            if role=='test': fs['wrong_profile']=postprocess(prof.predict(np.column_stack([b.X,profile_matrix(b.metadata,plan,wrong=True)])),task)
            timing['personal_'+role]=time.perf_counter()-tick
            _save_forecasts(folder,'personal',role,b,fs)
            metric_rows.extend(grouped_metrics(b,fs,task,'personal')); cases.extend(cases_for(b,fs,task,'personal'))
    pd.DataFrame(metric_rows).to_csv(folder/'metrics.csv',index=False,encoding='utf-8')
    write_json(folder/'cases.json',seal({'cases':cases}))
    write_json(folder/'sampling_diagnostics.json',seal({'roles':diagnostics,'sampling_rule_unchanged':True}))
    result={'run_id':prep['run_id'],'coverage':manifest['coverage'],'training_status':'completed','evaluation_status':'completed',
        'profile_status':personal['training_status'],'counts':counts,'effects':effect_summary(metric_rows),
        'evaluation_seconds':time.perf_counter()-start,'prediction_seconds':timing,'memory':memory_usage(),
        'selected_alpha':shared['selected_alpha'],'shared_frozen_hash':shared['content_hash'],'personal_frozen_hash':personal['content_hash'],
        'test_opened':load_sealed(folder/'test_opened.json'),'limitations':[
            'Partial downloaded Sample is not the complete publication dataset.',
            'Previously exposed drive_211 is exploratory, new test trips have unknown external exposure.',
            'Correlated windows are not independent trips/users; no significance claims.',
            'Vehicle/road conditions are confounded with user; unknown road/weather stays unknown.',
            'Profiles use other training trips, not necessarily earlier calendar dates; historical dates unavailable.',
            'Wrong-profile substitution is diagnostic only; no unseen-driver adaptation or causal personalization claim.',
            'All predictors stay offline; no driver preference, SQLite version, or driving policy replaced.']}
    artifacts=[p for p in folder.iterdir() if p.name.endswith(('_predictions.npz','_window_index.parquet','_windows.npz','_window_diagnostics.json'))
               or p.name in ('metrics.csv','cases.json','sampling_diagnostics.json','shared_frozen.json','personal_frozen.json','test_opened.json')]
    result['artifacts']={p.name:file_digest(p) for p in artifacts}
    write_once(folder/'evaluation.json',seal(result))
    return load_sealed(folder/'evaluation.json')


def _save_forecasts(folder,experiment,role,batch,forecasts):
    if any(p.shape!=batch.y.shape for p in forecasts.values()): raise ValueError('Unequal prediction samples')
    stem=experiment+'_'+role
    np.savez_compressed(folder/(stem+'_predictions.npz'),y=batch.y,sample_id=batch.metadata.sample_id.to_numpy(str),**forecasts)
    batch.metadata.to_parquet(folder/(stem+'_window_index.parquet'),index=False)
