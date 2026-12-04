"""Explicit synthetic fixtures; no generated sample is used for real training."""
from dataclasses import replace
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest

from drivedna_offline.data.adapters.drivedna import load_drive
from drivedna_offline.data.schema import ImportConfig, DataValidationError
from drivedna_offline.prediction.windows import build_samples, feature_names
from drivedna_offline.prediction.common import load_task
from drivedna_offline.prediction.models import RidgeModel
from drivedna_offline.evaluation.splits import validate_sources
from drivedna_offline.round8.common import config_load, ROOT, read_json, write_json, seal, load_sealed, file_digest
from drivedna_offline.round8.data import scan, inherited, make_split, validate_assignment, archived_source_path
from drivedna_offline.round8.learning import (balanced_weights,fit_weighted_grid,profile_plan,profile_matrix,matched_samples,macro_rmse)
from drivedna_offline.round8.metrics import grouped_metrics,cases_for
from drivedna_offline.round8 import pipeline


def fixture_drive(user='driver_A',trip='drive_1',phase=0,frame=None):
    t=np.arange(701)*.1
    if frame is None: frame=pd.DataFrame({'time_s':t,'vEgo':6+np.sin(t*.6+phase)*2+phase*.2,'is_human':1})
    cfg=ImportConfig(dataset_id='round8-synthetic-fixture',driver_id=user,session_id=trip,vehicle_id='SYNTHETIC',
        source_kind='synthetic_fixture',dataset_revision='test-v1')
    return load_drive(frame.to_csv(index=False).encode(),cfg,source_name=f'{user}_{trip}.csv')


def batch(drives,role):
    b=build_samples(drives,load_task(),role); m=b.metadata
    m['trip_key']=m.dataset_id+'/'+m.driver_id+'/'+m.trip_id; m['scene']='unknown'; m['test_exposure']='synthetic_fixture'
    return b


def fixtures():
    drives=[]; rows=[]
    for u,user in enumerate(['driver_A','driver_B']):
        for i,role in enumerate(['train','train','validation','test']):
            d=fixture_drive(user,f'drive_{i}',phase=.2+i*.3+u); drives.append(d)
            rows.append({'trip_key':'round8-synthetic-fixture/'+user+f'/drive_{i}','dataset_id':'round8-synthetic-fixture',
                'driver_id':user,'session_id':f'drive_{i}','vehicle_id':'SYNTHETIC','role':role,'sha256':d.metadata['sha256'],
                'status':'usable','valid_human_seconds':d.report['valid_seconds']})
    return drives,rows


def plan_fixture():
    ds,rows=fixtures(); train=[d for d,r in zip(ds,rows) if r['role']=='train']
    p=profile_plan(rows,rows,train,read_json(ROOT/'configs/round5_protocol.json'),config_load())
    return ds,rows,p


@pytest.mark.parametrize('directory',['Dataset','Dataest'])
def test_scanner_uses_index_user_identity_not_ambiguous_drive_filename(tmp_path,directory):
    rows=[]
    for user in ('driver_A','driver_B'):
        p=tmp_path/directory/'CAR'/user; p.mkdir(parents=True)
        (p/'drive_001.csv').write_text('time_s,vEgo,is_human\n0,1,1\n',encoding='utf-8')
        rows.append({'car_model':'CAR','driver':user,'drive':'drive_001','csv_schema':'drivedna_v1'})
    rows.append({'car_model':'OTHER','driver':'driver_C','drive':'drive_001','csv_schema':'drivedna_v1'})
    pd.DataFrame(rows).to_csv(tmp_path/'index.csv',index=False)
    m=scan(tmp_path,read_json(ROOT/'configs/round5_protocol.json'))
    assert [e['status'] for e in m['entries']]==['found','found','not_downloaded']
    assert len(set(e['trip_key'] for e in m['entries']))==3
    assert Path(m['entries'][0]['expected_path'])==tmp_path/'Dataset'/'CAR'/'driver_A'/'drive_001.csv'


def test_archived_path_relocation_checks_identity_hash_and_keeps_manifest(tmp_path):
    original=tmp_path/'Dataest'/'CAR'/'driver_A'/'drive_001.csv'
    moved=tmp_path/'Dataset'/'CAR'/'driver_A'/'drive_001.csv'; moved.parent.mkdir(parents=True)
    moved.write_text('synthetic fixture bytes',encoding='utf-8')
    entry={'actual_path':str(original),'vehicle_id':'CAR','driver_id':'driver_A','session_id':'drive_001','sha256':file_digest(moved)}
    before=deepcopy(entry)
    assert archived_source_path(entry,tmp_path)==moved and entry==before
    with pytest.raises(ValueError,match='missing or changed'):
        archived_source_path({**entry,'driver_id':'driver_B'},tmp_path)
    original.parent.mkdir(parents=True); original.write_text('unexpected changed original',encoding='utf-8')
    with pytest.raises(ValueError,match='missing or changed'): archived_source_path(entry,tmp_path)
    original.unlink(); moved.write_text('tampered canonical source',encoding='utf-8')
    with pytest.raises(ValueError,match='missing or changed'): archived_source_path(entry,tmp_path)


def test_split_deterministic_keeps_old_test_and_namespaces():
    _,rows=fixtures(); locked={rows[3]['trip_key']:'test',rows[0]['trip_key']:'train'}
    a=make_split(rows,locked,config_load()); b=make_split(list(reversed(rows)),locked,config_load())
    assert a==b
    for user in ('driver_A','driver_B'):
        roles=[r['role'] for r in a['assignments'] if r['driver_id']==user]
        assert sorted(roles)==['test','train','train','validation']
    bad=deepcopy(a['assignments']); next(r for r in bad if r['trip_key']==rows[3]['trip_key'])['role']='train'
    with pytest.raises(ValueError,match='Frozen'): validate_assignment(bad,locked)
    with pytest.raises(ValueError,match='Duplicate'): validate_assignment(a['assignments']+[a['assignments'][0]])


def test_duplicate_and_overlapping_content_rejected():
    d=fixture_drive(); clone=replace(d,metadata={**d.metadata,'driver_id':'relabelled','session_id':'other','source_ref':'copy.csv'})
    with pytest.raises(DataValidationError): validate_sources([d,clone])
    raw=d.frame[d.metadata['raw_columns']].iloc[100:400].copy()
    fragment=fixture_drive('other','fragment',frame=raw)
    with pytest.raises(DataValidationError,match='重叠'): validate_sources([d,fragment])


@pytest.mark.parametrize('issue',['gap','automatic','unknown','missing_speed','duplicate_clock'])
def test_no_windows_cross_invalid_or_nonhuman_labels(issue):
    d=fixture_drive(); raw=d.frame[d.metadata['raw_columns']].copy()
    if issue=='gap': raw.loc[300:,'time_s']+=2
    elif issue=='automatic': raw.loc[300,'is_human']=0
    elif issue=='unknown': raw.loc[300,'is_human']=np.nan
    elif issue=='missing_speed': raw.loc[300,'vEgo']=np.nan
    else: raw.loc[300,'time_s']=raw.loc[299,'time_s']
    bad=fixture_drive(frame=raw); b=batch([bad],'train'); row=int(bad.frame.source_row.iloc[300])
    before=b.metadata.input_first_source_row<row if issue=='gap' else b.metadata.input_first_source_row<=row
    assert not (before&(b.metadata.label_last_source_row>=row)).any()


def test_future_labels_do_not_affect_input():
    d=fixture_drive(); raw=d.frame[d.metadata['raw_columns']].copy(); a=batch([d],'train')
    raw.loc[raw.time_s>20,'vEgo']+=15; b=batch([fixture_drive(frame=raw)],'train')
    i=np.flatnonzero(a.metadata.anchor_s==20)[0]; j=np.flatnonzero(b.metadata.anchor_s==20)[0]
    np.testing.assert_array_equal(a.X[i],b.X[j]); assert not np.array_equal(a.y[i],b.y[j])


def test_weighted_ridge_matches_normal_equations_and_reloads(tmp_path):
    rng=np.random.default_rng(42); X=rng.normal(size=(60,7)); y=rng.normal(size=(60,3)); w=np.r_[np.full(50,.6),np.full(10,3.)]
    m=fit_weighted_grid(X,y,w,[2],list('abcdefg'))[0]
    np.testing.assert_allclose(m.mean,np.average(X,axis=0,weights=w))
    Z=(X-m.mean)/m.scale; expected=np.linalg.solve(Z.T@(Z*w[:,None])+2*np.eye(7),Z.T@((y-m.intercept)*w[:,None]))
    np.testing.assert_allclose(m.coefficients,expected,atol=1e-12)
    path=tmp_path/'model.npz'; m.save(path); np.testing.assert_array_equal(m.predict(X),RidgeModel.load(path).predict(X))
    with pytest.raises(FileExistsError): m.save(path)


def test_each_driver_equal_mass_and_macro_error():
    m=pd.DataFrame({'dataset_id':['x']*4,'driver_id':['A','A','A','B']}); w=balanced_weights(m)
    assert w[:3].sum()==pytest.approx(w[3]) and w.sum()==4
    y=np.zeros((4,2)); p=np.array([[1,1],[1,1],[1,1],[3,3]])
    assert macro_rmse(y,p,m)==pytest.approx(np.sqrt(5))


def test_profile_support_excludes_entire_target_trip_and_test_values():
    ds,rows,p=plan_fixture(); assert p['status']=='ready'
    for key,s in p['snapshots'].items():
        assert key not in s['support_trips']
        assert all(next(r for r in rows if r['trip_key']==k)['role']=='train' for k in s['support_trips'])
        assert all('/'+s['target']['driver_id']+'/' in k for k in s['support_trips'])
    train=[d for d,r in zip(ds,rows) if r['role']=='train']
    with pytest.raises(ValueError,match='exactly TRAIN'): profile_plan(rows,rows,ds,read_json(ROOT/'configs/round5_protocol.json'),config_load())
    # Arbitrary test/validation signals cannot enter profile estimation interface.
    again=profile_plan(rows,rows,train,read_json(ROOT/'configs/round5_protocol.json'),config_load())
    for key in p['snapshots']: assert p['snapshots'][key]['values']==again['snapshots'][key]['values']


def test_wrong_profile_is_other_user_and_matching_exclusions_are_joint():
    ds,rows,p=plan_fixture(); b=batch([d for d,r in zip(ds,rows) if r['role']=='test'],'test')
    correct=profile_matrix(b.metadata,p); wrong=profile_matrix(b.metadata,p,wrong=True)
    assert np.isfinite(correct).all() and np.isfinite(wrong).all()
    assert all(k!=v for k,v in p['wrong_mapping'].items())
    bad=deepcopy(p); bad['snapshots'][b.metadata.trip_key.iloc[0]]['support_trips'].append(b.metadata.trip_key.iloc[0])
    with pytest.raises(ValueError,match='current prediction'): profile_matrix(b.metadata,bad)
    bad=deepcopy(p); bad['snapshots'][b.metadata.trip_key.iloc[0]]['target']['driver_id']='other'
    with pytest.raises(ValueError,match='wrong user'): profile_matrix(b.metadata,bad)
    p['eligible_trips'].remove(b.metadata.trip_key.iloc[0]); matched=matched_samples(b,p)
    assert len(matched.X)==len(b.X)//2


def test_profile_needs_two_users_and_missing_fields_not_zero_filled():
    ds,rows=fixtures(); ds=ds[:4]; rows=rows[:4]
    p=profile_plan(rows,rows,ds[:2],read_json(ROOT/'configs/round5_protocol.json'),config_load())
    assert p['status']=='insufficient_data' and p['eligible_trips']==[]
    ds,rows=fixtures(); train=[]
    for d,r in zip(ds,rows):
        if r['role']=='train':
            raw=d.frame[d.metadata['raw_columns']].copy(); raw.vEgo=1.0+len(train)
            train.append(fixture_drive(r['driver_id'],r['session_id'],frame=raw))
    p=profile_plan(rows,rows,train,read_json(ROOT/'configs/round5_protocol.json'),config_load())
    assert p['status']=='insufficient_data'
    assert any(s['exclusion_reasons'] for s in p['snapshots'].values())


def test_common_sample_metrics_namespaces_and_fixed_worst_cases():
    b=batch([fixture_drive('A','drive_001',phase=.3),fixture_drive('B','drive_001',phase=.6)],'test')
    preds={'a':b.y+1,'b':b.y-2,'c':b.y.copy()}; rows=grouped_metrics(b,preds,load_task(),'fixture')
    trips={r['group'] for r in rows if r['scope']=='trip'}; assert len(trips)==2
    select=[r for r in rows if r['scope']=='window_all' and r['stratum']=='all' and r['horizon']=='sequence']
    assert {r['sample_windows'] for r in select}=={len(b.X)}
    assert next(r for r in select if r['method']=='a')['rmse_mps']==pytest.approx(1)
    assert all(r['mae_mps'] is None for r in rows if r['sample_windows']==0)
    preds['b'][20]+=100
    cases=cases_for(b,preds,load_task(),'fixture')
    assert any(c['sample']['sample_id']==b.metadata.sample_id.iloc[20] and 'worst_b_1' in c['selection_reasons'] for c in cases)
    with pytest.raises(ValueError,match='identical'): grouped_metrics(b,{'bad':b.y[:-1]},load_task(),'fixture')


def test_staged_pipeline_train_only_freeze_common_samples_and_reload(tmp_path,monkeypatch):
    ds,rows,plan=plan_fixture(); task=load_task(); prep={'run_id':'synthetic-unit-test','status':'ready','processed_folder':str(tmp_path),'code':{},'input_hashes':{},'processed_hashes':{}}
    write_json(tmp_path/'preparation.json',seal(prep)); write_json(tmp_path/'profile_plan.json',seal(plan))
    context=(tmp_path,prep,config_load(),task,{'coverage':'synthetic_fixture'},{'assignments':rows},read_json(ROOT/'configs/round5_protocol.json'))
    monkeypatch.setattr(pipeline,'context',lambda *a,**k:context)
    requested=[]
    def loader(folder,manifest,split,protocol,task,role):
        requested.append(role)
        if role=='test': assert (folder/'shared_frozen.json').exists() and (folder/'personal_frozen.json').exists()
        b=batch([d for d,r in zip(ds,rows) if r['role']==role],role)
        if not (folder/(role+'_windows.npz')).exists(): pipeline.save_batch(folder,role,b)
        return b
    monkeypatch.setattr(pipeline,'role_batch',loader)
    pipeline.train_shared(tmp_path); assert 'test' not in requested
    pipeline.train_personal(tmp_path); assert 'test' not in requested
    frozen_before=file_digest(tmp_path/'shared_model.npz')
    result=pipeline.evaluate(tmp_path)
    assert result['evaluation_status']=='completed' and requested.count('test')==1
    assert file_digest(tmp_path/'shared_model.npz')==frozen_before
    p=read_json(tmp_path/'shared_model_preprocessor.json'); assert not p['test_fit'] and not p['validation_fit']
    assert all('/drive_2' not in k and '/drive_3' not in k for k in p['fit_trips'])
    original_train=pipeline.read_batch(tmp_path,'train')
    np.testing.assert_array_equal(p['mean'],np.average(original_train.X,axis=0,weights=balanced_weights(original_train.metadata)))
    with np.load(tmp_path/'personal_test_predictions.npz',allow_pickle=False) as z:
        assert z['matched_ridge'].shape==z['profile_ridge'].shape==z['wrong_profile'].shape==z['y'].shape
    assert pipeline.evaluate(tmp_path)==result and requested.count('test')==1


def test_evaluate_requires_both_freezes_before_test(tmp_path,monkeypatch):
    monkeypatch.setattr(pipeline,'context',lambda *a:(tmp_path,{},config_load(),load_task(),{}, {},{}))
    with patch.object(pipeline,'role_batch',side_effect=AssertionError('Must not open labels')) as loader:
        with pytest.raises(FileNotFoundError): pipeline.evaluate(tmp_path)
        loader.assert_not_called(); assert not (tmp_path/'test_opened.json').exists()


def test_missing_real_data_marks_not_executed_without_fake_model(tmp_path,monkeypatch):
    cfg=config_load(); cfg.update(data_root=str(tmp_path/'missing'),processed_root=str(tmp_path/'processed'),model_root=str(tmp_path/'models'))
    path=tmp_path/'config.json'; write_json(path,cfg)
    monkeypatch.setattr(pipeline,'old_result',lambda *_:{'content_hash':'synthetic-prerequisite-only'})
    folder,result=pipeline.prepare(path)
    assert result['status']=='blocked' and result['training_status']=='not_executed'
    assert not list(folder.glob('*.npz')) and not (folder/'test_opened.json').exists()
