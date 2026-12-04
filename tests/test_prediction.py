"""Synthetic signal fixtures only; these tests do not constitute real training."""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from drivedna_offline.data.adapters.drivedna import load_drive
from drivedna_offline.data.schema import ImportConfig, DataValidationError
from drivedna_offline.prediction.common import load_task, METHODS, write_json
from drivedna_offline.prediction.windows import build_samples, feature_names, categorize
from drivedna_offline.prediction.models import fit_grid, predictions, postprocess, RidgeModel
from drivedna_offline.prediction.metrics import errors, evaluate_samples, select_cases
from drivedna_offline.prediction.pipeline import prepare, role_samples
from drivedna_offline.round5.data import fixed_split


@pytest.fixture
def task():
    return load_task()


def drive(number=0, frame=None, speed_unit='m/s', time_unit='s'):
    t = np.arange(301)*.1
    if frame is None:
        frame = pd.DataFrame({'time_s':t,'vEgo':5+number+.2*t+np.sin(t*.35+number)*.1,'is_human':1,'aEgo':100})
    cfg = ImportConfig(dataset_id='prediction-synthetic-fixture',dataset_revision='test-v1',source_kind='synthetic_fixture',
                       driver_id='test_driver',session_id=f'drive_{number}',vehicle_id='FIXTURE',speed_unit=speed_unit,time_unit=time_unit)
    return load_drive(frame.to_csv(index=False).encode(),cfg,source_name=f'fixture_{number}.csv')


def anchor(batch,t=10):
    return int(np.flatnonzero(np.isclose(batch.metadata.anchor_s,t))[0])


def test_task_fixed_shapes_units_and_full_history_support(task):
    d = drive()
    batch = build_samples([d],task,'train')
    assert batch.X.shape == (23,101) and batch.y.shape == (23,30)
    assert len(feature_names(task)) == 101
    i = anchor(batch)
    np.testing.assert_allclose(batch.X[i,:51],d.frame.speed_mps.iloc[50:101])
    np.testing.assert_allclose(batch.X[i,51:],np.diff(d.frame.speed_mps.iloc[50:101])/.1)
    np.testing.assert_allclose(batch.y[i],d.frame.speed_mps.iloc[101:131])


def test_future_and_earlier_than_history_never_enter_features(task):
    d = drive()
    raw = d.frame[d.metadata['raw_columns']].copy()
    base = build_samples([d],task,'test')
    raw.loc[raw.time_s>10,'vEgo'] += 30
    raw.loc[raw.time_s<5,'vEgo'] += 20
    raw['aEgo'] = -9999
    raw['explicit_preference_demo'] = 42
    changed = build_samples([drive(frame=raw)],task,'test')
    a,b = anchor(base),anchor(changed)
    np.testing.assert_array_equal(base.X[a],changed.X[b])
    np.testing.assert_array_equal(base.history[a],changed.history[b])
    assert not np.array_equal(base.y[a],changed.y[b])
    assert base.metadata.iloc[a].stratum == changed.metadata.iloc[b].stratum


@pytest.mark.parametrize('issue',['gap','automatic','unknown','negative_speed','missing_speed','duplicate_time','backward_time'])
def test_windows_do_not_bridge_invalid_boundaries(task,issue):
    d = drive()
    raw = d.frame[d.metadata['raw_columns']].copy()
    if issue=='gap': raw.loc[120:,'time_s'] += 1
    elif issue=='automatic': raw.loc[120,'is_human'] = 0
    elif issue=='unknown': raw.loc[120,'is_human'] = np.nan
    elif issue=='negative_speed': raw.loc[120,'vEgo'] = -1
    elif issue=='missing_speed': raw.loc[120,'vEgo'] = np.nan
    elif issue=='duplicate_time': raw.loc[120,'time_s'] = raw.loc[119,'time_s']
    else: raw.loc[120,'time_s'] = 2
    changed = drive(frame=raw)
    batch = build_samples([changed],task,'train')
    source_row = changed.frame.loc[120,'source_row']
    assert not ((batch.metadata.input_first_source_row < source_row)&(batch.metadata.label_last_source_row>=source_row)).any()
    assert len(batch.X) < 23


def test_missing_native_tick_is_not_interpolated(task):
    d = drive()
    raw = d.frame[d.metadata['raw_columns']].copy().drop(index=120)
    batch = build_samples([drive(frame=raw)],task,'train')
    assert batch.diagnostics[0]['rejected']['timestamp_grid_mismatch'] > 0
    assert not ((batch.metadata.input_start_s<12)&(batch.metadata.label_end_s>12)).any()


def test_windows_never_join_trips_and_duplicates_rejected(task):
    a,b = drive(0),drive(1)
    batch = build_samples([a,b],task,'train')
    assert len(batch.X)==46 and set(batch.metadata.trip_id)=={'drive_0','drive_1'}
    with pytest.raises(ValueError,match='Duplicate trip'):
        build_samples([a,a],task,'train')


def test_original_trip_split_and_copied_files_rejected():
    drives = [drive(i) for i in range(4)]
    roles = {'train':['drive_0','drive_1'],'validation':['drive_2'],'test':['drive_3']}
    assert fixed_split(drives,roles)['assignments']==roles
    with pytest.raises(DataValidationError,match='overlaps'):
        fixed_split(drives,{**roles,'test':['drive_1']})
    duplicate = deepcopy(drives[0]); duplicate.metadata['session_id']='drive_3'
    with pytest.raises(DataValidationError):
        fixed_split(drives[:3]+[duplicate],roles)


def test_units_are_converted_before_windows(task):
    d=drive()
    raw=d.frame[d.metadata['raw_columns']].copy()
    raw.time_s *= 1000; raw.vEgo *= 3.6
    a=build_samples([d],task,'train')
    b=build_samples([drive(frame=raw,speed_unit='km/h',time_unit='ms')],task,'train')
    np.testing.assert_allclose(a.X,b.X,atol=1e-10)
    np.testing.assert_allclose(a.y,b.y,atol=1e-10)


def test_standardizer_and_model_fit_use_training_only(task):
    training = build_samples([drive(0),drive(1)],task,'train')
    model = fit_grid(training.X,training.y,[1],feature_names(task))[0]
    saved_mean=model.mean.copy(); saved_coef=model.coefficients.copy()
    test=build_samples([drive(3)],task,'test')
    predictions(test.X+100,model,task)
    predictions(test.X-100,model,task)
    np.testing.assert_array_equal(saved_mean,model.mean)
    np.testing.assert_array_equal(saved_coef,model.coefficients)
    np.testing.assert_allclose(model.mean,training.X.mean(axis=0))


def test_ridge_svd_matches_regularized_normal_equation():
    rng=np.random.default_rng(42)
    X=rng.normal(size=(80,6)); X[:,0]=7
    y=rng.normal(size=(80,3))
    model=fit_grid(X,y,[3],list('abcdef'))[0]
    Z=(X-X.mean(axis=0))/np.where(X.std(axis=0)==0,1,X.std(axis=0))
    expected=np.linalg.solve(Z.T@Z+3*np.eye(6),Z.T@(y-y.mean(axis=0)))
    np.testing.assert_allclose(model.coefficients,expected,atol=1e-12)
    assert model.scale[0]==1


def test_saved_model_and_fixed_input_predictions_match_exactly(task,tmp_path):
    batch=build_samples([drive()],task,'train')
    model=fit_grid(batch.X,batch.y,[10],feature_names(task))[0]
    path=tmp_path/'model.npz'; model.save(path)
    loaded=RidgeModel.load(path)
    assert loaded.feature_order==feature_names(task)
    np.testing.assert_array_equal(model.predict(batch.X),loaded.predict(batch.X))
    with pytest.raises(FileExistsError): model.save(path)


def test_three_methods_share_shapes_samples_and_clipping(task):
    batch=build_samples([drive()],task,'train')
    model=fit_grid(batch.X,batch.y,[10],feature_names(task))[0]
    forecast=predictions(batch.X,model,task)
    assert set(forecast)==set(METHODS)
    table=evaluate_samples(batch,forecast,task)
    counts=[r['sample_windows'] for r in table if r['stratum']=='all' and r['horizon']=='sequence']
    assert counts==[len(batch.X)]*3
    for value in forecast.values():
        assert value.shape==batch.y.shape and np.all((value>=0)&(value<=90))
    broken=dict(forecast); broken['ridge']=broken['ridge'][:-1]
    with pytest.raises(ValueError,match='identical'): evaluate_samples(batch,broken,task)
    np.testing.assert_array_equal(postprocess(np.array([-1,100]),task),[0,90])
    with pytest.raises(ValueError,match='Nonfinite'): postprocess(np.array([np.nan]),task)


@pytest.mark.parametrize('values,label',[(np.zeros(51),'stopped'),(np.ones(51)*5,'near_constant'),(np.arange(51)*.1+5,'accelerating'),(10-np.arange(51)*.1,'decelerating')])
def test_input_only_strata(values,label,task):
    assert categorize(values,task)==label


def test_missing_strata_are_null_and_cases_include_worst(task):
    batch=build_samples([drive()],task,'test')
    forecast={name:batch.y.copy() for name in METHODS}
    forecast['ridge'][4] += 20
    table=evaluate_samples(batch,forecast,task)
    empty=[r for r in table if r['sample_windows']==0]
    assert empty and all(r['mae_mps'] is None and r['rmse_mps'] is None for r in empty)
    cases=select_cases(batch,forecast,task)
    worst=next(c for c in cases if 'worst_ridge_1' in c['selection_reasons'])
    assert worst['sample']['sample_id']==batch.metadata.iloc[4].sample_id
    assert any('fixed_first' in c['selection_reasons'] for c in cases)
    assert any('fixed_last' in c['selection_reasons'] for c in cases)


def test_metrics_exact_hand_computed_values():
    result=errors(np.array([[1.,2.],[3.,4.]]),np.array([[2.,2.],[1.,4.]]))
    assert result['mae_mps']==.75 and result['rmse_mps']==pytest.approx(np.sqrt(1.25))


def test_same_input_repeats_same_training_and_sampling(task):
    a=build_samples([drive()],task,'train'); b=build_samples([drive()],task,'train')
    pd.testing.assert_frame_equal(a.metadata,b.metadata)
    ma=fit_grid(a.X,a.y,[1,10],feature_names(task))
    mb=fit_grid(b.X,b.y,[1,10],feature_names(task))
    for x,y in zip(ma,mb): np.testing.assert_array_equal(x.predict(a.X),y.predict(b.X))


def test_role_loader_does_not_read_test_for_training(task,monkeypatch):
    import drivedna_offline.prediction.pipeline as pipeline
    seen=[]
    def load(entry,protocol):
        seen.append(entry['session_id']); return drive(entry['number'])
    monkeypatch.setattr(pipeline,'load_entry',load)
    entries=[{'session_id':f'drive_{i}','number':i} for i in range(4)]
    split={'assignments':{'train':['drive_0','drive_1'],'validation':['drive_2'],'test':['drive_3']}}
    role_samples({'entries':entries},split,{},task,'train')
    assert seen==['drive_0','drive_1']


def test_missing_real_data_records_not_executed_without_fake_model(tmp_path,monkeypatch):
    import drivedna_offline.prediction.pipeline as pipeline
    monkeypatch.setattr(pipeline,'discover',lambda cfg: {'entries':[], 'missing_files':[{'session_id':'drive_204'}], 'found_files':0})
    folder,state=prepare(output=tmp_path)
    assert state['training_status']=='not_executed' and state['preparation_status']=='blocked'
    assert not (folder/'model.npz').exists()


def test_evaluation_requires_a_frozen_model_before_opening_test(tmp_path,monkeypatch,task):
    import drivedna_offline.prediction.pipeline as pipeline
    monkeypatch.setattr(pipeline,'context',lambda folder:(tmp_path,{},task,{}, {},{}))
    with pytest.raises(FileNotFoundError): pipeline.evaluate(tmp_path)
    assert not (tmp_path/'test_opened.json').exists()


def test_prediction_export_preserves_frozen_sample_manifest(task,tmp_path):
    from drivedna_offline.prediction.pipeline import save_predictions
    from drivedna_offline.simulation.common import file_digest
    batch=build_samples([drive()],task,'train')
    model=fit_grid(batch.X,batch.y,[1],feature_names(task))[0]
    batch.metadata.to_csv(tmp_path/'train_samples.csv',index=False,encoding='utf-8',lineterminator='\n')
    before=file_digest(tmp_path/'train_samples.csv')
    save_predictions(tmp_path,'train',batch,predictions(batch.X,model,task),task)
    assert file_digest(tmp_path/'train_samples.csv')==before


def test_constant_acceleration_uses_current_acceleration_and_future_offsets(task):
    t=np.arange(301)*.1
    d=drive(frame=pd.DataFrame({'time_s':t,'vEgo':5+t,'is_human':1}))
    batch=build_samples([d],task,'test')
    model=fit_grid(batch.X,batch.y,[1],feature_names(task))[0]
    forecast=predictions(batch.X,model,task)
    np.testing.assert_allclose(forecast['constant_acceleration'],batch.y,atol=1e-11)
    assert not np.allclose(forecast['constant_speed'],forecast['constant_acceleration'])
