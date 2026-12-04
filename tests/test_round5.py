"""Synthetic fixtures only: separation, mapping, constraints and reporting."""
from copy import deepcopy
import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from drivedna_offline.data.adapters.drivedna import load_drive
from drivedna_offline.data.schema import ImportConfig, DataValidationError
from drivedna_offline.features.extract import extract_features
from drivedna_offline.memory import ProfileStore
from drivedna_offline.round5.common import PROTOCOL, read_json, seal, verify, write_json, digest
from drivedna_offline.round5.data import discover, fixed_split, load_entry, quality_report, regular_profile
from drivedna_offline.round5.mapping import build_mapping
from drivedna_offline.round5.metrics import simulation_statistics, pair_conditions
from drivedna_offline.simulation.common import load_config
from drivedna_offline.simulation.geometry import target_speed
from drivedna_offline.simulation.personalization import ReferencePlanner, emergency_reason, apply_emergency_override


@pytest.fixture
def protocol(tmp_path):
    value = read_json(PROTOCOL)
    value['source_kind'] = 'synthetic_fixture'
    value['dataset_id'] = 'round5-synthetic-test'
    value['quality'].update(minimum_human_seconds=1, minimum_human_samples=10)
    value['mapping']['min_samples'] = 3
    suite = tmp_path / "synthetic_baseline_suite.json"
    baseline = read_json(PROTOCOL.parents[1] / value["baseline_config"])
    write_json(suite, {"source_kind": "synthetic_fixture", "config": baseline})
    value["baseline_reference_suite"] = str(suite)
    return value


def drive(n, *, factor=1.0, speed_unit='m/s', time_unit='s', signals=None):
    if signals is None:
        t = np.arange(100) * 0.1
        speed = 4 + n * 0.3 + np.sin(t * (0.4 + n * 0.1)) * factor
        signals = pd.DataFrame({'time_s': t, 'vEgo': speed, 'aEgo': 0.1, 'is_human': 1})
    cfg = ImportConfig(dataset_id='round5-synthetic-test', dataset_revision='synthetic-v1', source_kind='synthetic_fixture',
        driver_id='fixture_driver', session_id=f'drive_{n}', vehicle_id='FIXTURE_VEHICLE', speed_unit=speed_unit, time_unit=time_unit)
    d = load_drive(signals.to_csv(index=False).encode(), cfg, source_name=f'synthetic_{n}.csv')
    d.metadata['original_session_id'] = d.metadata['session_id']
    return d


def test_derivatives_break_at_gap_invalid_speed_and_control_switch():
    d = drive(1, signals=pd.DataFrame({'time_s': [0,.1,.2,1,1.1,1.2,1.3,1.4,1.5,1.6],
        'vEgo': [0,.1,.2,.8,.9,1,1.1,-.1,1.2,1.3], 'is_human': [1,1,1,1,1,0,1,1,1,1]}))
    f = extract_features(d).frame
    assert pd.notna(f.loc[2,'jerk_mps3'])
    assert f.loc[[3,4,5,6,7,8,9],'jerk_mps3'].isna().all()
    assert f.loc[[3,5,6,7,8],'accel_mps2'].isna().all()


def test_si_and_explicit_kmh_ms_conversion_have_same_statistics(protocol):
    a = drive(1)
    signals = a.frame[a.metadata['raw_columns']].copy()
    signals['time_s'] *= 1000
    signals['vEgo'] *= 3.6
    b = drive(2, signals=signals, speed_unit='km/h', time_unit='ms')
    af, bf = extract_features(a).frame, extract_features(b).frame
    np.testing.assert_allclose(af.accel_mps2,bf.accel_mps2,equal_nan=True,atol=1e-10)
    np.testing.assert_allclose(af.jerk_mps3,bf.jerk_mps3,equal_nan=True,atol=1e-9)
    assert b.metadata['conversions']['speed_multiplier'] == pytest.approx(1/3.6)


def test_whole_trip_roles_and_duplicates_are_rejected():
    drives = [drive(n) for n in range(4)]
    valid = {'train':['drive_0','drive_1'],'validation':['drive_2'],'test':['drive_3']}
    assert fixed_split(drives,valid)['assignments'] == valid
    with pytest.raises(DataValidationError,match='overlaps'):
        fixed_split(drives,dict(valid,test=['drive_1']))
    duplicate = deepcopy(drives[0]); duplicate.metadata['session_id']='drive_3'; duplicate.metadata['source_ref']='renamed.csv'
    with pytest.raises(DataValidationError):
        fixed_split(drives[:3]+[duplicate],valid)
    fragment = deepcopy(drives[3]); fragment.metadata['original_session_id']='drive_0'
    with pytest.raises(DataValidationError):
        fixed_split(drives[:3]+[fragment],valid)


def test_test_signal_changes_do_not_change_training_profile_or_mapping(protocol):
    training = [drive(0),drive(1)]
    validation = regular_profile([drive(2)],protocol)['drivers'][0]['observed_statistics']
    test_before = drive(3)
    profile1 = regular_profile(training,protocol)['drivers'][0]
    mapping1 = build_mapping(profile1['observed_statistics'],validation,protocol,load_config())
    test_after = drive(3,factor=9)
    assert test_before.metadata['sha256'] != test_after.metadata['sha256']
    profile2 = regular_profile(training,protocol)['drivers'][0]
    mapping2 = build_mapping(profile2['observed_statistics'],validation,protocol,load_config())
    assert profile1 == profile2 and mapping1 == mapping2
    assert {s['session_id'] for s in profile1['evidence']['sources']} == {'drive_0','drive_1'}


def test_missing_or_sparse_metric_falls_back_independently(protocol):
    stats = regular_profile([drive(0),drive(1)],protocol)['drivers'][0]['observed_statistics']
    validation = deepcopy(stats)
    stats['jerk_abs_mps3'].update(p90=None,n=0)
    stats['deceleration_mps2']['session_count']=1
    result = build_mapping(stats,validation,protocol,load_config())
    assert result['targets']['reference_jerk_limit_mps3'] is None
    assert result['targets']['stop_deceleration_mps2'] == 1.5
    assert [r['fallback_reason'] for r in result['decisions']][1:] == ['insufficient_training_samples_or_trips','missing_or_nonpositive_training_statistic']
    assert not result['cornering']['enabled'] and not result['following']['enabled']


def test_validation_outlier_reverts_target_without_reestimating_training(protocol):
    stats = regular_profile([drive(0),drive(1)],protocol)['drivers'][0]['observed_statistics']
    prior = deepcopy(stats)
    validation = deepcopy(stats)
    validation['acceleration_mps2']['p50'] *= 10
    result = build_mapping(stats,validation,protocol,load_config())
    assert result['targets']['acceleration_ramp_mps2'] == 1.2
    assert stats == prior
    assert result['decisions'][0]['fallback_reason'].startswith('validation_statistic')


@pytest.mark.parametrize('scenario',['straight','stop','curve'])
def test_default_reference_is_exact_round4_function(scenario):
    config=load_config(); planner=ReferencePlanner(config,scenario)
    for n in range(500):
        t=n*.05;remaining=50-n*.1
        assert planner.step(t,remaining) == target_speed(config,scenario,t,remaining)


def test_all_fallback_reference_and_its_derivative_equal_default():
    config=load_config()
    targets={'acceleration_ramp_mps2':1.2,'stop_deceleration_mps2':1.5,'reference_jerk_limit_mps3':None}
    baseline=ReferencePlanner(config,'stop');fallback=ReferencePlanner(config,'stop',targets)
    for n in range(600):
        assert baseline.step(n*.05,45-n*.08)==fallback.step(n*.05,45-n*.08)
        assert baseline.acceleration==fallback.acceleration


@pytest.mark.parametrize('mode',['default','personalized'])
def test_emergency_brake_always_overrides_comfort_and_pid(mode):
    targets={'acceleration_ramp_mps2':.4,'stop_deceleration_mps2':.5,'reference_jerk_limit_mps3':.5}
    planner=ReferencePlanner(load_config(),'stop',targets if mode=='personalized' else None)
    for n in range(100): planner.step(n*.05,50)
    reason=emergency_reason({'speed_mps':10,'distance_to_route_m':0},'stop',1,
        {'emergency_deceleration_mps2':6,'emergency_margin_m':.5})
    assert reason=='stop_distance_emergency_guard'
    assert planner.step(5,1,emergency=True)==0
    control=SimpleNamespace(throttle=.6,brake=0,steer=.1)
    apply_emergency_override(control,reason)
    assert control.throttle==0 and control.brake==1 and control.steer==.1


def test_empty_and_gapped_simulation_statistics_are_not_fake_zeros(protocol):
    empty=simulation_statistics([],protocol,.05)['statistics']
    assert empty['jerk_abs_mps3']['p90'] is None
    rows=[{'elapsed_s':i*.05,'frame':i,'speed_mps':1+i*.05} for i in range(10)]
    rows[4]['frame'] += 10
    stat=simulation_statistics(rows,protocol,.05)['statistics']
    assert stat['jerk_abs_mps3']['n']==0
    assert stat['headway_s']['n']==0 and stat['headway_s']['p50'] is None


def test_frozen_snapshot_isolated_from_sqlite_current_pointer(tmp_path,protocol):
    bundle=regular_profile([drive(0),drive(1)],protocol)
    profile=bundle['drivers'][0]
    with ProfileStore(tmp_path/'profiles.sqlite3') as store:
        first=store.save_profile(profile,analysis=bundle['analysis'])
        snapshot=seal({'profile':profile,'version':first.record['version']})
        changed=deepcopy(profile);changed['explicit_preferences']={'fixture_only': True}
        second=store.save_profile(changed,analysis=bundle['analysis'])
        store.set_current(profile['dataset_id'],profile['driver_id'],first.record['version'])
        assert first.record['content_hash'] != second.record['content_hash']
        assert verify(snapshot)['profile']==profile
        assert store.get_version(profile['dataset_id'],profile['driver_id'],first.record['version'])['profile']==profile
        duplicate=store.save_profile(profile,analysis=bundle['analysis'])
        assert not duplicate.created and len(store.list_versions(profile['dataset_id'],profile['driver_id']))==2
    with ProfileStore(tmp_path/'profiles.sqlite3') as store:
        assert store.get_version(profile['dataset_id'],profile['driver_id'],first.record['version'])['profile']==snapshot['profile']


def write_subset(tmp_path, protocol):
    rows=[]
    for i,trip in enumerate(sum(protocol['assignments'].values(),[])):
        folder=tmp_path/'Dataest'/protocol['source_vehicle']/protocol['driver_id']/trip.replace('drive_','driver_')
        folder.mkdir(parents=True)
        raw=drive(i).frame[['time_s','vEgo','aEgo','is_human']]
        raw.to_csv(folder/(trip+'.csv'),index=False)
        rows.append({'car_model':protocol['source_vehicle'],'driver':protocol['driver_id'],'drive':trip,'csv_schema':'drivedna_v1','csv_rows':100,'csv_cols':4,'csv_s':9.9,'csv_hz':10})
    rows.append(dict(rows[0],car_model='NOT_DOWNLOADED',drive='drive_999'))
    pd.DataFrame(rows).to_csv(tmp_path/'index.csv',index=False)
    return tmp_path


def test_source_subset_path_override_and_missing_out_of_scope(tmp_path,protocol):
    write_subset(tmp_path,protocol)
    manifest=discover(protocol,tmp_path)
    assert manifest['found_files']==4 and manifest['missing_files']==[] and manifest['other_index_rows_out_of_scope']==1
    assert all(e['layout_override'] for e in manifest['entries'])
    e=manifest['entries'][0];d=load_entry(e,protocol)
    assert quality_report(d,e,protocol)['status']=='qualified'
    (Path(e['actual_path'])).unlink()
    assert len(discover(protocol,tmp_path)['missing_files'])==1


def test_prepare_pipeline_never_fits_test_or_reuses_current_profile(tmp_path,protocol,monkeypatch):
    from drivedna_offline.round5 import cli
    write_subset(tmp_path/'raw',protocol)
    cfg=tmp_path/'protocol.json';write_json(cfg,protocol)
    monkeypatch.setattr(cli,'find_preflight',lambda _: {'status':'not_executed','reason':'SYNTHETIC TEST'})
    first=cli.prepare(cfg,tmp_path/'studies',tmp_path/'profiles.sqlite3',tmp_path/'raw')
    frozen1=read_json(first/'frozen_study.json')
    assert not (first/'independent_test.json').exists()
    test_path=next((tmp_path/'raw').rglob('drive_211.csv'))
    raw=pd.read_csv(test_path);raw['vEgo']*=2;raw.to_csv(test_path,index=False)
    second=cli.prepare(cfg,tmp_path/'studies',tmp_path/'profiles.sqlite3',tmp_path/'raw')
    frozen2=read_json(second/'frozen_study.json')
    assert frozen1['mapping_hash']==frozen2['mapping_hash']
    assert frozen1['source_manifest_hash']!=frozen2['source_manifest_hash']
    assert frozen1['sqlite_candidate']['content_hash']==frozen2['sqlite_candidate']['content_hash']
    assert frozen2['sqlite_candidate']['version']==1 and frozen2['sqlite_candidate']['created'] is False
    bundle=read_json(second/'candidate_profile.json')
    assert {s['session_id'] for s in bundle['drivers'][0]['sessions']}==set(protocol['assignments']['train'])


def test_initial_state_and_controller_mismatch_prevents_pair_claim():
    sample={'initial_state':{k:0.0 for k in ('x_m','y_m','z_m','yaw_deg','vx_mps','vy_mps','vz_mps','speed_mps')},'config':{'pid':1}}
    changed=deepcopy(sample);changed['config']['pid']=2
    assert not pair_conditions(sample,changed)['comparable_simulation_conditions']
    changed=deepcopy(sample);changed['initial_state']['x_m']=.01
    assert not pair_conditions(sample,changed)['comparable_simulation_conditions']


def test_frozen_report_handles_unexecuted_pair_without_fabricated_metrics(tmp_path,protocol,monkeypatch):
    from drivedna_offline.round5 import cli
    from drivedna_offline.round5.report import create_report
    write_subset(tmp_path/'raw',protocol)
    cfg=tmp_path/'protocol.json';write_json(cfg,protocol)
    monkeypatch.setattr(cli,'find_preflight',lambda _: {'status':'not_executed','reason':'SYNTHETIC TEST'})
    study=cli.prepare(cfg,tmp_path/'studies',tmp_path/'profiles.sqlite3',tmp_path/'raw')
    frozen=read_json(study/'frozen_study.json')
    plans=[{'scenario':'straight','repeat':1,'pair_id':'fixture_pair','mode':m,'run_id':'fixture_'+m} for m in ('default','personalized')]
    suite={'suite_id':'synthetic_suite','plans':plans,'config':load_config(),'study_context':{'frozen_hash':frozen['content_hash']}}
    suite['manifest_hash']=digest(suite)
    folder=study/'simulation/synthetic_suite';write_json(folder/'suite.json',suite)
    for plan in plans:
        write_json(folder/'runs'/plan['run_id']/'report.json',dict(plan,status='not_executed',source_kind='synthetic_fixture',end_reason='fixture_connection_failed',metrics={}))
    html_path=create_report(study)
    result=read_json(study/'report.json')
    assert result['simulation_counts']['not_executed']==2
    assert result['independent_test']['used_to_fit_profile_or_mapping'] is False
    assert result['independent_test']['session_ids']==['drive_211']
    assert result['pairs'][0]['metrics'][0]['default'] is None
    assert '合成测试夹具' in html_path.read_text(encoding='utf-8')
    before=(study/'independent_test.json').read_bytes()
    create_report(study)
    assert (study/'independent_test.json').read_bytes()==before
    frozen['mapping']['targets']['acceleration_ramp_mps2']=99
    write_json(study/'frozen_study.json',frozen)
    with pytest.raises(ValueError,match='modified'):
        create_report(study)


@pytest.mark.parametrize('changed_dynamics',[False,True])
def test_preflight_repetition_count_is_not_a_driving_condition(tmp_path,monkeypatch,changed_dynamics):
    from drivedna_offline.round5 import cli
    baseline=load_config(); prior=deepcopy(baseline);prior['repeats']=1
    if changed_dynamics:
        prior['controller']['max_throttle']=.1
    plans=[{'scenario':s,'run_id':s} for s in ('straight','stop','curve')]
    write_json(tmp_path/'preflight/synthetic_only/suite.json',{'config':prior,'plans':plans})
    monkeypatch.setattr(cli,'OUTPUT',tmp_path)
    # Stub return values are test-only; no fake CARLA telemetry is written.
    monkeypatch.setattr(cli,'load_run',lambda p: ({'scenario':p.parent.name,'run_id':p.parent.name,'status':'passed','source_kind':'carla_simulation'},[],None))
    assert cli.find_preflight(baseline)['status']==('not_executed' if changed_dynamics else 'passed')
