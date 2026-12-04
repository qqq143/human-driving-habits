"""Synthetic engineering fixtures, never real driving or CARLA acceptance."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from drivedna_offline.simulation.common import ROOT, read_json, digest
from drivedna_offline.contextual.events import extract_events, aggregate_evidence
from drivedna_offline.contextual.policy import ContextEngine, ContextPlanner, region_rules


@pytest.fixture
def config():return read_json(ROOT/'configs/round10_context.json')


@pytest.fixture
def route():
    r={'map':'synthetic_fixture_map','points':[{'x':i*2.,'y':0.,'z':0.,'yaw_deg':0.,'road_id':1,'lane_id':-1,'s':i*2.} for i in range(51)],'goal_station_m':95.}
    r['route_id']=digest(r);return r


def row(i,s=0.,v=1.):
    return {'frame':i,'simulation_time_s':100+i*.05,'elapsed_s':i*.05,'speed_mps':v,'route_station_m':s,'distance_to_route_m':0.}


def test_segment_boundaries_are_rechecked(config):
    f=pd.DataFrame({'t_rel_s':[0.,.1,.2,2.,2.1], 'speed_mps':[0.,.1,.2,8.,8.1], 'segment_id':[1,1,1,2,2],
        'valid_for_profile':True,'dt_s':[np.nan,.1,.1,np.nan,.1],'accel_mps2':[np.nan,1,1,np.nan,1],'jerk_mps3':np.nan})
    events,_=extract_events(f,{},config['events']);assert events==[]
    f.loc[3,'accel_mps2']=4
    with pytest.raises(ValueError,match='boundaries'):extract_events(f,{},config['events'])


def test_event_statistics_equal_trip_and_no_test_fit(config):
    identity={'dataset_id':'fixture','driver_id':'d','vehicle_id':'v'}
    events=[]
    for trip,value,count,role in [('a',1.,3,'train'),('b',2.,6,'train'),('c',1.5,3,'validation'),('d',99.,100,'test')]:
        events.extend([dict(identity,trip_key=trip,magnitude_p50_mps2=value,duration_s=10.,role=role,speed_band_mps=[0,5],maneuver='regular_acceleration_proxy') for _ in range(count)])
    result=aggregate_evidence(events,[identity],config['events'])[0]
    assert result['observed_train_trip_equal_mps2']==1.5
    assert result['validation_mps2']==1.5
    assert not result['checks']['event_count']


def test_missing_fields_rejected(config):
    with pytest.raises(ValueError,match='missing'):extract_events(pd.DataFrame({'speed_mps':[1]}),{},config['events'])


def test_region_namespaced_and_versioned(route,config):
    regions=region_rules(route,'hash','low_speed_zone',config['policy'])
    regions[0]['opendrive_sha256']='different'
    with pytest.raises(ValueError,match='mismatch'):ContextEngine('x',route,'hash',regions,config['policy'])


def test_known_upcoming_region_brakes_before_boundary(route,config):
    regions=region_rules(route,'hash','low_speed_zone',config['policy'])
    e=ContextEngine('x',route,'hash',regions,config['policy'])
    d=e.observe(row(0,s=regions[0]['start_m']-5,v=5))
    assert d['region_ids']==[] and d['upcoming_constraint_ids']==['demo_low_speed_zone']
    assert d['effective_cap_mps']==3
    assert d['mode']=='normal'  # Immediate hard bound independent of label hysteresis.


@pytest.mark.parametrize('fault',['episode','stale','missing','gap','map'])
def test_invalid_context_latches_until_episode_exit(route,config,fault):
    e=ContextEngine('x',route,'hash',[],config['policy']);e.observe(row(0));r=row(1);kwargs={}
    if fault=='episode':kwargs['episode']='other'
    if fault=='stale':kwargs['now']=r['simulation_time_s']+.3
    if fault=='missing':r['speed_mps']=None
    if fault=='gap':r['frame']=3
    if fault=='map':kwargs['map_hash']='other'
    assert e.observe(r,**kwargs)['quality']=='invalid'
    assert e.observe(row(2))['mode']=='controlled_exit'


def test_constraints_and_emergency_override_personal_comfort(route,config):
    regions=region_rules(route,'hash','low_speed_zone',config['policy'])
    e=ContextEngine('x',route,'hash',regions,config['policy'],{'acceleration_mps2':999})
    e.observe(row(0,s=30,v=3));planner=ContextPlanner(read_json(ROOT/'configs/simulation_baseline.json'),e)
    planner.velocity=8;planner.acceleration=1
    assert planner.step(3,50)<=3
    assert planner.step(3,50,emergency=True)==0
    assert planner.acceleration==0


def test_context_is_causal_and_episode_parameters_are_isolated(route,config):
    a=ContextEngine('a',route,'hash',[],config['policy'],{'acceleration_mps2':.7})
    b=ContextEngine('b',route,'hash',[],config['policy'])
    first=[a.observe(row(i)) for i in range(30)]
    again=ContextEngine('a',route,'hash',[],config['policy'],{'acceleration_mps2':.7})
    assert first==[again.observe(row(i)) for i in range(30)]
    assert b.observe(row(0))['parameters']['acceleration_mps2']==1.2
    assert first[-1]['parameters']['acceleration_mps2']<1.2
    assert first[0]['following_enabled'] is False
    json.dumps(first,allow_nan=False)


def test_normal_recovery_waits_for_dwell(route,config):
    regions=region_rules(route,'hash','low_speed_zone',config['policy'])
    e=ContextEngine('x',route,'hash',regions,config['policy'])
    for i in range(50):d=e.observe(row(i,s=30))
    assert d['mode']=='region'
    for i in range(50,60):d=e.observe(row(i,s=80))
    assert d['mode']=='region'
    for i in range(60,100):d=e.observe(row(i,s=80))
    assert d['mode']=='normal'


def test_observer_restored_when_exception(route,config,tmp_path):
    from drivedna_offline.contextual.runtime import installed_observer
    from drivedna_offline.simulation import runner
    log,planner=runner.RunLog,runner.ReferencePlanner
    with pytest.raises(RuntimeError):
        with installed_observer(ContextEngine('x',route,'h',[],config['policy']),tmp_path,True,{}):raise RuntimeError('fixture')
    assert runner.RunLog is log and runner.ReferencePlanner is planner


def test_terminal_stop_latches_and_cannot_restart_creeping(route,config):
    e=ContextEngine('x',route,'hash',[],config['policy']);e.observe(row(0,s=94,v=.4))
    planner=ContextPlanner(read_json(ROOT/'configs/simulation_baseline.json'),e)
    planner.velocity=.6
    assert planner.step(20,1)==0 and planner.parking
    e.observe(row(1,s=94,v=0))
    assert planner.step(20.05,1)==0


def test_event_evidence_separates_source_driver_and_vehicle(config):
    identities=[{'dataset_id':source,'driver_id':driver,'vehicle_id':vehicle}
                for source,driver,vehicle in [('fixture_a','d','v'),('fixture_b','d','v'),('fixture_a','other','v'),('fixture_a','d','different_car')]]
    events=[]
    for value,identity in enumerate(identities,1):
        for _ in range(3):
            events.append(dict(identity,trip_key='same_named_trip',role='train',speed_band_mps=[0,5],
                maneuver='regular_acceleration_proxy',magnitude_p50_mps2=float(value),duration_s=1.))
    result=aggregate_evidence(events,identities,config['events'])
    for value,identity in enumerate(identities,1):
        evidence=next(r for r in result if all(r[k]==v for k,v in identity.items()) and r['speed_band_mps']==[0,5] and r['maneuver']=='regular_acceleration_proxy')
        assert evidence['observed_train_trip_equal_mps2']==value
        assert evidence['evidence_status']=='insufficient'


def test_calibration_rejects_unstable_response(tmp_path,config):
    from drivedna_offline.contextual.report import select_calibration
    reports=[]
    for i,(target,measured) in enumerate([(1.,.6),(1.2,.5),(1.4,.7)]):
        reports.append({'run_id':'synthetic_'+str(i),'status':'passed','behavior':{'acceleration_mps2':measured},
            'calibration':{'parameter':'acceleration_mps2','value':target,'evidence':{'observed_train_trip_equal_mps2':.6}}})
    select_calibration(tmp_path,{'reports':reports,'artifact_hashes':{}},{'config':config,'geometry':{'development':{'route_id':'fixture'}}})
    mapping=read_json(tmp_path/'mapping.json')
    assert mapping['status']=='not_ready' and mapping['targets']=={}
    assert not mapping['decisions'][0]['expected_response_monotonic']


def test_failed_stage_prevents_next_stage_before_connect(tmp_path,config):
    from drivedna_offline.contextual.runtime import check_gate
    from drivedna_offline.simulation.common import write_json
    write_json(tmp_path/'evaluation.json',{'status':'failed'})
    write_json(tmp_path/'context_manifest.json',{'stage':'observe','phase':'formal'})
    with pytest.raises(ValueError,match='has not passed'):check_gate(tmp_path,'observe',config)


def test_simulation_comparison_uses_same_si_event_definition(config):
    from drivedna_offline.contextual.report import behavior
    rows=[{'elapsed_s':i*.05,'speed_mps':i*.05,'frame':i,'quality':'valid'} for i in range(100)]
    result=behavior(rows,config['events'])
    assert result['sample_hz']==10 and result['acceleration_mps2']==pytest.approx(1.)
    assert result['deceleration_mps2'] is None and result['acceleration_events']==1


def test_simulation_decimation_keeps_native_frame_gap(config):
    from drivedna_offline.contextual.report import behavior
    rows=[{'elapsed_s':i*.05,'speed_mps':i*.05,'frame':i,'quality':'valid'} for i in range(10)]
    # A bad raw row at an odd index must not disappear through decimation.
    rows[3]['quality']='frame_or_time_gap'
    result=behavior(rows,config['events'])
    assert result['acceleration_events']==0 and result['acceleration_mps2'] is None


def test_re_evaluation_preserves_the_gate_receipt_bytes(tmp_path):
    from drivedna_offline.contextual.report import write_versioned
    from drivedna_offline.simulation.common import file_digest
    path=tmp_path/'evaluation.json'
    write_versioned(path,{'status':'failed','reason':'fixture old protocol'})
    gate_hash=file_digest(path);old_bytes=path.read_bytes()
    write_versioned(path,{'status':'failed','reason':'fixture additional diagnosis'})
    historical=tmp_path/('evaluation_'+gate_hash+'.json')
    assert historical.read_bytes()==old_bytes and file_digest(historical)==gate_hash
    write_versioned(path,read_json(path))
    assert len(list(tmp_path.glob('evaluation_*.json')))==1
