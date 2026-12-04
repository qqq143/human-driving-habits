"""Synthetic fixtures for numerical/engineering checks, never CARLA evidence."""
from copy import deepcopy
import json
import sqlite3
import numpy as np
import pandas as pd
import pytest
from drivedna_offline.simulation.common import ROOT,read_json
from drivedna_offline.personal_driving.extensions.estimation import CausalKalman,fit_kalman
from drivedna_offline.personal_driving.extensions.hybrid import fit_hybrid,samples,predict_hybrid,regime
from drivedna_offline.personal_driving.extensions.preview import speed_envelope,horizon_caps
from drivedna_offline.personal_driving.extensions.uncertainty import fit_domain,check_domain,trip_bootstrap
from drivedna_offline.personal_driving.extensions.learning import fit_correlated_idm,build_choices,learn_choices
from drivedna_offline.personal_driving.extensions.preferences import PreferenceTransition,read_trip


def anchors(role='train'):
    return [dict(role=role,trip_key=role+str(trip),sha256=role+str(trip),dataset_id='fixture',driver_id='a',
        time_s=i*.1,speed_mps=2.+i*.03,acceleration_mps2=.3,segment_id=1) for trip in range(2) for i in range(50)]


def test_kalman_forward_only_and_ramp_recovery():
    def run(values):
        k=CausalKalman(.05,.01);return [k.step(i*.1,v,1) for i,v in enumerate(values)]
    v=2+np.arange(100)*.03
    a=run(v);v[60:]=99.;b=run(v)
    assert a[:60]==b[:60]
    assert a[0]['acceleration_mps2'] is None
    assert a[-1]['acceleration_mps2']==pytest.approx(.3,abs=.01)


@pytest.mark.parametrize('condition',['gap','segment','invalid','reverse','nan'])
def test_kalman_boundary_reset(condition):
    k=CausalKalman(.05,.01)
    k.step(0,2,1);k.step(.1,2.1,1)
    t,v,segment,valid=.2,2.2,1,True
    if condition=='gap':t=3
    if condition=='segment':segment=2
    if condition=='invalid':valid=False
    if condition=='reverse':t=.05
    if condition=='nan':v=float('nan')
    r=k.step(t,v,segment,valid)
    assert r['reset'] and r['acceleration_mps2'] is None


def test_noise_selection_ignores_validation_and_rejects_test():
    c=read_json(ROOT/'configs/personal_driving_extensions.json')['kalman'];v=anchors('validation')
    a=fit_kalman(anchors(),v,c)
    for row in v:row['speed_mps']*=4
    b=fit_kalman(anchors(),v,c)
    assert a['parameters']==b['parameters'] and a['candidates']==b['candidates']
    with pytest.raises(ValueError):fit_kalman(anchors('test'),v,c)
    with pytest.raises(ValueError):fit_kalman(anchors(),anchors(),c)


def make_run():
    n=300;t=np.arange(n)*.05;v=2+.2*np.sin(t)
    return pd.DataFrame(dict(frame=np.arange(n),simulation_time_s=t,speed_mps=v,
        acceleration_mps2=np.r_[0,np.diff(v)/.05],throttle=.2+.1*np.sin(t*.7),brake=np.zeros(n)))


def test_hybrid_modes_and_no_cross_gap_or_run():
    c=read_json(ROOT/'configs/personal_driving_extensions.json')['hybrid'];d=make_run()
    rows=samples([('a',d)],c)
    changed=d.copy();changed.loc[120,'frame']+=2
    assert len(samples([('a',changed)],c))<len(rows)
    assert regime(0,0,1)=='hold' and regime(.1,.2,0)=='launch'
    assert regime(.1,0,0)=='creep' and regime(1,0,.2)=='braking' and regime(2,.1,0)=='moving'
    with pytest.raises(ValueError):fit_hybrid([('a',d)],[('a',d)],c)


def test_hybrid_fit_keeps_missing_mode_and_raw_spikes(config=None):
    c=read_json(ROOT/'configs/personal_driving_extensions.json')['hybrid'];d=make_run()
    a=fit_hybrid([('a',d),('b',d)],[('c',d),('d',d)],c)
    assert a['modes']['moving']['train_samples']>100
    assert a['modes']['hold']['status']=='not_executed' and not a['complete_episode_control_accepted']
    bad=d.copy();bad.loc[100,'speed_mps']+=10
    b=fit_hybrid([('a',d),('b',d)],[('c',bad),('d',bad)],c)
    assert a['modes']['moving']['coefficients']==b['modes']['moving']['coefficients']
    assert max(x['peak_mps'] for x in b['modes']['moving']['validation'])>1
    assert predict_hybrid(a,0,0,0,1,0,1)['speed_mps'] is None


def test_map_preview_anticipates_stop_and_cannot_cross_map_identity():
    plan=speed_envelope([0,10,20,30],[0,.05,.05,0],[10]*4,map_hash='mapA',expected_map_hash='mapA')
    assert plan['caps_mps'][-1]==0 and plan['caps_mps'][1]<=np.sqrt(1.5/.05)
    assert plan['caps_mps'][0]<10
    assert len(horizon_caps(plan,1,2,.05,10,'mapA'))==10
    with pytest.raises(ValueError):horizon_caps(plan,1,2,.05,10,'mapB')
    with pytest.raises(ValueError):speed_envelope([0,0],[0,0],[4,4],map_hash='a',expected_map_hash='a')
    for field in ('lateral_acceleration','deceleration','jerk'):
        with pytest.raises(ValueError):
            speed_envelope([0,10],[0,0],[4,4],map_hash='a',expected_map_hash='a',**{field:float('nan')})


def test_domain_training_only_missing_and_out_of_distribution():
    a=fit_domain(anchors());b=json.loads(json.dumps(a))
    assert check_domain(a,{'speed_mps':2.5,'acceleration_mps2':.3})==check_domain(b,{'speed_mps':2.5,'acceleration_mps2':.3})
    assert not check_domain(a,{'speed_mps':50,'acceleration_mps2':20})['supported']
    assert not check_domain(a,{'speed_mps':2})['supported']
    with pytest.raises(ValueError):fit_domain(anchors('validation'))


def test_paired_trip_uncertainty_reproducible_and_small_samples_abstain():
    rows=[dict(user='source/a',trip_key=str(i),metric='mae',unit='m/s',candidate=.8+i*.01,baseline=1.) for i in range(6)]
    a=trip_bootstrap(rows);assert a==trip_bootstrap(rows)
    assert a['interval'][1]<0
    assert trip_bootstrap(rows[:1])['interval'] is None
    with pytest.raises(ValueError):trip_bootstrap(rows+[rows[0]])
    bad=deepcopy(rows);bad[0]['unit']='s'
    with pytest.raises(ValueError):trip_bootstrap(bad)


def test_correlated_idm_missing_leader_and_split_rejected():
    assert fit_correlated_idm([])['status']=='not_executed'
    assert fit_correlated_idm(anchors())['status']=='not_executed'
    with pytest.raises(ValueError):fit_correlated_idm(anchors('test'))


def test_idm_mcmc_reproducible_and_no_correlation_across_leader_switch():
    from drivedna_offline.personal_driving.behavior import idm_acceleration
    rows=[]
    for trip in range(2):
        for i in range(60):
            rows.append(dict(role='train',dataset_id='fixture',driver_id='a',trip_key=str(trip),segment_id=1,time_s=i*.1,
                speed_mps=5.,lead_distance_m=20.,lead_rel_speed_mps=0.,leader_id='a' if i<30 else 'b',lead_valid=True,
                leader_continuous=True,relative_speed_unit='m/s',relative_speed_sign='leader_minus_ego',
                acceleration_mps2=float(idm_acceleration(5,20,0,[30,1.5,2,1,1.5]))))
    a=fit_correlated_idm(rows,draws=20,warmup=10,chains=2)
    assert a==fit_correlated_idm(rows,draws=20,warmup=10,chains=2)
    assert a['linked_residual_pairs']==116 and not a['control_eligible']
    rows[0]['leader_id']=' '
    assert fit_correlated_idm(rows)['status']=='not_executed'


def episode():
    return dict(role='train',dataset_id='fixture',driver_id='a',trip_key='fixture/1',context_verified=True,dynamics_verified=True,
        map_hash='fixture',source_kind='synthetic_fixture',target_speed_mps=2.,demonstrated_index=0,
        constraints=dict(speed_cap_mps=4.,acceleration_mps2=2.,deceleration_mps2=2.,jerk_mps3=3.,stop_station_m=20.))


def test_irl_choices_filter_constraints_and_connect_to_fit():
    def rollout(e,controls):return dict(speed_mps=np.ones(5)*controls,acceleration_mps2=np.zeros(5),jerk_mps3=np.zeros(5),station_m=np.arange(5))
    e=build_choices(episode(),[2.,3.,5.],rollout)
    assert e['kept_choice_indices']==[0,1]
    result=learn_choices([e]);assert result['status']=='fitted' and not result['control_eligible']
    with pytest.raises(ValueError):build_choices(dict(episode(),demonstrated_index=2),[2.,3.,5.],rollout)
    with pytest.raises(ValueError):build_choices(dict(episode(),context_verified=False),[2.,3.],rollout)
    with pytest.raises(ValueError):build_choices(dict(episode(),source_kind='operator_feedback'),[2.,3.],rollout)


def feedback_snapshot():
    return dict(dataset_id='source',driver_id='a',scenario='stop',trip_id='fixture',profile_version=1,transition_seconds=2.,effective_at_s=1.,
        before={'stop':{'acceleration_ramp_mps2':1.2,'reference_jerk_limit_mps3':None}},
        after={'stop':{'acceleration_ramp_mps2':.8,'reference_jerk_limit_mps3':1.}})


def test_preference_nonaccumulating_bounded_transition_emergency_and_expiry():
    p=PreferenceTransition(feedback_snapshot(),('source','a','stop','fixture'),{'acceleration_ramp_mps2':(.5,2),'reference_jerk_limit_mps3':(.5,2)})
    a=p.step(2);assert a==p.step(2) and a['overrides']['acceleration_ramp_mps2']==pytest.approx(1.)
    assert p.step(2,emergency=True)['brake']==1
    assert p.step(3,trip_status='completed')['overrides']=={}
    assert p.step(4)['status']=='expired'
    with pytest.raises(ValueError):p.step(1)
    with pytest.raises(ValueError):PreferenceTransition(feedback_snapshot(),('source','b','stop','fixture'),{})


def test_feedback_sqlite_readonly_namespace_isolation(tmp_path):
    p=tmp_path/'fixture.sqlite3'
    with sqlite3.connect(p) as c:
        c.execute('CREATE TABLE feedback_trips(trip_id TEXT,dataset_id TEXT,driver_id TEXT,scenario TEXT,status TEXT,payload TEXT)')
        c.execute('INSERT INTO feedback_trips VALUES(?,?,?,?,?,?)',('fixture','source','a','stop','completed',json.dumps(feedback_snapshot())))
    before=p.read_bytes();r=read_trip(p,'source','a','stop','fixture')
    assert not r['control_eligible'] and p.read_bytes()==before
    with pytest.raises(ValueError):read_trip(p,'other','a','stop','fixture')


def test_extension_archive_verification_and_page_are_readonly(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    from drivedna_offline.personal_driving.extensions import page,pipeline
    from drivedna_offline.simulation.common import write_json,file_digest
    monkeypatch.setattr(page,'ROOT',tmp_path)
    monkeypatch.setattr(pipeline,'ROOT',tmp_path)
    monkeypatch.setattr(pipeline,'run',lambda *_a,**_k:pytest.fail('Read-only page must not train'))
    folder=tmp_path/'reports/algorithm_extensions/synthetic_fixture'
    folder.mkdir(parents=True)
    artifact=folder/'uncertainty.json';write_json(artifact,{'source_kind':'synthetic_fixture'})
    manifest=dict(run_id='synthetic_fixture',status='completed',new_carla_runs=0,
        artifacts={str(artifact.relative_to(tmp_path)):file_digest(artifact)})
    write_json(folder/'manifest.json',manifest)
    assert pipeline.verify(folder)['status']=='completed'
    before=artifact.read_bytes()
    app=AppTest.from_string('from drivedna_offline.personal_driving.extensions.page import render_extensions\nrender_extensions()',default_timeout=20).run()
    assert not app.exception and not app.error and not app.button
    app.run()
    assert artifact.read_bytes()==before and not app.exception
    artifact.write_text('{}',encoding='utf-8')
    with pytest.raises(ValueError,match='Modified'):pipeline.verify(folder)
    app.run()
    assert app.error and not app.exception
