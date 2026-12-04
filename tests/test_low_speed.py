"""Synthetic engineering tests; never proof of CARLA model acceptance."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from drivedna_offline.simulation.common import ROOT,read_json,write_json,file_digest
from drivedna_offline.personal_driving.low_speed.state import state_decision
from drivedna_offline.personal_driving.low_speed.collect import fixed_input,validate_config,run_one,collect
from drivedna_offline.personal_driving.low_speed.evaluate import causal_frame,rollout_validation
from drivedna_offline.personal_driving.low_speed.integration import require_acceptance,AcceptedPlant,HybridMPC,measured_horizon_caps
from drivedna_offline.personal_driving.extensions.hybrid import regime,predict_hybrid,features


def test_missing_state_is_not_zero_and_emergency_wins():
    assert state_decision(0,None,initial=True)['status']=='waiting'
    assert state_decision(1,None)['reason']=='missing_acceleration'
    assert state_decision(1,0) is None
    assert state_decision(0,None,initial=True,emergency=True)['reason']=='emergency_priority'
    assert state_decision(None,None)['brake']==1.


def test_failed_model_cannot_be_used_via_diagnostic_interface():
    with pytest.raises(ValueError,match='receipt'):predict_hybrid({},0,0,0,0,0,0,purpose='control')
    with pytest.raises(ValueError):predict_hybrid({},0,0,0,0,0,0,purpose='unknown')


def test_hysteresis_prevents_boundary_chatter_and_obeys_brake():
    mode='launch';trace=[]
    for v in [.49,.51,.499,.52]:
        mode=regime(v,.2,0,mode,.03);trace.append(mode)
    assert trace==['launch']*4
    assert regime(.54,.2,0,mode,.03)=='creep'
    assert regime(.5,.2,.2,mode,.03)=='braking'
    assert regime(.04,0,1,'braking',.03)=='hold'


def fixture_frame(n=100):
    t=np.arange(n)*.05;v=np.ones(n)*2
    raw=pd.DataFrame(dict(frame=np.arange(n),simulation_time_s=t,speed_mps=v,acceleration_mps2=np.zeros(n),throttle=np.ones(n)*.2,brake=np.zeros(n)))
    forward=pd.DataFrame(dict(frame=np.arange(n),forward_speed_mps=v))
    return raw,forward


@pytest.mark.parametrize('signal',['signed_forward','speed_norm'])
def test_derivatives_keep_clock_and_are_causal(signal):
    r,f=fixture_frame();a,_=causal_frame(r,f,.05,signal)
    r.loc[60:,'speed_mps']=30;f.loc[60:,'forward_speed_mps']=30
    b,_=causal_frame(r,f,.05,signal)
    pd.testing.assert_frame_equal(a.iloc[:60],b.iloc[:60])
    r.loc[20,'frame']+=1000;f.loc[20,'frame']+=1000
    c,_=causal_frame(r,f,.05,signal)
    assert c.loc[20:21,'acceleration_mps2'].isna().all()
    assert np.isnan(c.loc[0,'acceleration_mps2'])
    with pytest.raises(ValueError):causal_frame(r,f.iloc[:-1],.05,signal)


def test_raw_negative_projection_preserved_norm_is_explicit_definition():
    r,f=fixture_frame();f.loc[10,'forward_speed_mps']=-1e-9
    norm,q=causal_frame(r,f,.05,'speed_norm')
    signed,_=causal_frame(r,f,.05,'signed_forward')
    assert norm.loc[10,'speed_mps']==2 and np.isnan(signed.loc[10,'speed_mps'])
    assert f.loc[10,'forward_speed_mps']==-1e-9 and q['negative_signed_forward_rows']==1


def test_forward_peak_ignores_frame_gap():
    raw, dynamics = fixture_frame()
    for table in (raw, dynamics):
        table.loc[40:, 'frame'] += 3
    raw.loc[40:, 'simulation_time_s'] += .15
    dynamics.loc[40:, 'forward_speed_mps'] += 5
    aligned, quality = causal_frame(raw, dynamics, .05)
    assert np.isnan(aligned.loc[40, 'acceleration_mps2'])
    assert quality['forward_difference_peak_mps2'] == 0


def test_fixed_inputs_and_split_validation():
    c=read_json(ROOT/'configs/low_speed_identification_v2.json');validate_config(c)
    p=c['plans'][0]
    assert fixed_input(c,p,0)==('hold',0.,1.)
    assert fixed_input(c,p,2.05)[1]==.24 and fixed_input(c,p,2.3)[1]==0
    assert fixed_input(c,p,100)==('finished',0.,1.)
    bad=deepcopy(c);bad['plans'][1]['id']=bad['plans'][0]['id']
    with pytest.raises(ValueError):validate_config(bad)
    bad=deepcopy(c);bad['plans'][0]['role']='test'
    with pytest.raises(ValueError):validate_config(bad)


def test_recursive_validation_never_teacher_forces(monkeypatch):
    from drivedna_offline.personal_driving.low_speed import evaluate as module
    r,_=fixture_frame(26);seen=[]
    def step(model,v,a,*args,**kwargs):
        seen.append((v,a));return dict(speed_mps=v+.05,acceleration_mps2=1.,mode='moving')
    monkeypatch.setattr(module,'predict_hybrid',step)
    model=dict(dt=.05,delay_steps=2,modes={'moving':{}})
    settings=dict(horizons_seconds=[1.],stride_seconds=1.,minimum_windows_per_run=1,max_rmse_mps=2.,max_peak_mps=2.,minimum_supported_fraction=1.)
    x=rollout_validation(model,[('fixture',r)],settings)
    assert x['runs'][0]['completed_windows']==1
    assert seen[1]==pytest.approx((2.05,1.)) and seen[-1][0]>2.9
    old=seen.copy();seen.clear();r.loc[4:,'speed_mps']=9
    changed=rollout_validation(model,[('fixture',r)],settings)
    assert seen==old and changed['runs'][0]['rmse_mps']>x['runs'][0]['rmse_mps']


def test_unsupported_rollouts_are_not_removed_from_denominator(monkeypatch):
    from drivedna_offline.personal_driving.low_speed import evaluate as module
    r,_=fixture_frame(50)
    monkeypatch.setattr(module,'predict_hybrid',lambda *a,**k:dict(speed_mps=None,reason='unsupported'))
    m=dict(dt=.05,delay_steps=2,modes={'moving':{}})
    c=dict(horizons_seconds=[1.],stride_seconds=.5,minimum_windows_per_run=1,max_rmse_mps=.3,max_peak_mps=.7,minimum_supported_fraction=.95)
    r=rollout_validation(m,[('fixture',r)],c)['runs'][0]
    assert r['eligible_windows']>0 and r['completed_windows']==0 and r['rmse_mps'] is None and r['status']=='failed'


def test_measured_preview_rejects_missing_state_and_anticipates_limit():
    e=dict(stations_m=[0.,5.,10.],caps_mps=[5.,1.,0.],map_hash='fixture')
    caps=measured_horizon_caps(e,0,2,1,.1,10,2,'fixture',1.2,1.5)
    assert len(caps)==10 and caps[-1]<caps[0]
    with pytest.raises(ValueError):measured_horizon_caps(e,0,2,float('nan'),.1,10,2,'fixture',1.2,1.5)
    with pytest.raises(ValueError):measured_horizon_caps(e,0,2,0,.1,10,2,'other',1.2,1.5)


def test_acquisition_connection_failure_keeps_empty_logs(tmp_path,monkeypatch):
    from drivedna_offline.personal_driving.low_speed import collect as module
    from drivedna_offline.simulation.common import load_config
    c=read_json(ROOT/'configs/low_speed_identification.json');b=load_config();b['sensor_drain_seconds']=0
    monkeypatch.setattr(module.runner,'connect',lambda *_:(_ for _ in ()).throw(TimeoutError('fixture')))
    r=run_one(tmp_path/'fixture',c,b,{},c['plans'][0])
    assert r['status']=='not_executed' and r['rows']==0 and r['cleanup']['success']
    assert (tmp_path/'fixture/steps.csv').is_file() and (tmp_path/'fixture/report.json').is_file()


def test_control_gate_failure_is_before_connection(tmp_path,monkeypatch):
    from drivedna_offline.personal_driving.low_speed import runtime
    monkeypatch.setattr(runtime,'ROOT',tmp_path)
    monkeypatch.setattr(runtime,'AcceptedPlant',lambda *_:(_ for _ in ()).throw(ValueError('fixture gate failed')))
    monkeypatch.setattr(runtime.runner,'connect',lambda *_:pytest.fail('Gate must precede connection'))
    result=runtime.execute(tmp_path/'fixture')
    assert result['actual_runs']==0 and result['status']=='not_executed'
    assert list(tmp_path.glob('reports/low_speed/mpc_*/attempt.json'))


def test_hybrid_mpc_emergency_bypasses_unavailable_dynamics():
    # Explicit fixture adapter: bypass loading only for this numerical test.
    a=object.__new__(AcceptedPlant);a.model={'dt':.05,'delay_steps':2};a.predict=lambda *a,**k:pytest.fail('Emergency must not query dynamics')
    c=read_json(ROOT/'configs/personal_driving.json')['mpc'];controller=HybridMPC(a,c)
    r=controller.step(float('nan'),float('nan'),0,[],emergency=True)
    assert r['brake']==1 and r['throttle']==0 and r['reason']=='emergency_priority'


def test_delay_candidates_score_identical_rows_and_hold_out_whole_train_run():
    from drivedna_offline.personal_driving.low_speed.selection import select_delay
    c=read_json(ROOT/'configs/low_speed_identification_v2.json')['model']
    runs=[]
    for name,phase in [('a',0.),('b',1.),('c',2.)]:
        r,_=fixture_frame(120);t=np.arange(120)*.05
        r['throttle']=.2+.05*np.sin(t+phase);r['speed_mps']=2+.1*np.sin(t+phase)
        r['acceleration_mps2']=np.r_[np.nan,np.diff(r.speed_mps)/.05]
        runs.append((name,r))
    result=select_delay(runs,c,[0,1,2])
    assert result['selection_role']=='train'
    for candidate in result['candidates']:
        for fold in candidate['training_folds']:
            assert fold['samples']==result['common_samples'][fold['held_training_run']]
    with pytest.raises(ValueError):select_delay(runs+[runs[0]],c,[0,1])


def test_zero_delay_rollout_end_boundary(monkeypatch):
    from drivedna_offline.personal_driving.low_speed import evaluate as module
    r,_=fixture_frame(26)
    monkeypatch.setattr(module,'predict_hybrid',lambda model,v,a,*args,**kw:dict(speed_mps=v,acceleration_mps2=0.,mode='moving'))
    m=dict(dt=.05,delay_steps=0,modes={'moving':{}})
    c=dict(horizons_seconds=[1.],stride_seconds=1.,minimum_windows_per_run=1,max_rmse_mps=.3,max_peak_mps=.7,minimum_supported_fraction=.95)
    result=rollout_validation(m,[('fixture',r)],c)
    assert result['status']=='passed'


def test_failure_trace_keeps_first_negative_prediction_and_target(monkeypatch):
    from drivedna_offline.personal_driving.low_speed import evaluate as module
    raw, _ = fixture_frame(26)
    values = iter([2.1, -.02])
    monkeypatch.setattr(module, 'predict_hybrid', lambda *a, **kw:
                        dict(speed_mps=next(values), acceleration_mps2=0., mode='moving'))
    trace = []
    settings = read_json(ROOT/'configs/low_speed_identification_v2.json')['rollout']
    result = rollout_validation(dict(dt=.05, delay_steps=0, modes={'moving': {}}),
                                [('fixture', raw)], settings, trace=trace)
    assert result['runs'][0]['eligible_windows'] == 1
    assert result['runs'][0]['completed_windows'] == 0
    row, = trace
    assert (row['first_failure_step'], row['command_frame'], row['target_frame']) == (2, 4, 4)
    assert row['raw_next_speed'] == -.02 and row['actual_target_speed'] == 2
    assert row['input_speed'] == 2.1 and row['reason'] == 'nonphysical_rollout'


def test_real_archive_control_gate_and_page(monkeypatch,tmp_path):
    from streamlit.testing.v1 import AppTest
    from drivedna_offline.personal_driving.low_speed import integration,page,runtime
    captures=sorted((ROOT/'reports/low_speed').glob('evaluation_*/manifest.json'))
    if not captures:pytest.skip('No local real archive; synthetic tests cover isolated logic')
    archive=captures[-1].parent
    with pytest.raises(ValueError):require_acceptance(archive)
    monkeypatch.setattr(runtime,'execute',lambda *_a,**_k:pytest.fail('Page must not execute'))
    app=AppTest.from_string('from drivedna_offline.personal_driving.low_speed.page import render_low_speed\nrender_low_speed()',default_timeout=20).run()
    assert not app.exception and not app.error and not app.button
    app.run();assert not app.exception and not app.error
    # Hash check fails before any eligibility flag can be trusted.
    folder=tmp_path/'reports/low_speed/evaluation_fixture';folder.mkdir(parents=True)
    payload=tmp_path/'payload.json';payload.write_text('{}',encoding='utf-8')
    m=dict(schema='low-speed-evaluation-v1',artifacts={'payload.json':file_digest(payload)})
    write_json(folder/'manifest.json',m);payload.write_text('{"tampered":true}',encoding='utf-8')
    monkeypatch.setattr(integration,'ROOT',tmp_path)
    with pytest.raises(ValueError,match='Modified'):require_acceptance(folder)
