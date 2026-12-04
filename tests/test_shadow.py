"""Explicit synthetic engineering fixtures; never real driving/CARLA evidence."""

from scripts.ui_test_helpers import select_view
import copy
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import pytest
from drivedna_offline.simulation.common import ROOT, read_json, write_json, digest, file_digest
from drivedna_offline.prediction.models import RidgeModel, predictions
from drivedna_offline.prediction.windows import feature_names
from drivedna_offline.shadow.predictor import Predictor
from drivedna_offline.shadow.history import History, adapt_state
from drivedna_offline.shadow.bridge import Bridge, result_status
from drivedna_offline.shadow.report import score_run, compare_pair


@pytest.fixture
def cfg():
    config = read_json(ROOT/'configs/round9_shadow.json')
    config["inference_python"] = sys.executable
    return config


@pytest.fixture
def task(): return read_json(ROOT/'configs/prediction_task.json')


@pytest.fixture
def contract(tmp_path,task):
    # Deterministic synthetic parameters, not trained or reported as real results.
    model=RidgeModel(np.zeros(101),np.ones(101),np.zeros((101,30)),np.ones(30),1.,feature_names(task))
    path=tmp_path/'synthetic_model.npz'; model.save(path)
    value={'input_shape':[101],'history_points':51,'output_shape':[30],'feature_order':model.feature_order,
           'artifacts':{'model':{'path':str(path),'sha256':file_digest(path)}},'task':task,
           'training_feature_range':{'minimum':[0.]*101,'maximum':[20.]*101},
           'output_offsets_seconds':(np.arange(1,31)*.1).tolist()}
    value['contract_hash']=digest(value); target=tmp_path/'contract.json'; write_json(target,value)
    return target


def row(i,step=.05,speed=None):
    v=2+i*step if speed is None else speed
    return {'simulation_time_s':100+i*step,'elapsed_s':i*step,'frame':i+1000,'speed_mps':v,
            'vx_mps':v,'vy_mps':0.,'vz_mps':0.,'yaw_deg':0.,'quality':'valid',
            'x_m':i*.1,'y_m':0.,'z_m':0.,'target_speed_mps':v,'throttle':.2,'brake':0.,'steer':0.}


def test_inference_same_transform_reload_no_permissions(contract,task):
    p=Predictor(contract); x=np.r_[np.linspace(1,6,51),np.ones(50)]
    expected=predictions(x[None,:],p.model,task)
    for method in expected: np.testing.assert_array_equal(p.predict(x)['predictions'][method],expected[method][0])
    assert p.predict(x)==Predictor(contract).predict(x)
    assert not any(hasattr(p,k) for k in ('world','vehicle','controller','tick','apply_control','fit'))


@pytest.mark.parametrize('kind',['missing','corrupt','schema','nan','shape','kmh_domain'])
def test_inference_failures_explicit(contract,kind):
    if kind=='missing':
        with pytest.raises(OSError): Predictor(contract.parent/'absent.json')
    elif kind=='corrupt':
        Path(read_json(contract)['artifacts']['model']['path']).write_bytes(b'broken')
        with pytest.raises(ValueError,match='checksum'): Predictor(contract)
    elif kind=='schema':
        c=read_json(contract); c['input_shape']=[100]; c.pop('contract_hash'); c['contract_hash']=digest(c); write_json(contract,c)
        with pytest.raises(ValueError,match='schema'): Predictor(contract)
    else:
        x=np.zeros(101)
        if kind=='nan': x[0]=np.nan
        elif kind=='shape': x=x[:-1]
        else: x[:51]=100
        with pytest.raises(ValueError): Predictor(contract).predict(x)


@pytest.mark.parametrize('step',[.05,.1])
def test_actual_seconds_and_no_future_information(task,cfg,step):
    h=History('synthetic_episode',task,step,1e-6); events=[]
    for i in range(round(5/step)+1): events.extend(h.push(row(i,step),cfg))
    assert [r['status'] for r in events]==['warming_up']*5+['ready']
    frozen=copy.deepcopy(events[-1]); features=frozen['features']
    assert len(features)==101 and features[:51]==pytest.approx(np.arange(51)*.1+2)
    assert features[51:]==pytest.approx(np.ones(50))
    for i in range(round(5/step)+1,round(8/step)+1): h.push(row(i,step,speed=60),cfg)
    assert frozen==events[-1] and len(h.samples)<=51


@pytest.mark.parametrize('change',['gap','reverse_time','switch_episode','invalid_speed','invalid_clock'])
def test_history_cannot_cross_breaks(task,cfg,change):
    h=History('a',task,.05,1e-6)
    for i in range(101): h.push(row(i),cfg)
    if change=='switch_episode':
        h=History('b',task,.05,1e-6); assert h.push(row(0),cfg)[0]['status']=='warming_up'; return
    if change=='gap': events=h.push(row(120),cfg)
    elif change=='reverse_time': events=h.push(row(0),cfg)
    elif change=='invalid_clock':
        r=row(120); r['simulation_time_s']=float('nan'); events=h.push(r,cfg)
    else:
        r=row(120); r['speed_mps']=float('nan'); events=h.push(r,cfg)
    assert events and all(e['status']!='ready' for e in events)
    assert len(h.samples)<=1


def test_signed_deceleration_units_and_reverse(task,cfg):
    h=History('braking',task,.05,1e-6)
    for i in range(101): events=h.push(row(i,speed=10-i*.05),cfg)
    assert events[-1]['features'][51:]==pytest.approx([-1.]*50)
    reverse=row(0); reverse['vx_mps']=-2
    assert adapt_state(reverse,cfg)[1]=='unsupported_reverse_motion'
    vertical=row(0); vertical['vz_mps']=1
    assert adapt_state(vertical,cfg)[1]=='unsupported_vertical_or_lateral_motion'
    with pytest.raises(ValueError): History('bad_rate',task,.06,1e-6)


def test_late_result_episode_and_clock_separation(cfg):
    task={'episode_id':'a','submitted_wall':10.,'cutoff_sim_time_s':200.}
    result={'episode_id':'b','status':'success'}
    assert result_status(task,result,'a',10.01,200.1,cfg)=='old_episode'
    result['episode_id']='a'
    assert result_status(task,result,'a',10.2,200.1,cfg)=='timeout'
    assert result_status(task,result,'a',10.01,201.,cfg)=='stale_result'
    assert result_status(task,result,'a',10.01,200.1,cfg)=='success'


def test_system_clock_matches_independent_interpreters():
    import subprocess
    import sys
    from drivedna_offline.shadow.clock import seconds
    interpreters=[Path(sys.executable)]
    legacy=ROOT/'.venv-carla-0915/Scripts/python.exe'
    if legacy.exists(): interpreters.append(legacy)
    for interpreter in interpreters:
        before=seconds()
        value=float(subprocess.check_output([str(interpreter),'-c',
            'from drivedna_offline.shadow.clock import seconds; print(seconds())'],cwd=ROOT,text=True,timeout=10))
        after=seconds()
        assert before<=value<=after


def test_queue_saturated_and_hung_worker_do_not_wait(contract,task,cfg,tmp_path,monkeypatch):
    # Real isolated subprocess using synthetic input and explicit timeout fault.
    cfg=copy.deepcopy(cfg); cfg['prediction_budget_seconds']=.02
    bridge=Bridge(tmp_path,'synthetic-timeout',contract,task,cfg,.05,'timeout')
    clock = [1.0]
    monkeypatch.setattr("drivedna_offline.shadow.bridge.seconds", lambda: clock[0])
    try:
        for i in range(201): bridge.observe(row(i))
        clock[0] += .04
        bridge.observe(row(201))
    finally: cleanup=bridge.close()
    events=[json.loads(line) for line in (tmp_path/'shadow_events.jsonl').read_text(encoding='utf-8').splitlines()]
    assert any(e.get('status')=='queue_full_drop_newest' for e in events)
    assert any(e.get('status')=='timeout' for e in events)
    assert cleanup['worker_stopped'] and cleanup['threads_stopped']
    assert sum(e['kind']=='trigger' for e in events)==11


@pytest.mark.parametrize('fault',['exception','nan','load_failure'])
def test_fault_isolation_keeps_observer_and_cleanup(contract,task,cfg,tmp_path,fault):
    bridge=Bridge(tmp_path,'synthetic-'+fault,contract,task,cfg,.05,fault)
    try:
        for i in range(121):
            bridge.observe(row(i))
            if i==100:
                import time
                time.sleep(.015)
    finally: cleanup=bridge.close()
    events=[json.loads(line) for line in (tmp_path/'shadow_events.jsonl').read_text(encoding='utf-8').splitlines()]
    assert cleanup['worker_stopped'] and cleanup['threads_stopped']
    assert any(e.get('status') in ('inference_error','model_load_failed') for e in events)


@pytest.mark.parametrize('world_step',[.05,.1])
def test_all_triggers_same_window_metrics_partial_future(tmp_path,cfg,task,contract,world_step):
    from drivedna_offline.simulation.logging import RunLog
    log=RunLog(tmp_path,world_step)
    for i in range(round(7/world_step)+1): log.append(row(i,step=world_step,speed=4.))
    log.close()
    common={'episode_id':'episode','input_start_sim_time_s':100.,'frame_id':1100,'features':[4.]*51+[0.]*50}
    events=[dict(common,kind='trigger',task_id='a',anchor_elapsed_s=5.,cutoff_sim_time_s=105.,status='submitted'),
            {'kind':'completion','task_id':'a','episode_id':'episode','status':'success',
             'predictions':{m:[4.]*30 for m in ('ridge','constant_speed','constant_acceleration')},
             'outside_train_range_features':0,'max_abs_training_z':0},
            dict(common,kind='trigger',task_id='b',anchor_elapsed_s=6.,cutoff_sim_time_s=106.,status='queue_full_drop_newest')]
    (tmp_path/'shadow_events.jsonl').write_text('\n'.join(json.dumps(e) for e in events),encoding='utf-8')
    metrics,coverage,latency,forecasts,cases=score_run(tmp_path,{'run_id':'episode','scenario':'straight'},cfg,read_json(contract),world_step)
    assert coverage['planned']==2 and coverage['successful']==1 and coverage['full_sequence_scorable']==0
    assert {m['sample_windows'] for m in metrics if m['horizon']=='1s'}=={1}
    assert {m['sample_windows'] for m in metrics if m['horizon']=='3s'}=={0}
    assert forecasts[0]['true_future_speed_mps'][-1] is None
    assert not cases


def test_non_interference_detects_control_and_extra_tick(cfg):
    a=[row(i) for i in range(5)]; b=copy.deepcopy(a)
    report={'status':'passed','end_reason':'completed','cleanup':{'success':True}}
    assert compare_pair(a,b,report,report,cfg)['status']=='passed'
    b[2]['throttle']+=.001
    assert compare_pair(a,b,report,report,cfg)['status']=='failed'
    assert compare_pair(a,a[:-1],report,report,cfg)['status']=='failed'


def test_read_only_shadow_page(tmp_path,monkeypatch):
    from streamlit.testing.v1 import AppTest
    from drivedna_offline.shadow import page
    monkeypatch.setenv('DRIVEDNA_DB_PATH',str(tmp_path/'ui.sqlite3'))
    monkeypatch.setattr(page,'REPORTS',tmp_path/'empty')
    with patch('drivedna_offline.shadow.runtime.run',side_effect=AssertionError('Must not run')) as run:
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=30).run()
        select_view(app, '影子预测'); app.run()
        assert not app.exception and not app.error; run.assert_not_called()
