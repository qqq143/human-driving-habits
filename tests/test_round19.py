"""Synthetic engineering checks. Measured CARLA outcomes are separate stage receipts."""
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from round19_archive import file_digest, protocol, read_json
from round19_history import samples, evidence
from round19_replay import stop_route
from round19_runtime import gates, verified_applied
from round19_solver import (Controller, Observations, clock_step, precheck, ramp,
                            search, validate, perf_counter)
from drivedna_offline.personal_driving.launch_response import pedal_history


C=read_json(ROOT/"configs/personal_driving.json")["mpc"]


class Plant:
    narx=dict(dt=.05,delay_steps=0,hysteresis_mps=.03)

    def step(self,v,a,t,b,pt,pb,mode,gear,clock,enforce):
        return dict(mode="moving",reason="outside_full_feature_support" if t>.21 else "",
                    outside="throttle" if t>.21 else "",speed=v,acceleration=0.)


def observation():
    return dict(frame=10,v=1.,a=0.,t=.2,b=0.,mode="moving",gear=1,station=0.,
                remaining=60.,lookback=120,past=(.2,)*9,hist=((1.,1,.2,0.),)*9,
                caps=np.ones(24)*2.,clock=(9,0.,0),idle=0)


@pytest.mark.parametrize("v,a,t,b,why,gap",[
    (.004,-.045,0.,1.,"pedal_and_slew",.47),
    (1.507,7.421749,.252,0.,"acceleration_and_jerk",6.146749),
    (2.817706,-.110355,0.,.143,"first_step_speed_cap",.739156)])
def test_first_step_certificates(v,a,t,b,why,gap):
    o=dict(observation(),v=v,a=a,t=t,b=b)
    reason,excess=precheck(o,np.full(24,2.00355),60.,C)
    assert reason==why and excess==pytest.approx(gap)
    assert precheck(observation(),np.ones(24)*2.,60.,C)==(None,None)


def test_observation_clock_from_readback_matches_native_and_rejects_gaps():
    t=[0.,0.,.18,.2,0.,0.,.12];b=[.5,0.,0.,0.,0.,0.,0.]
    native=pedal_history(t,b,.05,6.)
    history=Observations(Plant(),6.)
    for i,(th,br) in enumerate(zip(t,b)):
        o=history.add(10+i,i*.1,1,th,br,0.)
        np.testing.assert_allclose(o["clock"],native[i])
        assert o["hist"][-1]==(i*.1,1,th,br)
    with pytest.raises(ValueError,match="noncontiguous"):history.add(18,.8,1,0.,0.,0.)


def test_invalid_proposal_does_not_displace_feasible_incumbent():
    o=observation();offers=[]
    stats=search(Plant(),C,o,"bounded",[.6,-.1],None,perf_counter()+2,lambda u,c:offers.append((u,c)))
    assert stats["domain_rejections"] and offers
    for u,_ in offers:
        valid,reason=validate(Plant(),o,u,C)
        assert not reason and valid["violation"]<=1e-12
    too_fast=ramp(o,C,.2);too_fast[-1]=-.49
    assert validate(Plant(),o,too_fast,C)[1].startswith("constraint:slew")


def test_terminal_reserve_and_nonfinite_values_are_checked_to_step_24():
    o=dict(observation(),remaining=2.25)
    assert validate(Plant(),o,ramp(o,C,.2),C)[1]=="constraint:stop_reserve"
    bad=np.zeros(24);bad[15]=np.nan
    assert validate(Plant(),observation(),bad,C)[1]=="invalid_plan"


def test_rollout_tolerance_does_not_expand_actuator_bounds():
    o=dict(observation(),t=0.,b=.5)
    assert validate(Plant(),o,np.full(24,-.500001),C)[1]=="actuator_bound"


def test_timed_origin_ingests_raw_readback_and_derives_acceleration():
    from round19_replay import timed_snapshot
    h=Observations(Plant(),6.)
    entries=[h.add(i,i*.05,1,.2,0.,i*.04) for i in range(6)]
    entries[-1]=dict(entries[-1],a=998.,mode="corrupt_cached_mode",clock=(7,8,9))
    seen={}
    driver=SimpleNamespace(model=Plant(),decide=lambda o,start,algo: seen.update(o) or {})
    decision,_=timed_snapshot(driver,entries,5,6.,"bounded")
    assert decision["ingest_ms"]>=0 and seen["a"]==pytest.approx(1.)
    assert seen["clock"]!=(7,8,9) and seen["mode"]!="corrupt_cached_mode"


def test_no_use_of_unacknowledged_or_late_warm_plan():
    controller=Controller.__new__(Controller)
    controller.policy={"readback_atol":1e-6}
    base=dict(status="solved",frame=91,deadline_miss=False,plan=[.1]*24,throttle=.1,brake=0.)
    assert not controller.commit(base,.2,0.,92)
    assert controller.warm is None
    assert not controller.commit(dict(base,deadline_miss=True),.1,0.,92)
    assert not controller.commit(base,.1,0.,94)
    assert controller.commit(base,.1,0.,92)
    assert controller.warm==base["plan"] and controller.last==92


def test_past_deadline_emits_no_mpc_and_late_offers_are_drained():
    controller=Controller.__new__(Controller)
    queue=[("offer",1,([.2]*24,1.)),("done",1,{})]
    controller.pipe=SimpleNamespace(poll=lambda _:bool(queue),recv=lambda:queue.pop(0))
    controller.busy=1;controller.cycle=1;controller.warm=None;controller.last=None
    controller.c=C;controller.holding=False;controller.reserve=.006
    controller.context=lambda x:x
    d=controller.decide(observation(),perf_counter()-.06,"bounded")
    assert d["status"]=="fallback" and d["deadline_miss"] and not d["plan"]
    assert controller.busy is None and not queue and controller.warm is None


@pytest.mark.parametrize("changes,ok",[
    ({},True),({"observed_next":55},False),({"rpc_ok":False},False),({"status":"holding"},False),
    ({"deadline_miss":True},False),({"actual_b":.05},False)])
def test_controller_authority_requires_exact_next_snapshot(changes,ok):
    r=dict(frame=53,observed_next=54,status="solved",deadline_miss=False,rpc_ok=True,
           requested_t=.23,actual_t=.230000002,requested_b=0.,actual_b=0.)
    assert verified_applied(dict(r,**changes),1e-6) is ok


def test_histories_use_preissued_actions_and_readback_only_at_origin(tmp_path):
    run=tmp_path/"runs"/"demo";run.mkdir(parents=True)
    with (run/"steps.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["frame","command_frame","speed_mps","throttle","brake"]);w.writeheader()
        for i in range(3):w.writerow(dict(frame=70+i,command_frame=70+i,speed_mps=i*.2,throttle=.2,brake=0))
    rows=[dict(frame=70+i,actual_gear=0,actual_throttle=.20000004,actual_brake=0) for i in range(3)]
    def record():
        (run/"dynamics.jsonl").write_text("\n".join(map(json.dumps,rows)))
        return dict(raw=str(tmp_path),id="demo",steps_sha256=file_digest(run/"steps.csv"),dynamics_sha256=file_digest(run/"dynamics.jsonl"))
    _,motion,commands=samples(record(),with_commands=True)
    assert commands[-1][0]==.2 and motion[-1][2]==.20000004
    rows[-1]["actual_throttle"]=.3
    with pytest.raises(ValueError,match="aligned"):samples(record(),with_commands=True)


def test_no_selection_when_larger_history_misses_more_targets():
    rows=[]
    for run in ("a","b","c"):
        for label in ("instant","history"):
            rows.append(dict(kind="braking",run=run,features=label,balanced=.7 if label=="history" else .6,
                target_rmse=.2 if label=="history" else .4,false_positive=0,false_speed_crossing=0,missed=int(label=="history")))
    assert not evidence(rows,3)["braking"]["supported"]


def test_no_control_gate_from_development_or_other_frozen_model(monkeypatch):
    import round19_runtime as rt
    d=dict(kind="development",status="failed",selected=None,checks={})
    n=dict(kind="numeric_development",status="passed")
    s=dict(kind="solver",status="failed",python="3.8.10",freeze={"sha256":"r18"},checks={"coverage":False})
    monkeypatch.setattr(rt,"receipt",lambda folder,*_:{1:d,2:n,3:s}[folder])
    reasons=gates(1,2,3)
    assert {"missing_independent_R19_confirmation","no_common_R19_freeze","coverage"}<=set(reasons)


def test_registered_roles_and_stop_reference():
    plans=read_json(ROOT/"configs/round19.json")["plans"]
    assert len(plans)==len({p["id"] for p in plans})
    assert len(plans)==len({p["seed"] for p in plans})
    assert {p["role"] for p in plans}=={"train","development","solver_holdout","confirmation"}
    route=dict(points=[dict(x=float(i),y=0.,z=0.,s=float(i),yaw_deg=0.) for i in (0,2,4,6)])
    short=stop_route(route,3.)
    assert short["points"][-1]["x"]==3. and len(short["points"])==3
    assert len(route["points"])==4


def test_registered_protocol_archive_binding():
    config = read_json(ROOT/"configs/round19.json")
    required = (ROOT/config["parent"]/"freeze.json", ROOT/config["opened"]/"manifest.json")
    if not all(path.is_file() for path in required):
        pytest.skip("External R18 frozen model and confirmation receipt are required")
    assert protocol() == config
