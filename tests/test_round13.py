"""Small numerical fixtures for the round 13 overlay and paired evaluation."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from round13 import verify_roles
from round13_scoring import common_scores
from audit_round13 import diagnose_window
from round12_scoring import Replay
from drivedna_offline.personal_driving.brake_response import BrakeResponseModel, estimate_updates, make_training_rows
from drivedna_offline.personal_driving.extensions.hybrid import FEATURES, features
from drivedna_offline.personal_driving.stop_transition import StopModel


def narx():
    def cell():
        return dict(scale=[1.]*9,coefficients=[0.]*9,feature_lower=[-100.]*9,
                    feature_upper=[100.]*9,speed_support_mps=[0.,6.])
    return dict(dt=.05,delay_steps=0,hysteresis_mps=.03,modes={m:cell() for m in ("hold","launch","creep","moving","braking")})


def test_release_support_is_phase_specific_and_leaves_baseline_intact():
    base=narx()
    k=FEATURES.index("negative_brake_change")
    base["modes"]["moving"]["feature_upper"][k]=0.
    box=dict(runs=["t1","t2"],samples=6,fields={"negative_brake_change":[.1,.1]})
    model=BrakeResponseModel(base,None,{"domains":{"moving/release":box}},response=False)
    args=(2.,0.,0.,0.,0.,.1,"moving")
    assert StopModel(base).step(*args)["outside"]=="negative_brake_change"
    assert model.step(*args)["reason"]==""
    assert model.step(2.,0.,.2,0.,0.,.1,"moving")["outside"]=="negative_brake_change"
    assert model.step(2.,0.,0.,0.,0.,.2,"moving")["outside"]=="negative_brake_change"
    assert base["modes"]["moving"]["feature_upper"][k]==0.
    box["runs"]=["one"]
    assert BrakeResponseModel(base,None,{"domains":{"moving/release":box}},response=False).step(*args)["reason"]


def test_braking_residual_is_causal_and_retains_negative_raw_output():
    base=narx()
    base["modes"]["braking"]["coefficients"][0]=-30.
    update=dict(domains={},response=dict(examples=[[1.,0.,.1,0.,0.]]*5,
        residual_mps=[.1]*5,scale=[1.]*5,k=5,radius=.1))
    m=BrakeResponseModel(base,None,update)
    pred=m.step(1.,0.,0.,.1,0.,.1,"braking")
    assert pred["raw"]==-.5
    assert pred["speed"]==pytest.approx(-.4) and pred["reason"]=="nonphysical_rollout"
    assert pred["acceleration"]==pytest.approx((-.4-1.)/.05)
    assert m.step(3.,0.,0.,.1,0.,.1,"braking")["rule"]=="narx"
    # Alter only a future label: neither input state nor free prediction may change.
    d=pd.DataFrame(dict(frame=range(5),speed_mps=[1.]*5,acceleration_mps2=0.,throttle=0.,brake=.1))
    before=Replay(m,d).trajectory(1,3)
    d.loc[2:,"speed_mps"]=4.
    after=Replay(m,d).trajectory(1,3)
    assert before[0]["actual_target_speed"]!=after[0]["actual_target_speed"]
    assert before[0]["speed"]==after[0]["speed"]


def test_observed_reinitialization_distinguishes_recursive_support_failure():
    base=narx()
    base["modes"]["moving"]["coefficients"][0]=2.
    base["modes"]["moving"]["feature_upper"][FEATURES.index("acceleration")]=1.
    d=pd.DataFrame(dict(frame=range(15,20),speed_mps=[2.]*5,acceleration_mps2=0.,throttle=0.,brake=0.))
    summary,trace=diagnose_window(Replay(StopModel(base),d),"fixture","release",1,4)
    assert summary["first_free_failure"]==2 and summary["first_free_frame"]==18
    assert summary["first_divergent_input_step"]==2 and summary["first_observed_failure"] is None
    assert trace[1]["observed_reason"]=="" and "acceleration" in trace[1]["free_bounds"]


def test_fitting_uses_known_pedal_sign_and_whole_run_neighbours():
    d=pd.DataFrame(dict(speed_mps=[2.]*13,acceleration_mps2=0.,throttle=0.,brake=[.1]*10+[0.]*3,
                        frame=range(13),simulation_time_s=np.arange(13)*.05))
    base=narx()
    rows=make_training_rows([("a",d),("b",d)],base)
    release=[r for r in rows if r["phase"]=="release"]
    assert len(release)==2 and all(r["x"][FEATURES.index("negative_brake_change")]==.1 for r in release)
    cfg=dict(neighbors=5,train_radius_quantile=.95,response_features=["speed","acceleration","brake","brake_change","throttle_change"],
             support_fields=dict(braking=["acceleration"],release=["negative_brake_change"],coast=["acceleration"]))
    fit=estimate_updates(rows,base,cfg)
    assert set(fit["response"]["runs"])=={"a","b"}
    assert fit["domains"]["moving/release"]["fields"]["negative_brake_change"]==[.1,.1]
    with pytest.raises(ValueError,match="training runs"):
        estimate_updates([r for r in rows if r["run_id"]=="a"],base,cfg)


def test_common_window_error_counts_only_intersection_and_keeps_denominator():
    d=pd.DataFrame(dict(frame=range(20),speed_mps=2.+np.arange(20)*.1,acceleration_mps2=2.,throttle=0.,brake=0.))
    models={k:StopModel(narx()) for k in ("a","b","c")}
    windows=pd.DataFrame([dict(run="run",model=m,horizon=.1,start=i,reason="outside" if i==3 and m=="b" else "")
                          for m in models for i in (1,3)])
    cfg={"rollout":{"horizons_seconds":[.1]}}
    scores,flags=common_scores([("run",d)],models,windows,cfg)
    assert flags.tolist()==[True,False]
    for row in scores:
        assert (row["planned"],row["completed_common"],row["scored_frames"])==(2,1,2)
        assert row["common_rmse"]==pytest.approx(np.sqrt((.1**2+.2**2)/2))
    with pytest.raises(ValueError,match="different planned"):
        common_scores([("run",d)],models,windows.iloc[1:],cfg)
    windows["reason"]="outside"
    assert all(s["common_rmse"] is None for s in common_scores([("run",d)],models,windows,cfg)[0])


def test_role_leakage_and_duplicate_trajectories_are_rejected():
    cfg={"plans":[{"id":"new","role":"train"},{"id":"blind","role":"validation"}]}
    roles=[dict(id=p["id"],role=p["role"],steps_sha256=p["id"]) for p in cfg["plans"]]
    with pytest.raises(ValueError,match="Duplicate"):
        verify_roles(roles+[dict(id="other",role="train",steps_sha256="blind")],cfg)
    with pytest.raises(ValueError,match="leaked"):
        verify_roles(roles+[dict(id="old",role="train",historical_role="validation",steps_sha256="old")],cfg)

