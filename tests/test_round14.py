"""Numerical fixtures for causality, phase isolation and denominator accounting."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from round14_scoring import coast_controls,release_control,score_event
from drivedna_offline.personal_driving.launch_response import CausalReplay,LaunchResponse,TargetedRelease,fit_launch,pedal_history


class Base:
    narx=dict(dt=.05,hysteresis_mps=.03,modes={"launch":{"speed_support_mps":[0.,.6]}})
    def step(self,v,a,t,b,pt,pb,previous,enforce_support=True):
        from drivedna_offline.personal_driving.extensions.hybrid import regime
        mode=regime(v,t,b,previous,.03)
        raw=v-.01 if mode=="launch" else v
        return dict(raw=raw,speed=raw,mode=mode,acceleration=(raw-v)/.05,rule="narx",outside="",
                    reason="nonphysical_rollout" if enforce_support and raw<0 else "")


def fixture_response():
    policy=dict(onset_neighbors=3,launch_neighbors=5)
    rec=[]
    for i in range(5):
        rec.extend([dict(kind="engage",run=str(i),x=[.24,.0],age=4,target=.22),dict(kind="waiting",run=str(i),target=.001),
                    dict(kind="powered",run=str(i),x=[0.,0.,.24,np.log1p(2),0.],target=.12)])
    return LaunchResponse(Base(),fit_launch(rec,policy))


def test_pedal_clock_uses_only_past_issued_controls():
    t=[0.,.2,.2,0.,0.,.24,.24,0.];b=[1.,0.,0.,0.,0.,0.,0.,1.]
    clock=pedal_history(t,b,.05,6.)
    assert clock[6].tolist()==pytest.approx([2.,.02,2.])
    assert np.array_equal(clock[:6],pedal_history(t[:6],b[:6],.05,6.))


def test_neutral_delay_and_gear_shift_are_predicted_with_no_future_gear():
    d=pd.DataFrame(dict(frame=np.arange(10),speed_mps=0.,acceleration_mps2=0.,actual_gear=0,
                        throttle=[0.]+[.24]*9,brake=0.))
    p={"pedal_exposure_s":6.}
    model=fixture_response()
    path=CausalReplay(model,d,p).trajectory(2,6)
    assert [r["rule"] for r in path[:3]]==["neutral_wait","neutral_engagement","powered_launch"]
    assert path[0]["raw"]<0 and path[0]["speed"]==pytest.approx(.001)
    assert path[1]["acceleration"]==pytest.approx((.22-.001)/.05)
    d.loc[3:,["speed_mps","acceleration_mps2","actual_gear"]]=[7.,40.,3]
    repeated=CausalReplay(model,d,p).trajectory(2,6)
    assert [r["speed"] for r in repeated]==[r["speed"] for r in path]
    assert repeated[0]["actual_target_speed"]!=path[0]["actual_target_speed"]


def test_launch_does_not_create_power_on_coast_or_while_holding():
    model=fixture_response()
    for b in (0.,1.):
        p=model.step(0.,0.,0.,b,.24,0.,"launch",0,[0,0,0])
        assert p["rule"]=="narx" and p["speed"]==p["primary_speed"]
    outside=model.step(.02,0.,.5,0.,.5,0.,"launch",1,[2,0,0])
    assert outside["rule"]=="narx"


def test_release_overlay_only_uses_matched_actual_input():
    baseline,alternate=Base(),Base()
    response=TargetedRelease(baseline,alternate)
    assert response.local("moving",0,0,.1) is alternate
    for args in [("moving",.2,0,.1),("moving",0,0,.15),("creep",0,0,.1),("moving",0,.1,.1)]:
        assert response.local(*args) is baseline


def test_stationary_release_controls_count_short_or_moving_records_separately():
    d=pd.DataFrame(dict(throttle=[0.]*9,brake=[1.,1.,0.,0.,0.,1.,0.,0.,0.],speed_mps=[0.]*8+[.08]))
    assert list(coast_controls(d,{"release_control_minimum_frames":3}))==[(1,4,True),(5,8,False)]


def test_aborted_window_is_not_scored_as_complete_no_false_start():
    class Interrupted:
        frames=np.arange(15);v=np.zeros(15)
        def trajectory(self,start,end):
            return [dict(speed=-.01,reason="nonphysical_rollout")]
    r=Interrupted();spec=dict(near_zero_mps=.05,consecutive_frames=3,lookback_frames=3,lookahead_frames=3,max_abs_timing_frames=2)
    control=release_control(r,1,7,True,spec)
    assert control["eligible"] and not control["passed"] and control["abort"]=="nonphysical_rollout"
    _,event=score_event(r,1,7,4,"restart",spec)
    assert event["predicted_frame"] is None and event["timing"]=="nonphysical_rollout"

