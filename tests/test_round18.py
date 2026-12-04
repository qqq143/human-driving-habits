"""Synthetic engineering fixtures for Round 18; actual CARLA evidence lives in reports."""
from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))
from round18 import decision
from round18_archive import unique
from replay_round18_mpc import RecordedStateSolver
from drivedna_offline.personal_driving.launch_response import pedal_history
from drivedna_offline.personal_driving.phase_dynamics import (LocalTransitions, fit_phase, interpolate,
                                                               neighbours, transition_inputs)


def test_kth_shell_is_rounded_before_ties_are_broken():
    design=np.array([[0.],[-1.],[1.]])
    tree=cKDTree(design)
    for query in (np.array([0.]),np.array([np.finfo(float).eps]),np.array([-np.finfo(float).eps])):
        ids,dist=neighbours(tree,design,query,2,12)
        assert list(ids)==[0,1]
        np.testing.assert_allclose(dist,[0.,1.])


def test_hold_release_launch_and_moving_brake_use_known_inputs():
    clock=[0,0.,0.]
    assert transition_inputs(.01,0,0,1,0,.2,"braking",1,clock,.03)[1]=="hold/braked/1"
    assert transition_inputs(.01,0,0,0,0,1,"hold",1,clock,.03)[1]=="creep/release/1"
    assert transition_inputs(.01,0,.2,0,0,0,"creep",0,[1,0.,3],.03)[1]=="launch/powered/0"
    assert transition_inputs(1.4,-1,0,.12,0,.12,"moving",1,clock,.03)[1]=="braking/braked/1"


def test_convex_transport_scales_observed_speed_without_clipping_output():
    model=LocalTransitions(dict(x=[[1.,0.,0.,.1,0.,0.,0.,0.,0.]]*3, y=[.4,.4,.4]),
                           dict(k=2,tie_decimals=12,near_zero_mps=.05))
    a,b=model.components([.55,0.,0.,.1,0.,0.,0.,0.,0.])
    assert a==pytest.approx(.4)
    assert b==pytest.approx(.4*.60/1.05)
    assert b<interpolate(a,b,.5)<a


def test_historical_validation_and_duplicate_source_bytes_cannot_enter_fit():
    wrong=dict(role="validation",id="new",steps_sha256="x",dynamics_sha256="a")
    with pytest.raises(ValueError,match="training runs"):fit_phase([wrong],{"new":None},{},{})
    with pytest.raises(ValueError,match="steps_sha256"):unique([wrong,dict(wrong,id="copy",dynamics_sha256="b")])


def test_failed_confirmation_and_event_dropout_refuse_control():
    with pytest.raises(ValueError,match="Incomplete"):decision({"schema":"round18-development-v1"})
    result=dict(schema="round18-confirm-v1",evaluation_complete=True,status="failed",selected="phase",checks={"phase":{"recursive":False}})
    with pytest.raises(ValueError,match="recursive"):decision(result)
    result["status"]="passed"
    with pytest.raises(ValueError,match="recursive"):decision(result)


def test_solver_trials_replay_causal_pedal_clock_without_mutating_history():
    class Probe:
        narx=dict(dt=.05,delay_steps=0)
        def __init__(self):self.clocks=[]
        def step(self,v,a,t,b,pt,pb,mode,gear,clock,support):
            self.clocks.append(tuple(clock))
            return dict(mode="creep",speed=v,acceleration=0.,reason="")
    plant=Probe()
    prior=[(0.,1.),(0.,0.),(.2,0.),(.2,0.),(0.,0.)]
    future=[.3,.3,0.,-.1,.3]
    t,b=map(np.array,zip(*prior))
    reference=pedal_history(np.r_[t,np.maximum(future,0)],np.r_[b,np.maximum(-np.array(future),0)],.05,6)
    solver=RecordedStateSolver(plant,{"dt":.05,"horizon":len(future)},(1,"creep",reference[len(t)-1],1,prior),6.)
    first=solver.rollout(future,.3,0)
    second=solver.rollout(future,.3,0)
    np.testing.assert_array_equal(first,second)
    np.testing.assert_allclose(np.array(plant.clocks).reshape(2,len(future),3)[0],reference[len(t):])
    assert solver.trials==2 and solver.past==prior
