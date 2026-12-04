"""Numerical fixtures for the offline stop transition and event scoring."""
import numpy as np
import pandas as pd
import pytest

from drivedna_offline.personal_driving.stop_transition import StopModel, fit_transition


def model_fixture():
    cell=dict(scale=np.ones(9),coefficients=np.zeros(9),feature_lower=np.full(9,-100.),
              feature_upper=np.full(9,100.),speed_support_mps=[0.,5.])
    return dict(dt=.05,hysteresis_mps=.03,modes={m:cell for m in ["hold","launch","braking","moving","creep"]})


def test_transition_uses_current_state_retains_raw_and_releases():
    tr=dict(examples=[[1.,-10.,.1,0.]]*3,labels=[True]*3,k=3,scale=[1]*4,hold_speed=.0001,near_zero_mps=.05)
    model=StopModel(model_fixture(),tr)
    prediction=model.step(1.,-10.,0.,.1,0.,.1,"braking")
    assert prediction["raw"]==1. and prediction["speed"]==.0001
    assert prediction["acceleration"]==pytest.approx((.0001-1.)/.05)
    assert model.step(.0001,-2.,.25,0.,0.,.1,"hold")["rule"]=="narx"
    assert model.step(8.,-10.,0.,.1,0.,.1,"braking")["reason"]=="unsupported_dynamics_domain"


def test_training_labels_require_sustained_stop_in_multiple_runs():
    v=[1.,1.,.02,.3,.4,.4,.02,.01,.01,0.]
    frame=pd.DataFrame(dict(speed_mps=v,acceleration_mps2=np.zeros(len(v)),brake=.1,throttle=0.))
    spec=dict(consecutive_frames=3,near_zero_mps=.05)
    with pytest.raises(ValueError):fit_transition([("a",frame)],spec)
    tr=fit_transition([("a",frame),("b",frame)],spec)
    assert sum(tr["labels"])==2 and tr["labels"][0] is False

