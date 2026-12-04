"""Synthetic engineering fixtures for the two independent round 17 evaluations."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from collect_round17 import config_at
from round17 import improvement,materialize
from round17_archive import check_unique,models_for
from round17_habits import launches,references,compare
from round17_scoring import truth_plan
from drivedna_offline.personal_driving.shared_vehicle import SharedResponse,equal_run_weights,fit_shared,physical_factors
from drivedna_offline.simulation.common import read_json

CFG,PREVIOUS=config_at(ROOT/"configs/round17.json")


def test_launch_requires_prior_standstill_and_contiguous_manual_segment():
    frame=pd.DataFrame({"valid_for_profile":True,"segment_id":[1]*10,"speed_mps":[0.]*6+[.35,.8,1.2,1.6],
                        "t_rel_s":np.arange(10)*.1})
    rules=CFG["human"]["launch"]
    # Real definition excludes an abrupt out-of-range 4 m/s² launch.
    assert launches(frame,rules)[0]==[]
    frame["t_rel_s"]=np.arange(10)*.20
    rows,_=launches(frame,rules)
    assert len(rows)==1 and rows[0]["value_mps2"]==pytest.approx(2.)
    frame.loc[7:,"segment_id"]=2
    assert not launches(frame,rules)[0]
    frame["segment_id"]=1
    frame.loc[5:,"valid_for_profile"]=False
    assert not launches(frame,rules)[0]


def test_references_balance_trips_then_drivers_and_require_independent_sources():
    cfg=dict(minimum_train_trips=2,target="p",mismatch="q")
    def row(driver,trip,val,n):
        return dict(driver_id=driver,vehicle_id="car",trip_key=driver+str(trip),behavior="launch",
                    role="train",observed_mps2=val,qualifies=True,event_count=n)
    tr=[row("p",1,.5,15),row("p",2,1.5,3),row("q",1,2.,60),row("q",2,2.,4),row("x",1,.1,800)]
    refs=references(tr,cfg)
    assert refs["launch"]["correct"]==1. and refs["launch"]["mismatch"]==2. and refs["launch"]["unified"]==1.5
    result=compare([dict(tr[0],role="test",observed_mps2=.6)],refs)[0]
    assert result["correct_signed"]==pytest.approx(.4)
    assert result["gain_vs_unified"]==pytest.approx(.5)
    assert result["gain_vs_mismatch"]==pytest.approx(1.)
    with pytest.raises(ValueError,match="training only"):references(tr+[dict(tr[0],role="test")],cfg)


def test_unseen_and_opened_runs_cannot_leak_and_physics_does_not_set_identity():
    assert {r["role"] for r in CFG["plans"] if r["vehicle"]==CFG["unseen"]}=={"confirmation"}
    assert len({r["id"] for r in CFG["plans"]})==len(CFG["plans"])
    old=[dict(id="old",steps_sha256="one")]
    with pytest.raises(ValueError,match="historical"):check_unique([dict(id="new",steps_sha256="one")],old)
    with pytest.raises(ValueError,match="Duplicate"):check_unique(old+old,[])
    with pytest.raises(ValueError,match="Wrong role"):materialize([dict(role="confirmation")],"train")
    with pytest.raises(ValueError,match="training runs"):fit_shared([dict(role="confirmation")],{}, {},True)
    with pytest.raises(ValueError,match="different actor"):models_for("tesla",dict(type_id="wrong"),{},None,CFG)


def test_fixed_physics_interactions_convert_wheel_centimeters_and_equalize_source_runs():
    binding=dict(intrinsic=dict(mass=1000.,torque_curve=[[0.,100.]],gears=[dict(ratio=2.)],final_ratio=4.,
                         wheels=[dict(radius=50.,max_brake_torque=100.)]*4))
    assert physical_factors(binding)==pytest.approx([1.6,.8])
    ids=["a","a","b","c","c","c"]
    weights=equal_run_weights(ids,dict(a="car1",b="car1",c="car2"))
    assert sum(weights[:3])==pytest.approx(sum(weights[3:]))
    assert weights[0]+weights[1]==pytest.approx(weights[2])


def test_shared_step_retains_negative_raw_and_free_replay_rejects_at_first_step():
    binding=dict(intrinsic=dict(mass=1000.,torque_curve=[[0.,100.]],gears=[dict(ratio=2.)],final_ratio=4.,
                         wheels=[dict(radius=50.,max_brake_torque=100.)]*4))
    raw=dict(coefficients=[-1.]+[0.]*8,scale=[1.]*9,feature_lower=[-10.]*9,feature_upper=[10.]*9)
    model=SharedResponse(dict(dt=.05,hysteresis_mps=.03,interactions=False,modes={"creep":raw}),binding)
    args=(.001,0.,0.,0.,0.,0.,"creep",1,[0.,0.])
    assert model.step(*args)["reason"]=="nonphysical_rollout"
    assert model.step(*args)["raw"]==pytest.approx(-.049)
    assert model.step(*args,enforce_support=False)["speed"]==pytest.approx(-.049)
    assert model.step(.001,12.,*args[2:])["outside"]=="acceleration"


def test_incomplete_rising_event_and_short_internal_stop_are_not_sustained():
    d=pd.DataFrame(dict(speed_mps=[0,0,0,.07,.01,.1,.2,.3,.01,.01,.01,.01],
        brake=[0]*8+[.2]*4,throttle=[0]*12,phase_applied=["coast"]*8+["brake"]*4))
    events,_,_,_=truth_plan(d,PREVIOUS)
    assert ("stop",8) in events and ("restart",3) not in events


def test_selection_requires_common_window_improvement_and_preserved_complete_events(tmp_path):
    base=dict(completed=30,failed_state_runs=2,failed_state_gates=1,stop={"ontime_complete":5},restart={"ontime_complete":3})
    d=pd.DataFrame([dict(comparison="A|B",model=k,scored_frames=40,rmse=v) for k,v in [("A",.2),("B",.18)]])
    d.to_csv(tmp_path/"common_windows.csv",index=False)
    assert improvement(tmp_path,{"A":base,"B":base},"A","B")["admitted"]
    worse=dict(base,restart={"ontime_complete":2})
    assert not improvement(tmp_path,{"A":base,"B":worse},"A","B")["admitted"]
    d["scored_frames"]=0;d.to_csv(tmp_path/"common_windows.csv",index=False)
    assert not improvement(tmp_path,{"A":base,"B":base},"A","B")["admitted"]


def test_replay_reader_accepts_binary_rounding_and_rejects_changed_frame_or_signal(tmp_path):
    from audit_round17_precision import compare_inputs

    source = tmp_path / "raw.csv"
    parsed = tmp_path / "parsed.csv"
    header = "frame,speed_mps,throttle,brake\n"
    source.write_text(header + "100,0.0,0.25200000405311584,0.0\n", encoding="utf8")
    parsed.write_text(header + "100,0.0,0.2520000040531158,0.0\n", encoding="utf8")
    assert 0 < compare_inputs(source, parsed)["throttle"] < 1e-15
    parsed.write_text(header + "101,0.0,0.2520000040531158,0.0\n", encoding="utf8")
    with pytest.raises(ValueError, match="Frame IDs"):
        compare_inputs(source, parsed)
    parsed.write_text(header + "100,0.0,0.253,0.0\n", encoding="utf8")
    with pytest.raises(ValueError, match="parsing precision"):
        compare_inputs(source, parsed)
