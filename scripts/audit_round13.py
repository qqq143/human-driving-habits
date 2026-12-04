"""Reconcile observed-state and recursive round 12 predictions on archived whole runs."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from audit_round12 import load_run, stop_indices
from round12 import capture_data
from round12_scoring import Replay
from drivedna_offline.personal_driving.extensions.hybrid import FEATURES, features
from drivedna_offline.personal_driving.stop_transition import StopModel
from drivedna_offline.simulation.common import file_digest, read_json, write_json

PREVIOUS = ROOT / "reports/round12/confirm_20261125T025552.331984+0000_4187ea39"
MATCH = ["entry", "prior_a", "brake", "delta_brake", "delta_throttle"]


def historical_inputs():
    result = read_json(PREVIOUS / "manifest.json")
    freeze = Path(result["freeze"])
    if file_digest(freeze / "freeze.json") != result["freeze_sha256"]:
        raise ValueError("Round 12 freeze receipt mismatch")
    receipt = read_json(freeze / "freeze.json")
    for key in ("code", "files"):
        root = ROOT if key == "code" else freeze
        for path, digest in receipt[key].items():
            if file_digest(root / path) != digest:
                raise ValueError("Frozen input changed: " + path)
    for name, digest in result["artifacts"].items():
        if file_digest(PREVIOUS / "paired" / name) != digest:
            raise ValueError("Confirmation evidence changed: " + name)
    return freeze, receipt


def check_telemetry(frame, dt):
    for col in ("speed_mps", "throttle", "brake", "actual_throttle", "actual_brake",
                "forward_speed_mps", "forward_api_acceleration_mps2"):
        if not np.isfinite(frame[col]).all():
            raise ValueError("Invalid telemetry: " + col)
    if (not np.isfinite(frame.acceleration_mps2.iloc[1:]).all()
            or not np.allclose(frame.simulation_time_s.diff().iloc[1:], dt, rtol=0, atol=1e-6)
            or not np.allclose(frame.throttle, frame.actual_throttle, rtol=0, atol=1e-6)
            or not np.allclose(frame.brake, frame.actual_brake, rtol=0, atol=1e-6)
            or not np.array_equal(frame.command_frame.iloc[1:], frame.frame.iloc[1:])):
        raise ValueError("Noncausal or unaligned telemetry")


def observed_rows(replay, frame, name, role):
    v, a, t, b = replay.v, replay.a, replay.t, replay.b
    stops = [i for i in stop_indices(v) if b[i] > .01]
    stop_set = set(stops)
    rows = []
    brake_age = 0
    for j in range(1,len(v)-1):
        k = j+1
        brake_age = brake_age+1 if b[k]>.01 else 0
        pred = replay.single(j)
        rows.append(dict(run=name, role=role, state_frame=replay.frames[j], frame=replay.frames[k],
            entry=v[j], measured=v[k], prior_a=a[j], difference_a=a[k],
            forward_before=frame.forward_speed_mps[j], forward_after=frame.forward_speed_mps[k],
            api_before=frame.forward_api_acceleration_mps2[j], api_after=frame.forward_api_acceleration_mps2[k],
            throttle=t[k], brake=b[k], previous_brake=b[j], previous_throttle=t[j], brake_age=brake_age,
            delta_brake=b[k]-b[j], delta_throttle=t[k]-t[j],
            gear_before=frame.actual_gear[j], gear_after=frame.actual_gear[k],
            mode=pred["mode"], previous_mode=replay.prior[j], prediction=pred["speed"], error=pred["speed"]-v[k],
            pre_stop=k+1 in stop_set, continuing=(k+5<len(v) and min(v[k:k+6])>.05 and v[k]<v[j])))
    obs=pd.DataFrame(rows)
    events=[]
    by_frame=obs.set_index("frame",drop=False)
    for stop in stops:
        for offset in range(-3,1):
            f=int(replay.frames[stop])+offset
            if f in by_frame.index:
                events.append(dict(**by_frame.loc[f].to_dict(),stop_frame=int(replay.frames[stop]),offset=offset))
    return obs,events


def matching_controls(observations):
    train=observations[(observations.role=="train") & (observations["mode"]=="braking")]
    controls=train[train.continuing & ~train.pre_stop]
    result=[]
    for _,case in observations[observations.pre_stop & (observations["mode"]=="braking")].iterrows():
        pool=controls[controls.run!=case.run]
        if pool.empty: continue
        scale=train.loc[train.run!=case.run,MATCH].std().clip(lower=1e-6)
        distance=(((pool[MATCH]-case[MATCH].astype(float))/scale)**2).sum(axis=1)
        idx=distance.idxmin()
        other=pool.loc[idx]
        row=dict(run=case.run,role=case.role,frame=case.frame,control_run=other.run,
                 control_frame=other.frame,standardized_distance=np.sqrt(distance.at[idx]))
        for col in MATCH+["measured","brake_age","gear_before","api_before","prediction","error"]:
            row["case_"+col]=case[col]
            row["control_"+col]=other[col]
        result.append(row)
    return result


def bounds(model, step, previous_throttle, previous_brake):
    cell=model.narx["modes"][step["mode"]]
    if hasattr(model,"support_cell"):
        cell=model.support_cell(step["mode"],step["throttle"],step["brake"],previous_brake)
    x=features(step["input_speed"],step["input_acceleration"],step["throttle"],step["brake"],
               previous_throttle,previous_brake)
    fields={}
    for column in filter(None,step["outside"].split(",")):
        k=FEATURES.index(column)
        lo,hi=cell["feature_lower"][k],cell["feature_upper"][k]
        if step["reason"]=="unsupported_dynamics_domain" and column=="speed":
            lo,hi=cell["speed_support_mps"]
        fields[column]=[float(x[k]),lo,hi]
    return json.dumps(fields,allow_nan=False)


def diagnose_window(replay,name,kind,start,end,eligible=True):
    free=replay.trajectory(start,end)
    records=[]
    key=dict(run=name,kind=kind,start=int(replay.frames[start]),end=int(replay.frames[end]),eligible=eligible)
    for i in range(start,end):
        n=i-start
        teacher=replay.model.step(replay.v[i],replay.a[i],replay.t[i+1],replay.b[i+1],
                                  replay.t[i],replay.b[i],replay.prior[i])
        raw=dict(**teacher,input_speed=replay.v[i],input_acceleration=replay.a[i],
                 throttle=replay.t[i+1],brake=replay.b[i+1])
        record=dict(**key,step=n+1,frame=int(replay.frames[i+1]),actual=replay.v[i+1],
                    throttle=raw["throttle"],brake=raw["brake"])
        for label,item in [("observed",raw),("free",free[n] if n<len(free) else None)]:
            if item is None:continue
            for col in ("input_speed","input_acceleration","mode","rule","speed","acceleration","reason","outside"):
                record[label+"_"+col]=item[col]
            record[label+"_bounds"]=bounds(replay.model,item,replay.t[i],replay.b[i])
        records.append(record)
    fail=free[-1]["reason"]
    row=records[len(free)-1]
    first_teacher=next((r for r in records if r["observed_reason"]),{})
    first_div=next((r for r in records if "free_speed" in r and
        (abs(r["free_input_speed"]-r["observed_input_speed"])>1e-8 or
         abs(r["free_input_acceleration"]-r["observed_input_acceleration"])>1e-8 or
         r["free_mode"]!=r["observed_mode"])),{})
    modes=list(dict.fromkeys(r["free_mode"] for r in records if "free_mode" in r))
    info=dict(**key,first_divergent_input_step=first_div.get("step"),first_divergent_frame=first_div.get("frame"),
              first_next_speed_error_step=next((r["step"] for r in records if "free_speed" in r
                        and not r["free_reason"] and abs(r["free_speed"]-r["actual"])>1e-8),None),
              first_observed_failure=first_teacher.get("step"),first_observed_reason=first_teacher.get("observed_reason"),
              first_free_failure=len(free) if fail else None,first_free_frame=row["frame"] if fail else None,
              free_reason=fail,free_bounds=row["free_bounds"],observed_reason_at_free_failure=row["observed_reason"] if fail else None,
              observed_bounds_at_free_failure=row["observed_bounds"] if fail else None,
              free_modes=",".join(modes),last_speed=row["free_speed"],last_observed=row["actual"])
    return info,records


def audit(out):
    freeze,receipt=historical_inputs()
    model=StopModel(read_json(freeze/"narx.json"),read_json(freeze/"transition.json"))
    observed,events,details,windows=[],[],[],[]
    paired=PREVIOUS/"paired"
    spec_rows=pd.read_csv(ROOT/"reports/round12/special_window_trace.csv")
    official=pd.read_csv(paired/"windows.csv").fillna({"reason":""})
    controls=pd.read_csv(paired/"controls.csv")
    marked=pd.read_csv(paired/"events.csv")
    snapshots=pd.read_csv(paired/"steps.csv")
    for entry in receipt["roles"]:
        name,role=entry["id"],entry["role"]
        if role not in ("train","validation"):continue
        cap=ROOT/"reports/low_speed"/entry["capture"]
        if file_digest(cap/"runs"/name/"steps.csv")!=entry["steps_sha256"]:
            raise ValueError(name)
        df=load_run(cap,name)
        check_telemetry(df,model.narx["dt"])
        replay=Replay(model,df)
        obs,stops=observed_rows(replay,df,name,"train" if role=="train" else "development")
        observed.append(obs)
        events.extend(stops)
        if role=="train":continue
        archived=snapshots[(snapshots.run==name)&(snapshots.model=="candidate")]
        if not np.allclose(obs.prediction,archived.prediction,atol=1e-8,rtol=0):raise ValueError("Step replay mismatch")
        planned=official[(official.run==name)&(official.model=="candidate")]
        protocol=[("rollout_"+str(r.horizon),r.start,r.start+round(r.horizon/.05),True,r.reason) for r in planned.itertuples()]
        for r in controls[(controls.run==name)&(controls.model=="candidate")].itertuples():
            protocol.append(("controls",r.start,r.end,r.eligible,r.abort if pd.notna(r.abort) else ""))
        for r in marked[(marked.run==name)&(marked.model=="candidate")].itertuples():
            protocol.append((r.kind,r.start,r.end,True,r.terminal_reason if pd.notna(r.terminal_reason) else ""))
        for kind,start,end,eligible,reason in protocol:
            summary,rows=diagnose_window(replay,name,kind,int(start-df.frame[0]),int(end-df.frame[0]),eligible)
            if summary["free_reason"]!=reason:raise ValueError("Free replay mismatch")
            if kind in ("controls","restart"):
                prev=spec_rows[(spec_rows.run==name)&(spec_rows.model=="candidate")&(spec_rows.kind==kind)&(spec_rows.start==start)]
                if len(prev)!=1 or int(prev.iloc[0].target_frame)!=rows[(summary["first_free_failure"] or len(rows))-1]["frame"]:
                    raise ValueError("Special window evidence mismatch")
            windows.append(summary)
            details.extend(rows)
    out.mkdir(parents=True,exist_ok=False)
    pd.DataFrame(events).to_csv(out/"approach_frames.csv",index=False)
    pd.DataFrame(matching_controls(pd.concat(observed,ignore_index=True))).to_csv(out/"matched_training_controls.csv",index=False)
    pd.DataFrame(details).to_csv(out/"observed_vs_free_steps.csv",index=False)
    w=pd.DataFrame(windows)
    w.to_csv(out/"observed_vs_free_windows.csv",index=False)
    print(w[w.kind.isin(["controls","restart"]) & w.eligible][["run","kind","start","first_free_failure","free_reason",
         "observed_reason_at_free_failure","free_modes","last_speed"]].to_string(index=False))
    print(pd.DataFrame(events).query("run=='r12_validation_9' and stop_frame==6726")[
        ["offset","frame","entry","prior_a","api_before","brake","measured","prediction","error","mode"]].to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    audit(parser.parse_args().output)

