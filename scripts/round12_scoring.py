"""Paired scoring on contiguous CARLA runs at the frozen zero-frame delay."""
import numpy as np
import pandas as pd

from drivedna_offline.personal_driving.extensions.hybrid import regime
from drivedna_offline.personal_driving.low_speed.evaluate import rollout_validation
from audit_round12 import stop_indices


class Replay:
    def __init__(self, model, frame):
        self.model = model
        self.v, self.a, self.t, self.b = frame[["speed_mps","acceleration_mps2","throttle","brake"]].to_numpy().T
        self.frames = frame.frame.to_numpy(int)
        self.prior = [None]*len(frame)
        mode = None
        for i in range(1,len(frame)-1):
            self.prior[i] = mode
            mode = regime(self.v[i],self.t[i+1],self.b[i+1],mode,model.narx["hysteresis_mps"])

    def trajectory(self, start, end):
        v, a, mode = self.v[start], self.a[start], self.prior[start]
        history = []
        for i in range(start,end):
            pred = self.model.step(v,a,self.t[i+1],self.b[i+1],self.t[i],self.b[i],mode)
            history.append(dict(**pred, input_speed=v,input_acceleration=a,
                                throttle=self.t[i+1],brake=self.b[i+1],
                                state_frame=self.frames[i],target_frame=self.frames[i+1],
                                actual_state_speed=self.v[i],actual_target_speed=self.v[i+1]))
            if pred["reason"]:
                break
            v,a,mode=pred["speed"],pred["acceleration"],pred["mode"]
        return history

    def single(self,i):
        return self.model.step(self.v[i],self.a[i],self.t[i+1],self.b[i+1],self.t[i],self.b[i],
                               self.prior[i],enforce_support=False)


def first_streak(values, predicate, count):
    for i in range(len(values)-count+1):
        if all(predicate(x) for x in values[i:i+count]):
            return i
    return None


def score_run(name, df, model_name, model, config, tables):
    replay = Replay(model,df)
    v,frames=replay.v,replay.frames
    spec=config["stop_evaluation"]
    threshold=spec["near_zero_mps"]
    k=spec["consecutive_frames"]
    stops=stop_indices(v,threshold,k)
    key=dict(run=name,model=model_name)
    single=[]
    for i in range(1,len(df)-1):
        pred=replay.single(i)
        single.append(dict(**key,frame=frames[i+1],mode=pred["mode"],actual=v[i+1],
                           raw=pred["raw"],prediction=pred["speed"],rule=pred["rule"],
                           error=pred["speed"]-v[i+1],outside=pred["outside"],
                           v=v[i],a=replay.a[i],throttle=replay.t[i+1],brake=replay.b[i+1],
                           previous_throttle=replay.t[i],previous_brake=replay.b[i],previous_mode=replay.prior[i]))
    tables["steps"].extend(single)
    for mode,group in pd.DataFrame(single).groupby("mode"):
        rmse=np.sqrt(np.mean(group.error**2))
        peak=group.error.abs().max()
        tables["states"].append(dict(**key,mode=mode,samples=len(group),rmse=rmse,peak=peak,
            passed=rmse<=config["model"]["max_validation_rmse_mps"] and peak<=config["model"]["max_validation_peak_mps"]))
    settings=config["rollout"]
    summaries=[]
    for seconds in settings["horizons_seconds"]:
        n=round(seconds/model.narx["dt"])
        residuals=[]
        reasons={}
        total=0
        for start in range(2,len(df)-n,round(settings["stride_seconds"]/model.narx["dt"])):
            total+=1
            path=replay.trajectory(start,start+n)
            last=path[-1]
            cause=last["reason"]
            row=dict(**key,horizon=seconds,start=frames[start],**last,
                     actual_stop_frames=",".join(str(frames[s]) for s in stops if start<=s<=start+n))
            if cause:
                reasons[cause]=reasons.get(cause,0)+1
                row["first_failure_step"]=len(path)
            else:
                errors=[p["speed"]-p["actual_target_speed"] for p in path]
                residuals.extend(errors)
                row["peak"]=max(abs(x) for x in errors)
            tables["windows"].append(row)
        completed=total-sum(reasons.values())
        rmse=float(np.sqrt(np.mean(np.square(residuals)))) if residuals else None
        peak=max(map(abs,residuals)) if residuals else None
        support=completed/total if total else 0.
        row=dict(**key,horizon=seconds,planned=total,completed=completed,support=support,rmse=rmse,peak=peak,
                 negative=reasons.get("nonphysical_rollout",0),outside=sum(c for r,c in reasons.items() if r!="nonphysical_rollout"),
                 passed=completed>=settings["minimum_windows_per_run"] and support>=settings["minimum_supported_fraction"]
                 and rmse is not None and rmse<=settings["max_rmse_mps"] and peak<=settings["max_peak_mps"])
        summaries.append(row)
        tables["rollouts"].append(row)
    if model_name=="baseline":
        original=rollout_validation(model.narx,[(name,df)],settings)
        for ours,ref in zip(summaries,original["runs"]):
            if (ours["planned"],ours["completed"])!=(ref["eligible_windows"],ref["completed_windows"]):
                raise ValueError("Baseline protocol window mismatch")
            for k1,k2 in (("rmse","rmse_mps"),("peak","peak_mps")):
                if ours[k1] is None and ref[k2] is None:
                    continue
                if not np.isclose(ours[k1],ref[k2],rtol=0,atol=1e-8):
                    raise ValueError("Baseline score mismatch")

    # Entire brake-controlled stops. Each event is counted once, regardless of overlapping windows.
    def timed_event(i, kind):
        start=max(1,i-spec["lookback_frames"])
        end=min(len(df)-1,i+spec["lookahead_frames"])
        path=replay.trajectory(start,end)
        valid=[p for p in path if not p["reason"]]
        # Include starting observation; identify the onset of a new sustained state.
        values=[v[start]]+[p["speed"] for p in valid]
        near=kind=="stop"
        flags=[s<=threshold if near else s>threshold for s in values]
        offset=next((j for j in range(1,len(flags)-k+1) if not flags[j-1] and all(flags[j:j+k])),None)
        predicted=None if offset is None else frames[start+offset]
        lag=None if predicted is None else int(predicted-frames[i])
        reason=(path[-1]["reason"] or "missed") if predicted is None else "detected"
        if end<i+spec["lookahead_frames"] or start>i-spec["lookback_frames"]:
            reason="short_record"
        p=replay.single(i-1)
        tables["events"].append(dict(**key,kind=kind,actual_frame=frames[i],start=frames[start],end=frames[end],
            predicted_frame=predicted,lag=lag,reason=reason,terminal_reason=path[-1]["reason"],
            actual_mps=v[i],entry_mps=v[i-1],raw_mps=p["raw"],pred_mps=p["speed"],
            overestimate=p["speed"]-v[i],rule=p["rule"],fast=near and v[i-1]>=spec["fast_entry_mps"],
            passed=reason=="detected" and abs(lag)<=spec["max_abs_timing_frames"] and
            (not near or abs(p["speed"]-v[i])<=config["model"]["max_validation_peak_mps"])))
    for i in stops:
        if replay.b[i]>.01:
            timed_event(i,"stop")
    for i in range(k,len(v)-k+1):
        if np.all(v[i-k:i]<=threshold) and np.all(v[i:i+k]>threshold):
            timed_event(i,"restart")

    # Actual near-zero plateaus after braking: measure each independently from its first observed frame.
    for i in stops:
        if replay.b[i]<=.01:
            continue
        end=i
        while end+1<len(v) and v[end+1]<=threshold and replay.b[end+1]>.01:
            end+=1
        if end-i<k: continue
        path=replay.trajectory(i,end)
        motion=next((p["target_frame"] for p in path if not p["reason"] and p["speed"]>threshold),None)
        tables["holds"].append(dict(**key,start=frames[i],end=frames[end],false_motion=motion,
                                    abort=path[-1]["reason"],passed=motion is None and not path[-1]["reason"]))

    # Short brake pulses preassigned in each capture plan; keep excluded and aborted controls visible.
    phases=df.phase_applied
    for _,seg in df.groupby(phases.ne(phases.shift()).cumsum()):
        if phases[seg.index[0]]!="gentle_brake" or len(seg)!=3:continue
        start=seg.index[0]-1
        end=min(seg.index[-1]+spec["control_tail_frames"],len(df)-1)
        eligible=(threshold<v[start]<=spec["control_max_entry_mps"] and np.all(v[start:end+1]>threshold)
                  and v[seg.index[-1]]<v[start])
        path=replay.trajectory(start,end)
        values=[p["speed"] for p in path if not p["reason"]]
        false_stop=any(p["rule"]=="brake_to_rest" or p["mode"]=="hold" for p in path if not p["reason"]) or first_streak(values,lambda x:x<=threshold,k) is not None
        tables["controls"].append(dict(**key,start=frames[start],end=frames[end],entry=v[start],minimum=min(v[start:end+1]),
              eligible=eligible,false_stop=false_stop,abort=path[-1]["reason"],
              passed=eligible and not false_stop and not path[-1]["reason"]))

