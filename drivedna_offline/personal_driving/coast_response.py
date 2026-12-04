"""Round 16 train-only low-speed responses. Compatible with the CARLA Python 3.8 client."""
from copy import deepcopy

import numpy as np
from scipy.spatial import cKDTree

from .low_speed_transitions import TransitionResponse


def coast_mask(speed, throttle, brake, previous_throttle, previous_brake, gear, threshold):
    return ((speed >= 0) & (speed <= threshold) & (gear == 1) & (throttle == 0) & (brake == 0)
            & (previous_throttle == 0) & (previous_brake == 0))


def coast_samples(runs, threshold):
    samples = []
    for run, d in runs:
        v, a, t, b, gear = d[["speed_mps","acceleration_mps2","actual_throttle","actual_brake","actual_gear"]].to_numpy().T
        ok = coast_mask(v[1:-1],t[2:],b[2:],t[1:-1],b[1:-1],gear[1:-1],threshold)
        for j in np.flatnonzero(ok)+1:
            samples.append(dict(run=run, frame=int(d.frame.iloc[j+1]), v=float(v[j]), a=float(a[j]),
                                target=float(v[j+1]), forward_entry=float(d.forward_speed_mps.iloc[j]),
                                forward_next=float(d.forward_speed_mps.iloc[j+1])))
    return samples


def fit_coast(rows, policy):
    runs = np.array([row["run"] for row in rows])
    x = np.array([[row["v"],row["a"]] for row in rows])
    k = policy["neighbors"]
    if k < 2:
        raise ValueError("Coast response requires at least two neighbours")
    if len(set(runs)) < 2 or any(np.count_nonzero(runs!=r)<k for r in set(runs)):
        raise ValueError("Coast response requires independent training neighbours")
    targets = np.asarray([row["target"] for row in rows])
    if not np.isfinite(x).all() or not np.isfinite(targets).all() or np.any(targets<0):
        raise ValueError("Coast training requires finite inputs and observed speed magnitudes")
    scale = np.maximum(x.std(axis=0),1e-8)
    z = x / scale
    distances = []
    for run in sorted(set(runs)):
        tree = cKDTree(z[runs!=run])
        ds, _ = tree.query(z[runs==run],k=k)
        distances.extend(ds[:,-1])
    return dict(features=["v","a"], k=k, scale=scale.tolist(), lower=x.min(axis=0).tolist(),
                upper=x.max(axis=0).tolist(), radius=float(np.quantile(distances,policy["radius_training_quantile"])),
                x=x.tolist(), targets=targets.tolist(), runs=sorted(set(runs)),samples=len(rows))


class CoastEstimate:
    def __init__(self, fit):
        self.fit = fit
        self.scale = np.asarray(fit["scale"])
        self.z = np.asarray(fit["x"]) / self.scale
        self.y = np.asarray(fit["targets"])
        self.tree = cKDTree(self.z)

    def __call__(self, v, a):
        f = self.fit
        if not (f["lower"][0]<=v<=f["upper"][0] and f["lower"][1]<=a<=f["upper"][1]):
            return None
        q = np.array([v,a])/self.scale
        distance, _ = self.tree.query(q,k=f["k"])
        if distance[-1] > f["radius"]:
            return None
        ids = np.asarray(self.tree.query_ball_point(q,float(distance[-1])+1e-12),dtype=int)
        distances = np.linalg.norm(self.z[ids]-q,axis=1)
        nearest = np.lexsort((ids,distances))[:f["k"]]
        return float(np.average(self.y[ids[nearest]],weights=1/np.maximum(distances[nearest],1e-8)))


def fit_wait(events):
    """Observed throttle age at the first motion, conditional on prior pedal exposure."""
    if len(events)<4 or len({row["run"] for row in events})<2:
        raise ValueError("Neutral onset requires independent training runs and a full-rank design")
    x = np.array([[r["x"][0],r["x"][1]] for r in events])
    t, exposure = x.T
    if not np.isfinite(x).all() or np.any(t<=0):
        raise ValueError("Invalid throttle or exposure in neutral onset events")
    design = np.column_stack((np.ones(len(x)),1/t,exposure,exposure/t))
    ages = np.asarray([r["age"] for r in events])
    if not np.isfinite(ages).all() or np.any(ages < 1):
        raise ValueError("Invalid observed onset age")
    coef, _, rank, _ = np.linalg.lstsq(design,ages,rcond=None)
    if rank != design.shape[1]:
        raise ValueError("Neutral-onset design is rank deficient")
    return dict(coefficients=coef.tolist(), lower=x.min(axis=0).tolist(), upper=x.max(axis=0).tolist(),
                runs=sorted({r["run"] for r in events}), samples=len(events))


def waiting_age(fit, throttle, exposure):
    if not (fit["lower"][0]-1e-7 <= throttle <= fit["upper"][0]+1e-7 and
            fit["lower"][1]-1e-7 <= exposure <= fit["upper"][1]+1e-7 and throttle>0):
        return None
    age = round(float(np.dot(fit["coefficients"],[1.,1/throttle,exposure,exposure/throttle])))
    return age if age>=1 else None


def release_cells(original, records):
    """Keep fitted speed and speed support; match gear and quiescent inputs before extending acceleration."""
    cells = deepcopy(original)
    for gear, cell in cells.items():
        matches = [r for r in records if r["full"] and str(r["gear"])==gear and r["throttle"]==0 and r["brake"]==0
                   and cell["speed_range"][0]<=r["entry"]<=cell["speed_range"][1]+1e-10]
        if len({r["run"] for r in matches})<2 or any(r["next_speed"]>.05 for r in matches):
            continue
        values = cell["acceleration_range"]+[r["prior_a"] for r in matches]
        cell["acceleration_range"] = [min(values),max(values)]
        cell["matched_range_runs"] = sorted({r["run"] for r in matches})
        cell["matched_range_samples"] = len(matches)
    return cells


class Response16:
    def __init__(self, round15, fit, components):
        self.components = frozenset(components)
        if self.components-{"coast","release","waiting"}:
            raise ValueError("Unknown round 16 component")
        self.previous = round15
        self.narx, self.base = round15.narx, round15.base
        self.release = (TransitionResponse(round15.previous,fit["release"],round15.motion_threshold)
                        if "release" in self.components else None)
        self.coast = CoastEstimate(fit["coast"]) if "coast" in self.components else None
        self.waiting = fit["waiting"] if "waiting" in self.components else None
        self.threshold = fit["threshold"]

    def step(self, v, a, t, b, pt, pb, previous, gear, clock, enforce_support=True):
        p = self.previous.step(v,a,t,b,pt,pb,previous,gear,clock,enforce_support)
        p["round15_speed"] = p["speed"]
        if self.release and previous=="hold" and abs(pb-1.)<=1e-6 and p["rule"]!="stationary_full_release":
            alternative = self.release.step(v,a,t,b,pt,pb,previous,gear,clock,enforce_support)
            if alternative["rule"]=="stationary_full_release":
                p.update(speed=alternative["speed"],acceleration=alternative["acceleration"],
                         reason="",outside="",rule="matched_full_release")
        if (self.coast and p["mode"]=="creep" and not p["outside"] and p["reason"] in ("","nonphysical_rollout")
                and coast_mask(v,t,b,pt,pb,gear,self.threshold)):
            speed = self.coast(v,a)
            if speed is not None:
                p.update(speed=speed,acceleration=(speed-v)/self.narx["dt"],rule="learned_coast_magnitude",reason="")
        if self.waiting and p["rule"] in ("neutral_wait","neutral_engagement"):
            age = waiting_age(self.waiting,t,clock[1])
            if age is not None:
                launcher = self.previous.previous
                ready = clock[0]>=age
                speed = launcher.predict_local("engage",[t,clock[1]])["target"] if ready else launcher.fitted["waiting_speed_mps"]
                p.update(speed=speed,acceleration=(speed-v)/self.narx["dt"],
                         rule="calibrated_engagement" if ready else "calibrated_wait")
        return p

