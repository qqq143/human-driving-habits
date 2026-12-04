"""Offline stop-transition candidate. Numerical path also runs in CARLA Python 3.8."""
import numpy as np

from .extensions.hybrid import FEATURES, features, regime


def fit_transition(training, stop_settings):
    """Nearest neighbours of braking frames. Future speed is a training label only."""
    examples, labels, sources, held = [], [], [], []
    for name, frame in training:
        v = frame.speed_mps.to_numpy()
        a = frame.acceleration_mps2.to_numpy()
        b = frame.brake.to_numpy()
        t = frame.throttle.to_numpy()
        k = stop_settings["consecutive_frames"]
        threshold = stop_settings["near_zero_mps"]
        for i in range(1, len(v)-k):
            if b[i+1] < .1-1e-7 or t[i+1] > .01:
                continue
            if v[i] <= threshold:
                if v[i+1] <= threshold:
                    held.append(v[i+1])
                continue
            examples.append([v[i], a[i], b[i+1], b[i+1]-b[i]])
            labels.append(bool(np.all(v[i+1:i+k+1] <= threshold)))
            sources.append(name)
    x = np.asarray(examples)
    if len(x)<3 or len(set(np.asarray(sources)[labels]))<2 or not held:
        raise ValueError("Insufficient independent training stop transitions")
    return dict(examples=x.tolist(), labels=labels, runs=sources, k=3,
                scale=np.maximum(x.std(axis=0), 1e-6).tolist(),
                hold_speed=float(np.median(held)), near_zero_mps=threshold)


class StopModel:
    def __init__(self, narx, transition=None):
        self.narx = narx
        self.transition = transition
        if transition:
            self.x = np.asarray(transition["examples"])
            self.y = np.asarray(transition["labels"])
            self.scale = np.asarray(transition["scale"])

    def step(self, v, a, t, b, pt, pb, previous, enforce_support=True):
        mode = regime(v,t,b,previous,self.narx["hysteresis_mps"])
        cell = self.narx["modes"][mode]
        x = features(v,a,t,b,pt,pb)
        acc = float((x / cell["scale"]) @ cell["coefficients"])
        dt = self.narx["dt"]
        raw = v + dt*acc
        outside = ((x < np.asarray(cell["feature_lower"])-1e-8) |
                   (x > np.asarray(cell["feature_upper"])+1e-8))
        result = dict(mode=mode, raw=raw, speed=raw, acceleration=acc, rule="narx", reason="",
                      outside=",".join(np.asarray(FEATURES)[outside]))
        if enforce_support:
            if outside.any():
                result["reason"] = "outside_full_feature_support"
                return result
            lo,hi = cell["speed_support_mps"]
            if not lo <= v <= hi:
                result.update(reason="unsupported_dynamics_domain",outside="speed")
                return result
        if self.transition and not outside.any() and cell["speed_support_mps"][0] <= v <= cell["speed_support_mps"][1] and b>=.1-1e-7 and t<=.01:
            stop = mode=="hold" and v <= self.transition["near_zero_mps"]
            if mode=="braking" and v>self.transition["near_zero_mps"]:
                query = np.array([v,a,b,b-pb])
                distance = np.sum(((self.x-query)/self.scale)**2,axis=1)
                closest = np.argsort(distance,kind="stable")[:self.transition["k"]]
                stop = self.y[closest].sum() > len(closest)/2
            if stop:
                speed = self.transition["hold_speed"]
                result.update(speed=speed,acceleration=(speed-v)/dt,rule="brake_to_rest")
        if enforce_support and (not np.isfinite(result["speed"]) or result["speed"]<0):
            result["reason"]="nonphysical_rollout"
        return result

