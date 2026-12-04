"""Forward-only speed/acceleration Kalman estimator with reset semantics."""
import math
import numpy as np


class CausalKalman:
    def __init__(self, jerk_noise, speed_noise, max_gap=.5):
        if any(not math.isfinite(x) or x <= 0 for x in (jerk_noise, speed_noise, max_gap)):
            raise ValueError("Positive finite noise and clock settings required")
        self.q, self.r, self.max_gap = jerk_noise, speed_noise, max_gap
        self.reset()

    def reset(self):
        self.last = self.x = self.P = None

    def step(self, time_s, speed_mps, segment, valid=True):
        if not valid or segment is None or not all(math.isfinite(x) for x in (time_s, speed_mps)) or speed_mps < 0:
            self.reset()
            return {"speed_mps": None, "acceleration_mps2": None, "innovation": None, "reset": True}
        dt = time_s-self.last[0] if self.last else None
        if self.last is None or segment != self.last[1] or not 0 < dt <= self.max_gap+1e-8:
            self.x = np.array([speed_mps, 0.])
            self.P = np.diag([self.r, 4.])
            output = {"speed_mps": speed_mps, "acceleration_mps2": None, "innovation": None, "reset": True}
        else:
            F = np.array([[1., dt], [0., 1.]])
            Q = self.q*np.array([[dt**3/3, dt**2/2], [dt**2/2, dt]])
            prediction = F@self.x
            covariance = F@self.P@F.T+Q
            innovation = speed_mps-prediction[0]
            variance = float(covariance[0, 0]+self.r)
            K = covariance[:, 0]/variance
            self.x = prediction+K*innovation
            M = np.eye(2)-np.outer(K, [1., 0.])
            self.P = M@covariance@M.T+self.r*np.outer(K, K)  # Joseph form
            output = {"speed_mps": float(self.x[0]), "acceleration_mps2": float(self.x[1]),
                "innovation": float(innovation), "innovation_variance": variance,
                "negative_log_likelihood": float(.5*(math.log(2*math.pi*variance)+innovation**2/variance)),
                "prediction_before_observation_mps": float(prediction[0]), "reset": False}
        self.last = (time_s, segment)
        return output


def score_signals(rows, q, r, gap):
    groups = {}
    for trip in sorted({x["trip_key"] for x in rows}):
        estimator = CausalKalman(q, r, gap)
        errors, naive, likelihood = [], [], []
        previous = None
        for row in (x for x in rows if x["trip_key"] == trip):
            result = estimator.step(row["time_s"], row["speed_mps"], row["segment_id"])
            if not result["reset"]:
                errors.append(result["innovation"])
                naive.append(row["speed_mps"]-previous)
                likelihood.append(result["negative_log_likelihood"])
            previous = row["speed_mps"]
        groups[trip] = {"samples": len(errors), "innovation_rmse_mps": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
            "constant_speed_rmse_mps": float(np.sqrt(np.mean(np.square(naive)))) if errors else None,
            "nll": float(np.mean(likelihood)) if likelihood else None}
    return groups


def fit_kalman(train, validation, settings):
    if not train or any(r["role"] != "train" for r in train):
        raise ValueError("Noise selection requires training rows")
    keys = {r["trip_key"] for r in train}
    hashes = {r["sha256"] for r in train}
    if any(r["role"] != "validation" or r["trip_key"] in keys or r["sha256"] in hashes for r in validation):
        raise ValueError("Invalid/overlapping validation sources")
    candidates = []
    for q in settings["jerk_noise_grid"]:
        for r in settings["speed_noise_grid"]:
            scores = score_signals(train, q, r, settings["anchor_gap_seconds"])
            usable = [x["nll"] for x in scores.values() if x["nll"] is not None]
            if usable:
                candidates.append({"q": q, "r": r, "train_trip_mean_nll": float(np.mean(usable))})
    if not candidates:
        return {"status": "not_executed", "reason": "no_contiguous_training_samples"}
    best = min(candidates, key=lambda x: x["train_trip_mean_nll"])
    return {"status": "fitted", "parameters": best, "candidates": candidates,
        "validation": score_signals(validation, best["q"], best["r"], settings["anchor_gap_seconds"]),
        "training_trips": sorted(keys), "control_eligible": False,
        "scope": "one-step innovation on archived 1-second anchors; raw derivatives/forecast labels unchanged"}
