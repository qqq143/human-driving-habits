"""Forward low-speed transitions with deterministic local responses. Python 3.8+."""
from copy import deepcopy

import numpy as np
from scipy.spatial import cKDTree

from .extensions.hybrid import FEATURES, MODES, features, regime
from .launch_response import LaunchResponse, pedal_history


def neighbours(tree, design, query, k, decimals):
    """Include the cutoff shell before ordering ties by the frozen training row."""
    count = len(design)
    distances, ids = tree.query(query, k=min(k + 1, count))
    distances, ids = np.atleast_1d(distances), np.atleast_1d(ids)
    if len(ids) > k and round(float(distances[k]), decimals) == round(float(distances[k-1]), decimals):
        ids = np.asarray(tree.query_ball_point(query, float(distances[k]) + 2 * 10.**-decimals), dtype=int)
    distances = np.round(np.linalg.norm(design[ids] - query, axis=1), decimals)
    order = np.lexsort((ids, distances))[:k]
    return ids[order], distances[order]


class StableLaunch(LaunchResponse):
    def __init__(self, old, decimals):
        super().__init__(old.base, old.fitted)
        self.decimals = decimals

    def predict_local(self, kind, query):
        x, scale, design, tree = self.arrays[kind]
        index = 0 if kind == "engage" else 2
        if not x[:, index].min() - 1e-7 <= query[index] <= x[:, index].max() + 1e-7:
            return None
        fit = self.fitted[kind]
        ids, distance = neighbours(tree, design, np.asarray(query) / scale, fit["k"], self.decimals)
        weight = 1 / np.maximum(distance, 1e-7)
        return {field: float(np.average(np.asarray(fit[field])[ids], weights=weight))
                for field in ("target", "age") if field in fit}


def stable_baseline(original, decimals):
    response = deepcopy(original)
    launcher = StableLaunch(response.previous.previous, decimals)
    response.previous.previous = launcher
    if response.release is not None:
        response.release.previous = launcher
    for cell in response.narx["modes"].values():
        cell["by_vehicle"] = {"tesla": dict(samples=cell["train_samples"], runs=cell["train_runs"])}
    return response


def transition_inputs(v, a, t, b, pt, pb, previous, gear, clock, hysteresis):
    mode = regime(v, t, b, previous, hysteresis)
    if b > .01:
        phase = "braked"
    elif t > .01:
        phase = "powered"
    elif pb > .01:
        phase = "release"
    else:
        phase = "coast"
    cell = "%s/%s/%d" % (mode, phase, int(gear > 0))
    x = [v, a, t, b, pt, pb, np.log1p(clock[0]), clock[1], np.log1p(clock[2])]
    return mode, cell, x


def interpolate(absolute, transported, fraction):
    return absolute + fraction * (transported - absolute)


class LocalTransitions:
    def __init__(self, data, policy):
        self.k = policy["k"]
        self.decimals = policy["tie_decimals"]
        self.zero = policy["near_zero_mps"]
        self.x = np.array(data["x"])
        self.y = np.array(data["y"])
        # Floors correspond to measurement scales. Only training rows set the scale.
        self.scale = np.maximum(self.x.std(axis=0), [.05, .5, .025, .025, .025, .025, .25, .025, .25])
        self.z = self.x / self.scale
        self.tree = cKDTree(self.z)

    def components(self, x):
        ids, distances = neighbours(self.tree, self.z, np.asarray(x) / self.scale, self.k, self.decimals)
        w = 1. / np.maximum(distances, 1e-7)**2
        absolute = float(np.average(self.y[ids], weights=w))
        origin = float(np.average(self.x[ids, 0], weights=w))
        # A local measured speed-retention ratio, including zero-motion targets.
        transported = absolute * ((x[0] + self.zero) / (origin + self.zero))
        return absolute, transported


class PhaseDynamics:
    def __init__(self, fitted):
        self.narx = fitted
        self.cells = {k: LocalTransitions(v, fitted["policy"]) for k, v in fitted["cells"].items()}
        self.bounds = {m: (np.array(c["feature_lower"]), np.array(c["feature_upper"]))
                       for m, c in fitted["modes"].items()}

    def step(self, v, a, t, b, pt, pb, previous, gear, clock, enforce_support=True):
        mode, cell, x = transition_inputs(v, a, t, b, pt, pb, previous, gear, clock, self.narx["hysteresis_mps"])
        base = features(v, a, t, b, pt, pb)
        lo, hi = self.bounds[mode]
        outside = ",".join(field for field, invalid in zip(FEATURES, (base < lo - 1e-8) | (base > hi + 1e-8)) if invalid)
        local = self.cells.get(cell)
        # Retain a diagnostic estimate for every measured single step. The
        # free rollout rejects untrained subphases even if the parent has data.
        if local is None:
            local = self.cells[mode]
            outside = ",".join(filter(None, [outside, "subphase"]))
        absolute, transported = local.components(x)
        speed = interpolate(absolute, transported, self.narx["modes"][mode]["transport_fraction"])
        reason = "outside_full_feature_support" if enforce_support and outside else ""
        if enforce_support and not reason and speed < 0:
            reason = "nonphysical_rollout"
        return dict(mode=mode, rule=cell, outside=outside, reason=reason, raw=absolute,
                    speed=speed, acceleration=(speed-v)/self.narx["dt"], input_gear=gear)


def fit_phase(training, frames, policy, limits):
    if (not training or any(row["role"] != "train" for row in training)
            or {row["id"] for row in training} != set(frames) or len(training) != len(frames)
            or len({r["steps_sha256"] for r in training}) != len(frames)):
        raise ValueError("Expected isolated, unique whole training runs")
    groups = {}
    support = {mode: [] for mode in MODES}
    dt = limits["model"]["dt"]
    hysteresis = limits["model"]["hysteresis_mps"]
    for name in sorted(frames):
        d = frames[name]
        v, a, t, b, g = d[["speed_mps", "acceleration_mps2", "throttle", "brake", "actual_gear"]].to_numpy().T
        clock = pedal_history(t, b, dt, limits["round14_policy"]["pedal_exposure_s"])
        previous = None
        for j in range(1, len(d)-1):
            k = j+1
            mode, cell, x = transition_inputs(v[j], a[j], t[k], b[k], t[j], b[j], previous, g[j], clock[k], hysteresis)
            previous = mode
            record = (name, x, float(v[k]))
            for key in (mode, cell):
                groups.setdefault(key, []).append(record)
            support[mode].append(features(v[j], a[j], t[k], b[k], t[j], b[j]))
    fitted = dict(schema="round18-phase-v1", training_ids=sorted(frames), policy=policy, dt=dt,
                  delay_steps=0, hysteresis_mps=hysteresis, modes={}, cells={})
    calibration = []
    for key, rows in groups.items():
        run = np.array([r[0] for r in rows])
        x = np.array([r[1] for r in rows])
        y = np.array([r[2] for r in rows])
        if len(set(run)) < policy["minimum_cell_runs"] or len(rows) <= policy["k"]:
            continue
        fitted["cells"][key] = dict(x=x.tolist(), y=y.tolist(), runs=sorted(set(run)))
        if key in MODES:
            continue
        # Every response contributing to calibration came from another trip.
        for test_id in sorted(set(run)):
            other = run != test_id
            if other.sum() < policy["k"]:
                continue
            local = LocalTransitions(dict(x=x[other], y=y[other]), policy)
            for query, truth in zip(x[~other], y[~other]):
                absolute, transported = local.components(query)
                calibration.append((key.split("/")[0], test_id, absolute, transported, truth))
    for mode, rows in support.items():
        raw = np.asarray(rows)
        ids = fitted["cells"][mode]["runs"]
        fold = [r for r in calibration if r[0] == mode]
        x = np.array([r[3]-r[2] for r in fold])
        y = np.array([r[4]-r[2] for r in fold])
        # Equal weight for each held training trip in the one-parameter fit.
        names, inverse, counts = np.unique([r[1] for r in fold], return_inverse=True, return_counts=True)
        w = 1./counts[inverse]
        den = float(np.dot(w*x, x))
        rank = den > np.finfo(float).eps and len(names) >= 2
        fraction = float(np.clip(np.dot(w*x, y)/den, 0., 1.)) if rank else 0.
        fitted["modes"][mode] = dict(train_samples=len(rows), train_runs=len(ids), by_vehicle={"tesla":dict(samples=len(rows),runs=len(ids))},
            checks=dict(solver=bool(len(fold) and np.isfinite(fraction)), rank=bool(rank)), transport_fraction=fraction,
            calibration_samples=len(fold), calibration_runs=list(names), feature_lower=raw.min(axis=0).tolist(), feature_upper=raw.max(axis=0).tolist())
    return fitted
