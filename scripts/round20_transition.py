"""Shared causal stop and launch transitions for development, replay and MPC."""
from typing import NamedTuple

import numpy as np
from scipy.spatial import cKDTree

from round19_history import HistoryResponse
from drivedna_offline.personal_driving.phase_dynamics import neighbours


PEDAL_ACTIVE = .01
STOP_SPEED = .05


class LaunchState(NamedTuple):
    engaged: bool
    brake_age: int
    effective_gear: int


def observed_state(history):
    _, gear, t, b = history[-1]
    powered = t > PEDAL_ACTIVE and b <= PEDAL_ACTIVE
    age = 0
    for _, _, _, brake in reversed(history):
        if brake <= PEDAL_ACTIVE:
            break
        age += 1
    # The state is inferred from observations only at initialization.
    motion = powered and history[-1][0] > STOP_SPEED
    return LaunchState(bool(motion or powered and gear > 0), age, int(gear))


def feature(v, a, t, b, pt, pb, clock, state, gear):
    return [v, a, t, b, pt, pb, float(gear > 0), np.log1p(clock[0]),
            np.log1p(state.brake_age)]


def fit_examples(runs, k, minimum_runs):
    """Fit separate conditional speed responses for each observed outcome."""
    tables = {}
    for name, records in runs.items():
        sides = {}
        for label in (False, True):
            rows = [r for r in records if r["event"] == label]
            if len(rows) < k or len({r["run"] for r in rows}) < minimum_runs:
                break
            sides[str(int(label))] = rows
        if len(sides) == 2:
            tables[name] = sides
    return tables


class LocalTransition:
    def __init__(self, sides, k):
        self.k = k
        rows = sides["0"] + sides["1"]
        x = np.array([r["x"] for r in rows], float)
        self.y = np.array([r["speed"] for r in rows], float)
        self.driven = np.array([r["driven"] for r in rows], float)
        self.events = np.array([r["event"] for r in rows], bool)
        self.scale = np.maximum(x.std(axis=0), [.05, .5, .025, .025, .025, .025, .25, .25, .25])
        self.low, self.high = x.min(axis=0), x.max(axis=0)
        self.z = x / self.scale
        self.tree = cKDTree(self.z)

    def predict(self, x):
        x = np.asarray(x)
        if np.any(x < self.low - 1e-8) or np.any(x > self.high + 1e-8):
            return None
        ids, d = neighbours(self.tree, self.z, x / self.scale, self.k, 12)
        w = 1 / np.maximum(d, 1e-7)**2
        mask = self.events[ids]
        event = np.dot(w, mask) > .5 * w.sum()
        use = mask == event
        return (bool(event), float(np.average(self.y[ids][use], weights=w[use])),
                bool(np.average(self.driven[ids][use], weights=w[use]) > .5))


class TransitionResponse(HistoryResponse):
    """The observed gear remains immutable during an open-loop prediction."""
    def __init__(self, base, tables, branches, k):
        self.base = base
        self.narx = base.narx
        enabled = set(branches)
        if "engagement" in enabled and "drive" in tables:
            enabled.add("drive")
        self.local = {name: LocalTransition(tables[name], k) for name in enabled}

    def initial_state(self, hist):
        return observed_state(hist)

    def advance(self, state, v, a, t, b, pt, pb, mode, gear, clock, enforce):
        powered = t > PEDAL_ACTIVE and b <= PEDAL_ACTIVE
        braking = b > PEDAL_ACTIVE and t <= PEDAL_ACTIVE
        internal = LaunchState(bool(powered and state.engaged),
                               min(9, state.brake_age + 1) if braking else 0, state.effective_gear)
        pred = self.base.step(v, a, t, b, pt, pb, mode, internal.effective_gear, clock, enforce)
        if pred["reason"] or pred.get("outside"):
            return pred, internal
        if powered and "engagement" in self.local:
            kind = "engagement" if not internal.engaged and v <= STOP_SPEED else (
                "drive" if internal.effective_gear == 0 else None)
        else:
            kind = "braking" if braking and .5 <= v <= 3.5 else None
            if "engagement" not in self.local and internal.effective_gear == 0 and pred["speed"] > STOP_SPEED:
                internal = internal._replace(effective_gear=1)
        table = self.local.get(kind)
        result = table.predict(feature(v, a, t, b, pt, pb, clock, internal, gear)) if table else None
        if result is not None:
            event, speed, driven = result
            pred.update(rule="r20_" + kind, speed=speed, acceleration=(speed-v)/self.narx["dt"],
                        predicted_transition=event)
            if kind == "engagement":
                internal = internal._replace(engaged=event, effective_gear=int(driven))
            elif kind == "drive" and event:
                internal = internal._replace(effective_gear=1)
        return pred, internal


def collect_examples(runs, base, policy, replay_factory=None):
    from collections import defaultdict
    from round19_history import HistoryReplay

    replay_factory = replay_factory or HistoryReplay
    examples = defaultdict(list)
    for ident, data in runs:
        replay = replay_factory(base, data, policy)
        v, g = replay.v, replay.gear
        for j in range(1, len(v)-4):
            k = j + 1
            t, b = replay.t[k], replay.b[k]
            hist = replay.history(j)
            state = observed_state(hist)
            braking = b > PEDAL_ACTIVE and t <= PEDAL_ACTIVE
            if braking and .5 <= v[j] <= 3.5:
                kind = "braking"
                event = any(max(v[i:i+3]) <= STOP_SPEED for i in (k, k+1))
            elif t > PEDAL_ACTIVE and b <= PEDAL_ACTIVE and v[j] <= STOP_SPEED and not state.engaged:
                kind = "engagement"
                event = min(v[k:k+3]) > STOP_SPEED
            elif t > PEDAL_ACTIVE and b <= PEDAL_ACTIVE and g[j] == 0 and v[j] > STOP_SPEED:
                kind = "drive"
                event = g[k] > 0
            else:
                continue
            x = feature(v[j], replay.a[j], t, b, replay.t[j], replay.b[j], replay.clock[k],
                        state._replace(brake_age=min(9, state.brake_age+1) if braking else 0), g[j])
            baseline = replay.single(j, True)
            if baseline["reason"]:
                continue
            examples[kind].append(dict(run=ident, x=list(map(float, x)), speed=float(v[k]),
                                       event=bool(event), driven=bool(g[k] > 0), baseline=baseline["speed"]))
    return examples


def leave_trip_out(examples, k, minimum_runs, brake_delta):
    """Compare responses with each held trip excluded from both fitting and scaling."""
    result = []
    for branch in ("engagement", "braking"):
        rows = examples.get(branch, [])
        for trip in sorted({r["run"] for r in rows}):
            testing = [r for r in rows if r["run"] == trip]
            training = [r for r in rows if r["run"] != trip]
            fit = fit_examples({branch: training}, k, minimum_runs)
            if branch not in fit or len({r["event"] for r in testing}) != 2:
                continue
            engine = LocalTransition(fit[branch], k)
            evaluated = []
            for row in testing:
                target = row["baseline"]
                flag = target > STOP_SPEED if branch == "engagement" else row["x"][0]-target >= brake_delta
                guess = engine.predict(row["x"])
                evaluated.append((row, target, flag, target if guess is None else guess[1],
                                  flag if guess is None else guess[0]))
            positives = [(r, v, f, w, g) for r, v, f, w, g in evaluated if r["event"]]
            controls = [(r, v, f, w, g) for r, v, f, w, g in evaluated if not r["event"]]
            errors = [float(np.sqrt(np.mean([(row[index]-row[0]["speed"])**2 for row in positives])))
                      for index in (1, 3)]
            missed = [sum(not row[index] for row in positives) for index in (2, 4)]
            false = [sum(bool(row[index]) for row in controls) for index in (2, 4)]
            balanced = [.5*(2-m/len(positives)-f/len(controls)) for m, f in zip(missed, false)]
            result.append(dict(branch=branch, trip=trip, positives=len(positives), controls=len(controls),
                               base_rmse=errors[0], candidate_rmse=errors[1], base_missed=missed[0],
                               candidate_missed=missed[1], base_false=false[0], candidate_false=false[1],
                               joint_improvement=errors[1]<errors[0] and balanced[1]>balanced[0]))
    return result
