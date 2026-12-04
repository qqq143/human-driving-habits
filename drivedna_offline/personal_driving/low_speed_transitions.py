"""Two scoped transitions on the frozen round 14 model. No controller is invoked."""
import numpy as np
from copy import deepcopy

from .brake_response import BrakeResponseModel
from .launch_response import LaunchResponse, TargetedRelease
from drivedna_offline.simulation.common import read_json


def reference_models(folder, flags):
    narx, transition, updates = [read_json(folder/name) for name in ("narx.json","transition.json","updates.json")]
    primary = BrakeResponseModel(narx,transition,updates)
    base = primary
    if flags["release_admitted"]:
        local = deepcopy(updates)
        local["domains"]["moving/release"] = read_json(folder/"release.json")
        base = TargetedRelease(primary,BrakeResponseModel(narx,transition,local))
    fitted = read_json(folder/"launch.json") if flags["launch_admitted"] else None
    return primary, LaunchResponse(primary), LaunchResponse(base,fitted)


def frozen_models(folder, receipt, config):
    primary, round13, round14 = reference_models(folder, receipt["reference_flags"])
    selected = receipt["selected"]
    if (selected not in {"round14", "release_only", "handoff_only", "combined"}
            or selected != receipt["selection"]["selected"]):
        raise ValueError("Unknown or inconsistent selected candidate")
    cells = read_json(folder/"full_release_response.json") if selected in {"combined", "release_only"} else None
    threshold = config["round15_policy"]["motion_threshold_mps"] if selected in {"combined", "handoff_only"} else None
    return primary, {"round13": round13, "round14": round14, "candidate": TransitionResponse(round14, cells, threshold)}


def full_release_examples(runs, threshold):
    records = []
    for run, frame in runs:
        v, a, t, b, gear = frame[["speed_mps", "acceleration_mps2", "actual_throttle",
                                  "actual_brake", "actual_gear"]].to_numpy().T
        for k in range(2, len(v)):
            if not (b[k-1] > .01 and b[k] <= .01 and t[k-1] <= .01 and t[k] <= .01 and v[k-1] <= threshold):
                continue
            end = k
            while end+1 < len(v) and t[end+1] <= .01 and b[end+1] <= .01:
                end += 1
            moving = np.flatnonzero(v[k:end+1] > threshold)
            records.append(dict(run=run, frame=int(frame.frame.iloc[k]), gear=int(gear[k-1]),
                previous_brake=b[k-1], brake=b[k], throttle=t[k], entry=v[k-1], prior_a=a[k-1],
                next_speed=v[k], raw_forward_next=frame.forward_speed_mps.iloc[k], coast_frames=end-k+1,
                maximum_coast_speed=max(v[k:end+1]), full=abs(b[k-1]-1.)<=1e-6,
                first_motion_frame=int(frame.frame.iloc[k+moving[0]]) if len(moving) else None,
                next_throttle=float(t[end+1]) if end+1<len(v) else None,
                next_brake=float(b[end+1]) if end+1<len(v) else None))
    return records


def fit_full_release(records, hold_speed, threshold, minimum_runs):
    cells = {}
    for gear in sorted({r["gear"] for r in records if r["full"]}):
        rows = [r for r in records if r["full"] and r["gear"]==gear]
        runs = sorted({r["run"] for r in rows})
        if len(runs) < minimum_runs or any(r["next_speed"]>threshold for r in rows):
            continue
        # Zero acceleration and the archived modeled hold speed are the equilibrium
        # initial state for a recursive window. Other bounds are observed inputs.
        cells[str(gear)] = dict(runs=runs, samples=len(rows),
            speed_range=[0., max([hold_speed]+[r["entry"] for r in rows])],
            acceleration_range=[min([0.]+[r["prior_a"] for r in rows]), max([0.]+[r["prior_a"] for r in rows])],
            next_speed_mps=float(np.median([r["next_speed"] for r in rows])))
    return cells


class TransitionResponse:
    def __init__(self, previous, release_cells=None, motion_threshold=None):
        self.previous = previous
        self.narx = previous.narx
        self.base = previous.base
        self.release_cells = release_cells or {}
        self.motion_threshold = motion_threshold

    def step(self, v, a, t, b, pt, pb, previous, gear, clock, enforce_support=True):
        p = self.previous.step(v,a,t,b,pt,pb,previous,gear,clock,enforce_support)
        p["primary_speed"] = p["speed"]
        p["round14_rule"] = p["rule"]
        cell = self.release_cells.get(str(int(gear)))
        if (cell and previous=="hold" and p["mode"]=="creep" and abs(pb-1.)<=1e-6
                and max(t,b,pt)<=.01 and cell["speed_range"][0]<=v<=cell["speed_range"][1]+1e-10
                and cell["acceleration_range"][0]-1e-10<=a<=cell["acceleration_range"][1]+1e-10
                and p["outside"] in ("","negative_brake_change")):
            speed = cell["next_speed_mps"]
            p.update(speed=speed, acceleration=(speed-v)/self.narx["dt"], rule="stationary_full_release",
                     reason="", outside="")
        elif self.motion_threshold is not None and v>self.motion_threshold and p["rule"]=="powered_launch":
            # The absolute-neighbour response is for starting from rest. Return
            # the already fitted dynamics, including its original domain checks.
            base = self.base.step(v,a,t,b,pt,pb,previous,enforce_support=enforce_support)
            p.update(speed=base["speed"], acceleration=base["acceleration"], outside=base["outside"],
                     reason=base["reason"], rule="moving_launch_handoff")
        return p

