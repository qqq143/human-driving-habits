"""Causal round 13 braking residual and observed support for brake release (offline)."""
from copy import deepcopy

import numpy as np
from scipy.spatial import cKDTree

from .extensions.hybrid import FEATURES, regime, samples
from .stop_transition import StopModel


def pedal_phase(mode, throttle, brake, previous_brake):
    if mode == "braking" and brake > .01 and throttle <= .01:
        return "braking"
    if mode in ("moving", "creep") and throttle <= .01 and brake <= .01:
        return "release" if previous_brake > .01 else "coast"
    return None


def make_training_rows(runs, narx):
    settings = {k:narx[k] for k in ("dt","delay_steps","hysteresis_mps")}
    if settings["delay_steps"] != 0:
        raise ValueError("The archived zero-delay model is required")
    rows = samples(runs, settings)
    for row in rows:
        x = row["x"]
        phase = pedal_phase(row["mode"], x[3], -x[4], -x[4]+x[8])
        row["phase"] = phase
    return rows


def estimate_updates(rows, narx, policy):
    domains = {}
    query, residual, groups = [], [], []
    for row in rows:
        phase = row["phase"]
        if phase is None:
            continue
        mode, x = row["mode"], row["x"]
        key = mode+"/"+phase
        box = domains.setdefault(key, {"fields": {}, "runs": set(), "samples": 0})
        box["samples"] += 1
        box["runs"].add(row["run_id"])
        for field in policy["support_fields"][phase]:
            val = float(x[FEATURES.index(field)])
            lim = box["fields"].setdefault(field, [val,val])
            lim[0],lim[1] = min(lim[0],val),max(lim[1],val)
        if phase != "braking" or row["v"] <= .05:
            continue
        cell = narx["modes"][mode]
        linear_acc = float(x/cell["scale"] @ cell["coefficients"])
        query.append([x[1], x[2], -x[4], -x[8], x[7]])
        residual.append((row["target"]-linear_acc)*narx["dt"])
        groups.append(row["run_id"])
    for box in domains.values():
        box["runs"] = sorted(box["runs"])
    x = np.asarray(query)
    run_ids = np.asarray(groups)
    k = policy["neighbors"]
    if len(set(groups)) < 2 or len(x) < k:
        raise ValueError("Insufficient whole training runs for braking response")
    scale = np.maximum(np.std(x, axis=0),1e-6)
    z = x/scale
    distances = []
    for run in sorted(set(groups)):
        other = z[run_ids!=run]
        if len(other)<k:
            raise ValueError("Insufficient independent neighbours")
        dd,_ = cKDTree(other).query(z[run_ids==run], k=k)
        distances.extend(dd[:,-1])
    return dict(domains=domains, response=dict(features=policy["response_features"], examples=x.tolist(),
                residual_mps=residual, runs=groups, scale=scale.tolist(), k=k,
                radius=float(np.quantile(distances, policy["train_radius_quantile"]))))


class BrakeResponseModel:
    """R12 stop transition takes priority. Moving-brake residuals never clip a prediction."""
    def __init__(self, narx, transition, updates, *, support=True, response=True):
        self.narx = narx
        self.base = StopModel(narx,transition)
        self.phase_models = {}
        if support:
            for key,box in updates["domains"].items():
                if len(box["runs"])<2:
                    continue
                mode = key.split("/")[0]
                adjusted = dict(narx, modes=dict(narx["modes"]))
                cell = deepcopy(narx["modes"][mode])
                for field,(lo,hi) in box["fields"].items():
                    j=FEATURES.index(field)
                    cell["feature_lower"][j]=min(cell["feature_lower"][j],lo)
                    cell["feature_upper"][j]=max(cell["feature_upper"][j],hi)
                adjusted["modes"][mode]=cell
                self.phase_models[key]=StopModel(adjusted,transition)
        self.response = updates["response"] if response else None
        if self.response:
            self.examples=np.asarray(self.response["examples"])
            self.scale=np.asarray(self.response["scale"])
            self.residual=np.asarray(self.response["residual_mps"])
            self.tree=cKDTree(self.examples/self.scale)

    def _local(self, mode, t, b, pb):
        phase=pedal_phase(mode,t,b,pb)
        return self.phase_models.get(mode+"/"+phase,self.base) if phase else self.base

    def support_cell(self, mode, t, b, pb):
        return self._local(mode,t,b,pb).narx["modes"][mode]

    def step(self, v, a, t, b, pt, pb, previous, enforce_support=True):
        mode=regime(v,t,b,previous,self.narx["hysteresis_mps"])
        local=self._local(mode,t,b,pb)
        p=local.step(v,a,t,b,pt,pb,previous,enforce_support=enforce_support)
        if (not self.response or mode!="braking" or t>.01 or v<=.05 or p["rule"]!="narx"
                or p["outside"] or p["reason"] not in ("","nonphysical_rollout")):
            return p
        lo,hi=self.narx["modes"][mode]["speed_support_mps"]
        if not lo<=v<=hi:
            return p
        x=np.array([v,a,b,b-pb,t-pt])/self.scale
        distance,idx=self.tree.query(x,k=self.response["k"])
        if distance[-1]>self.response["radius"]:
            return p
        # Deterministic tie handling across SciPy versions, including identical inputs.
        ties=self.tree.query_ball_point(x,r=float(distance[-1])+1e-12)
        ids=np.asarray(ties,dtype=int)
        exact=np.linalg.norm(self.examples[ids]/self.scale-x,axis=1)
        order=np.lexsort((ids,exact))[:self.response["k"]]
        idx,dist=ids[order],exact[order]
        weight=1/np.maximum(dist,1e-8)
        correction=float(np.average(self.residual[idx],weights=weight))
        speed=p["raw"]+correction
        p.update(speed=speed, acceleration=(speed-v)/self.narx["dt"], rule="moving_brake_residual",
                 reason="nonphysical_rollout" if enforce_support and (not np.isfinite(speed) or speed<0) else "")
        return p

