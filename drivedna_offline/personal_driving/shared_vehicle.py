"""Paired low-speed dynamics for measured CARLA configurations, including Python 3.8 inference."""
from collections import Counter

import numpy as np
from scipy.optimize import least_squares

from .extensions.hybrid import FEATURES, MODES, features, regime, samples


def physical_factors(binding):
    p=binding["intrinsic"]
    mass=float(p["mass"])
    radii=np.array([w["radius"]*.01 for w in p["wheels"]])
    brake=np.array([w["max_brake_torque"] for w in p["wheels"]])
    if not len(radii) or mass<=0 or np.any(radii<=0) or not p["torque_curve"] or not p["gears"]:
        raise ValueError("Incomplete measured vehicle specification")
    # Acceleration proxies per unit pedal. Wheel radii are supplied in cm by CARLA.
    drive=max(pt[1] for pt in p["torque_curve"])*p["final_ratio"]*p["gears"][0]["ratio"]/(mass*np.mean(radii))
    stop=np.sum(brake/radii)/mass
    if not np.isfinite([drive,stop]).all() or min(drive,stop)<=0:
        raise ValueError("Invalid vehicle response factors")
    return [float(drive),float(stop)]


def equal_run_weights(ids, vehicles):
    by_run=Counter(ids)
    by_car=Counter(vehicles[r] for r in by_run)
    return np.array([len(ids)/(len(by_car)*by_car[vehicles[r]]*by_run[r]) for r in ids])


def fit_shared(training, frame_by_id, settings, interactions):
    if not training or any(row["role"]!="train" for row in training):
        raise ValueError("Shared fitting requires designated training runs")
    ids=[r["id"] for r in training]
    if len(set(ids))!=len(ids) or len({r["steps_sha256"] for r in training})!=len(ids):
        raise ValueError("Duplicate training run or trajectory")
    if set(ids)!=set(frame_by_id):raise ValueError("Fitting frame set differs from training roles")
    variants={r["id"]:r["vehicle"] for r in training}
    factors={r["id"]:physical_factors(r["binding"]) for r in training}
    observations=samples([(r,frame_by_id[r]) for r in ids],settings)
    result=dict(schema="round17-shared-v1",interactions=interactions,dt=settings["dt"],delay_steps=0,
                hysteresis_mps=settings["hysteresis_mps"],training_ids=ids,modes={},
                feature_order=list(FEATURES)+(["throttle_times_drive_factor","negative_brake_times_brake_factor"] if interactions else []),
                training_vehicles=sorted(set(variants.values())),control_eligible=False)
    for mode in MODES:
        group=[r for r in observations if r["mode"]==mode]
        if not group:raise ValueError("No training data for "+mode)
        names=[r["run_id"] for r in group]
        x=np.stack([r["x"] for r in group])
        y=np.array([r["target"] for r in group])
        w=equal_run_weights(names,variants)
        raw_lo,raw_hi=x.min(axis=0),x.max(axis=0)
        if interactions:
            u=np.asarray([factors[r] for r in names])
            x=np.column_stack((x,x[:,3]*u[:,0],x[:,4]*u[:,1]))
        active=np.r_[0,np.flatnonzero(np.std(x[:,1:],axis=0)>1e-7)+1]
        scale=np.maximum(x.std(axis=0),.01);scale[0]=1.
        z=x[:,active]/scale[active]
        design=np.vstack((z*np.sqrt(w[:,None]),np.sqrt(settings["regularization"])*np.eye(len(active))))
        labels=np.r_[y*np.sqrt(w),np.zeros(len(active))]
        opt=least_squares(lambda beta:design@beta-labels,np.zeros(len(active)),jac=lambda beta:design.copy(),
                          bounds=(-100.,100.),loss="soft_l1",f_scale=.3,max_nfev=200)
        coef=np.zeros(x.shape[1]);coef[active]=opt.x
        rank=int(np.linalg.matrix_rank(z))
        result["modes"][mode]=dict(train_samples=len(group),train_runs=len(set(names)),checks=dict(solver=bool(opt.success),rank=rank==len(active)),
            fit_rank=rank,active=[int(i) for i in active],coefficients=coef.tolist(),scale=scale.tolist(),
            feature_lower=raw_lo.tolist(),feature_upper=raw_hi.tolist(),speed_support_mps=[raw_lo[1],raw_hi[1]],
            by_vehicle={v:dict(samples=sum(variants[r]==v for r in names),runs=len({r for r in names if variants[r]==v}))
                        for v in sorted(set(variants.values()))})
    return result


class SharedResponse:
    def __init__(self, weights, binding):
        self.narx=weights
        self.base=self
        self.factors=physical_factors(binding)
        self.cells={k:(np.asarray(v["coefficients"])/v["scale"],np.asarray(v["feature_lower"]),np.asarray(v["feature_upper"]))
                    for k,v in weights["modes"].items()}

    def step(self,v,a,t,b,pt,pb,previous,gear,clock,enforce_support=True):
        mode=regime(v,t,b,previous,self.narx["hysteresis_mps"])
        coef,lo,hi=self.cells[mode]
        x=features(v,a,t,b,pt,pb)
        acceleration=float(x@coef[:len(x)])
        if self.narx["interactions"]:
            acceleration+=t*self.factors[0]*coef[-2]-b*self.factors[1]*coef[-1]
        speed=v+self.narx["dt"]*acceleration
        outside=",".join(k for k,flag in zip(FEATURES,(x<lo-1e-8)|(x>hi+1e-8)) if flag)
        reason=""
        if enforce_support:
            if outside:reason="outside_full_feature_support"
            elif speed<0:reason="nonphysical_rollout"
        return dict(mode=mode,raw=speed,speed=speed,primary_speed=speed,acceleration=acceleration,
                    input_gear=gear,rule="shared_physics" if self.narx["interactions"] else "shared_basic",
                    reason=reason,outside=outside)
