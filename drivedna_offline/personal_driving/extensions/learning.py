"""Bounded Bayesian IDM with correlated residuals, plus verified IRL choices."""
from collections import Counter
import numpy as np
from ..behavior import idm_acceleration, fit_maxent_choice


def fit_correlated_idm(rows, *, seed=42, draws=500, warmup=300, chains=4):
    if not rows:
        return {"status":"not_executed","reason":"no_verified_continuous_leader_observations","control_eligible":False}
    if any(r["role"]!="train" for r in rows):raise ValueError("IDM training role required")
    if len({(r["dataset_id"],r["driver_id"]) for r in rows})!=1:raise ValueError("Mixed user identity")
    required=("leader_id","segment_id","time_s","lead_distance_m","lead_rel_speed_mps","acceleration_mps2")
    if any(any(r.get(k) is None for k in required) or not str(r.get("leader_id", "")).strip()
           or r.get("lead_valid") is not True or r.get("leader_continuous") is not True
           or r.get("relative_speed_sign")!="leader_minus_ego" or r.get("relative_speed_unit")!="m/s" for r in rows):
        return {"status":"not_executed","reason":"unverified_leader_or_units","control_eligible":False}
    counts=Counter(r["trip_key"] for r in rows)
    if len(counts)<2 or len(rows)<100:
        return {"status":"not_executed","reason":"insufficient_independent_trips","control_eligible":False}
    if draws<20 or warmup<0 or chains<2:raise ValueError("Insufficient MCMC budget")
    v,gap,closing,target,time=[np.array([r[k] for r in rows],float) for k in ("speed_mps","lead_distance_m","lead_rel_speed_mps","acceleration_mps2","time_s")]
    if not all(np.isfinite(x).all() for x in (v,gap,closing,target,time)):raise ValueError("Nonfinite following data")
    idm_acceleration(v,gap,-closing,[30,1.5,2,1,1.5])
    previous=np.full(len(rows),-1,int);last={}
    for i,r in enumerate(rows):
        key=(r["trip_key"],r["segment_id"],r["leader_id"])
        j=last.get(r["trip_key"])
        if j is not None:
            if time[i]<=time[j]:raise ValueError("Do not reorder duplicate/reversed clocks")
            old=(rows[j]["trip_key"],rows[j]["segment_id"],rows[j]["leader_id"])
            if key==old and time[i]-time[j]<=.5+1e-9:previous[i]=j
        last[r["trip_key"]]=i
    linked=previous>=0
    weights=np.array([len(rows)/(len(counts)*counts[r["trip_key"]]) for r in rows])
    prior=np.log([30,1.5,2,1,1.5,.3])
    lower=np.r_[np.log([5,.5,.5,.2,.3,.03]),0.]
    upper=np.r_[np.log([50,3,6,2.5,4,3]),.95]
    def logposterior(z):
        if np.any(z<lower) or np.any(z>upper):return -np.inf
        residual=target-idm_acceleration(v,gap,-closing,np.exp(z[:5]))
        sigma=np.exp(z[5]);innov=residual.copy();variance=np.full(len(rows),sigma*sigma)
        phi=z[6]**((time[linked]-time[previous[linked]])/.1)
        innov[linked]-=phi*residual[previous[linked]]
        variance[linked]*=(1-phi*phi)
        return float(-.5*np.sum(weights*(np.log(2*np.pi*variance)+innov*innov/variance))
                     -.5*np.sum(((z[:6]-prior)/.5)**2)-.5*((z[6]-.3)/.3)**2)
    rng=np.random.default_rng(seed);samples=[];acceptances=[]
    for _ in range(chains):
        z=np.r_[prior+rng.normal(0,.03,6),.3];logp=logposterior(z);chain=[];accepted=0
        for iteration in range(warmup+draws):
            proposal=z+rng.normal(0,[.012,.012,.012,.012,.012,.02,.015])
            value=logposterior(proposal)
            if np.log(rng.uniform())<value-logp:z,logp=proposal,value;accepted+=1
            if iteration>=warmup:chain.append(z.copy())
        samples.append(chain);acceptances.append(accepted/(warmup+draws))
    samples=np.asarray(samples);samples[:,:,:6]=np.exp(samples[:,:,:6])
    within=np.var(samples,axis=1,ddof=1).mean(axis=0)
    between=draws*np.var(samples.mean(axis=1),axis=0,ddof=1)
    rhat=np.sqrt(((draws-1)/draws*within+between/draws)/np.maximum(within,1e-15))
    flat=samples.reshape(-1,7)
    return {"status":"diagnostic_sampling_complete","control_eligible":False,"method":"bounded random-walk Metropolis; stationary continuous-time AR(1) residuals",
        "parameter_order":["desired_speed_mps","headway_s","standstill_gap_m","acceleration_mps2","deceleration_mps2","residual_sigma_mps2","rho_at_0.1s"],
        "median":np.median(flat,axis=0).tolist(),"posterior_quantiles":np.quantile(flat,[.025,.975],axis=0).tolist(),
        "classic_rhat":rhat.tolist(),"mixing_check_passed":bool(np.all(rhat<1.1) and min(acceptances)>.05),
        "acceptance":acceptances,"draws":draws,"warmup":warmup,"chains":chains,"seed":seed,"linked_residual_pairs":int(linked.sum()),
        "training_trips":sorted(counts),"limitation":"trip-balanced generalized posterior; classic Rhat alone is insufficient; no calibrated interval or control approval"}


def build_choices(episode, action_sequences, rollout):
    """Connect finite-choice IRL to dynamics without inventing alternatives."""
    if episode.get("role")!="train":raise ValueError("Only training demonstrations")
    required=("context_verified","dynamics_verified","map_hash","constraints")
    if not all(episode.get(k) for k in required):raise ValueError("Verified environment and dynamics required")
    if episode.get("source_kind") not in ("real_driving","carla_simulation","synthetic_fixture"):
        raise ValueError("Preferences are not demonstrations")
    limits=episode["constraints"];features=[];kept=[]
    index=episode["demonstrated_index"]
    if not isinstance(index,int) or not 0<=index<len(action_sequences):raise ValueError("Invalid demonstration index")
    for i,controls in enumerate(action_sequences):
        trajectory=rollout(episode,controls)
        v,a,j,s=[np.asarray(trajectory[k],float) for k in ("speed_mps","acceleration_mps2","jerk_mps3","station_m")]
        if not len(v) or any(x.shape!=v.shape or not np.isfinite(x).all() for x in (a,j,s)) or not np.isfinite(v).all():
            raise ValueError("Invalid dynamics rollout")
        feasible=bool(np.all(v>=0) and np.all(v<=limits["speed_cap_mps"]) and np.all(a<=limits["acceleration_mps2"])
            and np.all(a>=-limits["deceleration_mps2"]) and np.all(abs(j)<=limits["jerk_mps3"]) and np.all(s<=limits["stop_station_m"]))
        if not feasible:
            if i==index:raise ValueError("Observed demonstration outside feasible choice model")
            continue
        features.append([float(np.mean((v-episode["target_speed_mps"])**2)),float(np.mean(a*a)),float(np.mean(j*j))]);kept.append(i)
    if len(kept)<2:raise ValueError("Need at least two feasible alternatives")
    return dict(episode,cost_features=features,demonstrated_index=kept.index(index),kept_choice_indices=kept,
                feature_names=["speed_error_squared","acceleration_squared","jerk_squared"])


def learn_choices(episodes):
    return fit_maxent_choice(episodes,["speed_error_squared","acceleration_squared","jerk_squared"])
