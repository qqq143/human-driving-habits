"""Causal low-speed launch response; the period before engagement is estimated on whole runs."""
import numpy as np
from scipy.spatial import cKDTree


def pedal_history(throttle, brake, dt, seconds):
    """Row k describes only issued pedals up to and including command k."""
    t, b = np.asarray(throttle), np.asarray(brake)
    age = np.zeros(len(t), dtype=int)
    exposure = np.zeros(len(t))
    coast = np.zeros(len(t), dtype=int)
    prior_idle = 0
    lookback = round(seconds / dt)
    for k in range(len(t)):
        if t[k] > .01 and b[k] <= .01:
            if k and age[k-1]:
                age[k] = age[k-1] + 1
                exposure[k], coast[k] = exposure[k-1], coast[k-1]
            else:
                age[k] = 1
                exposure[k] = dt * float(t[max(0, k-lookback):k].sum())
                coast[k] = prior_idle
            prior_idle = 0
        else:
            prior_idle = prior_idle + 1 if b[k] <= .01 else 0
    return np.column_stack((age, exposure, coast))


def powered_features(v, a, throttle, clock):
    return [v, a, throttle, np.log1p(clock[0]), np.log1p(clock[2])]


def launch_examples(runs, base, policy):
    from .extensions.hybrid import regime
    records=[]
    for run,d in runs:
        v,a,t,b,g=d[["speed_mps","acceleration_mps2","throttle","brake","actual_gear"]].to_numpy().T
        clock=pedal_history(t,b,base["dt"],policy["pedal_exposure_s"])
        previous=None
        for j in range(1,len(v)-1):
            k=j+1
            previous=regime(v[j],t[k],b[k],previous,base["hysteresis_mps"])
            if previous!="launch" or clock[k,0]==0:
                continue
            record=dict(run=run,target=float(v[k]),frame=int(d.frame.iloc[k]))
            if g[j]==0 and v[j]<=.05:
                if k+2<len(v) and min(v[k:k+3])>.05:
                    records.append(dict(record,kind="engage",x=[t[k],clock[k,1]],age=int(clock[k,0])))
                elif v[k]<=.05:
                    records.append(dict(record,kind="waiting"))
            elif g[j]>=1:
                records.append(dict(record,kind="powered",x=powered_features(v[j],a[j],t[k],clock[k])))
    return records


def fit_launch(records, policy):
    result={"dt_features":["entry_speed_mps","prior_acceleration_mps2","known_throttle","log1p_throttle_age_frames",
                           "log1p_coast_frames_before_throttle"],"onset_features":["known_throttle","prior_throttle_integral_s"],
            "train_runs":sorted({r["run"] for r in records})}
    for kind in ("engage","powered"):
        rows=[r for r in records if r["kind"]==kind]
        k=policy["onset_neighbors"] if kind=="engage" else policy["launch_neighbors"]
        if len({r["run"] for r in rows})<2 or len(rows)<k:
            raise ValueError("Insufficient training for "+kind)
        x=np.asarray([r["x"] for r in rows])
        result[kind]=dict(x=x.tolist(),scale=np.maximum(x.std(axis=0),1e-6).tolist(),k=k,
                          target=[r["target"] for r in rows],source=[r["run"] for r in rows])
        if kind=="engage":
            result[kind]["age"]=[r["age"] for r in rows]
    waiting=[r["target"] for r in records if r["kind"]=="waiting"]
    if not waiting:
        raise ValueError("Missing observed neutral waiting speeds")
    result["waiting_speed_mps"]=float(np.median(waiting))
    return result


class TargetedRelease:
    """Use the measured acceleration bounds only for the sampled 0.10 release."""
    def __init__(self, primary, adjusted):
        self.primary, self.adjusted = primary, adjusted
        self.narx = primary.narx

    def local(self, mode, t, b, pb):
        if mode == "moving" and t <= .01 and b <= .01 and abs(pb-.10) <= 1e-6:
            return self.adjusted
        return self.primary

    def support_cell(self, mode, t, b, pb):
        return self.local(mode,t,b,pb).support_cell(mode,t,b,pb)

    def step(self,v,a,t,b,pt,pb,previous,enforce_support=True):
        from .extensions.hybrid import regime
        mode=regime(v,t,b,previous,self.narx["hysteresis_mps"])
        return self.local(mode,t,b,pb).step(v,a,t,b,pt,pb,previous,enforce_support)


class LaunchResponse:
    def __init__(self, base, fitted=None):
        self.base=base
        self.narx=base.narx
        self.fitted=fitted
        self.arrays={}
        if fitted:
            for kind in ("engage","powered"):
                p=fitted[kind]
                x=np.asarray(p["x"])
                scale=np.asarray(p["scale"])
                z=x/scale
                self.arrays[kind]=(x,scale,z,cKDTree(z))

    def predict_local(self,kind,query):
        x,scale,z,tree=self.arrays[kind]
        p=self.fitted[kind]
        # Throttle admission uses the observed training interval for this kind.
        ti=0 if kind=="engage" else 2
        if not x[:,ti].min()-1e-7<=query[ti]<=x[:,ti].max()+1e-7:
            return None
        q=np.asarray(query)/scale
        dist,_=tree.query(q,k=p["k"])
        ids=np.asarray(tree.query_ball_point(q,r=float(dist[-1])+1e-12),dtype=int)
        distances=np.linalg.norm(z[ids]-q,axis=1)
        order=np.lexsort((ids,distances))[:p["k"]]
        weights=1./np.maximum(distances[order],1e-7)
        selected=ids[order]
        return {key:float(np.average(np.asarray(p[key])[selected],weights=weights))
                for key in ("target","age") if key in p}

    def step(self,v,a,t,b,pt,pb,previous,gear,clock,enforce_support=True):
        p=self.base.step(v,a,t,b,pt,pb,previous,enforce_support=enforce_support)
        p.update(primary_speed=p["speed"],input_gear=gear,throttle_age=int(clock[0]))
        if (not self.fitted or p["mode"]!="launch" or p["outside"] or not clock[0]
                or p["reason"] not in ("","nonphysical_rollout")):
            return p
        lo,hi=self.narx["modes"]["launch"]["speed_support_mps"]
        if not lo<=v<=hi:
            return p
        if gear==0 and v<=.05:
            near=self.predict_local("engage",[t,clock[1]])
            if near is None:
                return p
            ready=clock[0]>=round(near["age"])
            speed=near["target"] if ready else self.fitted["waiting_speed_mps"]
            rule="neutral_engagement" if ready else "neutral_wait"
        elif gear>=1:
            near=self.predict_local("powered",powered_features(v,a,t,clock))
            if near is None:
                return p
            speed,rule=near["target"],"powered_launch"
        else:
            return p
        p.update(speed=speed,acceleration=(speed-v)/self.narx["dt"],rule=rule,reason="")
        return p


class CausalReplay:
    """Read observed motion/gear once at origin; subsequent state is reconstructed."""
    def __init__(self,model,data,policy):
        from .extensions.hybrid import regime
        self.model=model
        self.v,self.a,self.t,self.b,self.gear=data[["speed_mps","acceleration_mps2","throttle","brake","actual_gear"]].to_numpy().T
        self.frames=data.frame.to_numpy(int)
        self.clock=pedal_history(self.t,self.b,model.narx["dt"],policy["pedal_exposure_s"])
        self.prior=[None]*len(data)
        mode=None
        for j in range(1,len(data)-1):
            self.prior[j]=mode
            mode=regime(self.v[j],self.t[j+1],self.b[j+1],mode,model.narx["hysteresis_mps"])

    def advance(self,j,v,a,mode,gear,enforce):
        k=j+1
        return self.model.step(v,a,self.t[k],self.b[k],self.t[j],self.b[j],mode,gear,self.clock[k],enforce)

    def single(self,j,enforce=False):
        return self.advance(j,self.v[j],self.a[j],self.prior[j],self.gear[j],enforce)

    def trajectory(self,start,end):
        v,a,mode,gear=self.v[start],self.a[start],self.prior[start],self.gear[start]
        history=[]
        for j in range(start,end):
            p=self.advance(j,v,a,mode,gear,True)
            history.append(dict(**p,state_frame=int(self.frames[j]),target_frame=int(self.frames[j+1]),
                                input_speed=v,input_acceleration=a,throttle=self.t[j+1],brake=self.b[j+1],
                                actual_state_speed=self.v[j],actual_target_speed=self.v[j+1]))
            if p["reason"]:
                break
            v,a,mode=p["speed"],p["acceleration"],p["mode"]
            if gear==0 and v>.05:
                gear=1
        return history

