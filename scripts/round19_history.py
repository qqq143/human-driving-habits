"""Causal history available in both a paused snapshot and a free-running prediction.
Labels below are training/diagnostic outcomes only. No future gear or speed is a feature.
"""
from pathlib import Path
import csv
import json

import numpy as np
from scipy.spatial import cKDTree
from drivedna_offline.personal_driving.phase_dynamics import neighbours
from drivedna_offline.personal_driving.launch_response import CausalReplay
from round18_archive import RAW, checked


def samples(row, with_commands=False):
    source = RAW / row["raw"] / "runs" / row["id"]
    checked(source/"steps.csv",row["steps_sha256"])
    checked(source/"dynamics.jsonl",row["dynamics_sha256"])
    with (source/"steps.csv").open(encoding="utf8",newline="") as f:
        steps=list(csv.DictReader(f))
    with (source/"dynamics.jsonl").open(encoding="utf8") as f:
        dynamics=[json.loads(s) for s in f]
    frames=np.array([int(s["frame"]) for s in steps])
    if list(frames)!=[d["frame"] for d in dynamics] or not np.all(np.diff(frames)==1):
        raise ValueError("Discontinuous or misaligned trip "+row["id"])
    motion=[(float(s["speed_mps"]),int(d["actual_gear"]),float(d["actual_throttle"]),float(d["actual_brake"]))
            for s,d in zip(steps,dynamics)]
    if with_commands:
        commands=[(float(s["throttle"]),float(s["brake"])) for s in steps]
        for i,((t,b),(_,_,rt,rb)) in enumerate(zip(commands,motion)):
            if i and (int(steps[i]["command_frame"])!=frames[i] or max(abs(t-rt),abs(b-rb))>1e-6):
                raise ValueError("Pre-issued action and readback not aligned: "+row["id"])
        return frames,motion,commands
    return frames,motion


def branch(v,t,b):
    if .5<=v<=3.5 and b>.01 and t<=.01:
        return "braking"
    if v<=.05 and t>.01 and b<=.01:
        return "engagement"
    return None


def vector(hist, t, b, age, lags):
    v,g,pt,pb=hist[-1]
    a=(v-hist[-2][0])/.05
    base=[v,a,t,b,pt,pb,float(g),float(np.log1p(age))]
    extra=[]
    for n in lags:
        recent=hist[-n:]
        extra.extend([v-hist[-n-1][0], sum(p[2] for p in recent)/n, sum(p[3] for p in recent)/n,
                      sum(p[1]!=g for p in recent)/n])
    return base+extra


def labelled(row,cfg):
    frames,motion,commands=samples(row,with_commands=True)
    v=np.array([r[0] for r in motion])
    z=cfg["engagement_min_mps"]
    stop={k for k in range(1,len(v)-2) if v[k-1]>z and max(v[k:k+3])<=z}
    records=[]
    age=0
    for j in range(len(v)-6):
        k=j+1
        t,b=commands[k]
        age=age+1 if t>.01 and b<=.01 else 0
        kind=branch(v[j],t,b)
        if not kind or j<max(cfg["history_frames"]):
            continue
        if kind=="braking":
            positive=v[j]-v[k]>=cfg["braking_min_delta_mps"] and (k in stop or k+1 in stop)
            control=min(v[k:k+6])>z and v[k]<v[j]
        else:
            positive=min(v[k:k+3])>z
            control=max(v[k:k+3])<=z
        if not (positive or control):
            continue
        x=vector(motion[j-8:j+1],t,b,age,cfg["history_frames"])
        records.append(dict(run=row["id"],frame=int(frames[k]),kind=kind,x=x,y=float(v[k]),positive=bool(positive)))
    return records


class Nearest:
    def __init__(self, rows, size, k):
        self.x=np.asarray([r["x"][:size] for r in rows])
        self.y=np.asarray([r["y"] for r in rows])
        self.labels=np.asarray([r["positive"] for r in rows],float)
        self.scale=np.maximum(self.x.std(axis=0),([.05,.5,.025,.025,.025,.025,.25,.25]+[.05,.025,.025,.125]*3)[:size])
        self.z=self.x/self.scale
        self.tree=cKDTree(self.z)
        self.k=k

    def predict(self, x):
        ids,d=neighbours(self.tree,self.z,np.asarray(x[:len(self.scale)])/self.scale,self.k,10)
        w=1./np.maximum(d,1e-7)**2
        return float(np.average(self.y[ids],weights=w)),float(np.average(self.labels[ids],weights=w))


def crosscheck(tr, checks, cfg, leave_out):
    results=[]; predictions=[]
    for name in sorted({r["run"] for r in checks}):
        for kind in ("braking","engagement"):
            other=[x for x in tr if x["kind"]==kind and (not leave_out or x["run"]!=name)]
            held=[x for x in checks if x["kind"]==kind and x["run"]==name]
            if len(other)<cfg["k"] or not held:
                continue
            flags=np.array([r["positive"] for r in held],bool)
            for key,size in (("instant",8),("history",20)):
                engine=Nearest(other,size,cfg["k"])
                values=np.array([engine.predict(r["x"]) for r in held])
                hat=values[:,1]>=cfg["decision_probability"]
                err=values[:,0]-np.array([r["y"] for r in held])
                fn=int((flags&~hat).sum());fp=int((~flags&hat).sum())
                n=int(flags.sum());nc=len(held)-n
                results.append(dict(run=name,kind=kind,features=key,targets=n,controls=nc,missed=fn,false_positive=fp,
                    false_speed_crossing=int(((values[:,0]<=.05 if kind=="braking" else values[:,0]>.05)&~flags).sum()),
                    target_rmse=float(np.sqrt(np.mean(err[flags]**2))) if n else None,
                    controls_rmse=float(np.sqrt(np.mean(err[~flags]**2))) if nc else None,
                    balanced=.5*(1-fn/n+1-fp/nc) if n and nc else None))
                predictions.extend(dict(run=name,kind=kind,frame=r["frame"],features=key,positive=r["positive"],actual=r["y"],
                                        prediction=v[0],probability=v[1]) for r,v in zip(held,values))
    return results,predictions


def evidence(rows, min_runs):
    result={}
    for kind in ("braking","engagement"):
        entries={(r["run"],r["features"]):r for r in rows if r["kind"]==kind}
        pairs=[(base,entries[(run,"history")]) for (run,f),base in entries.items() if f=="instant"]
        comparable=[(a,b) for a,b in pairs if a["balanced"] is not None]
        wins=sum(b["balanced"]>a["balanced"] and b["target_rmse"]<a["target_rmse"] for a,b in comparable)
        changes={k:sum(b[k]-a[k] for a,b in pairs) for k in ("false_positive","false_speed_crossing","missed")}
        result[kind]=dict(comparable=len(comparable),joint_improvements=wins,delta=changes,
            supported=(len(comparable)>=min_runs and 2*wins>len(comparable) and changes["missed"]<0
                       and changes["false_positive"]<=0 and changes["false_speed_crossing"]<=0))
    return result


class HistoryResponse:
    def __init__(self, parent, rows, branches, cfg):
        self.base=parent
        self.narx=parent.narx
        self.cfg=cfg
        self.local={kind:Nearest([r for r in rows if r["kind"]==kind],20,cfg["k"]) for kind in branches}

    def transition(self,hist,v,a,t,b,pt,pb,previous,gear,clock,enforce):
        pred=self.base.step(v,a,t,b,pt,pb,previous,gear,clock,enforce)
        name=branch(v,t,b)
        if pred["reason"] or name not in self.local or len(hist)<9:
            return pred
        target,prob=self.local[name].predict(vector(hist,t,b,clock[0],self.cfg["history_frames"]))
        if prob>=self.cfg["decision_probability"]:
            pred.update(rule="r19_history_"+name, speed=target, acceleration=(target-v)/self.narx["dt"])
        return pred


def predict(model,hist,v,a,t,b,pt,pb,mode,gear,clock,enforce):
    if hasattr(model, "initial_state"):
        prediction, _ = model.advance(model.initial_state(hist), v, a, t, b, pt, pb, mode, gear, clock, enforce)
        return prediction
    if isinstance(model,HistoryResponse):
        return model.transition(hist,v,a,t,b,pt,pb,mode,gear,clock,enforce)
    return model.step(v,a,t,b,pt,pb,mode,gear,clock,enforce)


class HistoryReplay(CausalReplay):
    def history(self,j):
        return [(self.v[i],self.gear[i],self.t[i],self.b[i]) for i in range(max(0,j-8),j+1)]

    def single(self,j,enforce=False):
        return predict(self.model,self.history(j),self.v[j],self.a[j],self.t[j+1],self.b[j+1],
                       self.t[j],self.b[j],self.prior[j],self.gear[j],self.clock[j+1],enforce)

    def trajectory(self,start,end):
        hist=self.history(start)
        v,a,mode,gear=self.v[start],self.a[start],self.prior[start],self.gear[start]
        path=[]
        transition = self.model.initial_state(hist) if hasattr(self.model, "initial_state") else None
        for j in range(start,end):
            t,b=self.t[j+1],self.b[j+1]
            if transition is None:
                p=predict(self.model,hist,v,a,t,b,self.t[j],self.b[j],mode,gear,self.clock[j+1],True)
            else:
                p,transition=self.model.advance(transition,v,a,t,b,self.t[j],self.b[j],mode,gear,self.clock[j+1],True)
            path.append(dict(p,state_frame=int(self.frames[j]),target_frame=int(self.frames[j+1]),
                input_speed=v,input_acceleration=a,throttle=t,brake=b,actual_state_speed=self.v[j],
                actual_target_speed=self.v[j+1]))
            if p["reason"]:break
            v,a,mode=p["speed"],p["acceleration"],p["mode"]
            if transition is None and gear==0 and v>.05:
                gear=1
            hist=(hist+[(v,gear,t,b)])[-9:]
        return path
