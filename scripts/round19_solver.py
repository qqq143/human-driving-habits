"""Same snapshot history, route preview, bounded search and publish checks for replay and CARLA.
The optimization worker has no CARLA handle. Only its parent can issue a decision.
"""
from collections import deque
from multiprocessing import get_context
from typing import NamedTuple
from drivedna_offline.shadow.clock import seconds as perf_counter

import numpy as np
from scipy.optimize import minimize

from round19_history import predict
from drivedna_offline.personal_driving.extensions.hybrid import regime
from drivedna_offline.personal_driving.low_speed.integration import map_preview, measured_horizon_caps
from drivedna_offline.simulation.geometry import route_stations


def clock_step(old, idle, past_t, t, b, dt):
    if t>.01 and b<=.01:
        return ((old[0]+1,old[1],old[2]) if old[0] else (1,dt*float(np.sum(past_t)),idle)),0
    return (0,0.,0),idle+1 if b<=.01 else 0


class Observations:
    def __init__(self, model, exposure):
        self.model=model
        self.dt=model.narx["dt"]
        self.past=deque(maxlen=round(exposure/self.dt))
        self.recent=deque(maxlen=9)
        self.clock=(0,0.,0);self.idle=0;self.mode=None;self.frame=None

    def add(self, frame, speed, gear, t, b, station):
        if (not all(np.isfinite(x) for x in (speed,gear,t,b,station)) or speed<0 or
                not (0<=t<=1 and 0<=b<=1) or t*b>1e-9 or gear<0 or
                (self.frame is not None and frame!=self.frame+1)):
            raise ValueError("Invalid or noncontiguous actual snapshot")
        prev=self.recent[-1][0] if self.recent else None
        if len(self.recent)>=2:
            self.mode=regime(prev,t,b,self.mode,self.model.narx["hysteresis_mps"])
        self.clock,self.idle=clock_step(self.clock,self.idle,list(self.past),t,b,self.dt)
        self.past.append(t);self.recent.append((speed,gear,t,b));self.frame=frame
        return dict(frame=frame,v=speed,a=None if prev is None else (speed-prev)/self.dt,gear=gear,
                    t=t,b=b,station=station,mode=self.mode,clock=self.clock,idle=self.idle,
                    past=tuple(self.past),hist=tuple(self.recent))


class Preview:
    def __init__(self, route, map_hash, cruise, settings, delay):
        self.goal=route["goal_station_m"];self.map_hash=map_hash;self.c=settings;self.delay=delay
        self.env=map_preview(route,route_stations(route["points"]),cruise,map_hash,settings["deceleration_mps2"],settings["jerk_mps3"])

    def at(self,o):
        c=self.c
        return np.asarray(measured_horizon_caps(self.env,o["station"],o["v"],o["a"],c["dt"],c["horizon"],
                        self.delay,self.map_hash,c["acceleration_mps2"],c["deceleration_mps2"])),self.goal-o["station"]


def precheck(o,caps,rem,c,holding=False):
    v,a=o["v"],o["a"];dt=c["dt"]
    if not np.isfinite([v,a,rem]).all() or v<0 or len(caps)!=c["horizon"] or not np.isfinite(caps).all() or min(caps)<0:
        return "invalid_snapshot",None
    if (rem<=1 and v<=c["hold_enter_speed_mps"]) or (holding and rem<=1.5 and v<=c["hold_exit_speed_mps"]):
        return "stationary_hold",None
    if v*v/(2*c["emergency_deceleration_mps2"])+c["stop_buffer_m"]>=rem:
        return "emergency_stopping_reserve",None
    prev=o["t"]-o["b"];du=c["pedal_rate_per_second"]*dt
    cases=(("pedal_and_slew",max(-c["max_brake"]-(prev+du),(prev-du)-c["max_throttle"])),
           ("acceleration_and_jerk",max(a-c["jerk_mps3"]*dt-c["acceleration_mps2"],
                                        -c["deceleration_mps2"]-(a+c["jerk_mps3"]*dt))),
           ("first_step_speed_cap",v-c["deceleration_mps2"]*dt-caps[0]))
    for label,gap in cases:
        if gap>c["constraint_tolerance"]:return label,float(gap)
    return None,None


class RolloutState(NamedTuple):
    v: float
    a: float
    gear: int
    mode: str
    clock: tuple
    idle: int
    hist: tuple
    past: tuple
    t: float
    b: float
    station: float
    transition: object


def rollout_origin(model, o):
    transition = model.initial_state(o["hist"]) if hasattr(model, "initial_state") else None
    lookback = o["lookback"]
    past = tuple(o["past"])[-lookback:] if lookback else ()
    return RolloutState(o["v"], o["a"], o["gear"], o["mode"], o["clock"], o["idle"], tuple(o["hist"]),
                        past, o["t"], o["b"], 0., transition)


def rollout_step(model, state, pedal, dt, lookback, j):
    t, b = max(0., pedal), max(0., -pedal)
    s = state
    clock, idle = clock_step(s.clock, s.idle, s.past, t, b, dt)
    args = (s.v, s.a, t, b, s.t, s.b, s.mode, s.gear, clock, True)
    transition = s.transition
    if transition is None:
        p = predict(model, s.hist, *args)
    else:
        p, transition = model.advance(transition, *args)
    if p["reason"]:
        raise ValueError("%s:%s:step%d" % (p["reason"], p["outside"], j))
    v, a = p["speed"], p["acceleration"]
    if not np.isfinite([v, a]).all() or v < 0:
        raise ValueError("nonphysical:step%d" % j)
    station = s.station + .5 * (s.v + v) * dt
    gear = 1 if transition is None and s.gear == 0 and v > .05 else s.gear
    next_state = RolloutState(v, a, gear, p["mode"], clock, idle, (s.hist + ((v, gear, t, b),))[-9:],
                              (s.past + (t,))[-lookback:] if lookback else (), t, b, station, transition)
    return next_state, (station, v, a, (a-s.a)/dt)


def trajectory(model, o, u, c):
    state = rollout_origin(model, o)
    rows = []
    for j, pedal in enumerate(u, 1):
        state, row = rollout_step(model, state, pedal, c["dt"], o["lookback"], j)
        rows.append(row)
    return np.array(rows).T


def evaluate(model,o,u,c):
    u=np.asarray(u,dtype=float)
    if u.shape!=(c["horizon"],) or not np.isfinite(u).all():raise ValueError("invalid_plan")
    s,v,a,j=trajectory(model,o,u,c)
    caps=o["caps"];du=np.diff(np.r_[o["t"]-o["b"],u]);d=c["deceleration_mps2"];jr=c["jerk_mps3"]
    reserve=v*v/(2*d)+v*(d/jr+model.narx["delay_steps"]*c["dt"])+c["stop_buffer_m"]
    m=dict(speed=v,cap=caps-v,acceleration=c["acceleration_mps2"]-a,deceleration=a+d,
           jerk_up=jr-j,jerk_down=jr+j,slew_up=c["pedal_rate_per_second"]*c["dt"]-du,
           slew_down=c["pedal_rate_per_second"]*c["dt"]+du,stop_reserve=o["remaining"]-s-reserve,
           throttle=c["max_throttle"]-u,brake=c["max_brake"]+u)
    cost=float(c["speed_weight"]*sum((v-caps)**2)+c["acceleration_weight"]*sum(a*a)+
               c["jerk_weight"]*sum(j*j)+c["pedal_weight"]*sum(u*u))
    margins={k:float(min(vals)) for k,vals in m.items()}
    return cost,np.concatenate(list(m.values())),margins


def validate(model,o,u,c):
    # SLSQP bound constraints on the decision variables apply to bounded
    # proposals as well. Numerical tolerances on rollouts cannot enlarge them.
    values=np.asarray(u,dtype=float)
    if np.any(values < -c["max_brake"]) or np.any(values > c["max_throttle"]):
        return None,"actuator_bound"
    try:
        value,_,m=evaluate(model,o,u,c)
    except (ValueError,FloatingPointError) as e:
        return None,str(e)
    minimum=min(m.values())
    if not np.isfinite(list(m.values())+[value]).all() or minimum < -c["constraint_tolerance"]:
        return None,"constraint:"+min(m,key=m.get)
    return dict(u=list(map(float,u)),cost=value,margins=m,violation=max(0.,-minimum)),None


def ramp(o,c,target):
    n=c["horizon"];start=o["t"]-o["b"]
    inc=c["pedal_rate_per_second"]*c["dt"]*np.arange(1,n+1)
    return start+np.clip(target-start,-inc,inc)


class StopSearch(Exception):
    pass


def prefix_search(model, c, o, targets, warm, expires, consider):
    """Expand a small set of feasible prefixes and offer complete plans only."""
    paths = [(0., (), rollout_origin(model, o))]
    delta = c["pedal_rate_per_second"] * c["dt"]
    d, jerk = c["deceleration_mps2"], c["jerk_mps3"]
    reserve_time = d / jerk + model.narx["delay_steps"] * c["dt"]
    tol = c["constraint_tolerance"]
    stats = dict(prefix_steps=0, prefix_trials=0, first_prefix_rejection=None)
    for i, cap in enumerate(o["caps"], 1):
        next_paths = []
        for score, plan, state in paths:
            previous = state.t-state.b
            lo, hi = max(-c["max_brake"], previous-delta), min(c["max_throttle"], previous+delta)
            if lo > hi:
                continue
            choices = [lo, hi, previous, 0., previous-delta/2, previous+delta/2, *targets]
            if warm is not None:
                choices.append(warm[min(i, len(warm)-1)])
            for pedal in sorted(set(min(hi, max(lo, p)) for p in choices)):
                if perf_counter() >= expires:
                    return stats
                stats["prefix_trials"] += 1
                try:
                    new, (station, v, a, j) = rollout_step(model, state, pedal, c["dt"], o["lookback"], i)
                    violations = {"cap": v-cap, "acceleration": a-c["acceleration_mps2"],
                                  "deceleration": -d-a, "jerk": abs(j)-jerk,
                                  "stop_reserve": station+v*v/(2*d)+v*reserve_time+c["stop_buffer_m"]-o["remaining"]}
                    constraint = max(violations, key=violations.get)
                    if violations[constraint] > tol:
                        raise ValueError("constraint:%s:step%d" % (constraint, i))
                except (ValueError, FloatingPointError) as exc:
                    if stats["first_prefix_rejection"] is None:
                        stats["first_prefix_rejection"] = str(exc)
                    continue
                stats["prefix_steps"] = i
                cost = (score+c["speed_weight"]*(v-cap)**2+c["acceleration_weight"]*a*a+
                        c["jerk_weight"]*j*j+c["pedal_weight"]*pedal*pedal)
                command = plan + (pedal,)
                if i == c["horizon"]:
                    consider(np.asarray(command))
                else:
                    next_paths.append((cost, command, new))
        if not next_paths:
            break
        paths = sorted(next_paths, key=lambda p: (p[0], p[1]))[:4]
    return stats


def search(model,c,o,algorithm,targets,warm,expires,offer):
    checked=0;invalid=0;best=None;bad={};prefix={}
    def consider(u):
        nonlocal best,checked,invalid
        if perf_counter()>=expires:raise StopSearch
        checked+=1
        try:
            cost,slack,_=evaluate(model,o,u,c)
            within_bounds=np.all(u>=-c["max_brake"]) and np.all(u<=c["max_throttle"])
            if within_bounds and min(slack)>=-c["constraint_tolerance"] and (best is None or cost<best-1e-10):
                best=cost;offer(list(map(float,u)),cost)
            return cost,slack
        except (ValueError,FloatingPointError) as exc:
            invalid+=1;reason=str(exc);bad[reason]=bad.get(reason,0)+1
            return 1e8+float(np.dot(u,u)),np.full(11*c["horizon"],-1e3)
    try:
        start=ramp(o,c,o["t"]-o["b"])
        if warm is not None:
            start=np.r_[warm[1:],warm[-1]]
            consider(start)
        consider(ramp(o,c,o["t"]-o["b"]))
        if algorithm=="slsqp":
            cached=[None,None]
            def both(u):
                if perf_counter()>=expires:raise StopSearch
                if cached[0] is None or not np.array_equal(cached[0],u):
                    cached[:]=[np.array(u),consider(u)]
                return cached[1]
            minimize(lambda u:both(u)[0],start,method="SLSQP",
                     bounds=[(-c["max_brake"],c["max_throttle"])]*c["horizon"],
                     constraints={"type":"ineq","fun":lambda u:both(u)[1]},
                     options=dict(maxiter=c["max_iterations"],ftol=c["solver_tolerance"]))
        elif algorithm=="prefix":
            prefix=prefix_search(model,c,o,targets,warm,expires,consider)
            for target in targets:consider(ramp(o,c,target))
        else:
            for target in targets:consider(ramp(o,c,target))
    except StopSearch:
        pass
    return dict(trials=checked,domain_rejections=invalid,domain_failures=bad,**prefix)


def worker(pipe,frozen,c,targets):
    from round19_replay import load_model
    model=load_model(frozen)[1]
    pipe.send(("ready",0,perf_counter()))
    try:
        while True:
            req=pipe.recv()
            if req is None:break
            cycle,action,args=req
            if action=="ping":
                pipe.send(("pong",cycle,perf_counter()));continue
            o,algo,warm,end=args
            def offer(u,cost):pipe.send(("offer",cycle,(u,cost)))
            try:
                stats=search(model,c,o,algo,targets,warm,end,offer)
            except Exception as exc:
                stats={"worker_error":str(exc)}
            pipe.send(("done",cycle,stats))
    except (EOFError,BrokenPipeError):
        pass
    finally:
        pipe.close()


class Controller:
    def __init__(self,frozen,model,c,cfg,preview,exposure):
        self.model,self.c,self.policy,self.preview=model,c,cfg,preview
        self.lookback=round(exposure/c["dt"]);self.cycle=0;self.busy=None;self.warm=None;self.last=None
        self.holding=False;self.reserve=cfg["minimum_publication_reserve_ms"]/1000.
        ctx=get_context("spawn");self.pipe,child=ctx.Pipe()
        self.process=ctx.Process(target=worker,args=(child,frozen,c,cfg["bank_targets"]),daemon=True)
        self.process.start();child.close()
        if not self.pipe.poll(60) or self.pipe.recv()[0]!="ready":
            self.close();raise RuntimeError("MPC worker failed to initialize")
        self.latency=[]
        for i in range(8):
            a=perf_counter();self.pipe.send((-1,"ping",None));_,_,remote=self.pipe.recv();b=perf_counter()
            if not a-.0001<=remote<=b+.0001:self.close();raise RuntimeError("Monotonic clocks disagree")
            self.latency.append(b-a)

    def close(self):
        try:
            if self.process.is_alive():self.pipe.send(None)
        except (BrokenPipeError,EOFError,OSError):
            pass
        self.process.join(.2)
        if self.process.is_alive():self.process.terminate();self.process.join(2)
        self.pipe.close()

    def calibrate(self,o):
        q=self.context(o);u=ramp(q,self.c,q["t"]-q["b"]);times=[]
        for _ in range(12):
            a=perf_counter();validate(self.model,q,u,self.c);times.append(perf_counter()-a)
        self.reserve=max(self.reserve,self.policy["reserve_multiplier"]*(max(times)+max(self.latency)))
        return dict(ipc_ms=[x*1000 for x in self.latency],recheck_ms=[x*1000 for x in times],reserve_ms=self.reserve*1000)

    def context(self,o):
        caps,rem=self.preview.at(o)
        return dict(o,caps=caps,remaining=rem,lookback=self.lookback)

    def drain(self):
        while self.pipe.poll(0):
            what,cycle,_=self.pipe.recv()
            if what=="done" and cycle==self.busy:self.busy=None

    def commit(self,decision,actual_t,actual_b,next_frame,offline=False):
        match=max(abs(actual_t-decision["throttle"]),abs(actual_b-decision["brake"]))<=self.policy["readback_atol"]
        ok=decision["status"]=="solved" and next_frame==decision["frame"]+1 and not decision["deadline_miss"]
        # Offline preceding controls are from a different policy; a shifted plan is only a
        # proposal. It is checked anew against actual readback and the new snapshot.
        self.warm=decision.get("plan") if ok and (offline or match) else None
        self.last=next_frame if self.warm is not None else None
        return bool(ok and match and not offline)

    def decide(self,o,started,algorithm,emergency=False,initial=False):
        c=self.c;end=started+c["dt"];self.cycle+=1;cycle=self.cycle
        usewarm=self.warm if self.last==o["frame"] else None
        answer=dict(frame=o["frame"],cycle=cycle,status="fallback",reason=None,throttle=0.,brake=1.,plan=None,
                    warm_available=usewarm is not None,publication_violation=None,cost=None,first_bad=None,offers=0)
        def done():
            answer["decision_ms"]=(perf_counter()-started)*1000
            answer["deadline_miss"]=answer["decision_ms"]>1000*c["dt"]
            if answer["deadline_miss"] and answer["status"]=="solved":
                answer.update(status="fallback",reason="decision_deadline",throttle=0.,brake=1.,plan=None)
            return answer
        if emergency or o["a"] is None:
            answer.update(reason="emergency_priority" if emergency else "awaiting_initial_state",
                          status="fallback" if emergency or not initial else "waiting")
            return done()
        try:q=self.context(o)
        except ValueError as exc:
            answer["reason"]=str(exc);return done()
        why,delta=precheck(q,q["caps"],q["remaining"],c,self.holding)
        self.holding=why=="stationary_hold"
        if why:
            answer.update(reason=why,status="holding" if self.holding else "fallback",infeasibility_gap=delta)
            return done()
        self.drain()
        cutoff=end-self.reserve
        if self.busy is not None or perf_counter()>=cutoff:
            answer["reason"]="worker_busy" if self.busy is not None else "insufficient_decision_budget"
            return done()
        self.pipe.send((cycle,"solve",(q,algorithm,usewarm,cutoff-.003)))
        self.busy=cycle;plan=None
        while perf_counter()<cutoff:
            if self.pipe.poll(0):
                what,who,value=self.pipe.recv()
                if who!=cycle:continue
                if what=="offer":
                    answer["offers"]+=1;plan=value[0]
                elif what=="done":
                    self.busy=None;answer.update(value);break
            else:
                # Windows timed Pipe.poll can wake one scheduler quantum late.
                # A short relinquish keeps the outer deadline independent of the worker.
                from time import sleep
                sleep(0)
        if plan is None:
            answer["reason"]="no_verified_incumbent";return done()
        if perf_counter()+self.reserve*.5>=end:
            answer["reason"]="insufficient_publish_budget";return done()
        verified,why=validate(self.model,q,plan,c)
        if verified is None:
            answer["reason"]="postcheck:"+str(why);return done()
        if perf_counter()>=end:
            answer["reason"]="postcheck_deadline";return done()
        u=verified["u"][0]
        answer.update(status="solved",reason=None,plan=verified["u"],throttle=max(0.,u),brake=max(0.,-u),
                      cost=verified["cost"],publication_violation=verified["violation"],margins=verified["margins"])
        return done()
