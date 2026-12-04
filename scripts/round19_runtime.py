"""Dual receipt gate, followed by the existing synchronous per-frame CARLA executor."""
import importlib.util
import json
from pathlib import Path
from drivedna_offline.shadow.clock import seconds as perf_counter

from round19_archive import ROOT, deref, finish, link, protocol, receipt
from round19_replay import SOLVER_CODE, stop_route
from round19_solver import Controller, Observations, Preview
from drivedna_offline.simulation.common import digest, load_config, read_json


def gates(dynamics,numeric,solver):
    d=receipt(dynamics);n=receipt(numeric);s=receipt(solver,"solver")
    reasons=[]
    if d["kind"]!="confirmation" or not d.get("evaluation_complete"):
        reasons.append("missing_independent_R19_confirmation")
    if not d.get("selected") or d["status"]!="passed":
        reasons.append("dynamics_"+d["status"])
    flags=d.get("checks",{}).get(d.get("selected"),{})
    if not flags or not all(flags.values()):reasons.extend(["incomplete_full_domain"]+[k for k,v in flags.items() if not v])
    if not (n["kind"]=="numeric_confirmation" and n["status"]=="passed" and n.get("verified")
            and n.get("archive")==link(dynamics) and n.get("selection")==d.get("selected") and n.get("outcome")=="passed"
            and n.get("python")=="3.8.10" and n.get("gates")==d.get("checks")):
        reasons.append("missing_matching_native_confirmation")
    if not s.get("checks") or not all(s["checks"].values()) or s["status"]!="passed" or s["python"]!="3.8.10":
        reasons.extend(["solver_"+s["status"]]+[k for k,v in s["checks"].items() if not v])
    if not d.get("freeze") or s["freeze"]!=d["freeze"]:reasons.append("no_common_R19_freeze")
    if not reasons:
        from round19_dynamics import inputs, frozen_models
        f,_,_=frozen_models(deref(d["freeze"]))
        confirm=inputs(deref(d["capture"]),"confirmation",deref(d["freeze"]))
        dev=receipt(deref(f["development"]),"development",True)
        if (f["physics_sha256"]!=s["physics_sha256"] or f["physics_sha256"]!=d["physics_sha256"]
                or d["roles"]!=confirm["roles"] or f["selected"]!=d["selected"] or s["origins"]!=dev["capture"]):
            reasons.append("unbound_configuration_roles_or_physics")
        if f.get("model_family") == "round20_transitions":
            from round20_solver_data import solver_inputs
            if s["selected"] != "prefix" or not s.get("independent_capture"):
                reasons.append("missing_round20_solver_holdout")
            else:
                solver_cap = solver_inputs(deref(s["independent_capture"]), deref(d["freeze"]))
                if solver_cap["route_sha256"] != s["route_sha256"]:
                    reasons.append("unbound_solver_holdout_route")
    return reasons


def preflight(out,dynamics,numeric,solver):
    reasons=gates(dynamics,numeric,solver)
    return finish(out,"preflight","blocked" if reasons else "passed",SOLVER_CODE,reasons=reasons,
                dynamics=link(dynamics),numeric=link(numeric),solver=link(solver),applied_mpc_cycles=0,control_rpc=0)


def verified_applied(record,tol):
    return bool(record["status"]=="solved" and not record["deadline_miss"] and record["rpc_ok"]
                and record["observed_next"]==record["frame"]+1
                and max(abs(record["requested_t"]-record["actual_t"]),abs(record["requested_b"]-record["actual_b"]))<=tol)


def startup_decision(obs, settings, tolerance):
    """Release initialization brake only while the actor remains stationary."""
    dec = dict(frame=obs["frame"], status="fallback", throttle=0., brake=1.,
               reason="startup_readback_or_motion", predicted_speed_mps=None, comfort_override=True)
    if obs["v"] > settings["hold_enter_speed_mps"] or obs["t"] > tolerance:
        return dec
    change = settings["pedal_rate_per_second"] * settings["dt"]
    if obs["b"] - change <= settings["max_brake"]:
        return None
    return dict(dec, status="starting", reason="release_initial_brake",
                brake=max(0., obs["b"]-change), comfort_override=False)


def recorded_run(folder,freeze,solver,r,limits,model,route,seed):
    # Bind instance-local session/connector observers to a private copy of the original
    # executor. The original actor lifecycle, collision sensor, official lateral PID,
    # stop condition and metrics remain responsible for the run.
    from collect_round17 import MeasuredSession
    from drivedna_offline.simulation import runner
    from drivedna_offline.personal_driving.low_speed.state import state_decision
    cp=protocol();base=load_config(ROOT/limits["base_config"]);base["seed"]=seed
    original=read_json(ROOT/"configs/personal_driving.json");settings=original["mpc"]
    reference=r["routes"]["reference"];short=stop_route(route,cp["short"]["goal_station_m"])
    cap=base["scenarios"]["stop"]["cruise_speed_mps"];tol=cp["solver"]["readback_atol"]
    preview=Preview(short,reference["map_hash"],cap,settings,model.narx["delay_steps"])
    exposure=limits["round14_policy"]["pedal_exposure_s"]
    history=Observations(model,exposure)
    s=receipt(solver,"solver",True)
    ctl=Controller(freeze,model,settings,cp["solver"],preview,exposure)
    ctl.reserve=max(ctl.reserve,read_json(solver/"calibration.json")["reserve_ms"]*.001)
    package="drivedna_offline.personal_driving"
    spec=importlib.util.spec_from_file_location(package+"._r19_bound_executor",ROOT/"drivedna_offline/personal_driving/runtime.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    folder.mkdir(parents=True,exist_ok=False)
    attempts=[];completed=[]
    state=dict(vehicle=None,active=False,decision=None,awaiting=None,last_control=None,
               startup=s["selected"]=="prefix")
    journal=(folder/"command_receipts.jsonl").open("x",encoding="utf8")
    def log(stage,data):
        journal.write(json.dumps(dict(stage=stage,**data),allow_nan=False)+"\n");journal.flush()

    class Session(MeasuredSession):
        def initialize(self,map_name):
            world=super().initialize(map_name)
            if world.get_map().name!=reference["map"] or digest(world.get_map().to_opendrive())!=reference["map_hash"]:
                raise ValueError("Actual map differs from frozen route")
            settings_now=world.get_settings()
            if not settings_now.synchronous_mode or abs(settings_now.fixed_delta_seconds-settings["dt"])>1e-7:
                raise ValueError("One-tick synchrony or actual timestep mismatch")
            return world

        def track(self,actor):
            result=super().track(actor)
            if actor.type_id.startswith("vehicle."):
                vb=self.initialization["vehicle_binding"]
                if vb["type_id"]!=reference["vehicle"] or vb["physics_sha256"]!=r["physics_sha256"]:
                    raise ValueError("Actual spawned vehicle differs from released physics")
                state["vehicle"]=actor
            elif actor.type_id=="sensor.other.collision":state["active"]=True
            return result

        def tick(self):
            t=perf_counter();snap=super().tick();observed=perf_counter()
            if state["active"]:
                state.update(observed=observed,tick_ms=1000*(observed-t))
            return snap

    class Client:
        def __init__(self,client,carla):self.client=client;self.api=carla
        def __getattr__(self,key):return getattr(self.client,key)

        def apply_batch_sync(self,commands,do_tick):
            dec=state["decision"]
            is_control=len(commands)==1 and type(commands[0]).__name__=="ApplyVehicleControl"
            if dec is not None and not is_control and not all(type(cmd).__name__=="DestroyActor" for cmd in commands):
                raise ValueError("Unknown control command at publish boundary")
            if dec is None and state["active"] and is_control:
                raise ValueError("Control RPC has no decision for this snapshot")
            if dec is None or not is_control:
                return self.client.apply_batch_sync(commands,do_tick)
            if do_tick:raise ValueError("Only WorldSession may tick")
            state["decision"]=None
            control=state["last_control"]
            if control is None:raise ValueError("Control has no lateral tracking state")
            dispatch_guard=max(.001,max(ctl.latency))
            if dec["status"] in ("solved", "starting") and perf_counter()+dispatch_guard>=state["observed"]+settings["dt"]:
                dec.update(status="fallback",reason="publication_deadline",throttle=0.,brake=1.,comfort_override=True)
                control.throttle,control.brake=0.,1.
                commands=[self.api.command.ApplyVehicleControl(state["vehicle"].id,control)]
            requested_t,requested_b=float(control.throttle),float(control.brake)
            start=perf_counter()
            if dec["status"] in ("solved", "starting") and start-state["observed"]>=settings["dt"]:
                dec.update(status="fallback",reason="publication_deadline",throttle=0.,brake=1.,comfort_override=True)
                control.throttle,control.brake=0.,1.;requested_t,requested_b=0.,1.
                commands=[self.api.command.ApplyVehicleControl(state["vehicle"].id,control)]
                start=perf_counter()
            item=dict(frame=dec["frame"],status=dec["status"],reason=dec.get("reason"),requested_t=requested_t,
                      requested_b=requested_b,decision_ms=dec.get("decision_ms"),publication_ms=(start-state["observed"])*1000,
                      deadline_miss=(start-state["observed"])>settings["dt"],rpc_ok=False,observed_next=None,
                      actual_t=None,actual_b=None,applied_mpc=False)
            attempts.append(item)
            try:
                result=self.client.apply_batch_sync(commands,False)
                item["rpc_ms"]=(perf_counter()-start)*1000;item["rpc_ok"]=len(result)==1 and not result[0].error
            finally:log("command",item)
            state["awaiting"]=(dec,item)
            return result

    class Runner:
        def __getattr__(self,key):return getattr(runner,key)
        def connect(self,cfg):
            client,api,ver=runner.connect(cfg)
            if ver!=reference["versions"]:raise ValueError("CARLA client/server/version mismatch")
            return Client(client,api),api,ver

        def load_controller(self,cfg):
            original_factory=runner.load_controller(cfg)
            class Lateral:
                def __init__(self,*args,**kwargs):self.original=original_factory(*args,**kwargs)
                def run_step(self,*args):
                    state["last_control"]=self.original.run_step(*args)
                    return state["last_control"]
            return Lateral

        def observation(self,snap,vehicle,route,stations,initial,requested,target,command_frame):
            actual=vehicle.get_control()
            row=runner.observation(snap,vehicle,route,stations,initial,actual,target,command_frame)
            o=history.add(snap.frame,row["speed_mps"],int(actual.gear),actual.throttle,actual.brake,row["route_station_m"])
            state["o"]=o
            pending=state["awaiting"];state["awaiting"]=None
            if pending:
                dec,item=pending
                item.update(observed_next=snap.frame,actual_t=actual.throttle,actual_b=actual.brake,gear=actual.gear,
                            speed_mps=row["speed_mps"],station_m=row["route_station_m"],tick_ms=state["tick_ms"])
                item["applied_mpc"]=verified_applied(item,tol)
                if item["applied_mpc"]:
                    state["startup"]=False
                ctl.commit(dec,actual.throttle,actual.brake,snap.frame)
                completed.append(item);log("readback",item)
                if snap.frame!=dec["frame"]+1 or max(abs(item["requested_t"]-actual.throttle),
                                                       abs(item["requested_b"]-actual.brake))>tol:
                    raise RuntimeError("Command/readback mismatch")
            return row

    def decide(emergency,initial=False):
        dec = None
        if state["startup"] and not emergency and state["o"]["a"] is not None:
            dec = startup_decision(state["o"], settings, tol)
            if dec is not None:
                dec["decision_ms"] = 1000 * (perf_counter()-state["observed"])
        if dec is None:
            dec=ctl.decide(state["o"],state["observed"],s["selected"],emergency,initial)
            dec.update(predicted_speed_mps=None,comfort_override=dec["status"]!="solved")
        state["decision"]=dec
        return dec

    def initial_decision(speed,acceleration,*,emergency=False,initial=False):
        if state_decision(speed,acceleration,emergency=emergency,initial=initial) is not None:
            return decide(emergency,initial)
        return None

    class Facade:
        def step(self,speed,acceleration,remaining,caps,emergency=False):return decide(emergency)
        def track_applied(self,throttle,brake):pass  # acknowledgement comes from the next CARLA snapshot

    module.runner=Runner();module.WorldSession=Session;module.state_decision=initial_decision
    suite=dict(map=reference["map"],config=base,vehicle=reference["vehicle"],routes={"stop":short},
               software=runner.software_provenance(base),source_kind="carla_simulation")
    try:
        result=module.run_one(suite,dict(scenario="stop",run_id=folder.name),folder,
               dict(freeze=str(freeze),selected=r["selected"]),dict(mpc=settings,carla_gate=original["carla_gate"]),
               controller_factory=lambda *_:Facade(),preview_provider=lambda *_:None)
    finally:
        ctl.close();journal.close()
    count=sum(e["applied_mpc"] for e in completed)
    ok=(result["status"]=="passed" and count>0 and len(completed)==len(attempts) and
        all(e["rpc_ok"] and not e["deadline_miss"] and e["status"]!="fallback" for e in attempts) and
        any(e["speed_mps"]>base["scenarios"]["stop"]["stopped_speed_mps"] for e in completed) and
        result["metrics"].get("stopped_hold_s",0)>=base["scenarios"]["stop"]["stop_hold_seconds"]-1e-6)
    return dict(status="passed" if ok else "failed",original_status=result["status"],metrics=result["metrics"],
                end_reason=result["end_reason"],applied_mpc_cycles=count,control_rpc=len(attempts),
                deadline_violations=sum(e["deadline_miss"] for e in attempts),
                fallback=sum(e["status"]=="fallback" for e in attempts),holding=sum(e["status"]=="holding" for e in attempts),
                initialization=sum(e["status"] in ("waiting", "starting") for e in attempts),cleanup=result["cleanup"])


def run_short(out,preflight):
    p=receipt(preflight,"preflight")
    args=[deref(p[k]) for k in ("dynamics","numeric","solver")]
    reasons=gates(*args)
    if p["status"]!="passed" or reasons:
        return finish(out,"closed_loop","not_executed",SOLVER_CODE,reasons=reasons or p["reasons"],
                      preflight=link(preflight),actual_runs=0,applied_mpc_cycles=0,control_rpc=0,fallback=None,
                      deadline_violations=None,collisions=None,stop_error_m=None,independent="not_executed")
    from round19_dynamics import frozen_models
    from drivedna_offline.simulation.session import TickLease
    d=receipt(args[0],"confirmation",True);freeze=deref(d["freeze"])
    r,limits,models=frozen_models(freeze);settings=load_config(ROOT/limits["base_config"])
    results={};seeds=protocol()["short"]
    with TickLease(settings["host"],settings["port"]):
        for name in ("short","independent"):
            if gates(*args):raise ValueError("Receipt binding changed before control")
            results[name]=recorded_run(out/name,freeze,args[2],r,limits,models[r["selected"]],r["routes"][name],
                                       seeds["seed" if name=="short" else "independent_seed"])
            if results[name]["status"]!="passed":break
    return finish(out,"closed_loop","passed" if len(results)==2 and all(v["status"]=="passed" for v in results.values()) else "failed",
                  SOLVER_CODE,preflight=link(preflight),results=results,actual_runs=sum(x["metrics"].get("sample_count",0)>0 for x in results.values()),
                  applied_mpc_cycles=sum(x["applied_mpc_cycles"] for x in results.values()),independent=results.get("independent",{}).get("status","not_executed"))
