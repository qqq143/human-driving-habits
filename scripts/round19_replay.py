"""Native paired MPC replay; feasible origins require an independently checked full witness."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from time import sleep

import numpy as np

from round19_archive import CONTROL, ROOT, checked, finish, link, protocol, table
from round18_archive import RAW
from round18_models import load_snapshot
from round19_history import HistoryResponse, samples
from drivedna_offline.shadow.clock import seconds as perf_counter
from round19_solver import Controller, Observations, Preview, precheck, ramp, search
from drivedna_offline.simulation.common import read_json, write_json

SOLVER_CODE = CONTROL + ["scripts/round19.py", "scripts/round19_history.py", "scripts/round19_dynamics.py",
                         "scripts/round20.py", "scripts/round20_transition.py", "scripts/round20_solver_data.py",
                         "drivedna_offline/shadow/clock.py",
                         "drivedna_offline/personal_driving/runtime.py", "drivedna_offline/simulation/runner.py",
                         "drivedna_offline/simulation/geometry.py", "drivedna_offline/simulation/metrics.py",
                         "drivedna_offline/simulation/logging.py", "scripts/collect_round17.py"]

def load_model(folder):
    c=protocol()
    if Path(folder).resolve()==(ROOT/c["parent"]).resolve():
        snap,cfg,limits,_,model=load_snapshot(folder)
        return snap,model,limits,cfg
    from round19_dynamics import frozen_models
    r,limits,models=frozen_models(folder)
    _,cfg,_,_,_=load_snapshot(ROOT/c["parent"])
    return r,models[r["selected"]],limits,cfg


def stop_route(route,goal):
    from drivedna_offline.simulation.geometry import route_stations
    pts=route["points"];s=route_stations(pts)
    if not 0<goal<=s[-1]:raise ValueError("Invalid bound stop station")
    end=next(i for i in range(1,len(s)) if s[i]>=goal)
    left,right=pts[end-1],pts[end];ratio=(goal-s[end-1])/(s[end]-s[end-1])
    last=dict(right)
    for k in ("x","y","z","s","pitch_deg","roll_deg"):
        if k in last:last[k]=left[k]+ratio*(right[k]-left[k])
    last["yaw_deg"]=left["yaw_deg"]+ratio*((right["yaw_deg"]-left["yaw_deg"]+180.)%360.-180.)
    return dict(route,scenario="stop",points=pts[:end]+[last],goal_station_m=goal,length_m=goal)


def snapshots(row,model,look):
    frames,motion=samples(row)
    raw=RAW/row["raw"]/"runs"/row["id"]
    with (raw/"steps.csv").open(newline="",encoding="utf8") as f:station=[float(r["route_station_m"]) for r in csv.DictReader(f)]
    h=Observations(model,look)
    return [h.add(int(frame),*p,s+row.get("route_offset_m",0.)) for frame,p,s in zip(frames,motion,station)]


def select_origins(snapshots,modes,original):
    result=[]
    for mode in modes:
        ids=[i for i in range(2,len(snapshots)-1) if snapshots[i]["mode"]==mode]
        if not ids:raise ValueError("No registered origin for "+mode)
        select=(ids[0],ids[len(ids)//2]) if original else (ids[len(ids)//2],)
        result.extend((i,mode) for i in select)
    return sorted(result)


def independent_check(model,o,u,c):
    """Original model integrator and scalar inequalities, independent of publication residuals."""
    from replay_round18_mpc import RecordedStateSolver
    u=np.asarray(u,float)
    if u.shape!=(c["horizon"],) or not np.isfinite(u).all():return False,"invalid_plan",None
    if np.any(u < -c["max_brake"]) or np.any(u > c["max_throttle"]):return False,"actuator_bound",None
    if isinstance(model,HistoryResponse):
        # Reconstruct the proposed causal path from the native model, one origin at a time.
        from round19_solver import trajectory
        try:s,v,a,j=trajectory(model,o,u,c)
        except ValueError as e:return False,str(e),None
    else:
        state=(o["gear"],o["mode"],o["clock"],o["idle"],[(t,0.) for t in o["past"][:-1]]+[(o["t"],o["b"])])
        adapter=RecordedStateSolver(model,c,state,o["lookback"]*c["dt"])
        try:s,v,a,j=adapter.rollout(u,o["v"],o["a"])
        except ValueError as e:return False,str(e),None
    dt=c["dt"];d=c["deceleration_mps2"];jr=c["jerk_mps3"];prev=o["t"]-o["b"]
    residual=0.;first=None
    for i,cmd in enumerate(u):
        vv,aa,jj=v[i],a[i],j[i]
        reserve=vv*vv/(2*d)+vv*(d/jr+model.narx["delay_steps"]*dt)+c["stop_buffer_m"]
        violations={"negative_speed":-vv,"speed_cap":vv-o["caps"][i],"acceleration":aa-c["acceleration_mps2"],
                    "deceleration":-d-aa,"jerk":abs(jj)-jr,"slew":abs(cmd-prev)-c["pedal_rate_per_second"]*dt,
                    "throttle":cmd-c["max_throttle"],"brake":-c["max_brake"]-cmd,"stop_reserve":s[i]+reserve-o["remaining"]}
        worst=max(violations,key=violations.get);r=violations[worst]
        if first is None and r>c["constraint_tolerance"]:first="%s:step%d"%(worst,i+1)
        if not np.isfinite([vv,aa,jj,r]).all() or vv<0:return False,"nonphysical",None
        residual=max(residual,r);prev=cmd
    return residual<=c["constraint_tolerance"],first,float(residual)


def witness(driver,o,c,targets,prefix=False,observed=None):
    q=driver.context(o);why,gap=precheck(q,q["caps"],q["remaining"],c)
    if why:return dict(feasibility="analytically_infeasible" if why in ("pedal_and_slew","acceleration_and_jerk","first_step_speed_cap") else "protective",
                       proof=why,gap=gap,sequence=None,residual=None)
    rejected=[]
    if observed is not None:
        ok,why,err=independent_check(driver.model,q,observed,c)
        if ok:
            return dict(feasibility="witnessed",proof="recorded_sequence_independently_checked",
                        gap=None,sequence=list(observed),residual=err)
        rejected.append(dict(source="recorded_sequence",reason=why,peak_residual=err))
    for target in [o["t"]-o["b"]]+targets:
        u=ramp(o,c,target)
        ok,why,err=independent_check(driver.model,q,u,c)
        if ok:return dict(feasibility="witnessed",proof="independent_24_step_sequence",gap=None,sequence=u.tolist(),residual=err,
                          rejected=rejected)
        rejected.append(dict(target=target,reason=why,peak_residual=err))
    if prefix:
        plans=[]
        search(driver.model,c,q,"prefix",targets,None,perf_counter()+1.,lambda u,_:plans.append(u))
        for plan in plans:
            ok,why,err=independent_check(driver.model,q,plan,c)
            if ok:
                return dict(feasibility="witnessed",proof="prefix_sequence_independently_checked",
                            gap=None,sequence=plan,residual=err,rejected=rejected)
            rejected.append(dict(source="prefix",reason=why,peak_residual=err))
    return dict(feasibility="unknown",proof="finite_witness_bank_exhausted",gap=None,sequence=None,residual=None,rejected=rejected)


def timed_snapshot(driver,entries,i,look,algorithm):
    # History through the preceding frame is available between cycles. Start
    # the timer at current raw observation availability and ingest it inside it.
    prev=entries[i-1];raw=entries[i]
    h=Observations(driver.model,look)
    h.recent.extend(prev["hist"]);h.past.extend(prev["past"])
    h.frame=prev["frame"];h.mode=prev["mode"];h.clock=prev["clock"];h.idle=prev["idle"]
    start=perf_counter()
    current=h.add(raw["frame"],raw["v"],raw["gear"],raw["t"],raw["b"],raw["station"])
    ready=perf_counter()
    decision=driver.decide(current,start,algorithm)
    decision["ingest_ms"]=(ready-start)*1000
    return decision,start


def settle(driver):
    # Between independent recorded origins only. No late result is a publishable plan.
    limit=perf_counter()+3.
    while driver.busy is not None and perf_counter()<limit:
        driver.drain();sleep(.001)
    if driver.busy is not None:raise RuntimeError("Isolated worker unresponsive between origins")
    driver.warm=None;driver.last=None;driver.holding=False


def replay(out, freeze, origins=None, independent=None):
    if sys.version_info[:3]!=(3,8,10):raise ValueError("Native CARLA Python 3.8.10 required")
    from round19_dynamics import inputs
    c=protocol();parent,model,limits,old_cfg=load_model(freeze)
    settings=read_json(ROOT/"configs/personal_driving.json")["mpc"];policy=c["solver"]
    ref=read_json(ROOT/c["parent"]/"freeze.json")["reference"];look=limits["round14_policy"]["pedal_exposure_s"]
    cap=read_json(ROOT/limits["base_config"])["scenarios"]["stop"]["cruise_speed_mps"]
    full=Preview(ref["route"],ref["map_hash"],cap,settings,model.narx["delay_steps"])
    short=stop_route(ref["route"],c["short"]["goal_station_m"])
    short_preview=Preview(short,ref["map_hash"],cap,settings,model.narx["delay_steps"])
    old=read_json(ROOT/c["parent"]/"freeze.json")
    historical=next(r for r in old["development"] if r["id"]==old_cfg["solver_replay"]["run"])
    historical_snaps=snapshots(historical,model,look)
    old_indices=select_origins(historical_snaps,policy["normal_modes"],True)
    if [historical_snaps[i]["frame"] for i,_ in old_indices]!=[6805,6844,6864,6983,6990,7016,7048,7130,7235,7356]:
        raise ValueError("Different historical origin cohort")
    if origins is None:
        if Path(freeze).resolve()!=(ROOT/c["parent"]).resolve():
            r=read_json(Path(freeze)/"manifest.json");d=read_json(Path(r["development"]["path"])/"manifest.json")
            origins=Path(d["capture"]["path"])
        else:
            from round19_archive import receipt
            approved=[]
            for q in out.parent.glob("collect_development_*"):
                try:rc=receipt(q,"capture",True)
                except ValueError:continue
                if rc["purpose"]=="development":approved.append(q)
            if len(approved)!=1:raise ValueError("Specify one preregistered --origins acquisition")
            origins=approved[0]
    cohort=inputs(origins,"development")
    holdouts=[r for r in cohort["roles"] if r["role"]=="solver_holdout"]
    prefix=Path(out).resolve().parents[1].name=="round20"
    fresh=[]
    if independent is not None:
        from round20_solver_data import solver_inputs
        fresh=solver_inputs(independent,freeze)["roles"]
    driver=Controller(freeze,model,settings,policy,full,look)
    rows=[]; witnesses=[]; timing=[]; terminal=[];selected=None
    def comparison(run,snaps,indices,group,algos):
        for i,mode in indices:
            obs=snaps[i]
            subsequent=snaps[i+1:i+1+settings["horizon"]]
            observed=[s["t"]-s["b"] for s in subsequent] if prefix and len(subsequent)==settings["horizon"] else None
            proof=witness(driver,obs,settings,policy["witness_targets"],prefix,observed)
            witnesses.append(dict(group=group,run=run,frame=obs["frame"],mode=mode,**proof))
            for algo in algos:
                for restart in ("cold","warm"):
                    settle(driver)
                    primed=None
                    if restart=="warm":
                        primed,start=timed_snapshot(driver,snaps,i-1,look,algo)
                        driver.commit(primed,obs["t"],obs["b"],obs["frame"],offline=True)
                        while perf_counter()<start+settings["dt"]:sleep(0)
                    dec,_=timed_snapshot(driver,snaps,i,look,algo)
                    record=dict(group=group,run=run,frame=obs["frame"],mode=mode,algorithm=algo,startup=restart,
                         feasibility=proof["feasibility"],proof=proof["proof"],v=obs["v"],a=obs["a"],
                         actual_t=obs["t"],actual_b=obs["b"],previous_cycle_status=primed["status"] if primed else None,
                         applied_to_vehicle=False,rpc_ms=None,tick_ms=None,**{k:v for k,v in dec.items() if k!="frame"})
                    ok=None
                    if dec["status"]=="solved":
                        ok,why,res=independent_check(model,driver.context(obs),dec["plan"],settings)
                        record.update(publication_verified=ok,audit_reason=why,audit_violation=res)
                    rows.append(record)
    try:
        calibration=driver.calibrate(historical_snaps[old_indices[-1][0]])
        write_json(out/"calibration.json",calibration)
        if prefix:
            selected="prefix"
            comparison(historical["id"],historical_snaps,old_indices,"historical",[selected])
        else:
            comparison(historical["id"],historical_snaps,old_indices,"historical",["slsqp"])
            selected="bounded" if any(r["status"]!="solved" for r in rows if r["feasibility"] not in ("protective","analytically_infeasible")) else "slsqp"
            if selected=="bounded":comparison(historical["id"],historical_snaps,old_indices,"historical",["bounded"])
        write_json(out/"algorithm_before_independent.json",dict(selected=selected,settings=settings,policy=policy,
                   holdout_plans=[p for p in c["plans"] if p["role"]=="solver_holdout"],freeze=link(freeze,"freeze.json" if "selected" not in parent or parent.get("schema")=="round18-freeze-v1" else "manifest.json")))
        driver.preview=short_preview
        for r in holdouts:
            snaps=snapshots(r,model,look);indices=select_origins(snaps,policy["normal_modes"],False)
            comparison(r["id"],snaps,indices,"round19_regression" if prefix else "independent",[selected])
            if not prefix:
                terminal.append(dict(run=r["id"],goal_m=short["goal_station_m"],max_station_m=max(x["station"] for x in snaps),
                         observed_terminal_hold=any(x["v"]<=settings["hold_enter_speed_mps"] and abs(short["goal_station_m"]-x["station"])<=1 for x in snaps)))
        for r in fresh:
            snaps=snapshots(r,model,look)
            is_approach=r["plan"]["start_station_m"] is not None
            pool={mode:[i for i in range(2,len(snaps)-1) if snaps[i]["mode"]==mode]
                  for mode in policy["normal_modes"]}
            indices=[(ids[len(ids)//2],mode) for mode,ids in pool.items() if ids and not is_approach]
            goal=short["goal_station_m"]
            approach=next((i for i in range(2,len(snaps)-1) if 0 < goal-snaps[i]["station"] <= 5.
                           and snaps[i]["v"] > settings["hold_exit_speed_mps"] and snaps[i]["b"] > .01),None)
            if is_approach and approach is not None:
                indices.append((approach,"near_stop"))
            comparison(r["id"],snaps,indices,"independent",[selected])
            terminal.append(dict(run=r["id"],goal_m=goal,max_station_m=max(x["station"] for x in snaps),
                        all_planned_origins_found=bool(indices) and (is_approach or len(indices)==len(pool)),
                        observed_terminal_hold=any(x["v"]<=settings["hold_enter_speed_mps"]
                            and abs(goal-x["station"])<=1 for x in snaps)))
    finally:
        driver.close()
    table(out/"witnesses.csv",witnesses);table(out/"decisions.csv",rows);write_json(out/"decisions.json",rows)
    grouped={}
    for group,algo,kind in sorted({(r["group"],r["algorithm"],r["startup"]) for r in rows}):
        part=[r for r in rows if (r["group"],r["algorithm"],r["startup"])==(group,algo,kind)]
        elapsed=[r["decision_ms"] for r in part]
        witnessed=[r for r in part if r["feasibility"]=="witnessed"]
        solved=lambda r:r["status"]=="solved" and r.get("publication_verified") and not r["deadline_miss"]
        grouped["/".join((group,algo,kind))]=dict(origins=len(part),statuses=dict(Counter(r["status"] for r in part)),
            feasibility=dict(Counter(r["feasibility"] for r in part)),witness_solved=sum(bool(solved(r)) for r in witnessed),
            witness_total=len(witnessed),p50_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95)),
            max_ms=max(elapsed),late_decisions=sum(r["deadline_miss"] for r in part),
            late_mpc_publications=sum(r["deadline_miss"] and r["status"]=="solved" for r in part),
            invalid_mpc_publications=sum(r["status"]=="solved" and not r.get("publication_verified") for r in part))
    held=[r for r in rows if r["group"]=="independent"]
    modes={r["mode"] for r in held if r["feasibility"]=="witnessed"}
    checks=dict(complete_independent_cohort=bool(holdouts) and len(held)==len(holdouts)*len(policy["normal_modes"])*2,
         representative_witnesses=set(policy["required_witness_modes"])<=modes,
         observed_terminal_hold=any(r["observed_terminal_hold"] for r in terminal),
         all_witnessed_timely=any(r["feasibility"]=="witnessed" for r in held) and all(
             r["status"]=="solved" and r.get("publication_verified") and not r["deadline_miss"] for r in held if r["feasibility"]=="witnessed"),
         all_normal_origins_resolved=all(r["feasibility"]!="unknown" or r.get("publication_verified") is True for r in held),
         zero_invalid_or_late=all(not r["deadline_miss"] and (r["status"]!="solved" or r.get("publication_verified")) for r in held))
    if prefix:
        checks.update(complete_independent_cohort=bool(fresh) and len(terminal)==len(fresh) and
                      all(r["all_planned_origins_found"] for r in terminal),
                      terminal_approach_witness="near_stop" in modes)
    failed=next((dict(run=r["run"],frame=r["frame"],mode=r["mode"],reason=r["reason"],classification=r["feasibility"])
                for r in held if (r["feasibility"] in ("unknown","witnessed") and r["status"]!="solved") or r["deadline_miss"]),None)
    bound=link(freeze,"freeze.json") if Path(freeze).resolve()==(ROOT/c["parent"]).resolve() else link(freeze)
    return finish(out,"solver","passed" if all(checks.values()) else "failed",SOLVER_CODE,freeze=bound,origins=link(origins),
                  independent_capture=link(independent) if independent is not None else None,
                  python=sys.version.split()[0],settings=settings,selected=selected,checks=checks,summary=grouped,
                  witnessed_modes=sorted(modes),first_unresolved=failed,terminal=terminal,applied_mpc_cycles=0,
                  route_sha256=cohort["files"]["routes.json"],physics_sha256=cohort["probe"]["physics_sha256"])
