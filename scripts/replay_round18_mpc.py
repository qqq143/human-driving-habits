"""Solve-only MPC on actual held-open identification states. No simulator connection or command publisher."""
import argparse
from collections import Counter, deque
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from round18_archive import ROOT, RAW, checked, new_dir, sources
from drivedna_offline.personal_driving.control import ConstrainedMPC
from drivedna_offline.personal_driving.extensions.hybrid import regime
from drivedna_offline.personal_driving.launch_response import pedal_history
from drivedna_offline.personal_driving.low_speed.integration import map_preview, measured_horizon_caps
from drivedna_offline.simulation.common import read_json, write_json
from drivedna_offline.simulation.geometry import route_stations


class RecordedStateSolver(ConstrainedMPC):
    """Use the existing NLP and constraints with an isolated copy of causal state per trial."""
    def __init__(self, model, settings, observation, exposure_seconds):
        self.response = model
        self.plant = model.narx
        self.c = settings
        self.dt = settings["dt"]
        if self.plant["delay_steps"] != 0 or self.plant["dt"] != self.dt:
            raise ValueError("Diagnostic adapter expects the frozen zero-delay model and clock")
        self.gear, self.mode, self.clock, self.idle, self.past = observation
        self.lookback = round(exposure_seconds/self.dt)
        self.applied = self.past[-1][0] - self.past[-1][1]
        self.solution = np.full(int(settings["horizon"]), self.applied)
        self.holding = False
        self.trials = 0

    def rollout(self, controls, speed, acceleration):
        self.trials += 1
        gear, mode, clock, idle = self.gear, self.mode, self.clock, self.idle
        throttle_history = deque((t for t, _ in self.past[-self.lookback:]), maxlen=self.lookback)
        pt, pb = self.past[-1]
        rows = []
        station = 0.
        for pedal in controls:
            t, b = max(pedal,0.), max(-pedal,0.)
            if t>.01 and b<=.01:
                clock = (clock[0]+1,clock[1],clock[2]) if clock[0] else (1,self.dt*float(np.sum(throttle_history)),idle)
                idle = 0
            else:
                clock = (0,0.,0)
                idle = idle+1 if b<=.01 else 0
            throttle_history.append(t)
            prediction = self.response.step(speed,acceleration,t,b,pt,pb,mode,gear,clock,True)
            if prediction["reason"]:
                raise ValueError(prediction["reason"]+" "+prediction["outside"])
            v, a, mode = prediction["speed"], prediction["acceleration"], prediction["mode"]
            station += .5*(speed+v)*self.dt
            rows.append((station,v,a,(a-acceleration)/self.dt))
            if gear==0 and v>.05:
                gear=1
            speed, acceleration, pt, pb = v,a,t,b
        return np.array(rows).T


def solve_only(out, frozen=None):
    cfg,limits,suite,_,dev,baseline=sources()
    spec=cfg["solver_replay"]
    binding=next(r for r in dev if r["id"]==spec["run"])
    source=RAW/binding["raw"]/"runs"/binding["id"]
    checked(source/"steps.csv",binding["steps_sha256"])
    checked(source/"dynamics.jsonl",binding["dynamics_sha256"])
    with (source/"steps.csv").open(encoding="utf8", newline="") as stream:
        raw=list(csv.DictReader(stream))
    with (source/"dynamics.jsonl").open(encoding="utf8") as stream:
        dyn=[json.loads(line) for line in stream]
    if [int(r["frame"]) for r in raw]!=[r["frame"] for r in dyn]:
        raise ValueError("Motion and actuator frame grid differs")
    t,b,v,station = [np.array([float(r[k]) for r in raw]) for k in ("throttle","brake","speed_mps","route_station_m")]
    controller_cfg=ROOT/"configs/personal_driving.json"
    checked(controller_cfg,cfg["controller_config_sha256"])
    settings=read_json(controller_cfg)["mpc"]
    dt=settings["dt"];lookback=limits["round14_policy"]["pedal_exposure_s"]
    clock=pedal_history(t,b,dt,lookback);a=np.r_[np.nan,np.diff(v)/dt]
    prior=[None]*len(t)
    for i in range(1,len(t)-1):
        prior[i+1]=regime(v[i],t[i+1],b[i+1],prior[i],baseline.narx["hysteresis_mps"])
    selected=[]
    for mode in ("hold","launch","creep","moving","braking"):
        ids=[i for i in range(2,len(t)-1) if prior[i]==mode]
        if not ids:raise ValueError("Missing replay origin for "+mode)
        selected.extend((ids[0],ids[len(ids)//2]))
    archive=ROOT/spec["prior_arx"]
    checked(archive/"manifest.json",spec["prior_sha256"])
    m=read_json(archive/"manifest.json")
    plant_path=Path(m["model_folder"])/"plant.json"
    checked(plant_path,m["artifacts"][str(plant_path.relative_to(ROOT))])
    plant=read_json(plant_path)
    sim_path=ROOT/limits["base_config"]
    checked(sim_path,cfg["sim_base_sha256"])
    cap=read_json(sim_path)["scenarios"]["stop"]["cruise_speed_mps"]
    route=suite["route"];area=suite["map_hash"]
    envelope=map_preview(route,route_stations(route["points"]),cap,area,settings["deceleration_mps2"],settings["jerk_mps3"])
    output=[]
    extra_model=None
    if frozen is not None:
        from round18_models import load_snapshot
        frozen_receipt, _, _, _, extra_model=load_snapshot(frozen)
    for i in sorted(selected):
        past=list(zip(t[:i+1],b[:i+1]))
        idle=0
        for th,br in reversed(past):
            if th>.01 or br>.01:break
            idle+=1
        obs=(int(dyn[i]["actual_gear"]),prior[i],clock[i],idle,past)
        solver=RecordedStateSolver(baseline,settings,obs,lookback)
        arx=ConstrainedMPC(plant,settings)
        for th,br in past:arx.track_applied(th,br)
        arx.solution[:]=arx.applied
        arms=[("frozen_R16",solver),("moving_ARX",arx)] if extra_model is None else [
            (frozen_receipt["selected"],RecordedStateSolver(extra_model,settings,obs,lookback))]
        for name,driver in arms:
            caps=measured_horizon_caps(envelope,station[i],v[i],a[i],dt,int(settings["horizon"]),
                       driver.plant["delay_steps"],area,settings["acceleration_mps2"],settings["deceleration_mps2"])
            remaining=route["goal_station_m"]-station[i]
            started=perf_counter()
            try:
                response=driver.step(v[i],a[i],remaining,caps)
            except (ValueError,FloatingPointError) as exc:
                response=dict(throttle=0.,brake=1.,status="fallback",reason="unvalidated_rollout: "+str(exc))
            elapsed=perf_counter()-started
            if not (0<=response["throttle"]<=1 and 0<=response["brake"]<=1 and response["throttle"]*response["brake"]==0):
                raise ValueError("Invalid solver control output")
            output.append(dict(model=name,run=binding["id"],frame=int(raw[i]["frame"]),mode=prior[i],speed=v[i],acceleration=a[i],
                last_applied_throttle=t[i],last_applied_brake=b[i],remaining_m=remaining,cap0=caps[0],cap_last=caps[-1],horizon_caps_mps=json.dumps(caps),
                control_period_s=dt,elapsed_s=elapsed,over_period=elapsed>dt,over_solver_budget=elapsed>settings["max_solve_seconds"],
                trials=getattr(driver,"trials",None),status=response["status"],reason=response.get("reason"),
                optimizer_message=response.get("solver_message"),solver_s=response.get("solve_seconds"),violation=response.get("constraint_violation"),
                proposed_throttle=response["throttle"],proposed_brake=response["brake"],applied_to_vehicle=False))
    with (out/"solves.csv").open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=output[0]);writer.writeheader();writer.writerows(output)
    summary={}
    for label in sorted({r["model"] for r in output}):
        rows=[r for r in output if r["model"]==label]
        summary[label]=dict(origins=len(rows),statuses=dict(Counter(r["status"] for r in rows)),
            reasons=dict(Counter(r["reason"] for r in rows if r["reason"])),exceeded_50ms=sum(r["over_period"] for r in rows),
            elapsed_median_ms=1000*float(np.median([r["elapsed_s"] for r in rows])),elapsed_max_ms=1000*max(r["elapsed_s"] for r in rows))
    write_json(out/"manifest.json",dict(kind="read_only_solver_trial",source=binding,controller_settings=settings,
        freeze=str(frozen.resolve()) if frozen else None,map=area,route_goal_m=route["goal_station_m"],
        reference_cap_mps=cap,summary=summary,applied_cycles=0,carla_runs=0))
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--freeze",type=Path,help="Replay only the specified Round 18 development candidate")
    solve_only(new_dir("solver"),cli.parse_args().freeze)
