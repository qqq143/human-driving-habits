"""Verified development adapter; preview diagnostics alone never authorize control."""
from copy import deepcopy
import math
from pathlib import Path
import numpy as np
from drivedna_offline.simulation.common import ROOT,read_json,file_digest
from ..extensions.hybrid import predict_hybrid,features,regime
from ..extensions.preview import speed_envelope
from ..control import ConstrainedMPC


def require_acceptance(folder):
    folder=Path(folder).resolve();folder.relative_to((ROOT/'reports/low_speed').resolve())
    receipt=read_json(folder/'manifest.json')
    if receipt.get('schema')!='low-speed-evaluation-v1':raise ValueError('Full-domain evaluation required')
    for name,checksum in receipt['artifacts'].items():
        p=(ROOT/name).resolve();p.relative_to(ROOT.resolve())
        if file_digest(p)!=checksum:raise ValueError('Modified evaluation artifact')
    for name,checksum in receipt['code'].items():
        if file_digest(ROOT/name)!=checksum:raise ValueError('Implementation changed; rerun evaluation')
    capture=Path(receipt['capture']).resolve();capture.relative_to((ROOT/'reports/low_speed').resolve())
    if file_digest(capture/'manifest.json')!=receipt['capture_sha256']:raise ValueError('Capture receipt changed')
    from .receipts import verify_capture, parent_training_capture
    source=verify_capture(capture)
    parent_training_capture(source)
    if source.get('source_kind')!='carla_simulation' or source['status']!='passed':raise ValueError('Actual CARLA identification required')
    required=('capture_completed','all_modes_one_step','recursive_validation','valid_signal_samples')
    if receipt['status']!='passed' or not receipt.get('development_mpc_eligible') or not all(receipt.get('checks',{}).get(k) is True for k in required):
        raise ValueError('Full-domain and recursive gates not passed; new MPC remains not_executed')
    model_path=Path(receipt['model_directory'])/'model.json';model_path.resolve().relative_to((ROOT/'models/low_speed').resolve())
    if str(model_path.relative_to(ROOT)) not in receipt['artifacts']:raise ValueError('Unbound model artifact')
    model=read_json(model_path)
    if receipt['config'].get('velocity_signal')!='speed_norm':raise ValueError('Control and identified velocity definitions differ')
    if not model['offline_mode_checks_passed'] or not all(c['status']=='passed' for c in model['modes'].values()):raise ValueError('Unvalidated model mode')
    return model,receipt


class AcceptedPlant:
    def __init__(self,evaluation):
        self.model,self.receipt=require_acceptance(evaluation)

    def predict(self,v,a,t,b,pt,pb,previous_mode=None):
        mode=regime(v,t,b,previous_mode,self.model.get('hysteresis_mps',0.));cell=self.model['modes'][mode]
        x=features(v,a,t,b,pt,pb)
        if cell['status']!='passed' or np.any(x<np.asarray(cell['feature_lower'])-1e-8) or np.any(x>np.asarray(cell['feature_upper'])+1e-8):
            raise ValueError('State or applied-control history outside identified support')
        value=predict_hybrid(self.model,v,a,t,b,pt,pb,previous_mode=previous_mode)
        if value.get('speed_mps') is None or not math.isfinite(value['speed_mps']) or value['speed_mps']<0:raise ValueError('Unsupported/nonphysical dynamics rollout')
        return value


class HybridMPC(ConstrainedMPC):
    """Reuse existing constrained optimizer; only the identified rollout changes."""
    def __init__(self,accepted,settings):
        if not isinstance(accepted,AcceptedPlant):raise ValueError('Verified acceptance adapter required')
        self.adapter=accepted;self.plant=accepted.model;self.c=deepcopy(settings)
        if not math.isclose(self.plant['dt'],settings['dt']):raise ValueError('Timestep mismatch')
        for key in ('dt','horizon','max_iterations','acceleration_mps2','deceleration_mps2','jerk_mps3','pedal_rate_per_second','max_solve_seconds'):
            if not math.isfinite(settings[key]) or settings[key]<=0:raise ValueError('Invalid controller settings')
        self.history=[-1.]*self.plant['delay_steps'];self.before_history=-1.;self.applied=-1.;self.holding=False
        self.solution=np.full(int(settings['horizon']),-1.);self.mode=None

    def track_applied(self,throttle,brake):
        if self.history:self.before_history=self.history[0]
        super().track_applied(throttle,brake)

    def rollout(self,controls,speed,acceleration):
        queue=list(self.history);previous=self.before_history;mode=self.mode
        positions=[];speeds=[];accelerations=[];jerks=[];station=0.;dt=self.c['dt']
        for pedal in controls:
            queue.append(pedal);u=queue.pop(0)
            result=self.adapter.predict(speed,acceleration,max(u,0),max(-u,0),max(previous,0),max(-previous,0),mode)
            v,a,mode=result['speed_mps'],result['acceleration_mps2'],result['mode']
            station+=.5*(speed+v)*dt
            positions.append(station);speeds.append(v);accelerations.append(a);jerks.append((a-acceleration)/dt)
            speed,acceleration,previous=v,a,u
        return tuple(np.asarray(x) for x in (positions,speeds,accelerations,jerks))

    def step(self,speed,acceleration,remaining_m,caps,*,emergency=False):
        try:
            # Hysteresis state changes once per observed frame, never during optimizer trials.
            if not emergency:
                self.mode=regime(speed,max(self.applied,0),max(-self.applied,0),self.mode,self.plant.get('hysteresis_mps',0.))
            return super().step(speed,acceleration,remaining_m,caps,emergency=emergency)
        except (ValueError,FloatingPointError) as exc:
            return dict(throttle=0.,brake=1.,status='fallback',reason='unvalidated_rollout: '+str(exc),comfort_override=True,predicted_speed_mps=None)


def map_preview(route,stations,cap,map_hash,deceleration,jerk):
    yaw=np.unwrap(np.radians([p['yaw_deg'] for p in route['points']]))
    curvature=np.gradient(yaw,np.asarray(stations))
    return speed_envelope(stations,curvature,[cap]*len(stations),map_hash=map_hash,expected_map_hash=map_hash,
                          deceleration=deceleration,jerk=jerk)


def measured_horizon_caps(envelope,station,speed,acceleration,dt,horizon,delay_steps,map_hash,max_acceleration,max_deceleration):
    """Conservative reachable interval, not only constant-speed projection."""
    if map_hash!=envelope['map_hash'] or not all(math.isfinite(v) for v in (station,speed,acceleration,dt,max_acceleration,max_deceleration)) or speed<0 or min(dt,max_acceleration,max_deceleration)<=0:
        raise ValueError('Invalid measured preview state/map')
    if not envelope['stations_m'][0]<=station<=envelope['stations_m'][-1]:raise ValueError('Outside mapped route')
    if not isinstance(horizon,int) or horizon<1 or delay_steps<0:raise ValueError('Invalid preview horizon')
    s=np.asarray(envelope['stations_m']);caps=np.asarray(envelope['caps_mps']);result=[]
    for i in range(1,horizon+1):
        t=i*dt;frozen=min(t,delay_steps*dt);remaining=t-frozen
        v_after=max(0.,speed+acceleration*frozen)
        travel_time=min(frozen,speed/(-acceleration)) if acceleration<0 else frozen
        initial=max(0.,speed*travel_time+.5*acceleration*travel_time*travel_time)
        brake_time=min(remaining,v_after/max_deceleration)
        lower=station+initial+v_after*brake_time-.5*max_deceleration*brake_time*brake_time
        upper=station+initial+v_after*remaining+.5*max_acceleration*remaining*remaining
        points=np.r_[lower,upper,s[(s>=lower)&(s<=upper)]]
        result.append(float(np.min(np.interp(points,s,caps))))
    return result
