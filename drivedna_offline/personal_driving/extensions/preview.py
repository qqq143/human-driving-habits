"""Map-bound spatial speed preview with curvature and conservative jerk reserve."""
import math
import numpy as np


def speed_envelope(stations, curvature, speed_limits, *, map_hash, expected_map_hash,
                   lateral_acceleration=1.5, deceleration=1.5, jerk=1.5, terminal_speed=0.):
    s, k, caps = map(lambda x: np.asarray(x,float), (stations,curvature,speed_limits))
    if not map_hash or map_hash != expected_map_hash:
        raise ValueError("Map/version identity required")
    if s.ndim != 1 or len(s)<2 or s.shape!=k.shape or s.shape!=caps.shape or not all(np.isfinite(x).all() for x in (s,k,caps)):
        raise ValueError("Aligned finite map geometry and m/s limits required")
    if (np.any(np.diff(s)<=0) or np.any(caps<0)
        or not all(math.isfinite(x) and x>0 for x in (lateral_acceleration,deceleration,jerk))
        or not math.isfinite(terminal_speed) or terminal_speed<0):
        raise ValueError("Invalid preview constraints")
    caps=np.minimum(caps,np.sqrt(lateral_acceleration/np.maximum(abs(k),1e-12)))
    caps[-1]=min(caps[-1],terminal_speed)
    for i in range(len(s)-2,-1,-1):
        low,high=caps[i+1],caps[i]
        if high<=low:
            continue
        # Extra full ramp time is a conservative spatial reserve from zero a.
        for _ in range(50):
            v=(low+high)/2
            distance=(v*v-caps[i+1]**2)/(2*deceleration)+v*deceleration/jerk
            if distance<=s[i+1]-s[i]:low=v
            else:high=v
        caps[i]=low
    return {"stations_m":s.tolist(),"caps_mps":caps.tolist(),"map_hash":map_hash,
        "scope":"engineering map curvature/limits; no inferred road or personal curve preference",
        "requires_measured_state_feasibility_check":True}


def horizon_caps(envelope, station, measured_speed, dt, horizon, map_hash):
    if map_hash!=envelope["map_hash"] or not all(math.isfinite(x) for x in (station,measured_speed,dt)) or measured_speed<0 or dt<=0 or not isinstance(horizon,int) or horizon<1:
        raise ValueError("Invalid preview state/map")
    if not envelope["stations_m"][0] <= station <= envelope["stations_m"][-1]:
        raise ValueError("State outside mapped route")
    positions=station+np.arange(1,horizon+1)*dt*measured_speed
    return np.interp(positions,envelope["stations_m"],envelope["caps_mps"]).tolist()
