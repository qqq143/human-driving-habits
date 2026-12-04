"""Continuous routes traced through actual waypoint adjacency, never concatenated."""
import hashlib
from drivedna_offline.simulation.scenarios import _curve, _key, waypoint_record
from drivedna_offline.simulation.geometry import route_stations, angle_delta
from drivedna_offline.simulation.common import digest
from .policy import curve_intervals


def discover(world, baseline, config):
    m=world.get_map();selected=[];signatures=[]
    starts=sorted([m.get_waypoint(t.location) for t in m.get_spawn_points()],key=_key)
    for start in starts:
        if start.is_junction:continue
        path=_curve(start,baseline['route'])
        if path is None:continue
        for backwards,length in ((True,config['continuous']['extension_before_m']),(False,config['continuous']['extension_after_m'])):
            distance=0.
            while distance<length:
                current=path[0] if backwards else path[-1]
                options=current.previous(2.) if backwards else current.next(2.)
                options=[w for w in options if not w.is_junction and abs(angle_delta(w.transform.rotation.yaw,current.transform.rotation.yaw))<3 and _key(w) not in {_key(x) for x in path}]
                if len(options)!=1:break
                nxt=options[0];distance+=nxt.transform.location.distance(current.transform.location)
                if backwards:path.insert(0,nxt)
                else:path.append(nxt)
        points=[waypoint_record(w) for w in path];stations=route_stations(points)
        if any(b-a>4.01 or b-a<.01 for a,b in zip(stations,stations[1:])):continue
        route={'scenario':'stop','map':m.name,'points':points,'length_m':stations[-1], 'goal_station_m':stations[-1]-3,
               'source':'actual CARLA waypoint next/previous topology; simulation truth',
               'validation_scene':'continuous_context_route_not_legacy_feedback_scene',
               'total_heading_change_deg':sum(angle_delta(b['yaw_deg'],a['yaw_deg']) for a,b in zip(points,points[1:]))}
        curves=curve_intervals(route,config['policy']['curve_enter_per_m'])
        if not curves or curves[0][0]<18 or route['goal_station_m']-curves[-1][1]<22:continue
        # Development and confirmation must use different turn geometry, not another start on the same turn.
        signature={(p['road_id'],p['lane_id']) for p,s in zip(points,stations) if any(lo<=s<=hi for lo,hi in curves)}
        if any(signature & used for used in signatures):continue
        route['route_id']=digest(route);selected.append(route);signatures.append(signature)
        if len(selected)==2:break
    if len(selected)<2:raise RuntimeError('Map lacks two disjoint connected development/confirmation turns with approach and exit')
    return {'map':m.name,'opendrive_sha256':hashlib.sha256(m.to_opendrive().encode()).hexdigest(),
            'development':selected[0],'confirmation':selected[1],
            'selection_rule':'sorted topology first two disjoint turns, >=18m approach and >=22m exit; fixed before driving',
            'source_kind':'carla_map_ground_truth'}
