"""CARLA 0.9.15 fixed-input identification. Never invokes a learned controller."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import queue
import time
from uuid import uuid4

from drivedna_offline.simulation.common import ROOT,read_json,write_json,file_digest,digest,utc_now,load_config
from drivedna_offline.simulation import runner
from drivedna_offline.simulation.session import TickLease,WorldSession
from drivedna_offline.simulation.logging import RunLog
from drivedna_offline.simulation.scenarios import _straight,waypoint_record
from drivedna_offline.simulation.geometry import route_stations


def fixed_input(config,plan,elapsed):
    for phase,duration in config['schedule']:
        if elapsed < duration-1e-8:
            if phase=='hold':return phase,0.,1.
            if phase=='coast':return phase,0.,0.
            if phase=='creep':
                active=('creep_pulse_period_s' not in config or elapsed%config['creep_pulse_period_s']<config['creep_pulse_on_s']-1e-8)
                return phase,config['creep_throttle'] if active else 0.,0.
            if phase=='gentle_brake':return phase,0.,config['gentle_brake']
            if phase=='launch':return phase,plan['launch_throttle'],0.
            if phase=='brake':return phase,0.,plan['normal_brake']
            raise ValueError('Unknown fixed input phase')
        elapsed-=duration
    return 'finished',0.,1.


def validate_config(config):
    if config['protocol']!='low-speed-identification-v1' or config['activation']!='none':raise ValueError('Invalid protocol')
    plans=config['plans']
    if len({p['id'] for p in plans})!=len(plans) or any(p['role'] not in ('train','validation') for p in plans):raise ValueError('Unique development runs required')
    if any(not 0 < p[k] <= .3 for p in plans for k in ('launch_throttle','normal_brake')):raise ValueError('Identification pedal budget exceeded')
    if any(not math.isfinite(d) or d<=0 or s not in ('hold','coast','creep','gentle_brake','launch','brake') for s,d in config['schedule']):raise ValueError('Invalid fixed schedule')
    if sum(d for _,d in config['schedule'])>60:raise ValueError('Identification duration exceeded')
    if any(not math.isfinite(config[k]) or not 0<config[k]<=.3 for k in ('creep_throttle','gentle_brake')):raise ValueError('Invalid low-speed pedals')
    if any(not math.isfinite(v) or v<=0 for v in config['guard'].values()):raise ValueError('Invalid acquisition guard')
    if 'creep_pulse_period_s' in config and not 0<config['creep_pulse_on_s']<config['creep_pulse_period_s']:raise ValueError('Invalid pulse timing')


def prepare(base):
    client,_,versions=runner.connect(base)
    world=client.get_world();map_object=world.get_map()
    maps=sorted(client.get_available_maps())
    if map_object.name.rsplit('/',1)[-1] not in [m.rsplit('/',1)[-1] for m in maps]:raise ValueError('Loaded map unavailable')
    starts=[map_object.get_waypoint(t.location) for t in map_object.get_spawn_points()]
    starts=sorted((w for w in starts if w and not w.is_junction),key=lambda w:(w.road_id,w.lane_id,w.s))
    path=None
    for start in starts:
        path=_straight(start,base['route']['spacing_m'],base['route']['straight_length_m'])
        if path:break
    if not path:raise ValueError('No sufficiently long straight route on loaded map')
    points=[waypoint_record(w) for w in path];stations=route_stations(points)
    route=dict(points=points,goal_station_m=stations[-1],length_m=stations[-1],map=map_object.name)
    return {'map':map_object.name,'available_maps':maps,'map_hash':digest(map_object.to_opendrive()),
            'vehicle':base['vehicle'],'versions':versions,'software':runner.software_provenance(base),'route':route}


def run_one(folder,config,base,suite,plan,interrupt_after_steps=None):
    folder.mkdir(parents=True,exist_ok=True)
    log=RunLog(folder,base['fixed_delta_seconds'])
    extra=(folder/'dynamics.jsonl').open('x',encoding='utf-8')
    result=dict(plan,status='not_executed',source_kind='carla_simulation',ground_truth='使用仿真真值',
                learned_control=False,profile_enabled=False,rows=0,cleanup={'success':True},end_reason='initialization')
    write_json(folder/'report.json',result)
    events=queue.Queue();session=None;start=time.monotonic();phase='initial'
    try:
        client,carla,versions=runner.connect(base)
        if versions!=suite['versions'] or runner.software_provenance(base)!=suite['software']:raise ValueError('Runtime provenance changed')
        session=WorldSession(client,carla,base);world=session.initialize(suite['map'])
        if digest(world.get_map().to_opendrive())!=suite['map_hash']:raise ValueError('Map geometry changed')
        route=suite['route'];stations=route_stations(route['points'])
        vehicle=runner._spawn_vehicle(session,base,route,suite['vehicle'])
        sensor=session.track(world.spawn_actor(world.get_blueprint_library().find('sensor.other.collision'),carla.Transform(),attach_to=vehicle))
        sensor.listen(events.put)
        controller=runner.load_controller(base)(vehicle,args_lateral=dict(base['controller']['lateral'],dt=base['fixed_delta_seconds']),
                                                args_longitudinal=dict(base['controller']['longitudinal'],dt=base['fixed_delta_seconds']))
        waypoints=[world.get_map().get_waypoint_xodr(p['road_id'],p['lane_id'],p['s']) for p in route['points']]
        if any(w is None for w in waypoints):raise ValueError('Frozen route unavailable')
        snapshot=session.tick();initial=snapshot.timestamp.elapsed_seconds;control=vehicle.get_control();command_frame=None
        while True:
            row=log.append(runner.observation(snapshot,vehicle,route,stations,initial,control,None,command_frame))
            actor=snapshot.find(vehicle.id);forward=actor.get_transform().get_forward_vector()
            v=actor.get_velocity();a=actor.get_acceleration()
            actual=vehicle.get_control()
            extra.write(json.dumps({'frame':snapshot.frame,'phase_applied':phase,
                'forward_speed_mps':v.x*forward.x+v.y*forward.y+v.z*forward.z,
                'forward_api_acceleration_mps2':a.x*forward.x+a.y*forward.y+a.z*forward.z,
                'actual_throttle':actual.throttle,'actual_brake':actual.brake,'actual_gear':actual.gear,'actual_hand_brake':actual.hand_brake,
                'forward_x':forward.x,'forward_y':forward.y,'forward_z':forward.z},allow_nan=False)+'\n');extra.flush()
            result['rows']=len(log.rows)
            if interrupt_after_steps is not None and len(log.rows)>=interrupt_after_steps:raise KeyboardInterrupt('Requested identification interruption')
            if row['quality']=='frame_or_time_gap':raise RuntimeError('frame_or_time_gap')
            guard=config['guard']
            if not events.empty():raise RuntimeError('collision')
            if row['speed_mps']>guard['max_speed_mps'] or row['distance_to_route_m']>guard['max_lateral_m']:raise RuntimeError('identification_motion_guard')
            if route['goal_station_m']-row['route_station_m']<guard['route_buffer_m']:raise RuntimeError('identification_route_reserve')
            if time.monotonic()-start>guard['wall_timeout_seconds']:raise TimeoutError('identification_wall_timeout')
            phase,throttle,brake=fixed_input(config,plan,row['elapsed_s'])
            if phase=='finished':result.update(status='passed',end_reason='schedule_completed');break
            target=next((i for i,s in enumerate(stations) if s>=row['route_station_m']+3.),len(stations)-1)
            control=controller.run_step(0.,waypoints[target])
            control.throttle,control.brake=throttle,brake
            reply=client.apply_batch_sync([carla.command.ApplyVehicleControl(vehicle.id,control)],False)[0]
            if reply.error:raise RuntimeError(reply.error)
            snapshot=session.tick();command_frame=snapshot.frame
    except (Exception,KeyboardInterrupt) as exc:
        result.update(status='failed' if log.rows else 'not_executed',end_reason='interrupted' if isinstance(exc,KeyboardInterrupt) else 'acquisition_failed',error=str(exc))
    finally:
        if session is not None:result['cleanup']=session.close()
        time.sleep(base['sensor_drain_seconds'])
        collisions=[]
        while not events.empty():
            e=events.get_nowait();collisions.append({'frame':e.frame,'other_actor_id':e.other_actor.id})
        if collisions or not result['cleanup']['success']:result['status']='failed'
        result.update(collision_events=collisions,wall_seconds=time.monotonic()-start,initialization=session.initialization if session else None)
        log.close();extra.close();write_json(folder/'report.json',result)
    return result


def collect(config_path=ROOT/'configs/low_speed_identification.json',interrupt_after_steps=None):
    config=read_json(config_path);validate_config(config)
    folder=ROOT/'reports/low_speed'/('capture_'+utc_now().replace(':','').replace('-','')+'_'+uuid4().hex[:8])
    folder.mkdir(parents=True,exist_ok=False)
    manifest=dict(status='running',config=config,actual_runs=0,new_mpc_runs=0,source_kind='carla_simulation',
        results=[],schema='low-speed-capture-v1',code={str(p.relative_to(ROOT)):file_digest(p) for p in (Path(__file__),Path(__file__).with_name('state.py'))})
    write_json(folder/'manifest.json',manifest);print(folder,flush=True)
    for plan in config['plans']:write_json(folder/'runs'/plan['id']/'report.json',dict(plan,status='not_executed',rows=0,end_reason='scheduled'))
    try:
        base=load_config(ROOT/config['base_config']);base['fixed_delta_seconds']=config['model']['dt']
        manifest['base_config']=base
        with TickLease(base['host'],base['port']):
            suite=prepare(base);manifest['suite']=suite;write_json(folder/'manifest.json',manifest)
            for plan in config['plans']:
                runtime_config=dict(base,seed=plan['seed'])
                result=run_one(folder/'runs'/plan['id'],config,runtime_config,suite,plan,interrupt_after_steps)
                manifest['results'].append(result);manifest['actual_runs']+=int(result['rows']>0)
                write_json(folder/'manifest.json',manifest);print(plan['id']+': '+result['status']+' '+result['end_reason'],flush=True)
                if result['status']!='passed':break
        manifest['status']='passed' if len(manifest['results'])==len(config['plans']) and all(r['status']=='passed' for r in manifest['results']) else 'failed' if manifest['actual_runs'] else 'not_executed'
    except (Exception,KeyboardInterrupt) as exc:manifest.update(status='failed' if manifest['actual_runs'] else 'not_executed',error=str(exc))
    manifest['artifacts']={str(p.relative_to(folder)):file_digest(p) for p in folder.rglob('*') if p.is_file() and p.name!='manifest.json'}
    write_json(folder/'manifest.json',manifest)
    return folder


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,default=ROOT/'configs/low_speed_identification.json');parser.add_argument('--interrupt-after-steps',type=int)
    args=parser.parse_args();folder=collect(args.config,args.interrupt_after_steps)
    return 0 if read_json(folder/'manifest.json')['status']=='passed' else 2

if __name__=='__main__':raise SystemExit(main())
