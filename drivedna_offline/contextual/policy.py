"""Causal ordinary-data context and bounded reference planning (Python 3.8)."""
import math
from bisect import bisect_right
from drivedna_offline.simulation.geometry import route_stations, angle_delta


def curve_intervals(route, threshold):
    points=route['points']; stations=route_stations(points); intervals=[]
    for i in range(1,len(points)):
        ds=stations[i]-stations[i-1]
        k=abs(math.radians(angle_delta(points[i]['yaw_deg'],points[i-1]['yaw_deg'])))/ds
        if k >= threshold:
            lo,hi=stations[max(0,i-1)],stations[min(len(points)-1,i+1)]
            if intervals and lo<=intervals[-1][1]+2.1: intervals[-1][1]=hi
            else: intervals.append([lo,hi])
    return intervals


def region_rules(route, map_hash, case_id, config):
    curves=curve_intervals(route,config['curve_enter_per_m'])
    regions=[]
    if case_id in ('low_speed_zone','curve_zone_overlap'):
        if case_id=='curve_zone_overlap' and curves:
            lo,hi=max(1,curves[0][0]-4),min(route['goal_station_m']-12,curves[-1][1]+5)
        else:
            lo,hi=max(8,route['goal_station_m']*.25),route['goal_station_m']*.6
        regions=[{'region_id':'demo_low_speed_zone','rule_version':'round10-v1','map':route['map'],
                  'opendrive_sha256':map_hash,'route_id':route['route_id'],'start_m':lo,'end_m':hi,
                  'speed_cap_mps':config['region_speed_mps'],'source':'explicit_experiment_rule',
                  'road_lane_segments':[{'road_id':p['road_id'],'lane_id':p['lane_id'],'s':p['s']} for p,s in zip(route['points'],route_stations(route['points'])) if lo<=s<=hi]}]
    return regions


class ContextEngine:
    def __init__(self, episode, route, map_hash, regions, policy, preference=None):
        self.episode,self.route,self.map_hash=episode,route,map_hash
        self.policy=dict(policy);self.regions=regions;self.preference=preference or {}
        for r in regions:
            if r['map']!=route['map'] or r['opendrive_sha256']!=map_hash or r['route_id']!=route['route_id'] or r['rule_version']!='round10-v1':
                raise ValueError('Region map/route/version mismatch')
            if not (0<=r['start_m']<r['end_m']<=route['goal_station_m']) or not math.isfinite(r['speed_cap_mps']) or r['speed_cap_mps']<=0:
                raise ValueError('Invalid region bounds')
        self.curves=curve_intervals(route,policy['curve_enter_per_m'])
        exit_ranges=curve_intervals(route,policy['curve_exit_per_m'])
        self.curves=[next(([min(lo,a),max(hi,b)] for a,b in exit_ranges if a<=lo<=b),[lo,hi]) for lo,hi in self.curves]
        self.stations=route_stations(route['points'])
        self.last=None;self.decision=None;self.mode='normal';self.pending=None;self.failure=None
        self.pending_since=0.;self.mode_since=0.;self.hold_cap=policy['cruise_speed_mps']
        self.last_label_s=-policy['context_period_seconds']
        self.previous_parameters={k:policy[k] for k in ('acceleration_mps2','deceleration_mps2','jerk_mps3')}

    def observe(self,row,episode=None,map_hash=None,now=None):
        p=self.policy;t=row.get('simulation_time_s');elapsed=row.get('elapsed_s')
        required=('simulation_time_s','elapsed_s','frame','route_station_m','speed_mps','distance_to_route_m')
        reason=self.failure
        if any(not isinstance(row.get(k),(int,float)) or not math.isfinite(row[k]) for k in required): reason='missing_essential_state'
        elif row['speed_mps']<0: reason='invalid_speed'
        elif episode is not None and episode!=self.episode: reason='episode_mismatch'
        elif map_hash is not None and map_hash!=self.map_hash: reason='map_mismatch'
        elif now is not None and (now-t>p['stale_seconds'] or now<t-1e-6): reason='stale_or_future_state'
        elif self.last and (row['frame']!=self.last['frame']+1 or t<=self.last['simulation_time_s'] or t-self.last['simulation_time_s']>p['stale_seconds']): reason='frame_or_time_gap'
        if reason:
            self.failure=reason
            self.failure_speed=row.get('speed_mps') if isinstance(row.get('speed_mps'),(int,float)) and math.isfinite(row['speed_mps']) else None
            self.decision={'episode_id':self.episode,'frame':row.get('frame'),'simulation_time_s':t,'elapsed_s':elapsed,
                'mode':'controlled_exit','quality':'invalid','reason':reason,'effective_cap_mps':0.,'active_cap_mps':0.,
                'parameters':dict(self.previous_parameters),'region_ids':[],'constraints':[],'following_enabled':False}
            return self.decision
        s=row['route_station_m'];v=row['speed_mps']
        constraints=[];active=[];upcoming=[]
        for number,(lo,hi) in enumerate(self.curves):
            if s<=hi:
                constraints.append({'kind':'curve','id':'curve_'+str(number),'start_m':lo,'end_m':hi,'cap_mps':p['curve_speed_mps'],
                    'distance_m':max(0.,lo-s),'active':lo<=s<=hi,'source':'frozen_map_geometry'})
        for r in self.regions:
            if s<=r['end_m']:
                constraints.append({'kind':'region','id':r['region_id'],'start_m':r['start_m'],'end_m':r['end_m'],
                    'cap_mps':r['speed_cap_mps'],'distance_m':max(0.,r['start_m']-s),'active':r['start_m']<=s<=r['end_m'],
                    'source':'explicit_experiment_rule'})
        cap=p['cruise_speed_mps'];active_cap=p['cruise_speed_mps']
        for c in constraints:
            bound=c['cap_mps'] if c['active'] else math.sqrt(c['cap_mps']**2+2*p['constraint_deceleration_mps2']*max(0.,c['distance_m']-p['anticipation_margin_m']))
            c['anticipatory_cap_mps']=bound
            cap=min(cap,bound)
            if c['active']: active.append(c);active_cap=min(active_cap,c['cap_mps'])
            elif bound<p['cruise_speed_mps']: upcoming.append(c)
        kinds={c['kind'] for c in active+upcoming}
        raw='curve_region' if len(kinds)>1 else ('curve' if 'curve' in kinds else 'region' if kinds else 'normal')
        # Labels use confirmation/dwell. Harder constraints apply immediately independent of the label.
        if elapsed-self.last_label_s+1e-8>=p['context_period_seconds']:
            self.last_label_s=elapsed
            if raw!=self.pending:self.pending=raw;self.pending_since=elapsed
            wait=p['exit_stable_seconds'] if raw=='normal' else p['enter_confirm_seconds']
            if raw!=self.mode and elapsed-self.pending_since+1e-8>=wait and elapsed-self.mode_since+1e-8>=p['minimum_hold_seconds']:
                self.mode=raw;self.mode_since=elapsed
        if cap<self.hold_cap:self.hold_cap=cap
        elif raw==self.mode:self.hold_cap=min(cap,self.hold_cap+p['acceleration_mps2']*(t-self.last['simulation_time_s'] if self.last else 0))
        cap=min(cap,self.hold_cap)
        requested={k:p[k] for k in self.previous_parameters};reasons={}
        for key in requested:
            value=self.preference.get(key)
            if value is not None and 0<=v<5 and self.mode=='normal':
                lo,hi=p['bounds'][key];requested[key]=min(hi,max(lo,float(value)))
                reasons[key]='bounded_personal_candidate' if lo<=value<=hi else 'clipped_to_engineering_bounds'
            else: reasons[key]='uniform_or_outside_supported_context'
        delta=t-self.last['simulation_time_s'] if self.last else 0
        for key in requested:
            lo,hi=p['bounds'][key];change=(hi-lo)*delta/p['transition_seconds']
            old=self.previous_parameters[key]
            self.previous_parameters[key]=min(old+change,max(old-change,requested[key]))
        i=min(len(self.stations)-1,max(0,bisect_right(self.stations,s)-1));wp=self.route['points'][i]
        decision={'episode_id':self.episode,'frame':row['frame'],'simulation_time_s':t,'elapsed_s':elapsed,'station_m':s,
            'speed_mps':v,'mode':self.mode,'raw_mode':raw,'quality':'verified_simulation_ground_truth','reason':None,
            'map':self.route['map'],'opendrive_sha256':self.map_hash,'road_id':wp['road_id'],'lane_id':wp['lane_id'],
            'road_type':'unknown','current_curvature_per_m':abs(math.radians(angle_delta(wp['yaw_deg'],self.route['points'][max(0,i-1)]['yaw_deg'])))/max(.01,self.stations[i]-self.stations[max(0,i-1)]),
            'effective_cap_mps':cap,'active_cap_mps':active_cap,'constraints':constraints,
            'region_ids':[c['id'] for c in active if c['kind']=='region'],'upcoming_constraint_ids':[c['id'] for c in upcoming],
            'parameters':dict(self.previous_parameters),'requested_parameters':requested,'parameter_reasons':reasons,
            'following_enabled':False,'lead_state':'unavailable','weather_physics_verified':False,
            'personal_curve_enabled':False,'region_semantics':'experimental_not_geographical'}
        self.last=dict(row);self.decision=decision
        return decision


class ContextPlanner:
    """Only target velocity changes. Shared official PID and emergency override remain original."""
    def __init__(self,config,engine):
        self.config,self.engine=config,engine;self.velocity=0.;self.acceleration=0.;self.parking=False

    def step(self,elapsed_s,remaining_m,*,emergency=False):
        d=self.engine.decision;dt=self.config['fixed_delta_seconds']
        if emergency:
            self.velocity,self.acceleration=0.,0.;return 0.
        if d is None or d['quality']=='invalid':
            if getattr(self.engine,'failure_speed',None) is not None and self.engine.failure_speed<.15:
                raise RuntimeError('Controlled exit after essential context failure')
            self.velocity=max(0.,self.velocity-3*dt);self.acceleration=-3.;return self.velocity
        p=d['parameters'];usable=max(0.,remaining_m-self.config['controller']['stop_buffer_m'])
        if remaining_m<=self.engine.policy['parking_capture_distance_m'] and d['speed_mps']<=self.engine.policy['parking_capture_speed_mps']:
            self.parking=True
        if self.parking:
            self.acceleration=-self.velocity/dt;self.velocity=0.;return 0.
        desired=min(d['effective_cap_mps'],max(0.,elapsed_s-1)*p['acceleration_mps2'])
        brake_distance=self.velocity*p['deceleration_mps2']/(2*p['jerk_mps3'])
        desired=min(desired,math.sqrt(2*p['deceleration_mps2']*max(0.,usable-brake_distance)),.8*usable)
        requested=min(p['acceleration_mps2'],max(-p['deceleration_mps2'],(desired-self.velocity)/dt))
        accel=min(self.acceleration+p['jerk_mps3']*dt,max(self.acceleration-p['jerk_mps3']*dt,requested))
        new=self.velocity+accel*dt
        if (desired-self.velocity)*(desired-new)<=0:new=desired
        # Constraint reductions override the comfort ramp; actual peaks remain in telemetry.
        new=max(0.,min(new,d['effective_cap_mps']))
        self.acceleration=(new-self.velocity)/dt;self.velocity=new
        return new
