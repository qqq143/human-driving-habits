"""Bounded causal 20 Hz -> exact 10 Hz selection, without interpolation."""
from collections import deque
import math


def adapt_state(row, config):
    required = ('simulation_time_s','elapsed_s','frame','speed_mps','vx_mps','vy_mps','vz_mps','yaw_deg')
    if any(row.get(k) is None or not math.isfinite(row[k]) for k in required):
        return None, 'missing_or_nonfinite_signal'
    yaw = math.radians(row['yaw_deg'])
    forward = row['vx_mps']*math.cos(yaw) + row['vy_mps']*math.sin(yaw)
    lateral = -row['vx_mps']*math.sin(yaw) + row['vy_mps']*math.cos(yaw)
    if forward < config['reverse_threshold_mps']:
        return None, 'unsupported_reverse_motion'
    if abs(row['vz_mps']) > config['maximum_vertical_speed_mps'] or abs(lateral) > config['maximum_lateral_speed_mps']:
        return None, 'unsupported_vertical_or_lateral_motion'
    if not 0 <= row['speed_mps'] <= 90:
        return None, 'speed_out_of_domain'
    if row.get('quality') == 'frame_or_time_gap':
        return None, 'frame_or_time_gap'
    return {'time':row['simulation_time_s'], 'elapsed':row['elapsed_s'], 'frame':row['frame'],
            'speed':row['speed_mps'], 'signed_forward_mps':forward}, None


class History:
    def __init__(self, episode, task, world_step, tolerance):
        self.episode, self.task, self.step, self.tol = episode, task, world_step, tolerance
        self.samples = deque(maxlen=51)
        self.last = None
        self.segment = 0
        self.next_trigger = 0
        self.serial = 0
        ratio = task['sample_step_seconds']/world_step
        if abs(ratio-round(ratio)) > tolerance or ratio < 1:
            raise ValueError('World timestep must divide the exact model sampling step')

    def push(self, row, config):
        if any(row.get(k) is None or not math.isfinite(row[k]) for k in ('elapsed_s','simulation_time_s','frame')):
            self.samples.clear(); self.segment += 1; self.last = None; self.serial += 1
            return [{'episode_id':self.episode,'task_id':self.episode+':invalid_clock:'+str(self.serial),
                     'status':'invalid_input','reason':'invalid_clock','anchor_elapsed_s':None,'frame_id':None,
                     'cutoff_sim_time_s':None,'input_start_sim_time_s':None,'input_end_sim_time_s':None}]
        state, reason = adapt_state(row, config)
        if self.last is not None and row['elapsed_s'] < self.last['elapsed_s']:
            self.next_trigger = math.ceil(row['elapsed_s']/self.task['anchor_stride_seconds'])
        discontinuity = self.last is not None and (row['frame'] != self.last['frame']+1 or
            abs(row['simulation_time_s']-self.last['simulation_time_s']-self.step) > self.tol)
        if reason or discontinuity:
            self.samples.clear(); self.segment += 1
            reason = reason or 'clock_or_frame_discontinuity'
        self.last = dict(row)
        elapsed = row['elapsed_s']
        sample_tick = elapsed/self.task['sample_step_seconds']
        on_grid = abs(sample_tick-round(sample_tick))*self.task['sample_step_seconds'] <= self.tol
        if state is not None and on_grid:
            self.samples.append(state)
        # Emit every scheduled anchor, including missed anchors; never hide dropouts.
        emitted = []
        stride = self.task['anchor_stride_seconds']
        while self.next_trigger*stride <= elapsed+self.tol:
            target = self.next_trigger*stride; self.next_trigger += 1
            self.serial += 1
            record = {'episode_id':self.episode, 'task_id':self.episode+':'+str(self.serial),
                      'segment_id':self.segment, 'anchor_elapsed_s':target, 'frame_id':row['frame'],
                      'cutoff_sim_time_s':row['simulation_time_s'], 'input_start_sim_time_s':None,
                      'input_end_sim_time_s':row['simulation_time_s'], 'status':'warming_up'}
            if abs(elapsed-target) > self.tol:
                record['status'] = 'missed_anchor'
            elif reason:
                record['status'] = 'invalid_input'; record['reason'] = reason
            elif len(self.samples) == 51:
                samples = list(self.samples)
                times = [s['time'] for s in samples]
                if any(abs(t-(times[-1]+(i-50)*0.1)) > self.tol for i,t in enumerate(times)):
                    record['status'] = 'invalid_input'; record['reason'] = 'history_time_grid'
                else:
                    speeds = [s['speed'] for s in samples]
                    accel = [(speeds[i]-speeds[i-1])/(times[i]-times[i-1]) for i in range(1,51)]
                    record.update(status='ready', features=tuple(speeds+accel),
                                  input_start_sim_time_s=times[0], input_frame_ids=[s['frame'] for s in samples])
            emitted.append(record)
        return emitted
