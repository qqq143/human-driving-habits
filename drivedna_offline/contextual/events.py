"""Completed offline events. No smoothing or derivatives across human segments."""
import numpy as np


def extract_events(frame, identity, rules):
    required = ['t_rel_s', 'speed_mps', 'accel_mps2', 'jerk_mps3', 'segment_id', 'valid_for_profile', 'dt_s']
    if any(name not in frame for name in required):
        raise ValueError('Normalized feature fields missing')
    t = frame.t_rel_s.to_numpy(float)
    v = frame.speed_mps.to_numpy(float)
    a = frame.accel_mps2.to_numpy(float)
    j = frame.jerk_mps3.to_numpy(float)
    segment = frame.segment_id.to_numpy(float)
    valid = frame.valid_for_profile.eq(True).to_numpy() & np.isfinite(t) & np.isfinite(v)
    dt = frame.dt_s.to_numpy(float)
    # Check the archived derivative against its causal source, including boundaries.
    contiguous = np.zeros(len(t), dtype=bool)
    contiguous[1:] = (valid[1:] & valid[:-1] & np.isfinite(segment[1:]) &
                     (segment[1:] == segment[:-1]) & (np.diff(t) > 0) & (np.diff(t) <= .5 + 1e-8))
    safe_a = np.full(len(t), np.nan)
    indices = np.flatnonzero(contiguous)
    safe_a[indices] = (v[indices] - v[indices-1]) / (t[indices] - t[indices-1])
    if not np.allclose(a, safe_a, rtol=1e-6, atol=1e-7, equal_nan=True):
        raise ValueError('Archived derivatives inconsistent with segment boundaries')
    bands = np.searchsorted(rules['speed_bands_mps'], v, side='right') - 1
    allowed = contiguous & np.isfinite(a) & (np.abs(a) >= rules['min_abs_acceleration_mps2']) & (np.abs(a) <= rules['max_abs_acceleration_mps2'])
    labels = [(int(segment[i]), int(bands[i]), 'acceleration' if a[i] > 0 else 'deceleration') if allowed[i] else None for i in range(len(t))]
    events = []
    start = 0
    for end in range(1, len(t)+1):
        if end < len(t) and labels[end] == labels[start] and (labels[start] is None or contiguous[end]):
            continue
        if labels[start] is not None:
            duration = float(np.sum(dt[start:end]))
            if duration + 1e-8 >= rules['min_event_seconds']:
                _, band, maneuver = labels[start]
                finite_jerk = np.abs(j[start:end][np.isfinite(j[start:end])])
                events.append(dict(identity, event_index=len(events), segment_id=int(segment[start]),
                    start_row=int(start), end_row=int(end-1), start_s=float(t[start]-dt[start]), end_s=float(t[end-1]),
                    duration_s=duration, samples=end-start, speed_band_mps=rules['speed_bands_mps'][band:band+2],
                    maneuver='regular_'+maneuver+'_proxy', magnitude_p50_mps2=float(np.median(np.abs(a[start:end]))),
                    jerk_p50_mps3=float(np.median(finite_jerk)) if len(finite_jerk) else None,
                    road_type='unknown', region_id=None, unit='m/s^2', source_kind='real_driving'))
        start = end
    finite = a[np.isfinite(a)]
    return events, {'rows': len(t), 'human_valid_rows': int(valid.sum()),
        'derivative_rows': len(finite), 'derivative_abs_over_3': int((np.abs(finite)>3).sum()),
        'derivative_abs_p99_mps2': float(np.quantile(np.abs(finite), .99)) if len(finite) else None,
        'speed_unchanged_fraction': float(np.mean(finite==0)) if len(finite) else None,
        'events': len(events), 'retained_extremes': True}


def aggregate_evidence(events, assignments, rules):
    """Trip medians are equally weighted; validation never contributes to estimates."""
    subjects = sorted({(a['dataset_id'], a['driver_id'], a['vehicle_id']) for a in assignments})
    result = []
    for subject in subjects:
        for lo, hi in zip(rules['speed_bands_mps'][:-1], rules['speed_bands_mps'][1:]):
            for maneuver in ('regular_acceleration_proxy', 'regular_deceleration_proxy'):
                selected = [e for e in events if (e['dataset_id'],e['driver_id'],e['vehicle_id'])==subject and e['speed_band_mps']==[lo,hi] and e['maneuver']==maneuver]
                train = [e for e in selected if e['role']=='train']
                validation = [e for e in selected if e['role']=='validation']
                trips = []
                for key in sorted({e['trip_key'] for e in train}):
                    group = [e for e in train if e['trip_key']==key]
                    trips.append({'trip_key':key,'events':len(group),'duration_s':sum(e['duration_s'] for e in group),
                                  'median_mps2':float(np.median([e['magnitude_p50_mps2'] for e in group]))})
                qualified = [t for t in trips if t['events']>=rules['minimum_events_each_trip']]
                value = float(np.mean([t['median_mps2'] for t in qualified])) if qualified else None
                validation_value = float(np.mean([np.median([e['magnitude_p50_mps2'] for e in validation if e['trip_key']==key]) for key in sorted({e['trip_key'] for e in validation})])) if validation else None
                relative = abs(validation_value-value)/max(abs(value),.1) if value is not None and validation_value is not None else None
                checks = {'independent_train_trips':len(qualified)>=rules['minimum_train_trips'],
                    'event_count':sum(t['events'] for t in qualified)>=rules['minimum_train_events'],
                    'support_seconds':sum(t['duration_s'] for t in qualified)>=rules['minimum_support_seconds'],
                    'validation_count':len(validation)>=rules['minimum_validation_events'],
                    'validation_consistency':relative is not None and relative<=rules['max_validation_relative_difference']}
                result.append({'dataset_id':subject[0], 'driver_id':subject[1], 'vehicle_id':subject[2],
                    'speed_band_mps':[lo,hi], 'maneuver':maneuver, 'unit':'m/s^2', 'road_type':'unknown',
                    'train_trip_statistics':trips, 'observed_train_trip_equal_mps2':value,
                    'validation_events':len(validation), 'validation_mps2':validation_value,
                    'validation_relative_difference':relative, 'checks':checks,
                    'evidence_status':'eligible_for_calibration' if all(checks.values()) else 'insufficient',
                    'fallback_reasons':[k for k,v in checks.items() if not v],
                    'calibration_status':'not_executed', 'adopted_parameter':None,
                    'curve_preference':'disabled_unverified_signal_semantics', 'headway':'disabled_no_following_scenario'})
    return result
