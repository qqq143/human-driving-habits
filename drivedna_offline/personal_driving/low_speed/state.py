"""Explicit missing-state decisions; no acceleration imputation."""
import math


def state_decision(speed, acceleration, *, emergency=False, initial=False):
    if emergency:
        reason = 'emergency_priority'
    elif speed is None or not math.isfinite(speed) or speed < 0:
        reason = 'invalid_speed'
    elif acceleration is None or not math.isfinite(acceleration):
        reason = 'awaiting_initial_state' if initial else 'missing_acceleration'
    else:
        return None
    return {'status': 'waiting' if reason == 'awaiting_initial_state' else 'fallback',
            'reason': reason, 'throttle': 0., 'brake': 1.,
            'comfort_override': True, 'predicted_speed_mps': None}
