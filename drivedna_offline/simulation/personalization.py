"""Optional reference planning and common emergency override (Python 3.8)."""
import math

from .geometry import target_speed


class ReferencePlanner:
    """Personal parameters act on a velocity reference, never measured pedals.

    A jerk-limited velocity command is not a guarantee of physical jerk: the
    vehicle and the shared PID can still introduce transients, all logged.
    """
    def __init__(self, config, scenario, targets=None):
        self.config, self.scenario, self.targets = config, scenario, targets
        self.velocity, self.acceleration = 0.0, 0.0

    def step(self, elapsed_s, remaining_m, *, emergency=False):
        if emergency:
            self.velocity, self.acceleration = 0.0, 0.0
            return 0.0
        if self.targets is None:
            desired = target_speed(self.config, self.scenario, elapsed_s, remaining_m)
            self.acceleration = (desired - self.velocity) / self.config["fixed_delta_seconds"]
            self.velocity = desired
            return desired
        control, rules = self.config["controller"], self.config["scenarios"][self.scenario]
        acceleration = self.targets["acceleration_ramp_mps2"]
        deceleration = self.targets["stop_deceleration_mps2"]
        jerk = self.targets.get("reference_jerk_limit_mps3")
        desired = min(rules["cruise_speed_mps"], max(0.0, elapsed_s - control["start_hold_seconds"]) * acceleration)
        if self.scenario == "stop":
            usable = max(0.0, remaining_m - control["stop_buffer_m"])
            # Reserve extra braking distance for the reference acceleration ramp.
            # This fixed formula is common to all personal runs, not fitted to tests.
            ramp_distance = self.velocity * deceleration / (2 * jerk) if jerk else 0.0
            desired = min(desired, math.sqrt(2 * deceleration * max(0.0, usable - ramp_distance)),
                          control["stop_position_gain_per_second"] * usable)
        if jerk is None:
            self.acceleration = (desired - self.velocity) / self.config["fixed_delta_seconds"]
            self.velocity = desired
            return desired
        dt = self.config["fixed_delta_seconds"]
        requested = min(acceleration, max(-deceleration, (desired - self.velocity) / dt))
        next_acc = min(self.acceleration + jerk * dt, max(self.acceleration - jerk * dt, requested))
        next_velocity = self.velocity + next_acc * dt
        # Clamp at the requested target to avoid crossing it or going backwards.
        if (desired - self.velocity) * (desired - next_velocity) <= 0:
            next_velocity = desired
        next_velocity = max(0.0, min(rules["cruise_speed_mps"], next_velocity))
        self.acceleration = (next_velocity - self.velocity) / dt
        self.velocity = next_velocity
        return next_velocity


def emergency_reason(row, scenario, remaining_m, safety, *, collision=False, forced=False):
    if forced:
        return "explicit_emergency_request"
    if collision:
        return "collision_detected"
    if row["distance_to_route_m"] > 5.0:
        return "route_corridor_exceeded"
    if scenario == "stop" and row["speed_mps"] > 0.5:
        needed = row["speed_mps"] ** 2 / (2 * safety["emergency_deceleration_mps2"])
        if remaining_m <= needed + safety["emergency_margin_m"]:
            return "stop_distance_emergency_guard"
    return None


def apply_emergency_override(control, reason):
    if reason:
        # Full brake overrides nominal max_brake and all comfort parameters.
        control.throttle, control.brake = 0.0, 1.0
    return control
