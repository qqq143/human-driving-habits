"""Python 3.8 compatible constrained ARX MPC and applied-output tracking.

Only an explicitly requested development runner may use this module. Failures
return a full-brake fallback with a reason; never silently clip a solved speed.
"""
import math
import time
import numpy as np
from scipy.optimize import minimize


class AppliedOutputTracker:
    """Back-calculation PI with symmetric slew and exclusive pedals.

    Signed pedal smoothing makes normal brake release explicit. Actual applied
    output (including an external safety override) must be fed back via track.
    """
    def __init__(self, dt, rate=.6, kp=.15, ki=.01, tracking_gain=2.):
        if any(not math.isfinite(x) or x <= 0 for x in (dt, rate, kp, ki, tracking_gain)):
            raise ValueError("Positive finite controller settings required")
        self.dt, self.rate, self.kp, self.ki, self.tracking_gain = dt, rate, kp, ki, tracking_gain
        self.integral = self.applied = self.requested = 0.

    def transfer(self, error, actual_pedal):
        if not math.isfinite(error) or not -1 <= actual_pedal <= 1:
            raise ValueError("Invalid bumpless transfer state")
        self.applied = self.requested = actual_pedal
        self.integral = actual_pedal-self.kp*error

    def step(self, error, emergency=False):
        if emergency:
            self.integral = 0.
            self.applied = self.requested = -1.
            return 0., 1.
        if not math.isfinite(error):
            raise ValueError("Invalid feedback error")
        self.requested = self.kp*error+self.integral
        value = float(np.clip(self.requested, max(-1., self.applied-self.rate*self.dt), min(1., self.applied+self.rate*self.dt)))
        self.integral += self.ki*error*self.dt
        self.track(value)
        return max(0., value), max(0., -value)

    def track(self, actual_pedal):
        if not math.isfinite(actual_pedal) or not -1 <= actual_pedal <= 1:
            raise ValueError("Invalid applied pedal")
        self.integral += self.tracking_gain*self.dt*(actual_pedal-self.requested)
        self.integral = float(np.clip(self.integral, -1., 1.))
        self.applied = actual_pedal


class ConstrainedMPC:
    """Finite-horizon nonlinear program on signed pedals and measured state.

    ARX acceleration lag and transport delay are inside every rollout. Predicted
    acceleration/jerk, pedals/rates, speed caps and stopping reserve are explicit
    constraints. Numerical feasibility is independently checked after solving.
    This is a development controller, not a formal robust-safety proof.
    """
    def __init__(self, plant, settings):
        self.plant, self.c = plant, dict(settings)
        if plant.get("schema") != "delayed-arx-v2" or len(plant.get("coefficients", [])) != 5:
            raise ValueError("Identified ARX model required")
        if not math.isclose(plant["dt"], settings["dt"]):
            raise ValueError("Plant and controller timestep mismatch")
        if not np.isfinite(plant["coefficients"]).all() or not 0 <= plant["coefficients"][0] < 1:
            raise ValueError("Invalid dynamics coefficients")
        if int(plant["delay_steps"]) != plant["delay_steps"] or not 0 <= plant["delay_steps"] <= 20:
            raise ValueError("Invalid transport delay")
        for key in ("dt", "horizon", "max_iterations", "acceleration_mps2", "deceleration_mps2", "jerk_mps3", "pedal_rate_per_second", "max_solve_seconds"):
            if not math.isfinite(settings[key]) or settings[key] <= 0:
                raise ValueError("Invalid MPC settings")
        self.history = [0.]*plant["delay_steps"]
        self.applied = 0.
        self.holding = False
        self.solution = np.zeros(int(settings["horizon"]))

    def track_applied(self, throttle, brake):
        if any(not math.isfinite(x) or not 0 <= x <= 1 for x in (throttle, brake)) or throttle*brake > 1e-9:
            raise ValueError("Invalid/exclusive applied pedals")
        self.applied = throttle-brake
        if self.history:
            self.history = self.history[1:]+[self.applied]

    def rollout(self, controls, speed, acceleration):
        rho, bt, bb, drag, bias = self.plant["coefficients"]
        queue = list(self.history)
        positions, speeds, accelerations, jerks = [], [], [], []
        position = 0.
        dt = self.c["dt"]
        for pedal in controls:
            queue.append(pedal)
            u = queue.pop(0)
            next_a = rho*acceleration+bt*max(u, 0.)-bb*max(-u, 0.)-drag*speed+bias
            next_v = speed+dt*next_a
            position += .5*(speed+next_v)*dt
            positions.append(position); speeds.append(next_v); accelerations.append(next_a)
            jerks.append((next_a-acceleration)/dt)
            speed, acceleration = next_v, next_a
        return tuple(np.asarray(x) for x in (positions, speeds, accelerations, jerks))

    def step(self, speed, acceleration, remaining_m, caps, *, emergency=False):
        c = self.c
        def fallback(reason, **extra):
            return {"throttle": 0., "brake": 1., "status": "fallback", "reason": reason,
                    "comfort_override": True, "predicted_speed_mps": None, **extra}
        if emergency:
            return fallback("emergency_priority")
        n = int(c["horizon"])
        caps = np.asarray(caps, float)
        if caps.shape != (n,) or not np.isfinite(caps).all() or (caps < 0).any() or not all(math.isfinite(x) for x in (speed, acceleration, remaining_m)) or speed < 0:
            return fallback("invalid_state_or_preview")
        if self.holding and (speed > c["hold_exit_speed_mps"] or remaining_m > 1.5):
            self.holding = False
        if remaining_m <= 1.0 and speed <= c["hold_enter_speed_mps"]:
            self.holding = True
        if self.holding:
            return {**fallback("stationary_hold"), "status": "holding"}
        domain = self.plant.get("validated_speed_range_mps")
        if domain is not None and not domain[0] <= speed <= domain[1]:
            return fallback("outside_identified_speed_domain")
        if speed**2/(2*c["emergency_deceleration_mps2"])+c["stop_buffer_m"] >= remaining_m:
            return fallback("emergency_stopping_reserve")
        if speed > caps[0]+c["deceleration_mps2"]*c["dt"]+1e-6:
            return fallback("infeasible_sudden_speed_cap")

        def objective(u):
            _, v, a, j = self.rollout(u, speed, acceleration)
            return float(c["speed_weight"]*np.sum((v-caps)**2)+c["acceleration_weight"]*np.sum(a*a)
                         +c["jerk_weight"]*np.sum(j*j)+c["pedal_weight"]*np.sum(u*u))

        def constraints(u):
            s, v, a, j = self.rollout(u, speed, acceleration)
            du = np.diff(np.r_[self.applied, u])
            # Reserve for a jerk ramp into full ordinary deceleration and input delay.
            reserve = (np.maximum(v, 0)**2/(2*c["deceleration_mps2"])
                +np.maximum(v, 0)*(c["deceleration_mps2"]/c["jerk_mps3"]+self.plant["delay_steps"]*c["dt"])
                +c["stop_buffer_m"])
            return np.r_[v, caps-v, c["acceleration_mps2"]-a, a+c["deceleration_mps2"],
                c["jerk_mps3"]-j, c["jerk_mps3"]+j,
                c["pedal_rate_per_second"]*c["dt"]-du, c["pedal_rate_per_second"]*c["dt"]+du,
                remaining_m-s-reserve]

        started = time.monotonic()
        result = minimize(objective, np.r_[self.solution[1:], self.solution[-1]], method="SLSQP",
            bounds=[(-c["max_brake"], c["max_throttle"])]*n,
            constraints={"type": "ineq", "fun": constraints},
            options={"maxiter": int(c["max_iterations"]), "ftol": c["solver_tolerance"]})
        duration = time.monotonic()-started
        violation = max(0., -float(np.min(constraints(result.x)))) if np.isfinite(result.x).all() else float("inf")
        if not result.success or violation > c["constraint_tolerance"] or duration > c["max_solve_seconds"]:
            return fallback("solver_failure_or_infeasible_or_over_budget", solver_message=str(result.message),
                constraint_violation=violation if math.isfinite(violation) else None, solve_seconds=duration)
        self.solution = result.x.copy()
        _, v, a, j = self.rollout(result.x, speed, acceleration)
        value = float(result.x[0])
        return {"throttle": max(0., value), "brake": max(0., -value), "status": "solved", "reason": None,
            "comfort_override": False, "predicted_speed_mps": float(v[0]), "predicted_acceleration_mps2": float(a[0]),
            "predicted_jerk_mps3": float(j[0]), "constraint_violation": violation, "solve_seconds": duration}
