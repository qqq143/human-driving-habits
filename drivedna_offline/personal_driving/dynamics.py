"""Delayed ARX plant identification and multichannel telemetry diagnostics."""
import numpy as np
from scipy.optimize import least_squares


def correlation(x, y):
    x, y = np.asarray(x), np.asarray(y)
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 3 or np.std(x[good]) < 1e-9 or np.std(y[good]) < 1e-9:
        return None
    return float(np.corrcoef(x[good], y[good])[0, 1])


def telemetry_diagnostics(frame, dt=.05):
    """Keep legacy 3-D speed derivatives; compare projected channels separately."""
    d = frame
    continuous = np.r_[False, (np.diff(d.frame) == 1) & np.isclose(np.diff(d.simulation_time_s), dt, atol=1e-6)]
    v = d[["vx_mps", "vy_mps", "vz_mps"]].to_numpy(float)
    a = d[["sim_ax_mps2", "sim_ay_mps2", "sim_az_mps2"]].to_numpy(float)
    p = d[["x_m", "y_m", "z_m"]].to_numpy(float)
    norm = np.linalg.norm(v, axis=1)
    tangent = np.divide(v, norm[:, None], out=np.full_like(v, np.nan), where=norm[:, None] > .15)
    projected = np.sum(a*tangent, axis=1)
    delta = np.r_[np.nan, np.diff(norm)/dt]
    interval_acceleration = (projected+np.r_[np.nan, projected[:-1]])/2
    residual = np.where(continuous, delta-interval_acceleration, np.nan)
    displacement_error = np.r_[np.nan, np.linalg.norm(np.diff(p, axis=0)/dt-(v[1:]+v[:-1])/2, axis=1)]
    displacement_error[~continuous] = np.nan
    finite = np.isfinite(residual)
    ranking = np.argsort(-np.where(finite, abs(residual), -1))[:min(10, int(finite.sum()))]
    peaks = [{"frame": int(d.frame.iloc[i]), "speed_mps": float(norm[i]),
        "speed_difference_acceleration_mps2": float(delta[i]), "projected_snapshot_acceleration_mps2": float(projected[i]),
        "residual_mps2": float(residual[i]), "throttle": float(d.throttle.iloc[i]), "brake": float(d.brake.iloc[i]),
        "pedal_switch": bool(i and (d.brake.iloc[i] > 0) != (d.brake.iloc[i-1] > 0))} for i in ranking]
    return {"status": "diagnostic_only", "projection": "3-D velocity unit tangent; stationary <=0.15m/s excluded",
        "comparison": "interval speed difference minus trapezoidal snapshot tangential acceleration; not equivalent sensors",
        "valid_intervals": int(finite.sum()), "time_or_frame_gaps": int((~continuous[1:]).sum()),
        "residual_rmse_mps2": float(np.sqrt(np.mean(residual[finite]**2))) if finite.any() else None,
        "position_velocity_rmse_mps": float(np.sqrt(np.nanmean(displacement_error**2))) if np.isfinite(displacement_error).any() else None,
        "peak_intervals": peaks, "raw_data_modified": False, "unique_root_cause_confirmed": False}


def design(runs, delay, rules):
    X, y, run_ids = [], [], []
    exclusions = 0
    for run_id, d in runs:
        v = d.speed_mps.to_numpy(float)
        a = d.acceleration_mps2.to_numpy(float)
        t, b = d.throttle.to_numpy(float), d.brake.to_numpy(float)
        time, frames = d.simulation_time_s.to_numpy(float), d.frame.to_numpy(float)
        for i in range(max(1, delay), len(d)-1):
            start = i-delay
            good = (np.all(np.diff(frames[start:i+2]) == 1) and
                    np.allclose(np.diff(time[start:i+2]), rules["dt"], atol=1e-6, rtol=0))
            row = [a[i], t[i+1-delay], -b[i+1-delay], -v[i], 1.]
            good &= bool(np.isfinite(row).all() and np.isfinite(a[i+1]) and
                min(v[i], v[i+1]) >= rules["minimum_speed_mps"] and
                max(abs(a[i]), abs(a[i+1])) <= rules["max_fit_acceleration_mps2"])
            if good:
                X.append(row); y.append(a[i+1]); run_ids.append(run_id)
            else:
                exclusions += 1
    return np.asarray(X).reshape(-1, 5), np.asarray(y), run_ids, exclusions


def fit_plant(train_runs, validation_runs, rules):
    """Delay chosen by leave-one-training-run-out only; validation opened once."""
    training_ids = [k for k, _ in train_runs]
    validation_ids = [k for k, _ in validation_runs]
    if len(set(training_ids+validation_ids)) != len(training_ids+validation_ids):
        raise ValueError("Overlapping plant training/validation runs")
    if min(len(train_runs), len(validation_runs)) < rules["minimum_runs"]:
        return {"status": "not_executed", "reason": "insufficient_independent_runs", "control_eligible": False}
    lower, upper = [0, .01, .01, 0, -2], [.995, 30, 40, 2, 2]

    def fit(X, y):
        return least_squares(lambda c: X@c-y, [.5, 3, 5, .02, 0], bounds=(lower, upper),
            loss="soft_l1", f_scale=.3, max_nfev=300)

    candidates = []
    for delay in rules["delays"]:
        X, y, groups, excluded = design(train_runs, delay, rules)
        scores = []
        groups = np.asarray(groups)
        if len(y) < 30:
            continue
        for group in sorted(set(groups)):
            held = groups == group
            if min(held.sum(), (~held).sum()) < 10:
                continue
            result = fit(X[~held], y[~held])
            if result.success:
                scores.append(float(np.sqrt(np.mean((X[held]@result.x-y[held])**2))))
        if scores:
            candidates.append({"delay_steps": delay, "train_group_cv_rmse_mps2": float(np.mean(scores))})
    if not candidates:
        return {"status": "not_executed", "reason": "insufficient_identification_support", "control_eligible": False}
    selected = min(candidates, key=lambda x: (x["train_group_cv_rmse_mps2"], x["delay_steps"]))
    delay = selected["delay_steps"]
    X, y, groups, excluded = design(train_runs, delay, rules)
    fitted = fit(X, y)
    V, target, _, val_excluded = design(validation_runs, delay, rules)
    residual = V@fitted.x-target
    rmse = float(np.sqrt(np.mean(residual**2))) if len(residual) else None
    condition = float(np.linalg.cond(X))
    correlations = {name: correlation(residual, V[:, i]) for i, name in enumerate(("previous_acceleration", "throttle", "negative_brake", "negative_speed", "bias"))}
    rollout_errors = []
    for _, d in validation_runs:
        # Fixed 1-second free rollouts, raw observed speed as target. No teacher forcing.
        for start in range(max(1, delay), len(d)-21, 20):
            speed, acceleration = float(d.speed_mps.iloc[start]), float(d.acceleration_mps2.iloc[start])
            if not np.isfinite(acceleration) or speed < rules["minimum_speed_mps"]:
                continue
            window = d.iloc[max(0, start-delay):start+21]
            if not (np.all(np.diff(window.frame) == 1) and np.allclose(np.diff(window.simulation_time_s), rules["dt"], atol=1e-6, rtol=0)):
                continue
            for k in range(start, start+20):
                control = d.iloc[k+1-delay]
                acceleration = float(np.dot(fitted.x, [acceleration, control.throttle, -control.brake, -speed, 1.]))
                speed += rules["dt"]*acceleration
                rollout_errors.append(speed-float(d.speed_mps.iloc[k+1]))
    rollout_rmse = float(np.sqrt(np.mean(np.square(rollout_errors)))) if rollout_errors else None
    checks = {"solver": bool(fitted.success), "excitation_rank": np.linalg.matrix_rank(X) == 5,
        "conditioning": np.isfinite(condition) and condition <= rules["max_condition"],
        "validation_error": rmse is not None and rmse <= rules["max_validation_rmse_mps2"],
        "residual_input_independence": all(correlations[k] is not None and abs(correlations[k]) <= rules["max_residual_input_correlation"] for k in ("throttle", "negative_brake")),
        "free_rollout_error": rollout_rmse is not None and rollout_rmse <= rules["max_rollout_rmse_mps"]}
    return {"schema": "delayed-arx-v2", "status": "passed" if all(checks.values()) else "failed",
        "control_eligible": False, "development_model_accepted": bool(all(checks.values())),
        "coefficients": fitted.x.tolist(), "feature_order": ["a_t", "throttle_t_minus_delay", "negative_brake_t_minus_delay", "negative_speed_t", "bias"],
        "dt": rules["dt"], "delay_steps": delay, "checks": {k: bool(v) for k, v in checks.items()},
        "training_runs": training_ids, "validation_runs": validation_ids, "candidates": candidates,
        "validated_speed_range_mps": [float(np.min(-X[:, 3])), float(np.max(-X[:, 3]))],
        "low_speed_and_hold_validated": False,
        "complete_episode_control_accepted": False,
        "condition_number": condition if np.isfinite(condition) else None, "fit_samples": len(y), "validation_samples": len(target),
        "excluded_training_intervals": excluded, "excluded_validation_intervals": val_excluded,
        "validation_rmse_mps2": rmse, "free_rollout_rmse_mps": rollout_rmse, "residual_correlations": correlations,
        "fit_scope": "moving >=0.5m/s, abs acceleration <=8m/s2; low-speed hold is a separate unvalidated mode",
        "model_equation": "a[t+1]=rho*a[t]+bt*throttle[t-delay]-bb*brake[t-delay]-drag*v[t]+bias; v[t+1]=v[t]+dt*a[t+1]"}
