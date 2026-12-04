"""Regime-conditioned low-order NARX; includes startup and low-speed samples."""
from collections import Counter
import numpy as np
from scipy.optimize import least_squares

MODES = ("hold", "launch", "creep", "braking", "moving")
FEATURES = ("bias", "speed", "acceleration", "throttle", "negative_brake", "speed_squared",
            "friction_tanh", "throttle_change", "negative_brake_change")


def regime(v, throttle, brake, previous=None, hysteresis=0.):
    if v <= .05+(hysteresis if previous=='hold' else 0.) and brake >= .1 and throttle <= .01:
        return "hold"
    threshold=.5+(hysteresis if previous=='launch' else -hysteresis if previous in ('moving','creep') else 0.)
    if v < threshold and throttle > .01 and brake <= .01:
        return "launch"
    if brake > .01:
        return "braking"
    threshold=1.+(hysteresis if previous=='creep' else -hysteresis if previous=='moving' else 0.)
    return "creep" if v < threshold else "moving"


def features(v, a, throttle, brake, previous_throttle, previous_brake):
    return np.array([1., v, a, throttle, -brake, v*v, np.tanh(v/.1),
                     throttle-previous_throttle, previous_brake-brake])


def samples(runs, settings):
    result = []
    delay, dt = settings["delay_steps"], settings["dt"]
    for run_id, frame in runs:
        previous_mode=None
        d = frame.reset_index(drop=True)
        columns = d[["speed_mps", "acceleration_mps2", "throttle", "brake", "frame", "simulation_time_s"]].to_numpy(float)
        for i in range(max(1, delay), len(d)-1):
            window = columns[i-delay:i+2]
            if (not np.isfinite(window).all() or not np.all(np.diff(window[:, 4]) == 1)
                or not np.allclose(np.diff(window[:, 5]), dt, atol=1e-6, rtol=0)):
                previous_mode=None
                continue
            v, a = columns[i, :2]
            t, b = columns[i+1-delay, 2:4]
            pt, pb = columns[i-delay, 2:4]
            if min(v, columns[i+1, 0]) < 0 or not (0 <= t <= 1 and 0 <= b <= 1):
                previous_mode=None
                continue
            # The upcoming control is known; next velocity is a label only.
            previous_mode=regime(v,t,b,previous_mode,settings.get('hysteresis_mps',0.))
            result.append({"run_id": run_id, "mode": previous_mode,"row_index":i,
                "x": features(v, a, t, b, pt, pb), "v": v,
                "target": (columns[i+1, 0]-v)/dt})
    return result


def fit_hybrid(train_runs, validation_runs, settings):
    names = [k for k, _ in train_runs+validation_runs]
    if len(set(names)) != len(names):
        raise ValueError("Whole runs overlap")
    train, validation = samples(train_runs, settings), samples(validation_runs, settings)
    model = {"schema": "regime-narx-v1", "feature_order": FEATURES, "dt": settings["dt"],
        "delay_steps": settings["delay_steps"], "modes": {}, "control_eligible": False,
        "complete_episode_control_accepted": False,
        "training_runs": [k for k, _ in train_runs], "validation_runs": [k for k, _ in validation_runs]}
    if settings.get('hysteresis_mps',0.):model['hysteresis_mps']=settings['hysteresis_mps']
    for mode in MODES:
        tr = [r for r in train if r["mode"] == mode]
        va = [r for r in validation if r["mode"] == mode]
        entry = {"train_samples": len(tr), "validation_samples": len(va),
            "train_runs": len({r["run_id"] for r in tr}), "validation_runs": len({r["run_id"] for r in va})}
        if len(tr) < settings["minimum_samples"] or entry["train_runs"] < settings["minimum_runs"]:
            model["modes"][mode] = dict(entry, status="not_executed", reason="insufficient_training_mode_coverage")
            continue
        X = np.stack([r["x"] for r in tr]); y = np.array([r["target"] for r in tr])
        scale = np.maximum(np.std(X, axis=0), .01); scale[0] = 1.
        # Static hold/pedal modes cannot identify columns that never change.
        # Select varying columns from TRAIN only, retain their support bounds.
        active = np.r_[0, np.flatnonzero(np.std(X[:, 1:], axis=0)>1e-7)+1]
        design = X[:, active]/scale[active]
        counts = Counter(r["run_id"] for r in tr)
        weights = np.sqrt([len(tr)/(len(counts)*counts[r["run_id"]]) for r in tr])
        penalty = settings["regularization"]
        fit = least_squares(lambda beta: np.r_[(design@beta-y)*weights, np.sqrt(penalty)*beta],
            np.zeros(len(active)), bounds=(-100., 100.), loss="soft_l1", f_scale=.3, max_nfev=200)
        coefficients = np.zeros(len(FEATURES));coefficients[active] = fit.x
        per_run = []
        for run in sorted({r["run_id"] for r in va}):
            group = [r for r in va if r["run_id"] == run]
            error = (np.stack([r["x"] for r in group])/scale@coefficients-np.array([r["target"] for r in group]))*settings["dt"]
            per_run.append({"run_id": run, "samples": len(group), "rmse_mps": float(np.sqrt(np.mean(error**2))), "peak_mps": float(np.max(abs(error)))})
        rank = int(np.linalg.matrix_rank(design))
        checks = {"solver": bool(fit.success), "rank": rank == len(active),
            "validation_coverage": len(va) >= settings["minimum_samples"] and entry["validation_runs"] >= settings["minimum_runs"],
            "validation_error": bool(per_run) and all(r["rmse_mps"] <= settings["max_validation_rmse_mps"] and r["peak_mps"] <= settings["max_validation_peak_mps"] for r in per_run)}
        model["modes"][mode] = dict(entry, status="passed" if all(checks.values()) else "failed", checks=checks,
            rank=rank, active_features=[FEATURES[i] for i in active], coefficients=coefficients.tolist(), scale=scale.tolist(), validation=per_run,
            input_lower=X[:,1:5].min(axis=0).tolist(),input_upper=X[:,1:5].max(axis=0).tolist(),
            speed_support_mps=[float(np.min(X[:, 1])), float(np.max(X[:, 1]))])
    model["offline_mode_checks_passed"] = all(x["status"] == "passed" for x in model["modes"].values())
    model["status"] = "passed" if model["offline_mode_checks_passed"] else "failed"
    model["limitation"] = "One-step retrospective identification; no closed-loop or free-rollout acceptance. No acceleration peaks removed."
    return model


def predict_hybrid(model, v, a, throttle, brake, previous_throttle, previous_brake, *, purpose='diagnostic', previous_mode=None):
    if purpose not in ('diagnostic','control'):raise ValueError('Explicit diagnostic/control purpose required')
    if purpose=='control':
        # A fitted dictionary cannot authorize driving; the verified adapter is the only control entry.
        raise ValueError('Control requires a verified full-domain acceptance receipt and control adapter')
    if not np.isfinite([v,a,throttle,brake,previous_throttle,previous_brake]).all() or v < 0 or any(not 0<=x<=1 for x in (throttle,brake,previous_throttle,previous_brake)):
        raise ValueError("Invalid dynamics state")
    mode = regime(v, throttle, brake,previous_mode,model.get('hysteresis_mps',0.))
    cell = model["modes"].get(mode, {})
    if "coefficients" not in cell or not cell["speed_support_mps"][0] <= v <= cell["speed_support_mps"][1]:
        return {"speed_mps": None, "mode": mode, "reason": "unsupported_dynamics_domain"}
    x=features(v,a,throttle,brake,previous_throttle,previous_brake)
    if np.any(x[1:5]<np.array(cell["input_lower"])-1e-8) or np.any(x[1:5]>np.array(cell["input_upper"])+1e-8):
        return {"speed_mps":None,"mode":mode,"reason":"outside_identified_input_support"}
    acc = float(features(v,a,throttle,brake,previous_throttle,previous_brake)/np.array(cell["scale"])@np.array(cell["coefficients"]))
    return {"speed_mps": v+model["dt"]*acc, "acceleration_mps2": acc, "mode": mode,
            "control_eligible": False, "mode_status": cell["status"]}
