"""Evidence-gated IDM and finite-choice maximum-entropy inverse control.

These are numerical research implementations. They do not synthesize missing
leader identities, road rules or demonstrator choice sets from speed alone.
"""
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.special import logsumexp


def idm_acceleration(speed, gap, closing_speed, parameters):
    """SI units; closing_speed = ego minus leader, opposite DriveDNA vRel."""
    v, s, dv = map(lambda x: np.asarray(x, float), (speed, gap, closing_speed))
    if not all(np.isfinite(x).all() for x in (v, s, dv)) or (v < 0).any() or (s <= 0).any():
        raise ValueError("IDM requires valid speed and strictly positive gap")
    desired_speed, headway, standstill_gap, acceleration, deceleration = parameters
    if not np.isfinite(parameters).all() or min(parameters) <= 0:
        raise ValueError("Positive IDM parameters required")
    desired_gap = standstill_gap+np.maximum(0, v*headway+v*dv/(2*np.sqrt(acceleration*deceleration)))
    return acceleration*(1-(v/desired_speed)**4-(desired_gap/s)**2)


def fit_idm(rows, prior=(30., 1.5, 2., 1., 1.5), prior_sigma=(10., .5, 1., .5, .7)):
    """Bounded MAP with Gaussian prior; local Laplace covariance, not full MCMC."""
    if not rows:
        return {"status": "not_executed", "reason": "no_following_evidence", "control_eligible": False}
    if any(r["role"] != "train" for r in rows):
        raise ValueError("IDM calibration requires train role")
    if len({(r["dataset_id"], r["driver_id"]) for r in rows}) != 1:
        raise ValueError("Cannot mix user identities")
    required = ("leader_id", "lead_valid", "leader_continuous", "relative_speed_unit", "relative_speed_sign")
    if any(any(k not in r for k in required) or not r.get("leader_id") or r["lead_valid"] is not True
           or r["leader_continuous"] is not True or r["relative_speed_unit"] != "m/s"
           or r["relative_speed_sign"] != "leader_minus_ego" for r in rows):
        return {"status": "not_executed", "reason": "unverified_leader_identity_continuity_or_velocity_semantics", "control_eligible": False}
    trips = sorted({r["trip_key"] for r in rows})
    if len(trips) < 2 or len(rows) < 100:
        return {"status": "not_executed", "reason": "insufficient_independent_following_evidence", "control_eligible": False}
    v = np.array([r["speed_mps"] for r in rows])
    gap = np.array([r["lead_distance_m"] for r in rows])
    closing = -np.array([r["lead_rel_speed_mps"] for r in rows])
    target = np.array([r["acceleration_mps2"] for r in rows])
    if not np.isfinite(target).all():
        raise ValueError("Invalid acceleration evidence")
    # Equal total likelihood weight per trip; keep calibration prior distinct.
    weights = np.array([1/sum(t["trip_key"] == r["trip_key"] for t in rows) for r in rows])
    def residual(p):
        return np.r_[(idm_acceleration(v, gap, closing, p)-target)*np.sqrt(weights)/.3,
                     (p-np.asarray(prior))/np.asarray(prior_sigma)]
    result = least_squares(residual, prior, bounds=([5,.5,.5,.2,.3], [50,3,6,2.5,4]), max_nfev=300)
    covariance = np.linalg.pinv(result.jac.T@result.jac)
    return {"status": "fitted" if result.success else "failed", "control_eligible": False,
        "method": "bounded Gaussian MAP; approximate Laplace covariance; prior and fixed residual scale recorded",
        "parameters": result.x.tolist(), "parameter_order": ["desired_speed_mps", "headway_s", "standstill_gap_m", "acceleration_mps2", "deceleration_mps2"],
        "prior": list(prior), "prior_sigma": list(prior_sigma), "covariance": covariance.tolist(),
        "trips": trips, "samples": len(rows), "likelihood_uses_diagonal_residual_covariance": True,
        "temporal_correlation_modelled": False,
        "uncertainty_limitation": "Laplace local approximation; correlated observations, not a calibrated credible interval"}


def fit_maxent_choice(episodes, feature_names, regularization=1., max_iterations=200):
    """MaxEnt IRL on explicitly enumerated feasible trajectory choice sets.

    P(trajectory|context) proportional to exp(-cost features @ weights).
    This restricted finite-choice implementation is not a general road planner.
    """
    if not episodes:
        return {"status": "not_executed", "reason": "no_verified_demonstration_choice_sets", "control_eligible": False}
    if any(e["role"] != "train" for e in episodes):
        raise ValueError("IRL demonstration fitting requires train role")
    users = {(e["dataset_id"], e["driver_id"]) for e in episodes}
    if len(users) != 1:
        raise ValueError("Cannot mix demonstrator identities")
    if any(not e.get("context_verified") or not e.get("dynamics_verified") or e.get("source_kind") in ("operator_feedback", "preference") for e in episodes):
        return {"status": "not_executed", "reason": "missing_environment_or_feasible_behavior_model", "control_eligible": False}
    features, chosen = [], []
    for e in episodes:
        f = np.asarray(e["cost_features"], float)
        index = e["demonstrated_index"]
        if f.ndim != 2 or f.shape[1] != len(feature_names) or len(f) < 2 or not np.isfinite(f).all() or not isinstance(index, int) or not 0 <= index < len(f):
            raise ValueError("Invalid finite trajectory choice set")
        features.append(f); chosen.append(index)
    # Training-only normalization, archived for future held-out evaluation.
    scale = np.std(np.vstack(features), axis=0)
    scale[scale < 1e-8] = 1.
    features = [f/scale for f in features]
    trips = [e["trip_key"] for e in episodes]
    weights = np.array([1/(trips.count(t)*len(set(trips))) for t in trips])
    def loss(w):
        value = .5*regularization*float(w@w)
        gradient = regularization*w.copy()
        for f, index, weight in zip(features, chosen, weights):
            logits = -f@w
            z = logsumexp(logits)
            probability = np.exp(logits-z)
            value += weight*(z-logits[index])
            gradient += weight*(f[index]-probability@f)
        return value, gradient
    result = minimize(loss, np.ones(len(feature_names))*.1, jac=True, method="L-BFGS-B",
                      bounds=[(0, 20)]*len(feature_names), options={"maxiter": max_iterations})
    return {"status": "fitted" if result.success else "failed", "control_eligible": False,
        "method": "finite-feasible-choice MaxEnt inverse control", "feature_names": list(feature_names),
        "weights": result.x.tolist(), "training_scale": scale.tolist(), "regularization": regularization,
        "training_trips": sorted(set(trips)), "episodes": len(episodes), "loss": float(result.fun),
        "identifies_true_user_intent": False, "safety_constraints_are_not_learned": True}
