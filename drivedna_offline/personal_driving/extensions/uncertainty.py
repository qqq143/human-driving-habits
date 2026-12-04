"""Independent-trip uncertainty and train-only support rejection."""
from collections import Counter
import numpy as np


def trip_bootstrap(pairs, seed=42, resamples=2000, minimum_trips=5):
    """Input one paired difference per independent trip, per user/metric/unit."""
    if not pairs or len({p["trip_key"] for p in pairs}) != len(pairs):
        raise ValueError("Need one independent paired value per trip")
    if len({(p["user"], p["unit"], p["metric"]) for p in pairs}) != 1:
        raise ValueError("Do not mix users, metrics or units")
    differences = np.array([p["candidate"]-p["baseline"] for p in pairs], float)
    if not np.isfinite(differences).all() or resamples < 100:
        raise ValueError("Invalid bootstrap input/budget")
    result = {"trips": len(pairs), "mean_difference": float(np.mean(differences)), "unit": pairs[0]["unit"],
        "user": pairs[0]["user"], "metric": pairs[0]["metric"], "interval": None,
        "regressed_trips": [p["trip_key"] for p,d in zip(pairs,differences) if d > 0]}
    if len(pairs) < minimum_trips:
        return dict(result, status="insufficient_independent_trips")
    rng = np.random.default_rng(seed)
    means = np.mean(differences[rng.integers(0, len(pairs), (resamples,len(pairs)))], axis=1)
    return dict(result, status="exploratory", interval=np.quantile(means,[.025,.975]).tolist(),
        method="paired trip-cluster percentile bootstrap", resamples=resamples, seed=seed,
        limitation="Few trips and reused development validation; not a population or independent confirmation claim")


def fit_domain(rows, fields=("speed_mps","acceleration_mps2"), tail_fraction=.005, minimum_trips=2):
    if not rows or any(r["role"] != "train" for r in rows):
        raise ValueError("Domain fitting is training-only")
    if not 0 <= tail_fraction < .5:
        raise ValueError("Invalid tail probability")
    X = np.array([[r[k] for k in fields] for r in rows], float)
    if not np.isfinite(X).all():
        raise ValueError("Missing domain feature; no implicit imputation")
    trips = Counter(r["trip_key"] for r in rows)
    weights = np.array([1/trips[r["trip_key"]] for r in rows]); weights /= weights.sum()
    lower, upper = [], []
    for col in X.T:
        order = np.argsort(col, kind="stable"); cumulative = np.cumsum(weights[order])
        lower.append(float(np.interp(tail_fraction,cumulative,col[order])))
        upper.append(float(np.interp(1-tail_fraction,cumulative,col[order])))
    mean = weights@X
    cov = ((X-mean)*weights[:,None]).T@(X-mean)
    cov += np.eye(len(fields))*max(float(np.trace(cov))/len(fields),1.)*1e-6
    inverse = np.linalg.inv(cov)
    distances = np.einsum('ij,jk,ik->i',X-mean,inverse,X-mean)
    order = np.argsort(distances); cumulative = np.cumsum(weights[order])
    radius = float(np.interp(.995,cumulative,distances[order]))
    return {"fields": list(fields), "lower":lower,"upper":upper,"mean":mean.tolist(),"inverse_covariance":inverse.tolist(),
        "mahalanobis_limit":radius,"training_trips":sorted(trips),"eligible":len(trips)>=minimum_trips,
        "source_role":"train","threshold_scope":"fixed train empirical support; not calibrated OOD probability"}


def check_domain(model, row):
    values = [row.get(k) for k in model["fields"]]
    if any(v is None or not np.isfinite(v) for v in values):
        return {"supported":False,"reason":"missing_or_invalid_feature"}
    if not model["eligible"]:
        return {"supported":False,"reason":"insufficient_training_trips"}
    x = np.asarray(values); d=x-np.asarray(model["mean"])
    distance = float(d@np.array(model["inverse_covariance"])@d)
    supported = bool(np.all(x >= model["lower"]) and np.all(x <= model["upper"]) and distance <= model["mahalanobis_limit"]+1e-9)
    return {"supported":supported,"reason":None if supported else "outside_train_support","mahalanobis_squared":distance}
