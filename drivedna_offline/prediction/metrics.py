"""Common-sample errors, complete-trip strata and non-cherry-picked cases."""
import numpy as np
import pandas as pd
from .common import METHODS, STRATA


def errors(actual, predicted):
    if actual.shape != predicted.shape or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("All methods must use exactly the same finite labels and samples")
    if actual.size == 0:
        return {"mae_mps": None, "rmse_mps": None, "forecast_points": 0}
    residual = predicted-actual
    return {"mae_mps": float(np.mean(np.abs(residual))), "rmse_mps": float(np.sqrt(np.mean(residual**2))),
            "forecast_points": int(residual.size)}


def evaluate_samples(samples, forecasts, config):
    if set(forecasts) != set(METHODS) or any(v.shape != samples.y.shape for v in forecasts.values()):
        raise ValueError("Three methods must use identical sample indices and forecast shapes")
    rows = []
    horizons = [(str(int(h))+"s", [round(h/config["sample_step_seconds"])-1]) for h in config["evaluation"]["horizons_seconds"]]
    horizons.append(("sequence", list(range(samples.y.shape[1]))))
    for trip in sorted(samples.metadata.trip_id.unique()):
        trip_mask = samples.metadata.trip_id.eq(trip).to_numpy()
        for stratum in ("all", *STRATA):
            mask = trip_mask if stratum == "all" else trip_mask & samples.metadata.stratum.eq(stratum).to_numpy()
            for method in METHODS:
                for horizon, columns in horizons:
                    rows.append({"role": samples.metadata.role.iloc[0], "trip_id": trip, "stratum": stratum,
                        "method": method, "horizon": horizon, "sample_windows": int(mask.sum()),
                        "independent_trips": int(mask.any()), "unit": "m/s",
                        **errors(samples.y[mask][:, columns], forecasts[method][mask][:, columns])})
    return rows


def expectations(metrics, config):
    """Numerical engineering target only; no population significance inference."""
    results = []
    for trip in sorted({m["trip_id"] for m in metrics if m["role"] == "test"}):
        lookup = {(m["method"],m["horizon"]):m for m in metrics if m["role"]=='test' and m["trip_id"]==trip and m["stratum"]=='all'}
        simple = min(lookup[(name,"sequence")]["rmse_mps"] for name in METHODS[:2])
        ridge = lookup[("ridge","sequence")]["rmse_mps"]
        gain = (simple-ridge)/simple if simple > 0 else None
        checks = {"sequence_rmse_gain": gain is not None and gain >= config["evaluation"]["minimum_relative_rmse_gain"]}
        for horizon in ("1s","2s","3s"):
            best = min(lookup[(name,horizon)]["mae_mps"] for name in METHODS[:2])
            checks[horizon+"_mae"] = lookup[("ridge",horizon)]["mae_mps"] <= best*(1+config["evaluation"]["maximum_horizon_mae_regression"])
        results.append({"trip_id":trip, "ridge_rmse_mps":ridge, "best_simple_rmse_mps":simple,
                        "relative_rmse_gain":gain, "checks":checks, "numeric_target_met":all(checks.values()),
                        "conclusion_scope": config["holdout_conclusion"]})
    return results


def select_cases(samples, forecasts, config):
    selected = {}
    for trip in sorted(samples.metadata.trip_id.unique()):
        indices = np.flatnonzero(samples.metadata.trip_id.eq(trip).to_numpy()).tolist()
        for tag, idx in zip(("first", "middle", "last"), (indices[0], indices[len(indices)//2], indices[-1])):
            selected.setdefault(idx,[]).append("fixed_"+tag)
        for method in METHODS:
            loss = np.sqrt(np.mean((forecasts[method]-samples.y)**2, axis=1))
            worst = sorted(indices, key=lambda i:(-loss[i], samples.metadata.iloc[i].sample_id))[:config["cases"]["worst_per_model_trip"]]
            for rank, idx in enumerate(worst,1):
                selected.setdefault(idx,[]).append(f"worst_{method}_{rank}")
    return [{"sample":samples.metadata.iloc[idx].to_dict(), "selection_reasons":reasons,
             "history_speed_mps":samples.history[idx].tolist(), "true_future_speed_mps":samples.y[idx].tolist(),
             "predictions_mps":{name:forecasts[name][idx].tolist() for name in METHODS},
             "sequence_errors":{name:errors(samples.y[idx],forecasts[name][idx]) for name in METHODS}}
            for idx,reasons in sorted(selected.items())]
