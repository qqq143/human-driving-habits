"""Common-sample comparisons, including the unchanged original validation cohort."""
import numpy as np
import pandas as pd

from drivedna_offline.prediction.windows import Samples
from drivedna_offline.round8.metrics import grouped_metrics


def subset(batch, mask):
    mask = np.asarray(mask)
    return Samples(batch.X[mask], batch.y[mask], batch.history[mask],
                   batch.metadata.loc[mask].reset_index(drop=True), [])


def original_cohort(batch, original):
    """A bigger validation pool cannot masquerade as an old-cohort improvement."""
    ids = original.metadata.sample_id
    mask = batch.metadata.sample_id.isin(ids).to_numpy()
    found = batch.metadata.loc[mask].sample_id
    if len(found) != len(ids) or set(found) != set(ids):
        raise ValueError("Original validation samples changed or disappeared")
    order = original.metadata.set_index("sample_id").loc[found].index
    positions = original.metadata.set_index("sample_id").assign(position=np.arange(len(ids))).loc[order, "position"]
    for name in ("X", "y", "history"):
        if not np.array_equal(getattr(batch, name)[mask], getattr(original, name)[positions]):
            raise ValueError("Original validation values changed: "+name)
    return mask


def score(batch, forecasts, task, original_mask):
    if not batch.metadata.role.eq("validation").all():
        raise ValueError("Only development validation can be scored here")
    rows = []
    for cohort, mask in (("all_validation", np.ones(len(batch.y), bool)),
                         ("original_validation", original_mask), ("added_validation", ~original_mask)):
        if not mask.any():
            continue
        metrics = grouped_metrics(subset(batch, mask), {k: v[mask] for k, v in forecasts.items()}, task, cohort)
        rows.extend(r for r in metrics if r["scope"] not in ("vehicle", "driver_vehicle"))
    return pd.DataFrame(rows)


def verdict(metrics, config):
    """Fixed candidate vs its pre-expansion version, with per-user guardrails."""
    rows = metrics[(metrics.experiment == "original_validation") &
                   (metrics.stratum == "all") & (metrics.horizon == "sequence")]
    before = rows[rows.method == "previous_residual"].set_index(["scope", "group"])
    after = rows[rows.method == "pooled_residual"].set_index(["scope", "group"])
    if not before.index.equals(after.index) or not np.array_equal(before.sample_windows, after.sample_windows):
        raise ValueError("Development verdict requires identical samples")
    old, new = (float(df.loc[("driver_equal", "all"), "rmse_mps"]) for df in (before, after))
    users = before.index.get_level_values("scope") == "driver"
    if not users.any():
        raise ValueError("No users to evaluate")
    checks = {"original_cohort_gain": new <= old*(1-config["minimum_relative_rmse_gain"]),
              "each_user": bool((after.loc[users, "rmse_mps"] <= before.loc[users, "rmse_mps"]+
                  config["maximum_user_rmse_regression"]*np.maximum(before.loc[users, "rmse_mps"], .01)).all())}
    return {"status": "passed" if all(checks.values()) else "not_passed", "checks": checks,
            "reference_rmse_mps": old, "candidate_rmse_mps": new,
            "relative_gain": 1-new/old if old else None,
            "comparison": "same original validation samples; expanded vs previous fixed residual architecture",
            "independent_test": "not_executed", "enabled_for_control": False}
