"""Compact causal features and residual Ridge experts, offline development only."""
from pathlib import Path

import numpy as np

from drivedna_offline.prediction.common import STRATA, file_digest, load_sealed, seal, write_json
from drivedna_offline.prediction.models import RidgeModel, postprocess
from drivedna_offline.round8.learning import balanced_weights, fit_weighted_grid


def features(X):
    """51 observed speeds and 50 observed accelerations, no label argument.

Features at fixed physical horizons reduce sensitivity to a single 0.1s
derivative. Sign and speed interactions allow unequal accel/decel behavior.
No centered filter, learned threshold, imputer or future sample is used.
"""
    X = np.asarray(X, float)
    if X.ndim != 2 or X.shape[1] != 101 or not np.isfinite(X).all() or (X[:, :51] < 0).any():
        raise ValueError("Require finite fixed 5-second SI history")
    v, a = X[:, :51], X[:, 51:]
    current = v[:, -1]
    arrays, names = [current, current**2], ["current_speed_mps", "current_speed_squared"]
    for steps in (5, 10, 15, 20, 30, 40, 50):
        arrays.append(v[:, -steps-1]-current)
        names.append("speed_delta_"+str(steps/10)+"s")
    for steps in (2, 5, 10, 20, 50):
        accel = (current-v[:, -steps-1])/(steps/10)
        arrays.append(accel)
        names.append("endpoint_accel_"+str(steps/10)+"s")
        if steps in (5, 10, 20):
            arrays.extend([np.maximum(accel, 0), np.minimum(accel, 0), current*accel])
            names.extend(["positive_accel_"+str(steps), "negative_accel_"+str(steps), "speed_times_accel_"+str(steps)])
    for steps in (5, 10, 20):
        arrays.append(a[:, -steps:].std(axis=1))
        names.append("accel_std_"+str(steps/10)+"s")
    arrays.extend([a[:, -10:].min(axis=1), a[:, -10:].max(axis=1), np.ptp(v[:, -11:], axis=1),
                   np.mean(v[:, -11:] <= .05, axis=1)])
    names.extend(["accel_min_1s", "accel_max_1s", "speed_range_1s", "near_zero_fraction_1s"])
    return np.column_stack(arrays), names


def regimes(X, task):
    v = np.asarray(X)[:, :51]
    change = v[:, -1]-v[:, -11]
    limit = task["strata"]["near_constant_abs_acceleration_mps2"]
    return np.select([np.max(v[:, -11:], axis=1) <= task["strata"]["stopped_max_mps"],
        change > limit, change < -limit], ["stopped", "accelerating", "decelerating"], default="near_constant")


class ResidualForecaster:
    def __init__(self, models, task, architecture, alpha, support, source_kind="real_driving"):
        self.models, self.task, self.architecture, self.alpha, self.support = models, task, architecture, alpha, support
        self.source_kind = source_kind

    def predict(self, X):
        basis, names = features(X)
        if names != self.models["global"].feature_order:
            raise ValueError("Frozen feature order differs")
        output = self.models["global"].predict(basis)
        labels = regimes(X, self.task)
        if self.architecture == "regime_residual":
            for label in STRATA:
                mask = labels == label
                if mask.any() and label in self.models:
                    output[mask] = self.models[label].predict(basis[mask])
        return postprocess(output+np.asarray(X)[:, 50, None], self.task)

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        for name, model in self.models.items():
            model.save(folder/(name+".npz"))
        write_json(folder/"model.json", seal({"schema": "residual-forecast-v1", "architecture": self.architecture,
            "alpha": self.alpha, "task": self.task, "support": self.support, "preprocessing_role": "train",
            "enabled_for_control": False, "source_kind": self.source_kind,
            "artifacts": {p.name: file_digest(p) for p in folder.glob("*.npz")}}))

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        spec = load_sealed(folder/"model.json")
        if spec["schema"] != "residual-forecast-v1" or spec["preprocessing_role"] != "train" or spec["enabled_for_control"]:
            raise ValueError("Unsupported forecast bundle")
        models = {}
        for name, checksum in spec["artifacts"].items():
            if Path(name).name != name or file_digest(folder/name) != checksum:
                raise ValueError("Model archive changed")
            models[Path(name).stem] = RidgeModel.load(folder/name)
        return cls(models, spec["task"], spec["architecture"], spec["alpha"], spec["support"], spec["source_kind"])


def train_candidates(training, task, config, *, source_kind="real_driving"):
    if not training.metadata.role.eq("train").all() or not len(training.X):
        raise ValueError("Training only; validation/test cannot fit preprocessing")
    basis, names = features(training.X)
    residual = training.y-training.X[:, 50, None]
    weights = balanced_weights(training.metadata)
    groups = {"global": np.ones(len(training.X), bool)}
    labels = regimes(training.X, task)
    if not np.array_equal(labels, training.metadata.stratum.to_numpy()):
        raise ValueError("Frozen input-only regimes disagree with metadata")
    support = {}
    for label in STRATA:
        mask = labels == label
        trip_count = int(training.metadata.loc[mask, "trip_key"].nunique())
        support[label] = {"training_windows": int(mask.sum()), "independent_trips": trip_count,
            "fallback": "global" if mask.sum() < config["minimum_regime_training_windows"] or trip_count < config["minimum_regime_training_trips"] else None}
        if support[label]["fallback"] is None:
            groups[label] = mask
    fitted = {}
    for label, mask in groups.items():
        # Keep original driver-balanced weights; normalization fixes penalty scale.
        w = weights[mask]/weights[mask].mean()
        fitted[label] = fit_weighted_grid(basis[mask], residual[mask], w, config["alphas"], names)
    candidates = {}
    for architecture in config["architectures"]:
        for i, alpha in enumerate(sorted(config["alphas"])):
            models = {k: v[i] for k, v in fitted.items() if architecture == "regime_residual" or k == "global"}
            candidates[architecture+"_"+format(alpha, "g")] = ResidualForecaster(models, task, architecture, alpha, support, source_kind)
    return candidates
