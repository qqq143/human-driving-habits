"""Three forecasts sharing one feature order, sample set and postprocessor."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .common import METHODS


def postprocess(values, config):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite predictions; do not silently drop samples for one method")
    return np.clip(values, config["postprocess"]["minimum_mps"], config["postprocess"]["maximum_mps"])


@dataclass
class RidgeModel:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: np.ndarray
    alpha: float
    feature_order: list

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.feature_order) or not np.isfinite(X).all():
            raise ValueError("Invalid features or fixed feature order shape")
        return ((X - self.mean) / self.scale) @ self.coefficients + self.intercept

    def save(self, path):
        path = Path(path)
        with path.open("xb") as stream:
            np.savez_compressed(stream, mean=self.mean, scale=self.scale, coefficients=self.coefficients,
                                intercept=self.intercept, alpha=np.array(self.alpha), feature_order=np.asarray(self.feature_order))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as values:
            return cls(values["mean"], values["scale"], values["coefficients"], values["intercept"],
                       float(values["alpha"]), values["feature_order"].tolist())


def fit_grid(X, y, alphas, names):
    """Minimize ||Y - Z W - b||_F^2 + alpha ||W||_F^2; b unpenalized.

    The caller supplies TRAIN ONLY. Neither validation nor test can enter fit.
    Reuse one SVD for a small deterministic grid; no stochastic optimizer.
    """
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or y.ndim != 2 or len(X) != len(y) or len(X) < 2 or X.shape[1] != len(names):
        raise ValueError("Invalid or insufficient training arrays")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Training features/labels must be finite; no hidden imputation")
    mean, scale = X.mean(axis=0), X.std(axis=0, ddof=0)
    scale = np.where(scale == 0, 1.0, scale)
    intercept = y.mean(axis=0)
    U, singular, VT = np.linalg.svd((X-mean)/scale, full_matrices=False)
    projected = U.T @ (y-intercept)
    models = []
    for alpha in sorted(alphas):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        coefficients = VT.T @ ((singular / (singular**2 + alpha))[:, None] * projected)
        models.append(RidgeModel(mean.copy(), scale.copy(), coefficients, intercept.copy(), float(alpha), list(names)))
    return models


def predictions(X, model, config):
    past = round(config["history_seconds"] / config["sample_step_seconds"])
    future = np.arange(1, round(config["future_seconds"] / config["sample_step_seconds"]) + 1) * config["sample_step_seconds"]
    speed, acceleration = X[:, past], X[:, -1]
    raw = {"constant_speed": np.repeat(speed[:, None], len(future), axis=1),
           "constant_acceleration": speed[:, None] + acceleration[:, None] * future,
           "ridge": model.predict(X)}
    return {name: postprocess(raw[name], config) for name in METHODS}
