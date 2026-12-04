"""Synthetic engineering samples; these do not count as real model performance."""
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from drivedna_offline.development.forecast_model import features, regimes, train_candidates, ResidualForecaster
from drivedna_offline.prediction.common import read_json
from drivedna_offline.prediction.windows import Samples


@pytest.fixture
def setup():
    task = read_json("configs/prediction_task.json")
    config = read_json("configs/forecast_development.json")
    config.update(alphas=[100.], minimum_regime_training_windows=2)
    times = np.arange(-50, 1)/10
    histories = np.array([np.full(51, 0.), np.full(51, 4.), 5+.4*times, 5-.4*times]*4)
    X = np.column_stack([histories, np.diff(histories, axis=1)/.1])
    y = X[:, 50, None]+np.arange(1, 31)[None, :]*.01
    meta = pd.DataFrame({"dataset_id": "synthetic_fixture", "driver_id": ["a", "b"]*8,
        "trip_key": ["a/t1"]*8+["b/t2"]*8, "role": "train", "stratum": regimes(X, task)})
    return task, config, Samples(X, y, histories, meta, [])


def test_features_are_causal_fixed_and_input_only(setup):
    task, _, batch = setup
    basis, names = features(batch.X)
    assert basis.shape == (16, len(names)) and len(set(names)) == len(names)
    batch.y[:] = 9000
    assert np.array_equal(features(batch.X)[0], basis)
    assert list(regimes(batch.X, task)[:4]) == ["stopped", "near_constant", "accelerating", "decelerating"]
    with pytest.raises(ValueError):
        features(np.column_stack([batch.X, batch.y]))
    invalid = batch.X.copy()
    invalid[0, 1] = np.nan
    with pytest.raises(ValueError):
        features(invalid)


def test_preprocessing_train_only_and_persistent_predictions(setup, tmp_path):
    task, config, training = setup
    candidates = train_candidates(training, task, config, source_kind="synthetic_fixture")
    for name, model in candidates.items():
        old_mean = model.models["global"].mean.copy()
        original = model.predict(training.X)
        assert original.shape == training.y.shape
        assert np.isfinite(original).all() and (original >= 0).all() and (original <= 90).all()
        model.save(tmp_path/name)
        restored = ResidualForecaster.load(tmp_path/name)
        np.testing.assert_allclose(original, restored.predict(training.X), rtol=0, atol=1e-12)
        assert restored.source_kind == "synthetic_fixture"
        model.predict(training.X+100)
        assert np.array_equal(old_mean, model.models["global"].mean)
    bad = deepcopy(training)
    bad.metadata["role"] = "validation"
    with pytest.raises(ValueError, match="Training only"):
        train_candidates(bad, task, config)


def test_rare_regime_falls_back_without_fitting_validation(setup):
    task, config, training = setup
    config["minimum_regime_training_windows"] = 100
    candidate = train_candidates(training, task, config, source_kind="synthetic_fixture")["regime_residual_100"]
    assert set(candidate.models) == {"global"}
    assert all(x["fallback"] == "global" for x in candidate.support.values())
    assert len(candidate.predict(training.X)) == len(training.y)


def test_identical_input_training_is_deterministic(setup):
    task, config, training = setup
    first = train_candidates(training, task, config, source_kind="synthetic_fixture")
    second = train_candidates(training, task, config, source_kind="synthetic_fixture")
    for name in first:
        np.testing.assert_allclose(first[name].predict(training.X), second[name].predict(training.X), rtol=0, atol=1e-12)


def test_selection_rejects_per_user_regression_and_unequal_samples(setup):
    from drivedna_offline.development.forecast_study import select
    _, config, _ = setup
    records = []
    groups = [("driver_equal", "all", "all", "sequence"), ("driver", "a", "all", "sequence"),
        ("driver_equal", "all", "all", "1s"), ("driver_equal", "all", "accelerating", "sequence")]
    for method in ("constant_speed", "candidate"):
        for scope, group, stratum, horizon in groups:
            score = 1. if method == "constant_speed" else 1.2 if scope == "driver" else .8
            records.append({"method": method, "scope": scope, "group": group, "stratum": stratum,
                "horizon": horizon, "sample_windows": 200, "rmse_mps": score, "mae_mps": score})
    metrics = pd.DataFrame(records)
    result = select(metrics, ["candidate"], config)
    assert result["selected"] is None
    assert not result["trials"][0]["checks"]["each_user"]
    metrics.loc[(metrics.method == "candidate") & (metrics.scope == "driver"), "sample_windows"] = 199
    with pytest.raises(ValueError, match="identical"):
        select(metrics, ["candidate"], config)
