"""Tests for scripts/conformal.py: the conformal_kit copy and its additions."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import conformal  # noqa: E402
from conformal import ConformalFromPredictions  # noqa: E402


def _data(n, seed=0, hetero=False):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 5, size=(n, 3))
    scale = 0.2 + 0.4 * X[:, 0] if hetero else 0.5
    y = 2 * X[:, 0] - X[:, 1] + rng.normal(0, 1, n) * scale
    return X, y


class _Sigma:
    """A fixed, positive difficulty model."""

    def predict(self, X):
        return 0.2 + 0.4 * np.asarray(X)[:, 0]


def test_quantile_is_the_kth_smallest_score():
    scores = np.arange(1, 11, dtype=float)  # n = 10
    assert conformal.conformal_quantile(scores, 0.5) == 6.0  # k = ceil(5.5)
    assert conformal.conformal_quantile(scores, 0.9) == 10.0  # k = ceil(9.9)
    # k = ceil(10.45) = 11 > n: too few scores for 95%
    assert np.isinf(conformal.conformal_quantile(scores, 0.95))


def test_method_quantile_reads_both_tails_for_asymmetric():
    scores = np.array([-3.0, -1.0, 0.0, 1.0, 2.0, 5.0])
    q_lo, q_hi = conformal.method_quantile(scores, "asymmetric", 0.5)
    assert (q_lo, q_hi) == (3.0, 5.0)  # each tail at 0.75: k = 6 of 6
    assert conformal.method_quantile(scores, "absolute", 0.5) == 1.0


@pytest.mark.parametrize("method", ["absolute", "asymmetric"])
def test_from_predictions_matches_conformal_regressor(method):
    """The same numbers through either route give the same table."""
    X, y = _data(600)
    model = LinearRegression().fit(X[:200], y[:200])
    X_cal, y_cal, X_test, y_test = X[200:400], y[200:400], X[400:], y[400:]
    ref = conformal.ConformalRegressor(model, method, 0.9, name="lr")
    ref.calibrate(X_cal, y_cal)
    new = ConformalFromPredictions(method, 0.9, name="lr")
    new.calibrate(y_cal, model.predict(X_cal))
    for level in (0.8, 0.9, 0.95):
        pd.testing.assert_frame_equal(
            ref.check(X_test, y_test, confidence=level),
            new.check(y_test, model.predict(X_test), confidence=level),
        )


def test_normalized_from_predictions_matches_a_sigma_model():
    X, y = _data(600, hetero=True)
    model = LinearRegression().fit(X[:200], y[:200])
    X_cal, y_cal, X_test, y_test = X[200:400], y[200:400], X[400:], y[400:]
    ref = conformal.ConformalRegressor(
        model, "normalized", 0.9, name="lr", sigma_model=_Sigma()
    ).calibrate(X_cal, y_cal)
    new = ConformalFromPredictions("normalized", 0.9, name="lr").calibrate(
        y_cal, model.predict(X_cal), _Sigma().predict(X_cal)
    )
    pd.testing.assert_frame_equal(
        ref.check(X_test, y_test),
        new.check(y_test, model.predict(X_test), _Sigma().predict(X_test)),
    )


def test_coverage_reaches_the_target_on_exchangeable_data():
    coverage = []
    for seed in range(20):
        X, y = _data(900, seed=seed)
        model = LinearRegression().fit(X[:300], y[:300])
        cp = ConformalFromPredictions("absolute", 0.9)
        cp.calibrate(y[300:600], model.predict(X[300:600]))
        lower, upper = cp.interval(model.predict(X[600:]))
        coverage.append(np.mean((y[600:] >= lower) & (y[600:] <= upper)))
    # the target is 0.9; 20 draws of 300 test samples each
    assert np.mean(coverage) >= 0.88


def test_check_keeps_the_columns_and_adds_sample_ids():
    cp = ConformalFromPredictions("absolute", 0.9, "m")
    cp.calibrate(np.arange(20.0), np.zeros(20))  # scores 0..19
    # k = ceil(21 * 0.9) = 19 -> q = 18
    res = cp.check([0.0, 30.0], [0.0, 0.0], sample_ids=["a", "b"])
    assert list(res.columns) == [
        "model",
        "method",
        "confidence",
        "n_cal",
        "sample",
        "sample_id",
        "y_true",
        "pred",
        "lower",
        "upper",
        "width",
        "covered",
        "miss",
    ]
    assert res["lower"].tolist() == [-18.0, -18.0]
    assert res["upper"].tolist() == [18.0, 18.0]
    assert res["covered"].tolist() == [True, False]
    assert res["miss"].tolist() == [0.0, 12.0]
    assert conformal.summarize(res).loc[0, "empirical_coverage"] == 0.5


def test_too_few_calibration_samples_give_an_infinite_interval():
    cp = ConformalFromPredictions("absolute", 0.9).calibrate(
        np.zeros(5), np.zeros(5)
    )  # k = ceil(6 * 0.9) = 6 > 5
    lower, upper = cp.interval([1.0])
    assert np.isneginf(lower[0]) and np.isposinf(upper[0])


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError):
        ConformalFromPredictions("cqr")
    with pytest.raises(ValueError):
        ConformalFromPredictions("absolute", confidence=1.0)
    cp = ConformalFromPredictions("normalized")
    with pytest.raises(ValueError, match="sigma"):
        cp.calibrate([1.0, 2.0], [1.0, 2.0])
    with pytest.raises(ValueError, match="sigma"):
        cp.calibrate([1.0, 2.0], [1.0, 2.0], [1.0, 0.0])
    with pytest.raises(ValueError, match="values"):
        ConformalFromPredictions().calibrate([1.0], [1.0, 2.0])
    with pytest.raises(RuntimeError):
        ConformalFromPredictions().quantile()
    with pytest.raises(ValueError, match="sample_ids"):
        ConformalFromPredictions().calibrate([0.0] * 9, [0.0] * 9).check(
            [1.0], [1.0], sample_ids=["a", "b"]
        )
