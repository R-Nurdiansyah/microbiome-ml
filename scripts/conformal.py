"""
Split (inductive) conformal prediction for regression models that are ALREADY FITTED
(scikit-learn estimators, Pipelines, GridSearchCV, XGBRegressor, ... anything with
.predict(X)).

Workflow (each step is its own command):
    cp = ConformalRegressor(model, method="absolute", confidence=0.9)
    cp.calibrate(X_cal, y_cal)                  # step 1: calibration set
    res = cp.check(X_test, y_test)              # step 2: test set, one row per sample
    cp.summary(X_test, y_test)                  # one-row table for this model
    pred, lower, upper = cp.predict_interval(X_new)   # new data without y

Terms
    confidence          target coverage = 1 - alpha (what you ask for)
    empirical_coverage  fraction of test samples whose true y is inside its interval
                        (what you get; mean of the `covered` column)

Methods
    absolute    |y - yhat|                        interval yhat +/- q (same width everywhere)
    asymmetric  y - yhat, each tail separately    [yhat - q_lo, yhat + q_hi]
    normalized  |y - yhat| / sigma(x)             yhat +/- q * sigma(x)
                needs a difficulty model sigma(x): call fit_normalizer(X_train, y_train)
                or pass a fitted sigma_model
    cqr         max(lo(x) - y, y - hi(x))         [lo(x) - q, hi(x) + q]
                needs fitted lower/upper quantile models (lower_model, upper_model)

Guarantee: if calibration and test samples are exchangeable (e.g. a random split of
the same population) and the calibration samples were NOT used to train the model,
P(y in interval) >= confidence on average over test samples.

Origin: a copy of machine_learning/inductive_conformal_regression/conformal_kit/core.py.
Two additions for microbiome-ml, marked "microbiome-ml-post addition" below:
    method_quantile()            the quantile step on its own (ConformalRegressor
                                 now calls it; behaviour unchanged)
    ConformalFromPredictions     calibration from predictions made elsewhere, such
                                 as out-of-fold predictions from cross-validation
                                 (used by scripts/conformal_posthoc.py)
"""

import numpy as np
import pandas as pd

METHODS = ("absolute", "asymmetric", "normalized", "cqr")


# ---------------------------------------------------------------------------
# Core conformal step
# ---------------------------------------------------------------------------
def conformal_quantile(scores, level):
    """k-th smallest calibration score, k = ceil((n + 1) * level).
    Returns +inf when the calibration set is too small for the level."""
    scores = np.sort(np.asarray(scores, dtype=float))
    n = scores.size
    k = int(np.ceil((n + 1) * level))
    return np.inf if k > n else scores[k - 1]


def in_interval(y_true, lower, upper):
    """Boolean array: True where lower <= y_true <= upper."""
    y_true = np.asarray(y_true, dtype=float)
    return (y_true >= lower) & (y_true <= upper)


def method_quantile(scores, method, confidence):
    """Calibrated quantile(s) of *scores* for *method* at *confidence*.

    microbiome-ml-post addition (was inline in ConformalRegressor.quantile).
    asymmetric returns (q_lo, q_hi), each tail at 1 - alpha/2; the other
    methods return one q.
    """
    if method == "asymmetric":
        scores = np.asarray(scores, dtype=float)
        tail = 1 - (1 - confidence) / 2
        return (
            conformal_quantile(-scores, tail),
            conformal_quantile(scores, tail),
        )
    return conformal_quantile(scores, confidence)


def _pred(model, X):
    return np.asarray(model.predict(X), dtype=float).ravel()


# ---------------------------------------------------------------------------
# Conformal wrapper for a fitted model
# ---------------------------------------------------------------------------
class ConformalRegressor:
    """
    Parameters
    ----------
    model        : fitted regressor (point prediction). Optional for method="cqr"
                   (then the point prediction is the midpoint of the quantile models).
    method       : "absolute" | "asymmetric" | "normalized" | "cqr"
    confidence   : target coverage 1 - alpha (default 0.9). Can be overridden later in
                   predict_interval / check / summary without recalibrating.
    name         : label used in tables (default: class name of the model)
    sigma_model  : (normalized) fitted model predicting |residual| from X
    lower_model, upper_model : (cqr) fitted quantile models, e.g. trained at
                   quantiles alpha/2 and 1 - alpha/2
    """

    def __init__(
        self,
        model=None,
        method="absolute",
        confidence=0.9,
        name=None,
        sigma_model=None,
        lower_model=None,
        upper_model=None,
    ):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if method != "cqr" and model is None:
            raise ValueError("model is required for this method")
        if method == "cqr" and (lower_model is None or upper_model is None):
            raise ValueError("method='cqr' needs lower_model and upper_model")
        if not 0 < confidence < 1:
            raise ValueError("confidence must be in (0, 1), e.g. 0.9")
        self.model = model
        self.method = method
        self.confidence = confidence
        self.name = (
            name or type(model if model is not None else lower_model).__name__
        )
        self.sigma_model = sigma_model
        self.lower_model = lower_model
        self.upper_model = upper_model
        self.scores_ = None

    # ---------------- normalized: difficulty model ----------------
    def fit_normalizer(
        self, X_train, y_train, sigma_model=None, cv=5, random_state=0
    ):
        """Fit sigma(x) for method='normalized' on the TRAINING data.

        Residuals are out-of-fold (cross_val_predict on a clone of `model`), so they
        reflect error on unseen data. sigma(x) is then a model of |residual| ~ X
        (default: a clone of `model`). Use the training set, never the calibration set.
        For a GridSearchCV pass gs.best_estimator_ to avoid re-tuning in every fold.
        """
        from sklearn.base import clone
        from sklearn.model_selection import KFold, cross_val_predict

        y_train = np.asarray(y_train, dtype=float)
        folds = KFold(cv, shuffle=True, random_state=random_state)
        oof = cross_val_predict(clone(self.model), X_train, y_train, cv=folds)
        abs_res = np.abs(y_train - oof)
        self.sigma_model = clone(
            sigma_model if sigma_model is not None else self.model
        )
        self.sigma_model.fit(X_train, abs_res)
        self._sigma_floor = max(0.01 * np.median(abs_res), 1e-12)
        return self

    def _sigma(self, X):
        if self.sigma_model is None:
            raise RuntimeError(
                "method='normalized' needs fit_normalizer(X_train, y_train) "
                "or a fitted sigma_model"
            )
        floor = getattr(self, "_sigma_floor", 1e-12)
        return np.maximum(_pred(self.sigma_model, X), floor)

    # ---------------- step 1: calibration ----------------
    def calibrate(self, X_cal, y_cal):
        """Compute nonconformity scores on the calibration set (not used for training)."""
        y_cal = np.asarray(y_cal, dtype=float)
        if self.method == "absolute":
            self.scores_ = np.abs(y_cal - _pred(self.model, X_cal))
        elif self.method == "asymmetric":
            self.scores_ = y_cal - _pred(self.model, X_cal)  # signed residuals
        elif self.method == "normalized":
            self.scores_ = np.abs(
                y_cal - _pred(self.model, X_cal)
            ) / self._sigma(X_cal)
        elif self.method == "cqr":
            lo, hi = _pred(self.lower_model, X_cal), _pred(
                self.upper_model, X_cal
            )
            self.scores_ = np.maximum(lo - y_cal, y_cal - hi)
        self.n_cal_ = y_cal.size
        return self

    def quantile(self, confidence=None):
        """Calibrated score quantile(s) for a confidence level."""
        if self.scores_ is None:
            raise RuntimeError("call calibrate(X_cal, y_cal) first")
        conf = self.confidence if confidence is None else confidence
        return method_quantile(self.scores_, self.method, conf)

    # ---------------- step 2: prediction / testing ----------------
    def predict_interval(self, X, confidence=None):
        """Return (pred, lower, upper) arrays for new samples."""
        q = self.quantile(confidence)
        if self.method == "cqr":
            lo, hi = _pred(self.lower_model, X), _pred(self.upper_model, X)
            pred = (
                _pred(self.model, X)
                if self.model is not None
                else (lo + hi) / 2
            )
            return pred, lo - q, hi + q
        pred = _pred(self.model, X)
        if self.method == "absolute":
            return pred, pred - q, pred + q
        if self.method == "normalized":
            s = self._sigma(X)
            return pred, pred - q * s, pred + q * s
        q_lo, q_hi = q  # asymmetric
        return pred, pred - q_lo, pred + q_hi

    def check(self, X_test, y_test, confidence=None):
        """Per-sample table: y_true, pred, lower, upper, width, covered, miss.
        miss = signed distance outside the interval (0 if covered,
        negative = below lower bound, positive = above upper bound)."""
        conf = self.confidence if confidence is None else confidence
        pred, lower, upper = self.predict_interval(X_test, conf)
        y = np.asarray(y_test, dtype=float)
        covered = in_interval(y, lower, upper)
        miss = np.where(
            y < lower, y - lower, np.where(y > upper, y - upper, 0.0)
        )
        return pd.DataFrame(
            {
                "model": self.name,
                "method": self.method,
                "confidence": conf,
                "n_cal": self.n_cal_,
                "sample": np.arange(y.size),
                "y_true": y,
                "pred": pred,
                "lower": lower,
                "upper": upper,
                "width": upper - lower,
                "covered": covered,
                "miss": miss,
            }
        )

    def summary(
        self,
        X_test,
        y_test,
        confidence=None,
        bin_by=None,
        n_bins=3,
        bin_name="bin",
    ):
        """One-row DataFrame summarising check(); see summarize()."""
        return summarize(
            self.check(X_test, y_test, confidence),
            bin_by=bin_by,
            n_bins=n_bins,
            bin_name=bin_name,
            n_cal=self.n_cal_,
        )

    # ---------------- persistence ----------------
    def save(self, path):
        """Save the calibrated object (models + scores) with joblib."""
        import joblib

        joblib.dump(self, path)

    @staticmethod
    def load(path):
        import joblib

        return joblib.load(path)


# ---------------------------------------------------------------------------
# microbiome-ml-post addition: calibration from predictions made elsewhere
# ---------------------------------------------------------------------------
PREDICTION_METHODS = ("absolute", "asymmetric", "normalized")


def _positive(sigma):
    if sigma is None:
        raise ValueError(
            "method='normalized' needs sigma (one value per sample)"
        )
    sigma = np.asarray(sigma, dtype=float).ravel()
    if not np.all(np.isfinite(sigma)) or np.any(sigma <= 0):
        raise ValueError("sigma must be finite and > 0 for every sample")
    return sigma


def prediction_scores(method, y, pred, sigma=None):
    """Nonconformity scores from true values and predictions made elsewhere."""
    y = np.asarray(y, dtype=float).ravel()
    pred = np.asarray(pred, dtype=float).ravel()
    if y.shape != pred.shape:
        raise ValueError(f"y has {y.size} values but pred has {pred.size}")
    if method == "absolute":
        return np.abs(y - pred)
    if method == "asymmetric":
        return y - pred  # signed residuals
    if method == "normalized":
        sigma = _positive(sigma)
        if sigma.shape != y.shape:
            raise ValueError(
                f"y has {y.size} values but sigma has {sigma.size}"
            )
        return np.abs(y - pred) / sigma
    raise ValueError(f"method must be one of {PREDICTION_METHODS}")


class ConformalFromPredictions:
    """Split conformal when the calibration predictions already exist.

    ConformalRegressor predicts the calibration set itself with one fitted
    model. Here the predictions come from elsewhere, for example out-of-fold
    predictions from cross-validation: every calibration sample is predicted
    by a model that did not train on it, and the test predictions come from
    one model refitted on all of them. That is the CV+ shortcut: coverage is
    guaranteed at >= 1 - 2*alpha in theory and is usually close to 1 - alpha.

        cp = ConformalFromPredictions("absolute", confidence=0.9, name="rf")
        cp.calibrate(y_cal, oof_pred)              # sigma_cal= for normalized
        lower, upper = cp.interval(test_pred)
        res = cp.check(y_test, test_pred)          # same columns as check()

    method: "absolute" | "asymmetric" | "normalized" (cqr needs quantile
    models, so it stays with ConformalRegressor).
    """

    def __init__(self, method="absolute", confidence=0.9, name="model"):
        if method not in PREDICTION_METHODS:
            raise ValueError(f"method must be one of {PREDICTION_METHODS}")
        if not 0 < confidence < 1:
            raise ValueError("confidence must be in (0, 1), e.g. 0.9")
        self.method = method
        self.confidence = confidence
        self.name = name
        self.scores_ = None

    def calibrate(self, y_cal, pred_cal, sigma_cal=None):
        """Scores from calibration truths and their (out-of-fold) predictions."""
        self.scores_ = prediction_scores(
            self.method, y_cal, pred_cal, sigma_cal
        )
        self.n_cal_ = self.scores_.size
        return self

    def quantile(self, confidence=None):
        if self.scores_ is None:
            raise RuntimeError("call calibrate(y_cal, pred_cal) first")
        conf = self.confidence if confidence is None else confidence
        return method_quantile(self.scores_, self.method, conf)

    def interval(self, pred, sigma=None, confidence=None):
        """(lower, upper) around predictions; sigma per sample for normalized."""
        pred = np.asarray(pred, dtype=float).ravel()
        q = self.quantile(confidence)
        if self.method == "absolute":
            return pred - q, pred + q
        if self.method == "normalized":
            s = _positive(sigma)
            return pred - q * s, pred + q * s
        q_lo, q_hi = q  # asymmetric
        return pred - q_lo, pred + q_hi

    def check(
        self,
        y_test,
        pred_test,
        sigma_test=None,
        confidence=None,
        sample_ids=None,
    ):
        """Per-sample table with the columns of ConformalRegressor.check.

        `sample` stays the row position (summarize() indexes bin_by with it);
        `sample_ids`, if given, adds a `sample_id` column beside it.
        """
        conf = self.confidence if confidence is None else confidence
        lower, upper = self.interval(pred_test, sigma_test, conf)
        y = np.asarray(y_test, dtype=float).ravel()
        pred = np.asarray(pred_test, dtype=float).ravel()
        covered = in_interval(y, lower, upper)
        miss = np.where(
            y < lower, y - lower, np.where(y > upper, y - upper, 0.0)
        )
        df = pd.DataFrame(
            {
                "model": self.name,
                "method": self.method,
                "confidence": conf,
                "n_cal": self.n_cal_,
                "sample": np.arange(y.size),
                "y_true": y,
                "pred": pred,
                "lower": lower,
                "upper": upper,
                "width": upper - lower,
                "covered": covered,
                "miss": miss,
            }
        )
        if sample_ids is not None:
            ids = [str(s) for s in sample_ids]
            if len(ids) != y.size:
                raise ValueError(f"{len(ids)} sample_ids for {y.size} samples")
            df.insert(5, "sample_id", ids)
        return df


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def summarize(per_sample, bin_by=None, n_bins=3, bin_name="bin", n_cal=None):
    """Summary table from one or more check() outputs.

    per_sample : DataFrame from check(), or a list of them (concatenated)
    bin_by     : optional 1-D array, same length as the test set, to report coverage
                 and width inside quantile bins (e.g. the true y, a covariate, site).
                 Marginal coverage can hide under-coverage in some regions.
    Returns one row per model x method x confidence.
    """
    if isinstance(per_sample, (list, tuple)):
        per_sample = pd.concat(per_sample, ignore_index=True)
    rows = []
    for (m, meth, conf), g in per_sample.groupby(
        ["model", "method", "confidence"], sort=False
    ):
        err = g.pred - g.y_true
        row = {"model": m, "method": meth, "confidence": conf}
        if n_cal is None and "n_cal" in g:
            row["n_cal"] = int(g["n_cal"].iloc[0])
        elif n_cal is not None:
            row["n_cal"] = n_cal
        row.update(
            {
                "n_test": len(g),
                "n_covered": int(g.covered.sum()),
                "empirical_coverage": g.covered.mean(),
                "mean_width": g.width.mean(),
                "median_width": g.width.median(),
                "rmse": float(np.sqrt(np.mean(err**2))),
                "mae": float(np.mean(np.abs(err))),
                "r2": float(1 - np.mean(err**2) / np.var(g.y_true)),
            }
        )
        if bin_by is not None:
            by = np.asarray(bin_by, dtype=float)[g["sample"].to_numpy()]
            edges = np.quantile(by, np.linspace(0, 1, n_bins + 1))
            b = np.clip(
                np.searchsorted(edges, by, side="right") - 1, 0, n_bins - 1
            )
            for i in range(n_bins):
                k = b == i
                row[f"{bin_name}{i + 1}_range"] = (
                    f"{edges[i]:.3g}-{edges[i + 1]:.3g}"
                )
                row[f"{bin_name}{i + 1}_coverage"] = g.covered.to_numpy()[
                    k
                ].mean()
                row[f"{bin_name}{i + 1}_width"] = g.width.to_numpy()[k].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def print_table(table, digits=3, save=None):
    """Print a summary table (all columns); optionally save it to CSV."""
    print(
        "confidence = target (1 - alpha); empirical_coverage = fraction of test y "
        "inside its interval"
    )
    with pd.option_context(
        "display.width",
        250,
        "display.max_columns",
        None,
        "display.float_format",
        f"{{:.{digits}f}}".format,
    ):
        print(table.to_string(index=False))
    if save:
        table.to_csv(save, index=False, float_format="%.4f")
        print(f"saved -> {save}")


def conformal_table(
    models,
    X_cal,
    y_cal,
    X_test,
    y_test,
    methods=("absolute",),
    confidence=0.9,
    X_train=None,
    y_train=None,
    quantile_models=None,
    bin_by=None,
    n_bins=3,
    bin_name="bin",
    print_results=True,
    save=None,
    save_per_sample=None,
):
    """Calibrate and test several fitted models in one call.

    models          : dict {name: fitted model}
    X_cal, X_test   : array/DataFrame, or dict {name: array} when models use
                      different feature sets (e.g. different transforms)
    methods         : any of METHODS
    confidence      : float or list of floats (no recalibration needed per level)
    X_train, y_train: needed only for method="normalized" (fits sigma(x) per model)
    quantile_models : needed only for method="cqr": {name: (lower_model, upper_model)}
    Returns (summary DataFrame, per-sample DataFrame).
    """
    pick = lambda X, name: X[name] if isinstance(X, dict) else X  # noqa: E731
    levels = list(confidence) if np.ndim(confidence) else [confidence]
    per_sample, n_cal = [], len(y_cal)
    for name, model in models.items():
        for meth in methods:
            kw = {}
            if meth == "cqr":
                if not quantile_models or name not in quantile_models:
                    print(f"skip {name}/cqr: no quantile_models[{name!r}]")
                    continue
                kw = dict(
                    lower_model=quantile_models[name][0],
                    upper_model=quantile_models[name][1],
                )
            cp = ConformalRegressor(model, meth, levels[0], name=name, **kw)
            if meth == "normalized":
                if X_train is None:
                    print(f"skip {name}/normalized: needs X_train, y_train")
                    continue
                cp.fit_normalizer(pick(X_train, name), y_train)
            cp.calibrate(pick(X_cal, name), y_cal)
            for conf in levels:
                per_sample.append(cp.check(pick(X_test, name), y_test, conf))
    samples = pd.concat(per_sample, ignore_index=True)
    table = summarize(samples, bin_by, n_bins, bin_name, n_cal=n_cal)
    if print_results:
        print_table(table)
    if save:
        table.to_csv(save, index=False, float_format="%.4f")
    if save_per_sample:
        samples.to_csv(save_per_sample, index=False, float_format="%.4f")
    return table, samples
