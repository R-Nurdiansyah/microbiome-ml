#!/usr/bin/env python3
"""Post-hoc conformal prediction intervals for the winners of a finished sweep.

The sweeps (feature -> label -> hypertune, tallied by scripts/tally_stages.py)
pick one setting per label and CV scheme. This script puts a prediction
interval around that setting's holdout predictions. It reads the sweep's
outputs and never writes into them.

For each pick:

1. Find its run: <stage-root>/<stage>/<run-set>/<combo>/holdout_<g>/ (the
   baseline stage has no combo folder).
2. Rebuild its data the way `pipeline_steps.py cv` did: the prepared dataset
   (`outputs.prepared_dir` in the combo's resolved_config.yaml), the saved
   holdout and CV-fold files, the label variant, and the feature recipe
   fitted on the holdout's training samples.
3. Build the picked model: the picks table's model, with the tuned
   parameters and feature columns its record in the run's
   cv_results/results.ndjson holds, constructed and wrapped the way CV did.
   The pick is the best mean R2 over all CV schemes, so it can differ from
   the run's own winner for this one scheme (best_models/); that winner is
   used only when no model is named (--combo-dir without --model).
4. Calibrate: out-of-fold predictions on holdout-train with the scheme's own
   folds. Every training sample is predicted by a model that never saw its
   fold (its bioproject or site cluster, for a grouped scheme), so the
   residuals look like errors on new groups.
5. Refit the clone on all of holdout-train and predict the holdout test.
   The redo_1 sweeps ran with the holdout test off, so this is also the
   pick's first holdout R2.
6. Intervals from conformal.ConformalFromPredictions (absolute, asymmetric,
   normalized) at each confidence level. normalized takes sigma(x) from a
   random forest fitted on the out-of-fold |residuals|; its own out-of-fold
   predictions give sigma for the calibration samples.

Coverage: this is the CV+ shortcut (one refitted model, out-of-fold scores).
Its guarantee is >= 1 - 2*alpha; in practice it is usually close to
1 - alpha, and the holdout coverage in summary.csv shows which. Under a group
holdout the calibration and test samples are only roughly exchangeable, so
read coverage_by_group.csv as well as the overall number.

Usage, on the HPC from this repository:

    pixi run python scripts/conformal_posthoc.py \\
        --picks ML_outputs_2/tally/ITS_marine_bioproject/picks.tsv \\
        --stage-root ML_outputs_2 \\
        --out ML_outputs_2/conformal/ITS_marine_bioproject

    # one run by hand instead of a picks table
    pixi run python scripts/conformal_posthoc.py \\
        --combo-dir ML_outputs_2/hypertune/ITS_marine_bioproject/relabund_prev0 \\
        --label comb_temperature --scheme bioproject \\
        --out ML_outputs_2/conformal/one_run

Outputs under --out. Each job writes its own folder; the top-level tables
are rebuilt from every job folder after each job, so several runs into the
same --out add up, and a rerun replaces only its own job's rows:
    summary.csv            one row per label x scheme x method x confidence:
                           coverage, widths, q, holdout R2 / RMSE / MAE,
                           coverage and width per third of the label, and
                           how wide the interval is against the label's own
                           spread (relative_width) and against a no-model
                           interval around the mean (width_vs_baseline)
    coverage_by_group.csv  coverage and width per holdout test group
    status.tsv             one row per job folder: its latest status, and why
    run_log.jsonl          one line per run: inputs, options, commit, jobs
    <label>/<scheme>/status.json            this job's latest status
    <label>/<scheme>/summary.csv            this job's rows of summary.csv
    <label>/<scheme>/coverage_by_group.csv  this job's rows of that table
    <label>/<scheme>/per_sample.csv         the interval of every test sample
    <label>/<scheme>/oof_calibration.csv    out-of-fold predictions on train
    <label>/<scheme>/feature_selection.tsv  the recipe's per-taxon report
A job whose latest run failed stays in status.tsv but is kept out of the
other two tables.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import polars as pl
import scipy.sparse as sp
import yaml  # type: ignore[import-untyped]
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import PredefinedSplit, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent))
import conformal  # noqa: E402

LOGGER = logging.getLogger("conformal_posthoc")

METHODS = conformal.PREDICTION_METHODS
DEFAULT_CONFIDENCE = (0.8, 0.9, 0.95)
PICKS_COLUMNS = {
    "holdout_grouping",
    "label",
    "stage",
    "combo",
    "target_transform",
    "scheme",
}


# ----------------------------------------------------------------------------
# where a pick's run lives
# ----------------------------------------------------------------------------
@dataclass
class Job:
    """One pick: a label (variant included) x CV scheme of one sweep run."""

    label: str  # the run's label, e.g. ph or ph@yeo_johnson
    scheme: str
    holdout: str  # holdout directory token: bioproject, spatial, ...
    combo_dir: Path
    stage: str = ""
    combo: str = ""
    # the picked model, as the picks table names it (rf, svm, xgb, ...);
    # empty: the run's own CV winner (best_models/)
    model: str = ""
    params_text: str = ""  # the picks table's params column, to cross-check

    @property
    def holdout_dir(self) -> Path:
        return self.combo_dir / f"holdout_{self.holdout}"

    @property
    def splits_dir(self) -> Path:
        return self.holdout_dir / "splits"

    @property
    def run_dir(self) -> Path:
        return self.holdout_dir / "runs" / self.label / self.scheme

    @property
    def best_dir(self) -> Path:
        """best_models/<label>/<scheme>. The export writes a variant's
        folder with `_` for `@` (geo_oxy@log1p -> geo_oxy_log1p), so that
        name is tried too, then the only <folder>/<scheme> there is."""
        root = self.run_dir / "best_models"
        for name in (self.label, self.label.replace("@", "_")):
            if (root / name / self.scheme).is_dir():
                return root / name / self.scheme
        found = [p for p in root.glob(f"*/{self.scheme}") if p.is_dir()]
        if len(found) == 1:
            return found[0]
        return root / self.label / self.scheme

    @property
    def tag(self) -> str:
        return f"{self.label}/{self.scheme}"


def matching_scheme(holdout: str) -> str:
    """The CV scheme that mirrors a holdout: the holdout's own grouping, and
    site clusters for a spatial holdout."""
    token = str(holdout).lower()
    if token.startswith("spatial"):
        return "spatial_cluster"
    return token


def scheme_wanted(
    scheme: str, holdout: str, schemes: Union[str, Sequence[str]]
) -> bool:
    """`schemes`: "matching" (default), "all", or a list of scheme names."""
    if isinstance(schemes, str):
        if schemes == "all":
            return True
        if schemes == "matching":
            return scheme == matching_scheme(holdout)
        return scheme == schemes
    return scheme in set(schemes)


def combo_dir_for(
    stage_root: Path, stage: str, run_set: str, combo: str
) -> Path:
    """<root>/<stage>/<run-set>/<combo>, or <root>/<stage>/<run-set> for a
    stage that is one run rather than a sweep of combos (baseline)."""
    base = Path(stage_root) / str(stage) / str(run_set)
    sweep = base / str(combo)
    return sweep if sweep.is_dir() else base


def jobs_from_picks(
    picks_path: Union[str, Path],
    stage_root: Union[str, Path],
    run_set: Optional[str] = None,
    schemes: Union[str, Sequence[str]] = "matching",
    labels: Optional[Sequence[str]] = None,
) -> List[Job]:
    """Jobs for the rows of a tally_stages.py picks.tsv.

    `run_set` (the <dataset>_<holdout> folder name) defaults to the folder
    the picks table is in, as tally_stages.py lays it out.
    """
    from microbiome_ml.transforms.labels import variant_name

    picks_path = Path(picks_path)
    picks = pl.read_csv(picks_path, separator="\t", infer_schema_length=10000)
    missing = PICKS_COLUMNS - set(picks.columns)
    if missing:
        raise ValueError(f"{picks_path} lacks columns {sorted(missing)}")
    run_set = run_set or picks_path.parent.name
    keep = set(labels) if labels else None

    jobs: List[Job] = []
    seen_labels = set()
    for row in picks.iter_rows(named=True):
        base = str(row["label"])
        transform = row.get("target_transform") or "none"
        label = variant_name(base, str(transform))
        if keep is not None and base not in keep and label not in keep:
            continue
        seen_labels.add(label)
        holdout = str(row["holdout_grouping"])
        scheme = str(row["scheme"])
        if not scheme_wanted(scheme, holdout, schemes):
            continue
        jobs.append(
            Job(
                label=label,
                scheme=scheme,
                holdout=holdout,
                combo_dir=combo_dir_for(
                    Path(stage_root), row["stage"], run_set, row["combo"]
                ),
                stage=str(row["stage"]),
                combo=str(row["combo"]),
                model=str(row.get("model") or ""),
                params_text=str(row.get("params") or ""),
            )
        )
    for label in sorted(seen_labels - {j.label for j in jobs}):
        LOGGER.warning(
            "label %s: no picks row for schemes=%s; skipped", label, schemes
        )
    return jobs


def job_from_dir(
    combo_dir: Union[str, Path],
    label: str,
    scheme: Optional[str] = None,
    holdout: Optional[str] = None,
    model: Optional[str] = None,
) -> Job:
    """A job for one run named by hand. `holdout` defaults to the only
    holdout_* folder; `scheme` to the one matching the holdout; `model`
    (rf, svm, xgb, ...) to the run's own CV winner."""
    combo_dir = Path(combo_dir)
    if holdout is None:
        found = sorted(
            p.name[len("holdout_") :]
            for p in combo_dir.glob("holdout_*")
            if p.is_dir()
        )
        if len(found) != 1:
            raise ValueError(
                f"{combo_dir}: pass --holdout, found holdout folders {found}"
            )
        holdout = found[0]
    return Job(
        label=label,
        scheme=scheme or matching_scheme(holdout),
        holdout=holdout,
        combo_dir=combo_dir,
        stage=combo_dir.parent.parent.name,
        combo=combo_dir.name,
        model=model or "",
    )


# ----------------------------------------------------------------------------
# the model: the tally's pick, or the run's own CV winner
# ----------------------------------------------------------------------------
@dataclass
class BestModel:
    estimator: Any  # unfitted, with the tuned parameters set
    params: Dict[str, Any]
    feature_set: Optional[str]
    feature_names: Optional[List[str]]
    model_file: Path
    source: str = "run_winner"  # or "pick"


def load_best(best_dir: Union[str, Path]) -> BestModel:
    """The winner of one label x scheme, as best_models/ exported it.

    Clone, then the tuned parameters: what the holdout trainer does
    (ModelTrainer._clone_estimator), so a target-transform wrapper and its
    regressor's settings come along.
    """
    from microbiome_ml.train.results import CV_Result

    best_dir = Path(best_dir)
    records = [
        json.loads(line)
        for line in (best_dir / "results.ndjson").read_text().splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"{best_dir / 'results.ndjson'} has no record")
    if len(records) > 1:
        LOGGER.warning(
            "%s holds %d records; using the first", best_dir, len(records)
        )
    record = records[0]
    models = sorted((best_dir / "models").rglob("*.pkl")) + sorted(
        (best_dir / "models").rglob("*.pkl.gz")
    )
    if len(models) != 1:
        raise ValueError(
            f"{best_dir / 'models'}: expected one model pickle, "
            f"found {len(models)}"
        )
    estimator = clone(CV_Result.load_model(models[0]))
    params = dict(record.get("best_params") or {})
    if params:
        estimator.set_params(**params)
    names = record.get("feature_names")
    return BestModel(
        estimator=estimator,
        params=params,
        feature_set=record.get("feature_set"),
        feature_names=list(names) if names else None,
        model_file=models[0],
    )


# The models whose own threads share one copy of the data; CV runs their
# folds one after another and gives the threads to the model (cv.py).
THREADED_MODELS = frozenset(
    {"RandomForestRegressor", "ExtraTreesRegressor", "XGBRegressor"}
)


def params_text(params: Dict[str, Any]) -> str:
    """Parameters as the picks table writes them: `k=v, ...` by key, or
    `defaults`."""
    if not params:
        return "defaults"
    return ", ".join(f"{k}={params[k]}" for k in sorted(params))


def build_estimator(
    model: str,
    params: Dict[str, Any],
    transform: Optional[str] = None,
    n_jobs: Optional[int] = None,
) -> Any:
    """A fresh estimator built the way CrossValidator built it.

    The same constructor and seed (cv._MODEL_CONSTRUCTORS), the tuned
    parameters as CV recorded them (already in the estimator's own keys),
    the model's threads where it has them, then the target-transform
    wrapper for a label variant.
    """
    from microbiome_ml.train.cv import (
        _MODEL_CONSTRUCTORS,
        _resolve_model_alias,
    )
    from microbiome_ml.transforms.labels import wrap_target

    estimator = _MODEL_CONSTRUCTORS[_resolve_model_alias(model)]()
    if params:
        estimator.set_params(**params)
    if n_jobs and "n_jobs" in estimator.get_params():
        estimator.set_params(n_jobs=n_jobs)
    return wrap_target(estimator, transform)


def load_pick(job: Job, n_jobs: Optional[int] = None) -> BestModel:
    """The tally's picked model for *job*, rebuilt from the run's CV record.

    The picked model need not be the run's own winner: the tally picks the
    best mean pooled R2 over all CV schemes, while best_models/ holds each
    scheme's best. cv_results/results.ndjson keeps every model the run
    cross-validated, with its tuned parameters and feature columns, so the
    pick is rebuilt from its record (models are not pickled there).
    """
    from microbiome_ml.train.cv import (
        _MODEL_CONSTRUCTORS,
        _resolve_model_alias,
    )
    from microbiome_ml.transforms.labels import (
        estimator_name,
        split_label_variant,
    )

    path = job.run_dir / "cv_results" / "results.ndjson"
    records = [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    key = _resolve_model_alias(job.model)
    wanted = estimator_name(_MODEL_CONSTRUCTORS[key]())
    mine = [r for r in records if r.get("model") == wanted]
    if not mine:
        found = sorted({str(r.get("model")) for r in records})
        raise ValueError(
            f"{path}: no {wanted} record for the picked model "
            f"{job.model!r}; it has {found}"
        )
    # one record per model after a grid search; with several (plain `run`
    # over a list of settings) the best pooled R2 is the scheme's choice
    record = max(
        mine,
        key=lambda r: (
            r.get("pooled_validation_r2")
            if r.get("pooled_validation_r2") is not None
            else float("-inf")
        ),
    )
    params = dict(record.get("best_params") or {})
    if job.params_text and job.params_text != params_text(params):
        LOGGER.warning(
            "%s: picks table says params %r, the run's %s record has %r; "
            "using the record",
            job.tag,
            job.params_text,
            wanted,
            params_text(params),
        )
    _, transform = split_label_variant(job.label)
    names = record.get("feature_names")
    return BestModel(
        estimator=build_estimator(key, params, transform, n_jobs),
        params=params,
        feature_set=record.get("feature_set"),
        feature_names=list(names) if names else None,
        model_file=path,
        source="pick",
    )


def load_model(job: Job, n_jobs: Optional[int] = None) -> BestModel:
    """The picked model when the job names one, else the run's winner."""
    if job.model:
        return load_pick(job, n_jobs)
    LOGGER.info("%s: no model named; using the run's CV winner", job.tag)
    return load_best(job.best_dir)


# ----------------------------------------------------------------------------
# the run's data, rebuilt
# ----------------------------------------------------------------------------
@dataclass
class Matrices:
    X_train: Any
    y_train: np.ndarray
    train_ids: List[str]
    folds: np.ndarray
    X_test: Any
    y_test: np.ndarray
    test_ids: List[str]
    test_groups: Optional[List[str]]
    group_col: Optional[str]
    feature_set: str
    n_features: int


def read_config(combo_dir: Path) -> Dict[str, Any]:
    """The combo's resolved_config.yaml (config.yaml if that is missing)."""
    for name in ("resolved_config.yaml", "config.yaml"):
        path = Path(combo_dir) / name
        if path.exists():
            with path.open() as fh:
                return yaml.safe_load(fh) or {}
    raise FileNotFoundError(f"no resolved_config.yaml in {combo_dir}")


def prepared_path(cfg: Dict[str, Any], override: Optional[str]) -> Path:
    """The prepared dataset the sweep's jobs loaded."""
    if override:
        return Path(override)
    for section, key in (
        ("outputs", "prepared_dir"),
        ("sweep", "base_prepared"),
    ):
        value = (cfg.get(section) or {}).get(key)
        if value:
            return Path(value)
    raise ValueError(
        "no outputs.prepared_dir or sweep.base_prepared in the config; "
        "pass --dataset"
    )


def pick_group_column(
    columns: Sequence[str], holdout: str, requested: Optional[str] = None
) -> Optional[str]:
    """The holdout.csv column to report coverage by: the requested one, the
    holdout's grouping, a site-cluster column, or bioproject."""
    cols = set(columns)
    if requested:
        if requested not in cols:
            raise ValueError(f"--group-col {requested!r} not in holdout.csv")
        return requested
    candidates = [str(holdout)]
    if str(holdout).startswith("spatial"):
        candidates += ["spatial_cluster", "cluster"]
    candidates += ["bioproject", "spatial_cluster", "cluster"]
    for name in candidates:
        if name in cols:
            return name
    return None


def build_matrices(
    job: Job,
    cfg: Dict[str, Any],
    dataset_path: Path,
    best: BestModel,
    out_dir: Path,
    group_col: Optional[str] = None,
) -> Matrices:
    """Train and test matrices for *job*, as its CV and holdout saw them.

    Labels come from the cleaned label table (data.label_limits applied, the
    variant's own column), joined to the saved holdout and fold files: the
    samples CV scored, with the values it scored them on.
    """
    import pipeline_steps as steps  # noqa: E402
    import run_cv_to_final_eval as pipeline  # noqa: E402

    from microbiome_ml.train.matrix import feature_matrix, sparse_mode
    from microbiome_ml.transforms.labels import split_label_variant
    from microbiome_ml.wrangle.dataset import Dataset

    sec = pipeline._sections(cfg)
    dataset = pipeline.clean_labels(Dataset.load(dataset_path), cfg)
    base_label, _ = split_label_variant(job.label)
    dataset = steps._attach_splits(
        dataset, job.splits_dir, base_label, job.scheme
    )
    if job.label != base_label:
        dataset = steps._as_variant(dataset, base_label, job.label)
    feature_set = best.feature_set
    if sec["features"].get("base_set"):
        feature_set = steps._apply_recipe(
            dataset, sec["features"], job.label, out_dir
        )
    if not feature_set or feature_set not in dataset.feature_sets:
        raise ValueError(
            f"feature set {feature_set!r} not on the dataset "
            f"({sorted(dataset.feature_sets)})"
        )

    fs = dataset.feature_sets[feature_set]
    features = getattr(fs, "features", None)
    if not isinstance(features, pl.LazyFrame):
        features = fs.collect().lazy()
    names = features.collect_schema().names()
    if "sample" not in names and "acc" in names:
        features = features.rename({"acc": "sample"})
        names = features.collect_schema().names()
    cols = best.feature_names or [c for c in names if c != "sample"]
    missing = [c for c in cols if c not in names]
    if missing:
        raise ValueError(
            f"{len(missing)} CV feature columns are not in {feature_set}, "
            f"e.g. {missing[:5]}"
        )

    manager = dataset.splits[job.label]
    holdout = manager.holdout
    labels = dataset.labels.select(
        pl.col("sample").cast(pl.Utf8),
        pl.col(job.label).cast(pl.Float64).alias("_y"),
    ).filter(pl.col("_y").is_not_null() & pl.col("_y").is_not_nan())
    holdout = holdout.with_columns(pl.col("sample").cast(pl.Utf8))
    train = (
        holdout.filter(pl.col("split") == "train")
        .select("sample")
        .join(labels, on="sample", how="inner")
    )
    folds = manager.cv_schemes[job.scheme].select(
        pl.col("sample").cast(pl.Utf8), pl.col("fold").cast(pl.Int64)
    )
    n_train = train.height
    train = train.join(folds, on="sample", how="inner")
    if train.height < n_train:
        LOGGER.warning(
            "%s: %d of %d labelled training samples have no %s fold; "
            "left out, as in CV",
            job.tag,
            n_train - train.height,
            n_train,
            job.scheme,
        )
    if train.get_column("fold").n_unique() < 2:
        raise ValueError(f"{job.tag}: fewer than two CV folds")

    group_col = pick_group_column(holdout.columns, job.holdout, group_col)
    test_cols = ["sample"] + ([group_col] if group_col else [])
    test = (
        holdout.filter(pl.col("split") == "test")
        .select(test_cols)
        .join(labels, on="sample", how="inner")
    )
    if test.height == 0:
        raise ValueError(f"{job.tag}: no labelled holdout test samples")

    train_ids = train.get_column("sample").cast(pl.Utf8).to_list()
    test_ids = test.get_column("sample").cast(pl.Utf8).to_list()
    X_train = feature_matrix(
        features,
        train_ids,
        cols,
        fillna=0.0,
        sparse=sparse_mode(sec["cv"].get("sparse", "auto")),
    )
    # the training layout, as the holdout trainer does
    X_test = feature_matrix(
        features, test_ids, cols, fillna=0.0, sparse=sp.issparse(X_train)
    )
    return Matrices(
        X_train=X_train,
        y_train=train.get_column("_y").to_numpy().astype(float),
        train_ids=train_ids,
        folds=train.get_column("fold").to_numpy().astype(int),
        X_test=X_test,
        y_test=test.get_column("_y").to_numpy().astype(float),
        test_ids=test_ids,
        test_groups=(
            test.get_column(group_col).cast(pl.Utf8).to_list()
            if group_col
            else None
        ),
        group_col=group_col,
        feature_set=feature_set,
        n_features=len(cols),
    )


# ----------------------------------------------------------------------------
# calibration and intervals (no file access: unit-tested on arrays)
# ----------------------------------------------------------------------------
def sigma_model(
    n_trees: int = 200, seed: int = 0, n_jobs: Optional[int] = None
):
    """The difficulty model for `normalized`: |residual| ~ features."""
    return RandomForestRegressor(
        n_estimators=n_trees,
        min_samples_leaf=5,
        max_features=0.3,
        n_jobs=n_jobs,
        random_state=seed,
    )


def fit_and_calibrate(
    estimator: Any,
    X_train: Any,
    y_train: np.ndarray,
    folds: Sequence[int],
    X_test: Any,
    with_sigma: bool = True,
    sigma_trees: int = 200,
    n_jobs: Optional[int] = None,
    seed: int = 0,
) -> Tuple[Dict[str, np.ndarray], Any]:
    """Out-of-fold calibration predictions and the refitted model's test
    predictions; sigma for both when `with_sigma`.

    Folds come from the CV scheme (PredefinedSplit), so a grouped scheme
    keeps each group out of the model that predicts it. sklearn directly,
    not validation.out_of_fold_predictions, which turns X into a dense
    array and would break a sparse feature matrix.

    Returns ({"oof", "pred_test", ["sigma_cal", "sigma_test"]}, fitted model).
    """
    y_train = np.asarray(y_train, dtype=float)
    folds = np.asarray(folds, dtype=int)
    if len(np.unique(folds)) < 2:
        raise ValueError("need at least two CV folds to calibrate")
    cv = PredefinedSplit(test_fold=folds)
    from microbiome_ml.transforms.labels import estimator_name

    # a threaded model (its n_jobs already set) runs the folds one after
    # another, as CV does, so the data is held once; others in parallel
    fold_jobs = (
        None if estimator_name(estimator) in THREADED_MODELS else n_jobs
    )
    oof = cross_val_predict(
        clone(estimator), X_train, y_train, cv=cv, n_jobs=fold_jobs
    )
    final = clone(estimator).fit(X_train, y_train)
    out: Dict[str, np.ndarray] = {
        "oof": np.asarray(oof, dtype=float).ravel(),
        "pred_test": np.asarray(final.predict(X_test), dtype=float).ravel(),
    }
    if with_sigma:
        abs_res = np.abs(y_train - out["oof"])
        # as conformal_kit's fit_normalizer: keep sigma off zero
        floor = max(0.01 * float(np.median(abs_res)), 1e-12)
        sig = sigma_model(sigma_trees, seed, n_jobs)
        sigma_cal = cross_val_predict(clone(sig), X_train, abs_res, cv=cv)
        sigma_test = clone(sig).fit(X_train, abs_res).predict(X_test)
        out["sigma_cal"] = np.maximum(np.asarray(sigma_cal, float), floor)
        out["sigma_test"] = np.maximum(np.asarray(sigma_test, float), floor)
    return out, final


def interval_tables(
    y_cal: np.ndarray,
    preds: Dict[str, np.ndarray],
    y_test: np.ndarray,
    methods: Sequence[str],
    levels: Sequence[float],
    name: str,
    test_ids: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per-sample intervals and the calibrated q of every method x level.

    Calibrated once per method; each level reads its own quantile of the
    same scores (no recalibration).
    """
    samples, quantiles = [], []
    for method in methods:
        if method == "normalized" and "sigma_cal" not in preds:
            raise ValueError("normalized needs sigma_cal / sigma_test")
        sig_cal = preds.get("sigma_cal") if method == "normalized" else None
        sig_test = preds.get("sigma_test") if method == "normalized" else None
        cp = conformal.ConformalFromPredictions(method, levels[0], name)
        cp.calibrate(y_cal, preds["oof"], sig_cal)
        for level in levels:
            samples.append(
                cp.check(y_test, preds["pred_test"], sig_test, level, test_ids)
            )
            q = cp.quantile(level)
            q_lo, q_hi = q if isinstance(q, tuple) else (q, q)
            quantiles.append(
                {
                    "model": name,
                    "method": method,
                    "confidence": level,
                    "q_lo": float(q_lo),
                    "q_hi": float(q_hi),
                }
            )
    return pd.concat(samples, ignore_index=True), pd.DataFrame(quantiles)


def baseline_table(
    y_cal: np.ndarray, y_test: np.ndarray, levels: Sequence[float]
) -> pd.DataFrame:
    """Per level: the spread of the true values and a no-model interval.

    label_spread       width of the middle `confidence` share of the test
                       values (the 5th to 95th percentile at 0.9)
    baseline_width     the interval with no model: the calibration mean as
                       every sample's prediction, its margin sized the
                       same conformal way (absolute method)
    baseline_coverage  that interval's coverage on the test samples
    """
    y_cal = np.asarray(y_cal, dtype=float)
    y_test = np.asarray(y_test, dtype=float)
    center = float(np.mean(y_cal))
    cp = conformal.ConformalFromPredictions("absolute", levels[0], "mean")
    cp.calibrate(y_cal, np.full(y_cal.size, center))
    rows = []
    for level in levels:
        lower, upper = cp.interval(
            np.full(y_test.size, center), confidence=level
        )
        lo, hi = np.quantile(y_test, [(1 - level) / 2, (1 + level) / 2])
        rows.append(
            {
                "confidence": level,
                "label_spread": float(hi - lo),
                "baseline_width": float(upper[0] - lower[0]),
                "baseline_coverage": float(
                    np.mean((y_test >= lower) & (y_test <= upper))
                ),
            }
        )
    return pd.DataFrame(rows)


def summary_table(
    per_sample: pd.DataFrame,
    quantiles: pd.DataFrame,
    y_test: np.ndarray,
    y_cal: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """conformal.summarize, plus q and coverage per third of the label.

    With *y_cal*, also the baseline_table columns and two ratios:
    relative_width     mean_width / label_spread: 1 means the interval is
                       as wide as the middle share of the true values
    width_vs_baseline  mean_width / baseline_width: under 1, the model
                       narrows the range the label's average alone gives
    """
    table = conformal.summarize(
        per_sample, bin_by=y_test, n_bins=3, bin_name="y_bin"
    )
    table = table.merge(quantiles, on=["model", "method", "confidence"])
    if y_cal is None:
        return table
    levels = sorted(table["confidence"].unique())
    table = table.merge(
        baseline_table(y_cal, y_test, levels), on="confidence", how="left"
    )
    table["relative_width"] = table["mean_width"] / table["label_spread"]
    table["width_vs_baseline"] = table["mean_width"] / table["baseline_width"]
    return table


def coverage_by_group(
    per_sample: pd.DataFrame, groups: Sequence[str]
) -> pd.DataFrame:
    """Coverage and width per test group, for each method x level."""
    frame = per_sample.copy()
    frame["group"] = np.asarray(list(groups), dtype=object)[
        frame["sample"].to_numpy()
    ]
    out = (
        frame.groupby(["model", "method", "confidence", "group"], sort=True)
        .agg(
            n_test=("covered", "size"),
            n_covered=("covered", "sum"),
            coverage=("covered", "mean"),
            mean_width=("width", "mean"),
        )
        .reset_index()
    )
    out["n_covered"] = out["n_covered"].astype(int)
    return out


# ----------------------------------------------------------------------------
# one job, end to end
# ----------------------------------------------------------------------------
def run_job(
    job: Job,
    out_root: Path,
    methods: Sequence[str],
    levels: Sequence[float],
    dataset_override: Optional[str] = None,
    group_col: Optional[str] = None,
    sigma_trees: int = 200,
    n_jobs: Optional[int] = None,
    seed: int = 0,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """Rebuild, calibrate, test and write one job; (summary, by-group)."""
    from microbiome_ml.transforms.labels import estimator_name

    job_out = job_out_dir(out_root, job)
    job_out.mkdir(parents=True, exist_ok=True)
    cfg = read_config(job.combo_dir)
    dataset_path = prepared_path(cfg, dataset_override)
    best = load_model(job, n_jobs)
    LOGGER.info(
        "%s: %s (%s) from %s, params %s",
        job.tag,
        estimator_name(best.estimator),
        best.source,
        best.model_file,
        best.params,
    )
    mats = build_matrices(job, cfg, dataset_path, best, job_out, group_col)
    LOGGER.info(
        "%s: %d train samples in %d folds, %d test samples, %d features (%s)",
        job.tag,
        len(mats.train_ids),
        len(np.unique(mats.folds)),
        len(mats.test_ids),
        mats.n_features,
        mats.feature_set,
    )

    preds, final = fit_and_calibrate(
        best.estimator,
        mats.X_train,
        mats.y_train,
        mats.folds,
        mats.X_test,
        with_sigma="normalized" in methods,
        sigma_trees=sigma_trees,
        n_jobs=n_jobs,
        seed=seed,
    )
    name = estimator_name(final) or type(final).__name__
    per_sample, quantiles = interval_tables(
        mats.y_train, preds, mats.y_test, methods, levels, name, mats.test_ids
    )

    meta = {
        "label": job.label,
        "scheme": job.scheme,
        "holdout_grouping": job.holdout,
        "stage": job.stage,
        "combo": job.combo,
        "model_source": best.source,
        "picked_model": job.model,
        "feature_set": mats.feature_set,
        "n_features": mats.n_features,
        "n_folds": int(len(np.unique(mats.folds))),
    }
    oof = pd.DataFrame(
        {
            "sample_id": mats.train_ids,
            "fold": mats.folds,
            "y_true": mats.y_train,
            "oof_pred": preds["oof"],
        }
    )
    if "sigma_cal" in preds:
        oof["sigma"] = preds["sigma_cal"]
    oof.to_csv(
        job_out / "oof_calibration.csv", index=False, float_format="%.6g"
    )

    samples_out = per_sample.copy()
    if mats.test_groups is not None:
        samples_out.insert(
            6,
            mats.group_col,
            np.asarray(mats.test_groups, dtype=object)[
                samples_out["sample"].to_numpy()
            ],
        )
    if "sigma_test" in preds:
        samples_out["sigma"] = np.where(
            samples_out["method"] == "normalized",
            preds["sigma_test"][samples_out["sample"].to_numpy()],
            np.nan,
        )
    samples_out.to_csv(
        job_out / "per_sample.csv", index=False, float_format="%.6g"
    )

    summary = summary_table(per_sample, quantiles, mats.y_test, mats.y_train)
    for i, (key, value) in enumerate(meta.items()):
        summary.insert(i, key, value)
    summary.to_csv(job_out / SUMMARY, index=False, float_format="%.6g")
    by_group = None
    if mats.test_groups is not None:
        by_group = coverage_by_group(per_sample, mats.test_groups)
        by_group.insert(0, "group_col", mats.group_col)
        for i, key in enumerate(("label", "scheme", "holdout_grouping")):
            by_group.insert(i, key, meta[key])
        by_group.to_csv(job_out / BY_GROUP, index=False, float_format="%.6g")
    else:
        # a rerun without groups must not leave an old table to collate
        (job_out / BY_GROUP).unlink(missing_ok=True)
    return summary, by_group


# ----------------------------------------------------------------------------
# tables across runs
# ----------------------------------------------------------------------------
SUMMARY = "summary.csv"
BY_GROUP = "coverage_by_group.csv"
STATUS_JSON = "status.json"
STATUS_TSV = "status.tsv"
RUN_LOG = "run_log.jsonl"


def job_out_dir(out_root: Path, job: Job) -> Path:
    """<out>/<label>/<scheme>: everything one job writes."""
    return Path(out_root) / job.label / job.scheme


def collate(out_root: Union[str, Path]) -> Dict[str, int]:
    """Rebuild the top-level tables from every job folder under *out_root*.

    Each job keeps its own status.json, summary.csv and
    coverage_by_group.csv in <label>/<scheme>/, so separate runs into the
    same --out add up: a rerun replaces only its own job's rows. A job
    whose latest status is not ok is listed in status.tsv but kept out of
    the other two tables, even if an older run left its files behind.
    The top-level files are derived, so they are rewritten every time, and
    removed when no job folder contributes to them.
    """
    out_root = Path(out_root)
    status, summaries, groups = [], [], []
    for path in sorted(out_root.glob(f"*/*/{STATUS_JSON}")):
        row = json.loads(path.read_text())
        status.append(row)
        if row.get("status") != "ok":
            continue
        for name, bucket in ((SUMMARY, summaries), (BY_GROUP, groups)):
            table = path.parent / name
            if table.exists():
                bucket.append(pd.read_csv(table))

    def write(name: str, frames: List[pd.DataFrame], **kw: Any) -> None:
        target = out_root / name
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(target, **kw)
        else:
            target.unlink(missing_ok=True)

    write(
        STATUS_TSV,
        [pd.DataFrame(status)] if status else [],
        sep="\t",
        index=False,
    )
    write(SUMMARY, summaries, index=False, float_format="%.6g")
    write(BY_GROUP, groups, index=False, float_format="%.6g")
    return {
        "jobs": len(status),
        "ok": sum(r.get("status") == "ok" for r in status),
    }


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def _commit() -> Optional[str]:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance only
        return None


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Conformal prediction intervals for a sweep's picks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage, on the HPC", 1)[-1] if __doc__ else None,
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--picks", help="tally_stages.py picks.tsv")
    src.add_argument("--combo-dir", help="one sweep combo folder, by hand")
    p.add_argument(
        "--stage-root",
        help="folder holding the stage folders (ML_outputs_2); with --picks",
    )
    p.add_argument(
        "--run-set",
        help="the <dataset>_<holdout> folder name; default: the picks "
        "table's folder name",
    )
    p.add_argument("--label", help="with --combo-dir: the run's label")
    p.add_argument("--scheme", help="with --combo-dir: the CV scheme")
    p.add_argument("--holdout", help="with --combo-dir: holdout folder token")
    p.add_argument(
        "--model",
        help="with --combo-dir: the model to use (rf, svm, xgb, ...); "
        "default: the run's own CV winner",
    )
    p.add_argument(
        "--labels", nargs="+", help="with --picks: only these labels"
    )
    p.add_argument(
        "--schemes",
        nargs="+",
        default=["matching"],
        help="with --picks: 'matching' (the holdout's own grouping; "
        "spatial_cluster for a spatial holdout), 'all', or scheme names",
    )
    p.add_argument(
        "--methods", nargs="+", default=list(METHODS), choices=list(METHODS)
    )
    p.add_argument(
        "--confidence",
        nargs="+",
        type=float,
        default=list(DEFAULT_CONFIDENCE),
        help="target coverage levels, e.g. 0.8 0.9 0.95",
    )
    p.add_argument(
        "--dataset", help="prepared dataset dir; default from the config"
    )
    p.add_argument(
        "--group-col", help="holdout.csv column for coverage_by_group.csv"
    )
    p.add_argument("--out", required=True, help="output folder")
    p.add_argument("--n-jobs", type=int, default=None)
    p.add_argument("--sigma-trees", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    args = p.parse_args(argv)
    if args.picks and not args.stage_root:
        p.error("--picks needs --stage-root")
    if args.combo_dir and not args.label:
        p.error("--combo-dir needs --label")
    if any(not 0 < c < 1 for c in args.confidence):
        p.error("--confidence values must be in (0, 1)")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    schemes: Union[str, List[str]] = (
        args.schemes[0] if len(args.schemes) == 1 else list(args.schemes)
    )
    if args.picks:
        jobs = jobs_from_picks(
            args.picks, args.stage_root, args.run_set, schemes, args.labels
        )
    else:
        jobs = [
            job_from_dir(
                args.combo_dir,
                args.label,
                args.scheme,
                args.holdout,
                args.model,
            )
        ]
    if not jobs:
        LOGGER.error("no jobs to run")
        return 1
    LOGGER.info("%d job(s): %s", len(jobs), ", ".join(j.tag for j in jobs))

    levels = sorted(set(args.confidence))
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    status = []
    for job in jobs:
        t0 = time.time()
        row = {
            "label": job.label,
            "scheme": job.scheme,
            "holdout_grouping": job.holdout,
            "stage": job.stage,
            "combo": job.combo,
            "run_dir": str(job.run_dir),
            "status": "ok",
            "error": "",
        }
        try:
            run_job(
                job,
                out_root,
                args.methods,
                levels,
                dataset_override=args.dataset,
                group_col=args.group_col,
                sigma_trees=args.sigma_trees,
                n_jobs=args.n_jobs,
                seed=args.seed,
            )
        except Exception as exc:  # noqa: BLE001 - one failed job, not all
            LOGGER.exception("%s failed", job.tag)
            row["status"], row["error"] = (
                "error",
                f"{type(exc).__name__}: {exc}",
            )
        row["seconds"] = round(time.time() - t0, 1)
        row["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        status.append(row)
        job_out = job_out_dir(out_root, job)
        job_out.mkdir(parents=True, exist_ok=True)
        (job_out / STATUS_JSON).write_text(json.dumps(row, indent=2))
        # after every job, so a long run leaves usable tables
        collate(out_root)

    n_ok = sum(r["status"] == "ok" for r in status)
    entry = {
        "started": started,
        "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "commit": _commit(),
        "args": {k: v for k, v in vars(args).items()},
        "jobs": [f"{r['label']}/{r['scheme']}: {r['status']}" for r in status],
        "n_ok": n_ok,
    }
    # one line per run, appended: earlier runs into this --out stay listed
    with (out_root / RUN_LOG).open("a") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")
    LOGGER.info(
        "done: %d of %d job(s) ok this run; the tables in %s cover every "
        "job folder there",
        n_ok,
        len(jobs),
        out_root,
    )
    return 0 if n_ok else 1


if __name__ == "__main__":
    sys.exit(main())
