"""Tests for scripts/conformal_posthoc.py.

No prepared dataset is needed: the step that loads one (build_matrices) is
replaced by synthetic matrices where the whole command is run. That step is
checked on a real sweep run, on the HPC.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import scipy.sparse as sp
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import conformal_posthoc as cph  # noqa: E402

from microbiome_ml.train.results import CV_Result  # noqa: E402


def _grouped(n_groups=12, per=30, seed=0):
    """Samples in groups that each shift the label a little."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(n_groups), per)
    shift = rng.normal(0, 0.5, n_groups)[g]
    X = rng.normal(size=(g.size, 5))
    y = 2 * X[:, 0] + X[:, 1] + shift + rng.normal(0, 0.5, g.size)
    return X, y, g


def _picks(tmp_path):
    """A sweep root with a picks table: two stages, one with no combos."""
    root = tmp_path / "ML_outputs_2"
    (root / "hypertune" / "DS_bioproject" / "relabund_prev0").mkdir(
        parents=True
    )
    (root / "baseline" / "DS_bioproject").mkdir(parents=True)
    rows = [
        ("ph", "hypertune", "relabund_prev0", "none", "bioproject"),
        ("ph", "hypertune", "relabund_prev0", "none", "random"),
        ("temp", "baseline", "baseline_order", "yeo_johnson", "bioproject"),
        ("oxy", "hypertune", "relabund_prev0", None, "month"),
    ]
    picks = pl.DataFrame(
        {
            "holdout_grouping": ["bioproject"] * len(rows),
            "label": [r[0] for r in rows],
            "stage": [r[1] for r in rows],
            "combo": [r[2] for r in rows],
            "target_transform": [r[3] for r in rows],
            "model": ["rf"] * len(rows),
            "scheme": [r[4] for r in rows],
        }
    )
    path = root / "tally" / "DS_bioproject" / "picks.tsv"
    path.parent.mkdir(parents=True)
    picks.write_csv(path, separator="\t")
    return root, path


def _best_dir(best, model, params, n_models=1):
    """best_models/<label>/<scheme>/ as CV_Result exports it."""
    for i in range(n_models):
        CV_Result.save_model(model, best / "models" / "combo" / f"m{i}.pkl")
    best.mkdir(parents=True, exist_ok=True)
    record = {
        "feature_set": "tax_order_clr_bio",
        "label": "ph",
        "scheme": "bioproject",
        "best_params": params,
        "feature_names": ["a", "b"],
    }
    (best / "results.ndjson").write_text(json.dumps(record) + "\n")
    return best


# --- which runs ---------------------------------------------------------------
@pytest.mark.parametrize(
    "holdout,scheme",
    [
        ("bioproject", "bioproject"),
        ("spatial", "spatial_cluster"),
        ("spatial_cluster", "spatial_cluster"),
        ("random", "random"),
    ],
)
def test_matching_scheme(holdout, scheme):
    assert cph.matching_scheme(holdout) == scheme


def test_scheme_wanted():
    assert cph.scheme_wanted("bioproject", "bioproject", "matching")
    assert not cph.scheme_wanted("random", "bioproject", "matching")
    assert cph.scheme_wanted("random", "bioproject", "all")
    assert cph.scheme_wanted("month", "bioproject", ["month", "random"])
    assert cph.scheme_wanted("month", "bioproject", "month")


def test_jobs_from_picks_takes_the_matching_scheme(tmp_path, caplog):
    root, path = _picks(tmp_path)
    jobs = cph.jobs_from_picks(path, root)
    assert [(j.label, j.scheme) for j in jobs] == [
        ("ph", "bioproject"),
        ("temp@yeo_johnson", "bioproject"),
    ]
    ph, temp = jobs
    assert (
        ph.combo_dir == root / "hypertune" / "DS_bioproject" / "relabund_prev0"
    )
    # the baseline stage is one run, with no combo folder
    assert temp.combo_dir == root / "baseline" / "DS_bioproject"
    assert ph.run_dir == (
        ph.combo_dir / "holdout_bioproject" / "runs" / "ph" / "bioproject"
    )
    assert ph.best_dir == ph.run_dir / "best_models" / "ph" / "bioproject"
    assert ph.splits_dir == ph.combo_dir / "holdout_bioproject" / "splits"
    # oxy's only row is a month scheme, so it is skipped, with a warning
    assert "oxy" in caplog.text


def test_a_variant_finds_its_exported_best_models_folder(tmp_path):
    """The export writes geo_oxy@log1p's winner under geo_oxy_log1p/."""
    job = cph.Job("geo_oxy@log1p", "bioproject", "bioproject", tmp_path)
    exported = job.run_dir / "best_models" / "geo_oxy_log1p" / "bioproject"
    exported.mkdir(parents=True)
    assert job.run_dir.name == "bioproject"
    assert job.run_dir.parent.name == "geo_oxy@log1p"
    assert job.best_dir == exported


def test_jobs_from_picks_filters_schemes_and_labels(tmp_path):
    root, path = _picks(tmp_path)
    assert len(cph.jobs_from_picks(path, root, schemes="all")) == 4
    jobs = cph.jobs_from_picks(path, root, schemes=["random", "month"])
    assert [(j.label, j.scheme) for j in jobs] == [
        ("ph", "random"),
        ("oxy", "month"),
    ]
    jobs = cph.jobs_from_picks(path, root, schemes="all", labels=["temp"])
    assert [j.label for j in jobs] == ["temp@yeo_johnson"]


def test_picks_without_the_needed_columns_are_refused(tmp_path):
    path = tmp_path / "picks.tsv"
    pl.DataFrame({"label": ["ph"]}).write_csv(path, separator="\t")
    with pytest.raises(ValueError, match="lacks columns"):
        cph.jobs_from_picks(path, tmp_path)


def test_job_from_dir_finds_the_only_holdout(tmp_path):
    combo = tmp_path / "hypertune" / "DS_spatial" / "clr"
    (combo / "holdout_spatial").mkdir(parents=True)
    job = cph.job_from_dir(combo, "ph")
    assert (job.holdout, job.scheme, job.stage) == (
        "spatial",
        "spatial_cluster",
        "hypertune",
    )
    (combo / "holdout_bioproject").mkdir()
    with pytest.raises(ValueError, match="--holdout"):
        cph.job_from_dir(combo, "ph")
    assert (
        cph.job_from_dir(combo, "ph", "random", "bioproject").scheme
        == "random"
    )


# --- the winner and its config ---------------------------------------------------
def test_load_best_clones_and_sets_the_tuned_params(tmp_path):
    X, y, _ = _grouped()
    fitted = RandomForestRegressor(n_estimators=5, random_state=0).fit(X, y)
    best = cph.load_best(
        _best_dir(
            tmp_path / "best",
            fitted,
            {"n_estimators": 7, "min_samples_leaf": 3},
        )
    )
    params = best.estimator.get_params()
    assert (params["n_estimators"], params["min_samples_leaf"]) == (7, 3)
    assert not hasattr(best.estimator, "estimators_")  # unfitted clone
    assert best.feature_set == "tax_order_clr_bio"
    assert best.feature_names == ["a", "b"]


def test_load_best_wants_exactly_one_pickle(tmp_path):
    with pytest.raises(ValueError, match="one model pickle"):
        cph.load_best(_best_dir(tmp_path / "best", Ridge(), {}, n_models=2))


def test_prepared_path():
    assert cph.prepared_path(
        {"outputs": {"prepared_dir": "/p"}}, None
    ) == Path("/p")
    assert cph.prepared_path({"sweep": {"base_prepared": "/b"}}, None) == Path(
        "/b"
    )
    assert cph.prepared_path(
        {"outputs": {"prepared_dir": "/p"}}, "/o"
    ) == Path("/o")
    with pytest.raises(ValueError, match="--dataset"):
        cph.prepared_path({"outputs": {}}, None)


def test_read_config_prefers_the_resolved_one(tmp_path):
    (tmp_path / "config.yaml").write_text("a: 1\n")
    assert cph.read_config(tmp_path) == {"a": 1}
    (tmp_path / "resolved_config.yaml").write_text("a: 2\n")
    assert cph.read_config(tmp_path) == {"a": 2}
    with pytest.raises(FileNotFoundError):
        cph.read_config(tmp_path / "nowhere")


def test_pick_group_column():
    cols = ["sample", "split", "ph", "bioproject", "spatial_cluster"]
    assert cph.pick_group_column(cols, "bioproject") == "bioproject"
    assert cph.pick_group_column(cols, "spatial") == "spatial_cluster"
    assert cph.pick_group_column(cols, "random") == "bioproject"
    assert cph.pick_group_column(["sample", "split"], "random") is None
    assert cph.pick_group_column(cols, "random", "ph") == "ph"
    with pytest.raises(ValueError):
        cph.pick_group_column(cols, "random", "nope")


# --- calibration ---------------------------------------------------------------
def test_each_out_of_fold_prediction_leaves_its_fold_out():
    X, y, g = _grouped()
    train = g < 9
    Xtr, ytr, folds = X[train], y[train], g[train] % 3
    preds, _ = cph.fit_and_calibrate(
        LinearRegression(), Xtr, ytr, folds, X[~train], sigma_trees=20
    )
    assert preds["oof"].shape == (train.sum(),)
    for k in range(3):
        out = folds == k
        ref = LinearRegression().fit(Xtr[~out], ytr[~out]).predict(Xtr[out])
        np.testing.assert_allclose(preds["oof"][out], ref)
    # the test predictions come from one model on all the training rows
    np.testing.assert_allclose(
        preds["pred_test"],
        LinearRegression().fit(Xtr, ytr).predict(X[~train]),
    )
    assert (preds["sigma_cal"] > 0).all() and (preds["sigma_test"] > 0).all()


def test_calibration_takes_a_sparse_matrix():
    X, y, g = _grouped()
    Xs = sp.csr_matrix(np.where(np.abs(X) > 1, X, 0.0))
    preds, _ = cph.fit_and_calibrate(
        Ridge(), Xs[:300], y[:300], g[:300] % 3, Xs[300:], sigma_trees=10
    )
    assert np.isfinite(preds["oof"]).all()
    assert np.isfinite(preds["sigma_test"]).all()


def test_one_fold_is_refused():
    X, y, _ = _grouped()
    with pytest.raises(ValueError, match="two CV folds"):
        cph.fit_and_calibrate(
            Ridge(), X, y, np.zeros(len(y), dtype=int), X, with_sigma=False
        )


def test_interval_tables_summary_and_groups():
    rng = np.random.default_rng(1)
    y_cal = rng.normal(size=500)
    y_test = rng.normal(size=400)
    preds = {
        "oof": y_cal + rng.normal(0, 1, 500),
        "pred_test": y_test + rng.normal(0, 1, 400),
        "sigma_cal": np.ones(500),
        "sigma_test": np.ones(400),
    }
    ids = [f"s{i}" for i in range(400)]
    per, q = cph.interval_tables(
        y_cal, preds, y_test, list(cph.METHODS), [0.8, 0.9], "lr", ids
    )
    assert len(per) == 3 * 2 * 400 and len(q) == 3 * 2
    # sigma of one everywhere makes normalized the same as absolute
    pick = per[per.confidence == 0.9]
    np.testing.assert_allclose(
        pick[pick.method == "absolute"]["width"].to_numpy(),
        pick[pick.method == "normalized"]["width"].to_numpy(),
    )
    summary = cph.summary_table(per, q, y_test)
    assert len(summary) == 6
    assert {
        "q_lo",
        "q_hi",
        "empirical_coverage",
        "y_bin1_coverage",
        "r2",
    } <= set(summary.columns)
    cov = summary.set_index(["method", "confidence"])["empirical_coverage"]
    assert abs(cov[("absolute", 0.9)] - 0.9) < 0.05
    by = cph.coverage_by_group(per, [f"g{i % 4}" for i in range(400)])
    assert len(by) == 3 * 2 * 4
    assert by["n_test"].sum() == len(per)


def test_normalized_without_sigma_is_refused():
    preds = {"oof": np.zeros(20), "pred_test": np.zeros(3)}
    with pytest.raises(ValueError, match="sigma"):
        cph.interval_tables(
            np.zeros(20), preds, np.zeros(3), ["normalized"], [0.9], "m"
        )


# --- the command -------------------------------------------------------------------
def _fake_matrices():
    X, y, g = _grouped()
    train = g < 9
    return cph.Matrices(
        X_train=X[train],
        y_train=y[train],
        train_ids=[f"s{i}" for i in np.where(train)[0]],
        folds=g[train] % 3,
        X_test=X[~train],
        y_test=y[~train],
        test_ids=[f"s{i}" for i in np.where(~train)[0]],
        test_groups=[f"PRJ{k}" for k in g[~train]],
        group_col="bioproject",
        feature_set="tax_order_clr_bio",
        n_features=5,
    )


def _ready(tmp_path, monkeypatch):
    """A sweep root whose ph and temp picks both have a config and a
    winner; the dataset step returns synthetic matrices."""
    root, path = _picks(tmp_path)
    for combo in (
        root / "hypertune" / "DS_bioproject" / "relabund_prev0",
        root / "baseline" / "DS_bioproject",
    ):
        (combo / "resolved_config.yaml").write_text(
            "outputs:\n  prepared_dir: /not/used\n"
        )
    jobs = cph.jobs_from_picks(path, root, labels=["ph", "temp"])
    for job in jobs:
        _best_dir(job.best_dir, Ridge(), {"alpha": 2.0})
    seen = {}

    def fake_build(job, cfg, dataset_path, best, out_dir, group_col=None):
        seen["dataset"], seen["alpha"] = dataset_path, best.estimator.alpha
        return _fake_matrices()

    monkeypatch.setattr(cph, "build_matrices", fake_build)
    return root, path, {j.label: j for j in jobs}, seen


def _run(path, root, out, *labels):
    return cph.main(
        [
            "--picks",
            str(path),
            "--stage-root",
            str(root),
            "--labels",
            *labels,
            "--confidence",
            "0.9",
            "0.8",
            "--sigma-trees",
            "10",
            "--out",
            str(out),
        ]
    )


def test_main_writes_every_table(tmp_path, monkeypatch):
    root, path, _, seen = _ready(tmp_path, monkeypatch)
    out = tmp_path / "out"
    assert _run(path, root, out, "ph") == 0
    assert seen == {"dataset": Path("/not/used"), "alpha": 2.0}
    status = pd.read_csv(out / "status.tsv", sep="\t")
    assert status["status"].tolist() == ["ok"]
    summary = pd.read_csv(out / "summary.csv")
    assert len(summary) == 3 * 2
    assert set(summary["label"]) == {"ph"}
    assert set(summary["confidence"]) == {0.8, 0.9}
    job_dir = out / "ph" / "bioproject"
    per = pd.read_csv(job_dir / "per_sample.csv")
    assert {"sample_id", "bioproject", "lower", "upper", "covered"} <= set(
        per.columns
    )
    for name in (
        "oof_calibration.csv",
        "status.json",
        "summary.csv",
        "coverage_by_group.csv",
    ):
        assert (job_dir / name).exists(), name
    by = pd.read_csv(out / "coverage_by_group.csv")
    assert set(by["group"]) == {"PRJ9", "PRJ10", "PRJ11"}
    log = (out / "run_log.jsonl").read_text().splitlines()
    assert len(log) == 1 and json.loads(log[0])["n_ok"] == 1


def test_runs_into_one_out_add_up(tmp_path, monkeypatch):
    """A second run with another label keeps the first run's rows; a rerun
    of a label replaces its rows rather than adding a second copy."""
    root, path, _, _ = _ready(tmp_path, monkeypatch)
    out = tmp_path / "out"
    assert _run(path, root, out, "ph") == 0
    assert _run(path, root, out, "temp") == 0
    summary = pd.read_csv(out / "summary.csv")
    assert summary["label"].value_counts().to_dict() == {
        "ph": 6,
        "temp@yeo_johnson": 6,
    }
    status = pd.read_csv(out / "status.tsv", sep="\t")
    assert sorted(status["label"]) == ["ph", "temp@yeo_johnson"]
    by = pd.read_csv(out / "coverage_by_group.csv")
    assert set(by["label"]) == {"ph", "temp@yeo_johnson"}

    assert _run(path, root, out, "ph") == 0
    summary = pd.read_csv(out / "summary.csv")
    assert summary["label"].value_counts().to_dict() == {
        "ph": 6,
        "temp@yeo_johnson": 6,
    }
    assert len(pd.read_csv(out / "status.tsv", sep="\t")) == 2
    assert len((out / "run_log.jsonl").read_text().splitlines()) == 3


def test_a_failed_rerun_takes_its_old_rows_out(tmp_path, monkeypatch):
    root, path, jobs, _ = _ready(tmp_path, monkeypatch)
    out = tmp_path / "out"
    assert _run(path, root, out, "ph", "temp") == 0
    (jobs["ph"].best_dir / "results.ndjson").unlink()
    assert _run(path, root, out, "ph") == 1
    status = pd.read_csv(out / "status.tsv", sep="\t").set_index("label")
    assert status.loc["ph", "status"] == "error"
    assert status.loc["temp@yeo_johnson", "status"] == "ok"
    # ph's old summary is still in its folder, but not in the table
    assert (out / "ph" / "bioproject" / "summary.csv").exists()
    summary = pd.read_csv(out / "summary.csv")
    assert set(summary["label"]) == {"temp@yeo_johnson"}


def test_collate_on_an_empty_folder_writes_nothing(tmp_path):
    (tmp_path / "summary.csv").write_text("stale\n")
    assert cph.collate(tmp_path) == {"jobs": 0, "ok": 0}
    assert not (tmp_path / "summary.csv").exists()
    assert not (tmp_path / "status.tsv").exists()


def test_a_failed_job_is_recorded_not_raised(tmp_path):
    root, path = _picks(tmp_path)
    (root / "baseline" / "DS_bioproject" / "resolved_config.yaml").write_text(
        "outputs:\n  prepared_dir: /x\n"
    )
    out = tmp_path / "out"
    code = cph.main(
        [
            "--picks",
            str(path),
            "--stage-root",
            str(root),
            "--labels",
            "temp",
            "--out",
            str(out),
        ]
    )
    assert code == 1  # no job succeeded
    status = pd.read_csv(out / "status.tsv", sep="\t")
    assert status.loc[0, "status"] == "error"
    assert "results.ndjson" in status.loc[0, "error"]
    job_status = out / "temp@yeo_johnson" / "bioproject" / "status.json"
    assert json.loads(job_status.read_text())["status"] == "error"
    assert not (out / "summary.csv").exists()
