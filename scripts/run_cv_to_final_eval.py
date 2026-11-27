#!/usr/bin/env python3
"""Run microbiome ML pipeline from CV to final holdout evaluation.

This script is designed for large-data runs outside notebooks.

Example:
    pixi run python scripts/run_cv_to_final_eval.py --config pipeline.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
import yaml

matplotlib.use("Agg")  # headless: these also run on compute nodes

import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402

try:
    import microbiome_ml  # noqa: F401
except ModuleNotFoundError:
    # Fallback for running from a checkout where the package has not been
    # installed into the environment yet (e.g. before `pixi install`).
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from microbiome_ml.train.cv import CrossValidator  # noqa: E402
from microbiome_ml.train.full_fit import write_full_fit_report  # noqa: E402
from microbiome_ml.train.results import (  # noqa: E402
    CV_Result,
    HoldoutEvaluation,
)
from microbiome_ml.train.trainer import ModelTrainer  # noqa: E402
from microbiome_ml.transforms.labels import (  # noqa: E402
    apply_label_limits,
    estimator_name,
    transforms_for,
)
from microbiome_ml.utils.logging import setup_logging  # noqa: E402
from microbiome_ml.visualise.visualisations import Visualiser  # noqa: E402
from microbiome_ml.wrangle.dataset import (  # noqa: E402
    Dataset,
    rank_from_feature_set,
)

LOGGER = logging.getLogger("pipeline")


def load_yaml_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError("Top-level config must be a mapping")
    return data


def _parse_override(item: str) -> Tuple[str, Any]:
    """Split ``KEY=VALUE``; VALUE is parsed as YAML so types match the file."""
    if "=" not in item:
        raise ValueError(
            f"--set expects KEY=VALUE, got {item!r} "
            "(e.g. --set split.holdout.grouping=bioproject)"
        )
    key, raw = item.split("=", 1)
    key = key.strip()
    if not key:
        raise ValueError(f"--set has an empty key in {item!r}")
    try:
        value = yaml.safe_load(raw) if raw.strip() != "" else None
    except yaml.YAMLError as exc:
        raise ValueError(f"--set {key}: could not parse {raw!r}: {exc}")
    return key, value


def _set_by_path(cfg: Dict[str, Any], dotted: str, value: Any) -> None:
    """Assign ``value`` at dotted path ``a.b.c``, creating dicts as needed."""
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        child = node.get(part)
        if child is None:
            child = {}
            node[part] = child
        elif not isinstance(child, dict):
            raise ValueError(
                f"--set {dotted}: '{part}' is not a mapping in the config"
            )
        node = child
    node[parts[-1]] = value


_HOLDOUT_SUMMARY_METRICS = ("r2", "q2", "mse", "mae", "pcc", "pval", "n_test")


def _metrics_with_shap(ev: HoldoutEvaluation, top_n: int) -> Dict[str, Any]:
    """Return ``ev.metrics`` plus the top-N SHAP features when SHAP ran."""
    metrics: Dict[str, Any] = dict(ev.metrics)
    shap_result = getattr(ev, "shap_result", None)
    if shap_result is not None and hasattr(shap_result, "top_features"):
        metrics["shap_top_features"] = list(shap_result.top_features(top_n))
    if shap_result is not None and hasattr(shap_result, "top_features_signed"):
        # direction: Spearman(feature value, SHAP value); >0 means higher
        # abundance pushes the prediction up, <0 pushes it down.
        metrics["shap_top_features_direction"] = {
            name: (None if direction != direction else round(direction, 4))
            for name, direction in shap_result.top_features_signed(top_n)
        }
    return metrics


def _plot_shap(
    vis: Visualiser,
    shap_result: Any,
    top_n: int,
    tag: Optional[str] = None,
    label: Optional[str] = None,
) -> None:
    """Write the direction-coloured bar chart and the beeswarm.

    The bar shows magnitude (mean |SHAP|) with sign from ``direction``; the
    beeswarm shows every sample so the sign and spread are visible directly.
    """
    suffix = f"_{tag}" if tag else ""
    title_tail = f" ({label})" if label else ""
    vis.plot_shap_summary(
        shap_result,
        style="bar",
        top_n=top_n,
        output=f"holdout_shap_bar{suffix}",
        title=f"SHAP feature importance{title_tail}",
    )
    vis.plot_shap_summary(
        shap_result,
        style="beeswarm",
        top_n=top_n,
        output=f"holdout_shap_beeswarm{suffix}",
        title=f"SHAP values per sample{title_tail}",
    )


def _log_best_combinations(cv: CrossValidator) -> None:
    """Log the CV winner per label/scheme, best -> worst, for quick reading."""
    if not cv.best_result_by_label_scheme:
        return
    LOGGER.info("Best CV combination per label/scheme (by avg validation R2):")
    for (label, scheme), result in CV_Result._sorted_by_avg_r2(
        cv.best_result_by_label_scheme
    ):
        model = result.model
        r2 = result.avg_validation_r2
        LOGGER.info(
            "  label=%-14s scheme=%-14s model=%-24s feature_set=%-14s "
            "avg_r2=%s",
            label,
            scheme,
            estimator_name(model) or "None",
            result.feature_set,
            f"{r2:.4f}" if r2 is not None else "None",
        )


def plot_holdout_distributions(
    splits_dir: Path,
    vis_cfg: Dict[str, Any],
    out_dir: Path,
    holdout_grouping: Optional[str] = None,
    stack_by: Optional[str] = None,
) -> None:
    """Label distribution train vs test, one figure per label.

    Driven by `visualise.holdout_distribution` in the config.

    Args:
        holdout_grouping: What to call this run in the returned stats, and
            so in holdout_distribution_summary.txt. May be a run stamp
            such as ``bioproject__temperature``.
        stack_by: The metadata *column* the bars stack by under
            ``grouping: auto``. Separate from `holdout_grouping` because a
            run stamp is not a column name. None, or a name the holdout
            table does not have, falls back to the taxon-presence column
            when there is one, else no stacking.
    """
    if not bool(vis_cfg.get("enabled", False)):
        return
    dist_cfg = vis_cfg.get("holdout_distribution")
    if dist_cfg is None:
        dist_cfg = {"enabled": True}
    if isinstance(dist_cfg, bool):
        dist_cfg = {"enabled": dist_cfg}
    if not isinstance(dist_cfg, dict):
        raise ValueError(
            "visualise.holdout_distribution must be a mapping or a boolean"
        )
    if not bool(dist_cfg.get("enabled", True)):
        return

    holdouts = sorted(Path(splits_dir).glob("*/holdout.csv"))
    if not holdouts:
        LOGGER.warning(
            "No holdout.csv under %s; no distribution plots", splits_dir
        )
        return

    grouping_cfg = dist_cfg.get("grouping", "auto")
    vis = Visualiser(out_dir, formats=list(vis_cfg.get("formats", ["png"])))
    rows: List[Dict[str, Any]] = []
    for path in holdouts:
        label = path.parent.name
        grouping = stack_by if grouping_cfg == "auto" else grouping_cfg
        # Only a real column can be stacked by; a taxon holdout stacks by
        # carrier/non-carrier instead, and a random one not at all.
        header = pl.read_csv(path, n_rows=0).columns
        if grouping is None or grouping not in header:
            grouping = (
                "holdout_taxon_presence"
                if "holdout_taxon_presence" in header
                else None
            )
        try:
            stats = vis.plot_holdout_distribution(
                path,
                label=label,
                grouping=grouping,
                bins=int(dist_cfg.get("bins", 30)),
                stat=dist_cfg.get("stat", ("count", "probability")),
                output=f"holdout_distribution_{label}",
            )
            rows.append(
                {"holdout_grouping": holdout_grouping or "random", **stats}
            )
        except Exception as exc:  # one bad label must not stop the run
            LOGGER.warning(
                "Could not plot holdout distribution for '%s': %s", label, exc
            )
        finally:
            plt.close("all")

    if rows:
        # Machine-readable twin of the figures; the sweep collates these
        # into one ranked text report (looking at N figures does not scale).
        # The directory is ensured here rather than relied on: Visualiser
        # creates it as a side effect of its own construction, which left
        # this write depending on an object it does not own.
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        pl.DataFrame(rows).write_csv(
            Path(out_dir) / "holdout_distribution_stats.tsv", separator="\t"
        )
    LOGGER.info("Wrote holdout distribution plots to %s", out_dir)


def plot_holdout_maps(
    splits_dir: Path,
    vis_cfg: Dict[str, Any],
    out_dir: Path,
    spatial: bool = False,
) -> None:
    """A map of the train, test and buffer samples, one figure per label.

    `visualise.holdout_map`: auto (the default) maps spatial holdouts
    only, true maps every holdout, false none. Cell and buffer sizes come
    from the run's spatial_report.tsv when there is one.
    """
    if not bool(vis_cfg.get("enabled", False)):
        return
    setting = vis_cfg.get("holdout_map", "auto")
    if isinstance(setting, str) and setting.strip().lower() == "auto":
        wanted = spatial
    else:
        wanted = bool(setting)
    if not wanted:
        return
    holdouts = sorted(Path(splits_dir).glob("*/holdout.csv"))
    sizes: Dict[str, Dict[str, Any]] = {}
    report = Path(splits_dir) / "spatial_report.tsv"
    if report.is_file():
        for row in pl.read_csv(report, separator="\t").iter_rows(named=True):
            sizes[str(row["label"])] = row
    vis = Visualiser(out_dir, formats=list(vis_cfg.get("formats", ["png"])))
    for path in holdouts:
        label = path.parent.name
        row = sizes.get(label, {})
        try:
            vis.plot_holdout_map(
                path,
                label=label,
                cell_km=row.get("cell_km"),
                buffer_km=row.get("buffer_km"),
                gap_km=row.get("gap_km"),
                output=f"holdout_map_{label}",
            )
        except Exception as exc:  # one bad label must not stop the run
            LOGGER.warning("Could not map holdout for '%s': %s", label, exc)
        finally:
            plt.close("all")
    LOGGER.info("Wrote holdout maps to %s", out_dir)


def _validate_grouping_references(
    cfg: Dict[str, Any], available: List[str]
) -> None:
    """Fail fast if split/cv config names a grouping that does not exist.

    Runs right after the groupings table is built, before the (slow)
    feature-engineering stage, so a typo costs seconds rather than minutes.
    """
    split_cfg = cfg.get("split") or {}
    holdout_g = (split_cfg.get("holdout") or {}).get("grouping")
    cv_g = (split_cfg.get("cv") or {}).get("grouping", "all")
    schemes = (cfg.get("cv") or {}).get("scheme")

    def _check(name: Any, where: str, extra_ok: Sequence[str] = ()) -> None:
        if name is None or name in extra_ok:
            return
        if not isinstance(name, str):
            raise ValueError(
                f"{where} must be a single column name, got {name!r}. "
                "To compare several groupings run the pipeline once per "
                "grouping (holdout) or list them under cv.scheme (CV)."
            )
        if name not in available:
            raise ValueError(
                f"{where} = '{name}' is not a grouping column. "
                f"Available: {available}. Add it via groupings.columns "
                "(a metadata column) or groupings.file (a CSV)."
            )

    # spatial_cluster comes from the spatial clusters, not the groupings
    # table (wrangle/spatial.py), so it is never a column here.
    _check(holdout_g, "split.holdout.grouping")
    _check(
        cv_g,
        "split.cv.grouping",
        extra_ok=("all", "random", "spatial_cluster"),
    )
    if schemes is not None:
        scheme_list = schemes if isinstance(schemes, list) else [schemes]
        for s in scheme_list:
            _check(
                s, "cv.scheme entry", extra_ok=("random", "spatial_cluster")
            )


def _write_holdout_summary(
    metrics_payload: Dict[str, Any],
    path: Path,
    holdout_grouping: Optional[str],
) -> None:
    """Write one row per evaluated model, sorted best -> worst by R².

    ``holdout_grouping`` (the split.holdout.grouping used, or "random") is
    stamped on every row so summaries from several runs can be concatenated.
    """

    def _r2(item: Any) -> float:
        value = item[1].get("r2") if isinstance(item[1], dict) else None
        return float("-inf") if value is None else float(value)

    rows = sorted(metrics_payload.items(), key=_r2, reverse=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "holdout_grouping",
                "key",
                "label",
                "scheme",
                "feature_set",
                "model",
                *_HOLDOUT_SUMMARY_METRICS,
            ]
        )
        for key, metrics in rows:
            m = metrics if isinstance(metrics, dict) else {}
            writer.writerow(
                [
                    holdout_grouping or "random",
                    key,
                    m.get("label"),
                    m.get("scheme"),
                    m.get("feature_set"),
                    m.get("model"),
                    *(m.get(name) for name in _HOLDOUT_SUMMARY_METRICS),
                ]
            )


_SECTIONS = (
    "data",
    "split",
    "cv",
    "outputs",
    "preprocessing",
    "features",
    "visualise",
    "shap",
    "final_fit",
    "holdout_evaluation",
)


def _as_dict(value: Any, name: str) -> Dict[str, Any]:
    """A nested config block as a mapping; absent, null or false -> {}."""
    if value is None or value is False:
        return {}
    if not isinstance(value, dict):
        raise ValueError(
            f"Config block '{name}' must be a mapping, got "
            f"{type(value).__name__}"
        )
    return value


def _sections(cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Stage 1: return every config section as a (validated) mapping."""
    out: Dict[str, Dict[str, Any]] = {}
    for name in _SECTIONS:
        section = cfg.get(name) or {}
        if not isinstance(section, dict):
            raise ValueError(f"Section '{name}' must be a mapping")
        out[name] = section

    # `groupings` section; older configs used features.create_default_groupings
    # and data.groupings (a CSV path) instead — still honoured as fallbacks.
    group_cfg = cfg.get("groupings")
    if group_cfg is None:
        group_cfg = {
            "defaults": out["features"].get("create_default_groupings", True),
            "columns": [],
            "file": out["data"].get("groupings"),
        }
    if not isinstance(group_cfg, dict):
        raise ValueError("Section 'groupings' must be a mapping")
    out["groupings"] = group_cfg
    return out


def clean_labels(dataset: Dataset, cfg: Dict[str, Any]) -> Dataset:
    """Null label values outside `data.label_limits`, before any split.

        data:
          label_limits:          # inclusive; null leaves a side open
            temperature: [-30, 122]
            ph: [0, 14]
            oxy: [0, 600]

    A key also covers its geo_/comb_ versions (`oxy` -> geo_oxy,
    comb_oxy). The values are dropped like any missing label, so the
    holdout, the folds and every transform see the same samples.
    """
    limits = (cfg.get("data") or {}).get("label_limits")
    if not limits or dataset.labels is None:
        return dataset
    dataset.labels, removed = apply_label_limits(dataset.labels, limits)
    for column, count in removed.items():
        LOGGER.info(
            "label_limits: %d %s value(s) outside the limits set missing",
            count,
            column,
        )
    return dataset


def single_target_transform(cv_cfg: Dict[str, Any]) -> Optional[str]:
    """The one `cv.target_transform` a single run can take.

    Several transforms per label are label variants (`ph@zscore`), which
    the Snakemake workflow runs as separate jobs; this script trains each
    label once, so it accepts one transform for all of them.
    """
    spec = cv_cfg.get("target_transform")
    if spec is None:
        return None
    labels = cv_cfg.get("label")
    names = {
        t
        for label in ([labels] if isinstance(labels, str) else labels or [""])
        for t in transforms_for(str(label), spec)
    }
    if len(names) > 1:
        raise ValueError(
            "cv.target_transform lists several transforms; run them with "
            "the Snakemake workflow, which trains one job per label "
            f"variant. Got {sorted(names)}"
        )
    return next(iter(names))


def build_dataset(
    cfg: Dict[str, Any], stream_dir: Optional[Path] = None
) -> Dataset:
    """Stage 2: load inputs, build groupings, QC, and feature tables.

    Everything here is independent of how the data is later split, so a
    sweep over holdout groupings can call this once and reuse the result.
    """
    sec = _sections(cfg)
    data_cfg = sec["data"]
    prep_cfg = sec["preprocessing"]
    feature_cfg = sec["features"]
    group_cfg = sec["groupings"]

    if not data_cfg.get("metadata") or not data_cfg.get("attributes"):
        raise ValueError("data.metadata and data.attributes are required")
    if not data_cfg.get("profiles"):
        raise ValueError("data.profiles is required")
    labels = data_cfg.get("labels")
    if not isinstance(labels, dict) or not labels:
        raise ValueError("data.labels must be a non-empty mapping")

    LOGGER.info("Building dataset")
    dataset = (
        Dataset()
        .add_metadata(
            metadata=data_cfg["metadata"],
            attributes=data_cfg["attributes"],
            study_titles=data_cfg.get("study_titles"),
        )
        .add_profiles(
            profiles=data_cfg["profiles"],
            root=data_cfg.get("root"),
            # Under features, not data: the sweep scripts read every
            # string under data as a file path.
            layout=str(feature_cfg.get("profile_layout") or "auto"),
        )
        .add_labels(labels)
    )

    # Groupings: the columns that `split.holdout.grouping`, `split.cv.grouping`
    # and `cv.scheme` can refer to. Built in this order so nothing is lost:
    #   1. defaults from metadata (missing ones skipped),
    #   2. user-named metadata columns (missing ones are an error),
    #   3. user CSV of custom columns (merged; duplicates are an error).
    if group_cfg.get("defaults", True):
        dataset = dataset.create_default_groupings(force=True)

    extra_columns = group_cfg.get("columns") or []
    if isinstance(extra_columns, str):
        extra_columns = [extra_columns]
    if not isinstance(extra_columns, list):
        raise ValueError("groupings.columns must be a list of column names")
    if extra_columns:
        dataset = dataset.create_default_groupings(
            groupings=[str(c) for c in extra_columns],
            force=False,
            strict=True,
        )

    groupings_file = group_cfg.get("file")
    if groupings_file:
        dataset = dataset.add_groupings(groupings_file)

    available_groupings = (
        [c for c in dataset.groupings.columns if c != "sample"]
        if dataset.groupings is not None
        else []
    )
    LOGGER.info("Grouping columns available: %s", available_groupings)
    _validate_grouping_references(cfg, available_groupings)

    if prep_cfg.get("enabled", True):
        dataset = dataset.apply_preprocessing(
            metadata_qc=bool(prep_cfg.get("metadata_qc", True)),
            profiles_qc=bool(prep_cfg.get("profiles_qc", True)),
            sync_after=bool(prep_cfg.get("sync_after", True)),
            metadata_mbp_cutoff=int(prep_cfg.get("metadata_mbp_cutoff", 1000)),
            profiles_cov_cutoff=float(
                prep_cfg.get("profiles_cov_cutoff", 50.0)
            ),
            profiles_dominated_cutoff=float(
                prep_cfg.get("profiles_dominated_cutoff", 0.99)
            ),
            profiles_rank=prep_cfg.get("profiles_rank", "order"),
        )

    # Per-taxon ICC and the shadow mapping are diagnostics about the
    # feature table, so they sit beside it rather than in the run outputs.
    icc_cfg = _as_dict(feature_cfg.get("icc"), "features.icc")
    shadow_cfg = _as_dict(feature_cfg.get("shadow"), "features.shadow")
    icc_on = bool(icc_cfg.get("enabled", False))
    report_dir = (
        Path(stream_dir).parent / "diagnostics"
        if stream_dir is not None
        else None
    )
    if report_dir is None and (icc_on or shadow_cfg.get("enabled", False)):
        LOGGER.warning(
            "features.icc / features.shadow write their tables next to "
            "the streamed features, and this run has no stream_dir; the "
            "filter still applies but no table is written"
        )

    if feature_cfg.get("add_taxonomic_features", True):
        ranks = feature_cfg.get("ranks")
        build_all = bool(feature_cfg.get("all", True))
        prefix = str(feature_cfg.get("prefix", "tax"))
        # Building a rank CV will not train on costs the full feature
        # table twice over: once in memory here, once on disk in the
        # saved dataset. When cv.feature_set names the sets to use,
        # build only those ranks.
        wanted = sec["cv"].get("feature_set")
        if wanted:
            wanted = wanted if isinstance(wanted, list) else [wanted]
            # tax_genus_clr_bio names the genus rank; the suffixes
            # record how it was built, not what to extract.
            # Once per rank: tax_order and tax_order_shad both name order,
            # and building it twice repeated ICC and the whole stream.
            needed = list(
                dict.fromkeys(
                    r
                    for r in (
                        rank_from_feature_set(str(name), prefix)
                        for name in wanted
                    )
                    if r
                )
            )
            if needed:
                skipped = (
                    [r for r in ranks if r not in needed]
                    if ranks
                    else "all other ranks"
                )
                LOGGER.info(
                    "cv.feature_set names %s: building only rank(s) %s "
                    "(skipping %s)",
                    wanted,
                    needed,
                    skipped,
                )
                ranks, build_all = needed, False
        # Stream each rank straight to the dataset directory when we know
        # it: the wide table is then built a chunk of samples at a time
        # and read back as a scan, instead of living in memory.
        if stream_dir is not None:
            Path(stream_dir).mkdir(parents=True, exist_ok=True)
        dataset = dataset.add_taxonomic_features(
            ranks=ranks,
            prefix=prefix,
            all=build_all,
            stream_dir=stream_dir,
            chunk_samples=int(feature_cfg.get("chunk_samples", 5000)),
            labelled_only=bool(feature_cfg.get("labelled_only", False)),
            file_format=str(feature_cfg.get("format", "csv")),
            min_prevalence=(
                None
                if feature_cfg.get("min_prevalence") in (None, "", False)
                else float(feature_cfg["min_prevalence"])
            ),
            transform=str(feature_cfg.get("transform", "relabund")),
            clr_pseudocount=float(feature_cfg.get("clr_pseudocount", 1e-6)),
            presence_threshold=float(
                feature_cfg.get("presence_threshold", 0.0)
            ),
            prevalence_by=feature_cfg.get("prevalence_by") or None,
            icc_by=(icc_cfg.get("group") or None) if icc_on else None,
            max_icc=(
                None
                if not icc_on or icc_cfg.get("max_icc") in (None, "", False)
                else float(icc_cfg["max_icc"])
            ),
            icc_report_dir=(
                report_dir
                if icc_on and icc_cfg.get("report", True) and report_dir
                else None
            ),
        )

        # Shadow sets are derived from the taxonomic ones, so they are
        # built after them and never replace them -- `<set>_shad` carries
        # every real column plus the shuffled copies.
        if shadow_cfg.get("enabled", False):
            dataset = dataset.add_shadow_features(
                n_shadow=int(shadow_cfg.get("n", 200)),
                seed=int(shadow_cfg.get("seed", 0)),
                mapping_dir=report_dir,
            )

    return dataset


def run_from_dataset(
    cfg: Dict[str, Any],
    dataset: Dataset,
    output_dir: Optional[Path] = None,
) -> Path:
    """Stages 3-6: split, cross-validate, export, and (optionally) evaluate
    on the holdout. Returns the base output directory.

    Safe to call repeatedly on the same ``dataset`` with different
    ``split.*`` settings: splits are recreated with ``force=True`` each time
    and feature tables are untouched.
    """
    sec = _sections(cfg)
    split_cfg = sec["split"]
    cv_cfg = sec["cv"]
    out_cfg = sec["outputs"]
    vis_cfg = sec["visualise"]
    shap_cfg = sec["shap"]
    holdout_eval_cfg = sec["holdout_evaluation"]
    dataset = clean_labels(dataset, cfg)

    base_dir = output_dir or Path(str(out_cfg.get("base_dir", "out/pipeline")))
    cv_out = base_dir / "cv_results"
    best_out = base_dir / "best_models"
    holdout_out = base_dir / "holdout"
    # Where the sample assignments are written: holdout.csv (train/test) and
    # cv_<scheme>.csv (fold membership, drawn from holdout-train only) per
    # label. Defaults to <base_dir>/splits; `outputs.splits_dir` overrides
    # (`holdout_splits_dir` is still accepted as the old name).
    splits_raw = out_cfg.get("splits_dir") or out_cfg.get("holdout_splits_dir")
    splits_out = Path(str(splits_raw)) if splits_raw else base_dir / "splits"

    # The grouping names may differ per call (sweeps); re-check them here.
    available_groupings = (
        [c for c in dataset.groupings.columns if c != "sample"]
        if dataset.groupings is not None
        else []
    )
    _validate_grouping_references(cfg, available_groupings)

    # Stage 3: Create holdout and CV splits.
    LOGGER.info("Creating holdout split and CV folds")
    holdout_cfg = split_cfg.get("holdout") or {}
    split_cv_cfg = split_cfg.get("cv") or {}
    if not isinstance(holdout_cfg, dict):
        raise ValueError("Section 'split.holdout' must be a mapping")
    if not isinstance(split_cv_cfg, dict):
        raise ValueError("Section 'split.cv' must be a mapping")

    taxon_rank = holdout_cfg.get("taxon_rank")
    if taxon_rank:
        # Split on community membership instead of a metadata column: the
        # taxon at this rank whose prevalence is nearest test_size defines
        # the holdout, so training never sees a community carrying it.
        dataset = dataset.create_taxon_holdout_split(
            rank=str(taxon_rank),
            label=holdout_cfg.get("label"),
            test_size=float(holdout_cfg.get("test_size", 0.2)),
            presence_threshold=float(
                holdout_cfg.get("presence_threshold", 0.0)
            ),
            min_test_samples=int(holdout_cfg.get("min_test_samples", 2)),
            force=bool(holdout_cfg.get("force", True)),
            output_dir=splits_out,
        )
    else:
        dataset = dataset.create_holdout_split(
            label=holdout_cfg.get("label"),
            test_size=float(holdout_cfg.get("test_size", 0.2)),
            n_bins=int(holdout_cfg.get("n_bins", 5)),
            grouping=holdout_cfg.get("grouping"),
            random_state=int(holdout_cfg.get("random_state", 42)),
            force=bool(holdout_cfg.get("force", True)),
            output_dir=splits_out,
        )
    LOGGER.info("Saved holdout split(s) to %s", splits_out)
    dataset = dataset.create_cv_folds(
        label=split_cv_cfg.get("label"),
        n_folds=int(split_cv_cfg.get("n_folds", 5)),
        n_bins=int(split_cv_cfg.get("n_bins", 5)),
        grouping=split_cv_cfg.get("grouping", "all"),
        random_state=int(split_cv_cfg.get("random_state", 42)),
        use_holdout=bool(split_cv_cfg.get("use_holdout", True)),
        force=bool(split_cv_cfg.get("force", True)),
        strict=bool(split_cv_cfg.get("strict", True)),
        methods=split_cv_cfg.get("methods", "kfold"),
        logo_max_groups=int(split_cv_cfg.get("logo_max_groups", 50)),
        spatial=(
            holdout_cfg.get("spatial") or {}
            if split_cv_cfg.get("spatial_cluster", False)
            else None
        ),
    )
    dataset.save_cv_folds(splits_out)
    LOGGER.info("Saved CV fold assignments to %s", splits_out)

    save_dataset_path = out_cfg.get("save_dataset_path")
    if save_dataset_path:
        dataset.save(
            save_dataset_path,
            compress=bool(out_cfg.get("save_dataset_compress", False)),
        )
        LOGGER.info("Saved processed dataset to %s", save_dataset_path)

    # Stage 3b: plot the label distribution either side of the holdout, so
    # an unrepresentative split is visible before anything is trained.
    plot_holdout_distributions(
        splits_out,
        vis_cfg,
        base_dir / "split_visualisations",
        stack_by=holdout_cfg.get("grouping"),
        holdout_grouping=(
            f"taxon_{taxon_rank}"
            if taxon_rank
            else holdout_cfg.get("grouping")
        ),
    )

    # Optional stop: inspect the split before spending CV on it.
    if not bool(cv_cfg.get("enabled", True)):
        LOGGER.info(
            "cv.enabled is false: stopping after the holdout split. "
            "Splits in %s, distribution plots in %s",
            splits_out,
            base_dir / "split_visualisations",
        )
        return base_dir

    # Stage 4: Run cross-validation and export CV artifacts.
    LOGGER.info("Running cross-validation")
    models = cv_cfg.get("models", ["rf"])
    if not isinstance(models, list):
        raise ValueError("cv.models must be a list (e.g., ['rf', 'xgboost'])")

    # Diagnostics for the model fitted on the whole CV pool. Independent
    # of holdout_evaluation: it describes the training fit, not the test
    # set, so it still runs when the holdout stage is switched off.
    final_fit_cfg = _as_dict(sec.get("final_fit"), "final_fit")
    final_fit_on = bool(final_fit_cfg.get("enabled", False))

    cv = CrossValidator(
        dataset=dataset,
        models=models,
        label=cv_cfg.get("label"),
        scheme=cv_cfg.get("scheme"),
        feature_set=cv_cfg.get("feature_set"),
        full_fit=final_fit_on,
        full_fit_oob=bool(final_fit_cfg.get("oob", True)),
        sparse=cv_cfg.get("sparse", "auto"),
        target_transform=single_target_transform(cv_cfg),
    )

    mode = str(cv_cfg.get("mode", "run")).strip().lower()
    param_path = str(cv_cfg.get("param_path", "parameters.yaml"))
    n_jobs_raw = cv_cfg.get("n_jobs", None)
    n_jobs: Optional[int] = None if n_jobs_raw is None else int(n_jobs_raw)

    if mode == "run_grid":
        results = cv.run_grid(param_path=param_path, n_jobs=n_jobs)
    elif mode == "run":
        results = cv.run(param_path=param_path, n_jobs=n_jobs)
    else:
        raise ValueError("cv.mode must be either 'run' or 'run_grid'")

    # By default only the tables that are not derivable elsewhere are kept:
    # per-combination model pickles are already covered by best_models/ and
    # holdout/, and results_folds.csv is an unpivot of results.ndjson.
    LOGGER.info("Exporting all CV results to %s", cv_out)
    CV_Result.export_result(
        results,
        cv_out,
        save_models=bool(out_cfg.get("cv_save_models", False)),
        fold_table=bool(out_cfg.get("cv_fold_table", False)),
    )

    # Keep the winner of every CV scheme per label (best_models/<label>/
    # <scheme>/), not just the overall best: the random scheme usually wins
    # CV because it leaks group structure, so schemes must be compared on
    # the holdout instead.
    LOGGER.info("Exporting best result per label/scheme to %s", best_out)
    best_for_holdout: Any
    if cv.best_result_by_label_scheme:
        CV_Result.export_best_results_by_scheme(
            cv.best_result_by_label_scheme,
            best_out,
            best_result_key_by_label_scheme=cv.best_result_key_by_label_scheme,
        )
        best_for_holdout = cv.best_result_by_label_scheme
    elif cv.best_result is not None:
        CV_Result.export_result(
            {cv.best_result_key or "best_result": cv.best_result}, best_out
        )
        best_for_holdout = cv.best_result
    else:
        raise RuntimeError("No best CV result was produced")

    _log_best_combinations(cv)

    if final_fit_on:
        write_full_fit_report(
            cv.best_result_by_label_scheme or {},
            base_dir / "final_fit",
            top_n=int(final_fit_cfg.get("top_n", 20)),
        )

    vis_enabled = bool(vis_cfg.get("enabled", False))
    vis_formats = list(vis_cfg.get("formats", ["png"]))
    top_n = int(vis_cfg.get("top_n", 20))
    if vis_enabled:
        LOGGER.info("Generating CV bar visualisations from %s", cv_out)
        Visualiser(
            base_dir / "cv_visualisations", formats=vis_formats
        ).plot_cv_bars(results=cv_out, out_dir=base_dir / "cv_visualisations")

    # Optional stop: inspect CV / best_models before committing to the
    # one-shot holdout evaluation. The holdout split was still created and
    # saved under splits/, so a later run with the same split.* settings
    # evaluates against the identical test samples.
    if not bool(holdout_eval_cfg.get("enabled", True)):
        LOGGER.info(
            "holdout_evaluation.enabled is false: stopping after CV. "
            "Best model per label/scheme is under %s "
            "(see best_models_summary.csv). Outputs in %s",
            best_out,
            base_dir,
        )
        return base_dir

    # Stage 5: Train final holdout model(s) per label/scheme, write metrics.
    # SHAP (optional, needs the `shap` package / `pixi run -e shap`) runs on
    # each holdout test split; the trainer writes shap_summary.csv and
    # shap_values.csv next to that model and logs a warning if shap is
    # missing instead of failing the run.
    shap_enabled = bool(shap_cfg.get("enabled", False))
    shap_top_n = int(shap_cfg.get("top_n", 20))
    LOGGER.info("Training final holdout model(s) (shap=%s)", shap_enabled)
    trainer = ModelTrainer(
        dataset=dataset,
        best_result=best_for_holdout,
        output_model_path=holdout_out,
        sparse=cv_cfg.get("sparse", "auto"),
    )
    evaluation = trainer.train_and_evaluate(
        compute_shap=shap_enabled,
        max_shap_background=int(shap_cfg.get("max_background", 100)),
    )

    metrics_path = holdout_out / "holdout_metrics.json"
    if isinstance(evaluation, dict):
        metrics_payload: Dict[str, Any] = {
            key: _metrics_with_shap(ev, shap_top_n)
            for key, ev in evaluation.items()
        }
    elif isinstance(evaluation, HoldoutEvaluation):
        metrics_payload = {
            "result": _metrics_with_shap(evaluation, shap_top_n)
        }
    else:
        metrics_payload = {"result": str(type(evaluation))}

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2)
    LOGGER.info("Wrote holdout metrics to %s", metrics_path)

    # Flat, sorted table so "which scheme generalises best" is one glance.
    summary_path = holdout_out / "holdout_summary.csv"
    _write_holdout_summary(
        metrics_payload,
        summary_path,
        f"taxon_{taxon_rank}" if taxon_rank else holdout_cfg.get("grouping"),
    )
    LOGGER.info("Wrote holdout summary to %s", summary_path)

    # Stage 6: Generate optional holdout visualisations.
    if vis_enabled:
        vis = Visualiser(holdout_out, formats=vis_formats)

        if isinstance(evaluation, dict):
            # Keys are "<label>" or "<label>/<scheme>"; flatten for filenames.
            for key, ev in evaluation.items():
                tag = key.replace("/", "__")
                scheme = (
                    ev.metrics.get("scheme")
                    if isinstance(ev.metrics, dict)
                    else None
                )
                groups = [scheme] * len(ev.targets) if scheme else None
                vis.visualise_model_performance(
                    ev.predictions,
                    ev.targets,
                    title=f"Holdout diagnostics ({key})",
                    groups=groups,
                    file_name=f"holdout_diagnostics_{tag}",
                )
                vis.plot_feature_importances(
                    ev,
                    output=f"holdout_feature_importance_{tag}",
                    top_n=top_n,
                )
                if ev.shap_result is not None:
                    _plot_shap(
                        vis, ev.shap_result, shap_top_n, tag=tag, label=key
                    )
        elif isinstance(evaluation, HoldoutEvaluation):
            scheme = (
                evaluation.metrics.get("scheme")
                if isinstance(evaluation.metrics, dict)
                else None
            )
            groups = [scheme] * len(evaluation.targets) if scheme else None
            vis.visualise_model_performance(
                evaluation.predictions,
                evaluation.targets,
                title="Holdout diagnostics",
                groups=groups,
                file_name="holdout_diagnostics",
            )
            vis.plot_feature_importances(
                evaluation,
                output="holdout_feature_importance",
                top_n=top_n,
            )
            if evaluation.shap_result is not None:
                _plot_shap(vis, evaluation.shap_result, shap_top_n)

    LOGGER.info("Pipeline finished. Outputs in %s", base_dir)
    return base_dir


def run_pipeline(
    cfg: Dict[str, Any], output_dir: Optional[Path] = None
) -> Path:
    """Full pipeline: build the dataset, then split / CV / holdout."""
    dataset = build_dataset(cfg)
    return run_from_dataset(cfg, dataset, output_dir=output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run microbiome CV + final holdout evaluation pipeline"
    )
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Path to YAML pipeline config",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory override (defaults to outputs.base_dir in YAML)",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Override a config value using a dotted key, e.g. "
            "--set split.holdout.grouping=bioproject "
            "--set outputs.base_dir=out/holdout_bioproject "
            "--set cv.scheme=[random,bioproject]. Values are parsed as YAML "
            "(null, true, 0.2, [a,b]). Repeatable; applied in order after "
            "the file is loaded."
        ),
    )
    args = parser.parse_args()

    setup_logging(args.log_level)
    LOGGER.setLevel(getattr(logging, args.log_level.upper()))
    cfg = load_yaml_config(args.config)
    for item in args.set:
        key, value = _parse_override(item)
        _set_by_path(cfg, key, value)
        LOGGER.info("Config override: %s = %r", key, value)
    run_pipeline(cfg, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
