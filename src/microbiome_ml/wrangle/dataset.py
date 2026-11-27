"""High-level sample coordination class for ML workflows."""

import json
import logging
import tarfile
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import polars as pl

from microbiome_ml.core.config import (
    AggregationConfig,
    AggregationMethod,
    WeightingStrategy,
)
from microbiome_ml.transforms.features import SUFFIX as TRANSFORM_SUFFIX
from microbiome_ml.utils.taxonomy import TaxonomicRanks
from microbiome_ml.wrangle.aggregation import FeatureAggregator
from microbiome_ml.wrangle.features import (
    FeatureSet,
    SampleFeatureSet,
    SpeciesFeatureSet,
)
from microbiome_ml.wrangle.metadata import SampleMetadata
from microbiome_ml.wrangle.profiles import (
    TaxonomicProfiles,
    canonical_transform,
)
from microbiome_ml.wrangle.shadow import SHADOW_SUFFIX, add_shadow_columns
from microbiome_ml.wrangle.species_table import LazySpeciesFeatureSet
from microbiome_ml.wrangle.splits import SplitManager

logger = logging.getLogger(__name__)


def _as_rank(rank: Union[str, TaxonomicRanks]) -> TaxonomicRanks:
    """Accept a rank as a name ('family'), a prefix ('f__' / 'f'), or enum."""
    if isinstance(rank, TaxonomicRanks):
        return rank
    text = str(rank).strip().lower()
    if not text:
        raise ValueError("Rank must not be empty")
    try:
        return TaxonomicRanks.from_name(text)
    except ValueError:
        pass
    prefix = text if text.endswith("__") else f"{text}__"
    try:
        return TaxonomicRanks.from_prefix(prefix)
    except ValueError:
        raise ValueError(
            f"Invalid taxonomic rank {rank!r}; use a name like 'family' or "
            "a prefix like 'f__'"
        )


@dataclass
class XY:
    """Model-ready arrays for one feature set and label.

    Attributes:
        samples: Sample ids, in row order.
        feature_names: Column names of ``X``.
        X: Feature matrix (n_samples x n_features), nulls filled.
        y: Label values.
        groups: Grouping column name -> value per row (``None`` for a null
            group), for the groupings that were requested.
    """

    samples: List[str]
    feature_names: List[str]
    X: np.ndarray
    y: np.ndarray
    groups: Dict[str, List[Any]] = field(default_factory=dict)


# Suffixes a feature set name can carry after its rank, in this order.
# They record how the table was built so several variants can live side
# by side in one dataset: tax_genus, tax_genus_clr, tax_genus_pa_bio.
FEATURE_SUFFIXES = ("clr", "pa", "log", "bio", SHADOW_SUFFIX)

# One suffix per feature transform (transforms/features.SUFFIX). A
# transform added there without one raises a KeyError below rather than
# silently naming two different tables the same thing.
_TRANSFORM_SUFFIX = TRANSFORM_SUFFIX


def feature_set_name(
    prefix: str,
    rank: str,
    transform: str = "relabund",
    prevalence_by: Optional[str] = None,
) -> str:
    """`tax_genus`, `tax_genus_clr`, `tax_genus_pa`, `tax_genus_clr_bio`."""
    name = (
        f"{prefix}_{rank}{_TRANSFORM_SUFFIX[canonical_transform(transform)]}"
    )
    if prevalence_by:
        name += "_bio"
    return name


def rank_from_feature_set(name: str, prefix: str = "tax") -> Optional[str]:
    """The rank in a feature set name, ignoring any build suffixes.

    `tax_genus_clr_bio` -> `genus`. Returns None for a name that does not
    look like one of ours, so callers can skip it rather than guess.
    """
    if not name.startswith(f"{prefix}_"):
        return None
    parts = name[len(prefix) + 1 :].split("_")
    while parts and parts[-1] in FEATURE_SUFFIXES:
        parts.pop()
    return "_".join(parts) or None


class Dataset:
    """Global entry point for microbiome ML workflows with flexible builder
    pattern.

    Can be initialized empty and components added iteratively, or with all data at once.
    Serves as the central data structure for ML workflows.

    Examples:
        # Empty initialization with builder pattern
        samples = (Dataset()
                  .add_metadata(metadata='path/to/metadata.csv', attributes='path/to/attributes.csv')
                  .add_profiles('path/to/profiles.csv')
                  .add_features('genus', rank=TaxonomicRanks.GENUS))

        # Full initialization
        samples = Dataset(
            metadata={'metadata': 'path/to/metadata.csv', 'attributes': 'path/to/attributes.csv'},
            profiles='path/to/profiles.csv'
        )

        # Mixed approach
        samples = Dataset(metadata=existing_metadata)
        samples.add_profiles('path/to/profiles.csv').add_features('genus', rank=TaxonomicRanks.GENUS)
    """

    def __init__(
        self,
        metadata: Optional[
            Union[SampleMetadata, Dict[str, Union[str, Path, pl.LazyFrame]]]
        ] = None,
        profiles: Optional[
            Union[TaxonomicProfiles, str, Path, pl.LazyFrame]
        ] = None,
        features: Optional[Dict[str, FeatureSet]] = None,
        labels: Optional[
            Union[pl.DataFrame, str, Path, Dict[str, Any]]
        ] = None,
        groupings: Optional[
            Union[pl.DataFrame, str, Path, Dict[str, Any]]
        ] = None,
    ):
        """Initialize Dataset with optional components.

        Args:
            metadata: SampleMetadata instance or dict with metadata sources
            profiles: TaxonomicProfiles instance or data source
            features: Dict of FeatureSets by name
            labels: Labels DataFrame or source
            groupings: Groupings DataFrame or source
        """
        # Initialize empty structure
        self.metadata: Optional[SampleMetadata] = None
        self.profiles: Optional[TaxonomicProfiles] = None
        self.feature_sets: Dict[str, FeatureSet] = {}  # Sample-wise features
        self.species_feature_sets: Dict[
            str, Union[SpeciesFeatureSet, LazySpeciesFeatureSet]
        ] = {}  # Species-wise features
        self.labels: Optional[pl.DataFrame] = None
        self.groupings: Optional[pl.DataFrame] = None
        self.splits: Dict[str, SplitManager] = {}
        self._sample_ids: Optional[List[str]] = None

        self.metadata_qc_done: bool = False
        self.profiles_qc_done: bool = False

        # Process provided components if given
        if metadata is not None:
            self.add_metadata(metadata)
        if profiles is not None:
            self.add_profiles(profiles)
        if features is not None:
            self.feature_sets.update(features)
        if labels is not None:
            self.add_labels(labels)
        if groupings is not None:
            self.add_groupings(groupings)

        self._sync_accessions()

    def add_metadata(
        self,
        data: Optional[
            Union[SampleMetadata, Dict[str, Union[str, Path, pl.LazyFrame]]]
        ] = None,
        metadata: Optional[
            Union[str, Path, pl.LazyFrame, pl.DataFrame]
        ] = None,
        attributes: Optional[
            Union[str, Path, pl.LazyFrame, pl.DataFrame]
        ] = None,
        study_titles: Optional[
            Union[str, Path, pl.LazyFrame, pl.DataFrame]
        ] = None,
        **kwargs: Any,
    ) -> "Dataset":
        """Add metadata component with flexible input handling.

        Args:
            data: SampleMetadata instance or dict with metadata sources
            metadata: Direct metadata source
            attributes: Direct attributes source
            study_titles: Direct study_titles source
            **kwargs: Additional metadata sources

        Returns:
            Self for chaining

        Examples:
            .add_metadata(metadata='path.csv', attributes='attr.csv')
            .add_metadata({'metadata': df, 'attributes': 'path.csv'})
            .add_metadata(existing_metadata_instance)
        """
        # Handle SampleMetadata instance
        if isinstance(data, SampleMetadata):
            self.metadata = data
        # Handle dict with named metadata sources
        elif isinstance(data, dict):
            self.metadata = SampleMetadata(
                metadata=data.get("metadata"),  # type: ignore
                attributes=data.get("attributes"),  # type: ignore
                study_titles=data.get("study_titles", None),  # type: ignore
            )
        # Handle direct keyword arguments
        else:
            # Use provided kwargs or direct parameters
            meta_source = metadata or kwargs.get("metadata")
            attr_source = attributes or kwargs.get("attributes")
            study_source = study_titles or kwargs.get("study_titles")

            if meta_source and attr_source:
                self.metadata = SampleMetadata(
                    metadata=meta_source,
                    attributes=attr_source,
                    study_titles=study_source,
                )

        self._sync_accessions()
        # Log the length
        logger.info(
            "Metadata component added with %d samples",
            len(self.get_sample_ids()),
        )
        return self

    def add_profiles(
        self,
        profiles: Union[
            TaxonomicProfiles, str, Path, pl.LazyFrame, pl.DataFrame
        ],
        root: Optional[Union[str, Path, pl.LazyFrame, pl.DataFrame]] = None,
        check_filled: bool = True,
        sample_size: int = 1000,
        layout: str = "auto",
        **kwargs: Any,
    ) -> "Dataset":
        """Add profiles component with flexible input handling.

        Args:
            profiles: TaxonomicProfiles instance or data source
            root: Optional root coverage data
            check_filled: Whether to check if profiles are filled
            sample_size: Sample size for filled format checking
            layout: "auto" (detect), "filled" or "unfilled"
            **kwargs: Additional TaxonomicProfiles parameters

        Returns:
            Self for chaining
        """
        # Handle TaxonomicProfiles instance
        if isinstance(profiles, TaxonomicProfiles):
            self.profiles = profiles
        # Handle file paths, DataFrames, LazyFrames
        else:
            self.profiles = TaxonomicProfiles(
                profiles=profiles,
                root=root,
                check_filled=check_filled,
                sample_size=sample_size,
                layout=layout,
                **kwargs,
            )

        self._sync_accessions()
        # Log the length
        logger.info(
            "Profiles component added with %d samples",
            len(self.get_sample_ids()),
        )
        return self

    def add_features(
        self,
        name: str,
        features: Optional[Union[FeatureSet, pl.DataFrame]] = None,
        rank: Optional[Union[str, TaxonomicRanks]] = None,
        accessions: Optional[List[str]] = None,
        feature_names: Optional[List[str]] = None,
        feature_array: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> "Dataset":
        """Add feature set with flexible input handling.

        Args:
            name: Name for the feature set
            features: FeatureSet instance or DataFrame
            rank: Taxonomic rank to create features from profiles
            accessions: Direct accessions list
            feature_names: Direct feature names list
            feature_array: Direct feature numpy array
            **kwargs: Additional parameters for FeatureSet creation

        Returns:
            Self for chaining

        Examples:
            .add_features('genus', rank=TaxonomicRanks.GENUS)  # From profiles
            .add_features('custom', features=dataframe)
            .add_features('existing', features=feature_set_instance)
            .add_features('direct', accessions=[...], feature_names=[...], feature_array=array)
        """
        # Handle FeatureSet instance
        if isinstance(features, FeatureSet):
            self.feature_sets[name] = features
        # Handle DataFrame conversion
        elif isinstance(features, pl.DataFrame):
            self.feature_sets[name] = FeatureSet.from_df(
                features, name=name, **kwargs
            )
        # Create from profiles using rank
        elif rank is not None:
            if self.profiles is None:
                raise ValueError(
                    "Profiles must be added before creating taxonomic features"
                )
            feature_set = self.profiles.create_features(rank)
            feature_set.name = name
            self.feature_sets[name] = feature_set
        # Create directly from components
        elif accessions and feature_names and feature_array is not None:
            self.feature_sets[name] = SampleFeatureSet(
                accessions=accessions,
                feature_names=feature_names,
                features=feature_array,
                name=name,
            )
        else:
            raise ValueError(
                "Must provide FeatureSet instance, DataFrame, rank parameter, or direct components"
            )

        return self

    def add_species_features(
        self,
        name: str,
        species_features: Optional[
            Union[SpeciesFeatureSet, LazySpeciesFeatureSet]
        ] = None,
        species_ids: Optional[List[str]] = None,
        feature_names: Optional[List[str]] = None,
        feature_array: Optional[np.ndarray] = None,
        data: Optional[Union[str, Path, pl.DataFrame, pl.LazyFrame]] = None,
        accession_col: str = "species",
        lazy: bool = False,
        taxonomy_map: Optional[
            Union[str, Path, pl.DataFrame, pl.LazyFrame]
        ] = None,
        **kwargs: Any,
    ) -> "Dataset":
        """Add species-wise feature set with flexible input handling.

        Args:
            name: Name for the species feature set
            species_features: SpeciesFeatureSet instance
            species_ids: List of species IDs
            feature_names: List of feature names
            feature_array: Feature data as numpy array
            data: DataFrame, LazyFrame, or CSV path with species features
            accession_col: Column name for species IDs in data (default: "species")
            lazy: Keep ``data`` (a path) as a lazy scan instead of loading it
                into memory. Parquet files/directories and CSVs are supported;
                use this for genome-scale tables. ``accession_col`` is the key
                column of the table.
            taxonomy_map: With ``lazy=True``, a table (path or frame) with
                ``acc`` and ``taxonomy`` columns that re-keys the table from
                accession to taxonomy. It must be one-to-one.
            **kwargs: Additional parameters

        Returns:
            Self for chaining

        Examples:
            # From SpeciesFeatureSet instance
            .add_species_features("traits", species_features=species_fs)

            # From numpy arrays
            .add_species_features("traits", species_ids=[...], feature_names=[...], feature_array=array)

            # From DataFrame/LazyFrame
            .add_species_features("traits", data=df, accession_col="species")

            # From CSV file
            .add_species_features("traits", data="species_traits.csv")
        """
        if isinstance(
            species_features, (SpeciesFeatureSet, LazySpeciesFeatureSet)
        ):
            self.species_feature_sets[name] = species_features
        elif lazy and isinstance(data, (str, Path)):
            self.species_feature_sets[name] = LazySpeciesFeatureSet.scan(
                data,
                name=name,
                key_col=accession_col,
                taxonomy_map=taxonomy_map,
            )
        elif (
            species_ids is not None
            and feature_names is not None
            and feature_array is not None
        ):
            self.species_feature_sets[name] = SpeciesFeatureSet(
                accessions=species_ids,
                feature_names=feature_names,
                features=feature_array,
                name=name,
            )
        elif data is not None:
            # Load data from various sources
            if isinstance(data, (str, Path)):
                df = pl.read_csv(data)
            elif isinstance(data, pl.LazyFrame):
                df = data.collect()
            elif isinstance(data, pl.DataFrame):
                df = data
            else:
                raise ValueError(f"Unsupported data type: {type(data)}")

            # Validate accession column exists
            if accession_col not in df.columns:
                raise ValueError(
                    f"Accession column '{accession_col}' not found in data"
                )

            # Extract species IDs and feature columns
            extracted_species_ids = (
                df.select(accession_col).to_series().to_list()
            )
            feature_cols = [col for col in df.columns if col != accession_col]

            if not feature_cols:
                raise ValueError("No feature columns found in data")

            # Convert to numpy array (species x features)
            feature_matrix = df.select(feature_cols).to_numpy()

            self.species_feature_sets[name] = SpeciesFeatureSet(
                accessions=extracted_species_ids,
                feature_names=feature_cols,
                features=feature_matrix,
                name=name,
            )
        else:
            raise ValueError(
                "Must provide SpeciesFeatureSet instance, species_ids+feature_names+feature_array, or data source"
            )

        return self

    def aggregate_species_to_samples(
        self,
        species_feature_name: Optional[str] = None,
        output_name: Optional[str] = None,
        method: Optional[Union[str, AggregationMethod]] = None,
        weighting: Optional[Union[str, WeightingStrategy]] = None,
        k: int = 10,
        min_abundance: float = 0.001,
        create_all: bool = False,
        **kwargs: Any,
    ) -> "Dataset":
        """Aggregate species-wise features to sample-wise features.

        Note:
            Aggregation requires taxonomic profiles with relative abundance data. If your
            profiles contain coverage data, they will be automatically converted to relative
            abundances during TaxonomicProfiles initialization.

        Args:
            species_feature_name: Name of species feature set to aggregate (required unless create_all=True)
            output_name: Name for resulting sample feature set (auto-generated if None)
            method: Aggregation method to use (default: ARITHMETIC_MEAN, or all if create_all=True)
            weighting: Weighting strategy (default: NONE, or all if create_all=True)
            k: Number of top species for top_k_abundant method
            min_abundance: Minimum abundance threshold
            create_all: If True, create all method×weighting×species_feature combinations
            **kwargs: Additional aggregation parameters

        Returns:
            Self for chaining

        Raises:
            ValueError: If species feature set not found or profiles missing

        Examples:
            # Single aggregation
            .aggregate_species_to_samples("traits", "sample_traits")

            # Create all possible combinations
            .aggregate_species_to_samples(create_all=True)

            # All combinations for specific feature set
            .aggregate_species_to_samples(species_feature_name="traits", create_all=True)
        """
        if self.profiles is None:
            raise ValueError("TaxonomicProfiles required for aggregation")

        if create_all or (species_feature_name is None and method is None):
            # Create all possible combinations
            return self._create_all_aggregations(
                species_feature_name=species_feature_name,
                k=k,
                min_abundance=min_abundance,
                **kwargs,
            )

        # Single aggregation mode
        if species_feature_name is None:
            raise ValueError(
                "species_feature_name is required unless create_all=True"
            )

        if species_feature_name not in self.species_feature_sets:
            raise ValueError(
                f"Species feature set '{species_feature_name}' not found"
            )

        # Set defaults
        if method is None:
            method = AggregationMethod.ARITHMETIC_MEAN
        if weighting is None:
            weighting = WeightingStrategy.NONE

        # Generate output name if not provided
        if output_name is None:
            method_str = (
                method.value
                if isinstance(method, AggregationMethod)
                else str(method)
            )
            weight_str = (
                weighting.value
                if isinstance(weighting, WeightingStrategy)
                else str(weighting)
            )
            output_name = f"{species_feature_name}_{method_str}_{weight_str}"

        # Get species features
        species_features = self.species_feature_sets[species_feature_name]

        # Create aggregation config
        config = AggregationConfig(
            method=(
                AggregationMethod(method)
                if isinstance(method, str)
                else method
            ),
            weighting=(
                WeightingStrategy(weighting)
                if isinstance(weighting, str)
                else weighting
            ),
            k=k,
            min_abundance=min_abundance,
            **kwargs,
        )

        # Perform aggregation
        aggregator = FeatureAggregator()
        sample_features = aggregator.get_sample_features(
            species_features=species_features,
            relabund_lf=self.profiles.profiles,
            config=config,
        )

        # Add to sample feature sets
        self.feature_sets[output_name] = sample_features

        return self

    def _create_all_aggregations(
        self,
        species_feature_name: Optional[str] = None,
        k: int = 10,
        min_abundance: float = 0.001,
        **kwargs: Any,
    ) -> "Dataset":
        """Create all possible aggregation combinations.

        Args:
            species_feature_name: Specific feature set name, or None for all
            k: Number of top species for top_k_abundant method
            min_abundance: Minimum abundance threshold
            **kwargs: Additional aggregation parameters

        Returns:
            Self for chaining
        """
        if not self.species_feature_sets:
            logger.warning(
                "No species feature sets found, skipping aggregation"
            )
            return self

        # Define aggregation methods to use
        methods = [
            AggregationMethod.ARITHMETIC_MEAN,
            AggregationMethod.GEOMETRIC_MEAN,
            AggregationMethod.HARMONIC_MEAN,
            AggregationMethod.MEDIAN,
            AggregationMethod.PRESENCE_ABSENCE,
            AggregationMethod.MAX_ABUNDANCE,
            AggregationMethod.MIN_ABUNDANCE,
            AggregationMethod.TOP_K_ABUNDANT,
        ]

        # Define weighting strategies
        weightings = [
            WeightingStrategy.NONE,
            WeightingStrategy.ABUNDANCE,
            WeightingStrategy.SQRT_ABUNDANCE,
        ]

        # Determine which species feature sets to process
        if species_feature_name is not None:
            if species_feature_name not in self.species_feature_sets:
                raise ValueError(
                    f"Species feature set '{species_feature_name}' not found"
                )
            feature_names = [species_feature_name]
        else:
            feature_names = list(self.species_feature_sets.keys())

        created_count = 0

        # Create all combinations
        for feat_name in feature_names:
            for method in methods:
                for weighting in weightings:
                    # Skip invalid combinations
                    if (
                        method == AggregationMethod.PRESENCE_ABSENCE
                        and weighting != WeightingStrategy.NONE
                    ):
                        continue  # Presence/absence doesn't use weighting

                    # Generate descriptive output name
                    method_str = method.value
                    weight_str = weighting.value
                    output_name = f"{feat_name}_{method_str}_{weight_str}"

                    # Skip if already exists
                    if output_name in self.feature_sets:
                        logger.debug(
                            f"Skipping existing feature set: {output_name}"
                        )
                        continue

                    try:
                        # Create aggregation
                        self.aggregate_species_to_samples(
                            species_feature_name=feat_name,
                            output_name=output_name,
                            method=method,
                            weighting=weighting,
                            k=k,
                            min_abundance=min_abundance,
                            **kwargs,
                        )
                        created_count += 1

                    except Exception as e:
                        logger.warning(
                            f"Failed to create aggregation {output_name}: {e}"
                        )
                        continue

        logger.info(f"Created {created_count} aggregated feature sets")
        return self

    def iter_species_feature_sets(
        self, names: Optional[List[str]] = None
    ) -> Any:  # Returns generator
        """Iterate over species feature sets.

        Args:
            names: List of species feature set names to iterate over (all if None)

        Yields:
            Tuple of (name, SpeciesFeatureSet) for each species feature set
        """
        if names is None:
            names = list(self.species_feature_sets.keys())
        for name in names:
            yield name, self.species_feature_sets[name]

    def iter_feature_sets(
        self, names: Optional[List[str]] = None
    ) -> Any:  # Returns generator
        """Iterate over feature sets.

        Args:
            names: List of feature set names to iterate over (all if None)

        Yields:
            Tuple of (name, FeatureSet) for each feature set
        """
        if names is None:
            names = list(self.feature_sets.keys())
        for name in names:
            yield name, self.feature_sets[name]

    def iter_labels(
        self, names: Optional[List[str]] = None
    ) -> Any:  # Returns generator
        """Iterate over label columns.

        Args:
            names: List of label names to iterate over (all if None)

        Yields:
            Tuple of (name, DataFrame) for each label set (sample + label column)
        """
        if self.labels is None:
            return

        available_names = [c for c in self.labels.columns if c != "sample"]
        if names is None:
            names = available_names

        for name in names:
            if name in available_names:
                yield name, self.labels.select(["sample", name])

    def iter_groupings(
        self, names: Optional[List[str]] = None
    ) -> Any:  # Returns generator
        """Iterate over grouping columns.

        Args:
            names: List of grouping names to iterate over (all if None)

        Yields:
            Tuple of (name, DataFrame) for each grouping set (sample + grouping column)
        """
        if self.groupings is None:
            return

        available_names = [c for c in self.groupings.columns if c != "sample"]
        if names is None:
            names = available_names

        for name in names:
            if name in available_names:
                yield name, self.groupings.select(["sample", name])

    def get_sample_ids(self) -> List[str]:
        """Get the canonical list of sample IDs after synchronization.

        Returns:
            List of sample IDs present in all components (strict intersection)
        """
        return self._sample_ids.copy() if self._sample_ids else []

    def _sync_accessions(self) -> None:
        """Synchronize accessions across all components using strict
        intersection via inner joins.

        This method:
        1. Collects sample lists from all components
        2. Computes strict intersection using Polars inner joins
        3. Uses built-in filter methods to remove samples not in intersection
        4. Updates self._sample_ids with canonical ordering

        Warnings are issued if synchronization drops significant samples.
        """
        logger.debug("Starting sample synchronization across components")
        # Collect sample DataFrames from all available components
        sample_dfs: List[Tuple[str, pl.DataFrame]] = []
        component_counts = {}

        def get_samples_df(source_obj: Any) -> pl.DataFrame:
            """Helper to safely get samples DataFrame from component."""
            if hasattr(source_obj, "_get_sample_list"):
                samples = source_obj._get_sample_list()
                if isinstance(samples, pl.LazyFrame):
                    return samples.select("sample").unique().collect()
                elif isinstance(samples, pl.DataFrame):
                    return samples.select("sample").unique()
                elif isinstance(samples, (set, list)):
                    return pl.DataFrame({"sample": list(samples)})
            return pl.DataFrame({"sample": []}, schema={"sample": pl.Utf8})

        if self.metadata is not None:
            metadata_samples = get_samples_df(self.metadata)
            sample_dfs.append(("metadata", metadata_samples))
            component_counts["metadata"] = metadata_samples.height
            logger.debug(
                f"Metadata component has {metadata_samples.height} samples"
            )

        if self.profiles is not None:
            profiles_samples = get_samples_df(self.profiles)
            sample_dfs.append(("profiles", profiles_samples))
            component_counts["profiles"] = profiles_samples.height
            logger.debug(
                f"Profiles component has {profiles_samples.height} samples"
            )

        if self.feature_sets:
            # Get intersection of all feature sets
            feature_accs_list = [
                fs._get_sample_list() for fs in self.feature_sets.values()
            ]
            if feature_accs_list:
                features_accs = set.intersection(*feature_accs_list)
                features_samples = pl.DataFrame(
                    {"sample": list(features_accs)}
                )
                sample_dfs.append(("feature_sets", features_samples))
                component_counts["feature_sets"] = features_samples.height
                logger.debug(
                    f"Feature sets (intersection) have {features_samples.height} samples"
                )

        # If no components, set to None and return
        if not sample_dfs:
            logger.debug("No components found, setting sample_ids to None")
            self._sample_ids = None
            return

        logger.debug(
            f"Computing intersection across {len(sample_dfs)} component(s)"
        )

        # Start with first component's samples
        canonical_df = sample_dfs[0][1]

        # Inner join with each subsequent component to get strict intersection
        for comp_name, comp_df in sample_dfs[1:]:
            canonical_df = canonical_df.join(
                comp_df, on="sample", how="inner", coalesce=True
            )

        # Sort for deterministic ordering and extract list
        self._sample_ids = (
            canonical_df.sort("sample").select("sample").to_series().to_list()
        )
        final_count = canonical_df.height
        logger.debug(f"Final canonical sample set: {final_count} samples")

        # Check for significant drops relative to each component
        for comp_name, comp_df in sample_dfs:
            comp_count = comp_df.height
            if comp_count == 0:
                continue

            dropped = comp_count - final_count
            pct_dropped = (dropped / comp_count) * 100

            if pct_dropped > 10:
                warnings.warn(
                    f"Accession sync removed {dropped} samples ({pct_dropped:.1f}%) from {comp_name}. "
                    f"Component has {comp_count}, but intersection has {final_count}.",
                    UserWarning,
                )

        # Warn if no samples remain after intersection
        if self._sample_ids is None or len(self._sample_ids) == 0:
            warnings.warn(
                "Accession synchronization resulted in empty sample set (no samples common to all components). "
                "No filtering will be performed. Check that your components have overlapping sample IDs.",
                UserWarning,
            )
            logger.warning(
                "No common samples found across components - synchronization aborted"
            )
            return

        # Filter components to canonical set using their built-in filter methods
        self._filter_components_to_canonical()

    def _filter_components_to_canonical(self) -> None:
        """Filter all components to match the canonical sample set using built-
        in filter methods."""
        if self._sample_ids is None or not self._sample_ids:
            logger.debug("No canonical sample IDs to filter to")
            return

        logger.debug(
            f"Filtering components to canonical set of {len(self._sample_ids)} samples"
        )
        # Create LazyFrame with canonical samples for filtering
        canonical_lf = pl.DataFrame({"sample": self._sample_ids}).lazy()

        # Filter metadata using built-in method
        if self.metadata is not None:
            self.metadata = self.metadata._filter_by_sample(canonical_lf)  # type: ignore

        # Filter profiles using built-in method
        if self.profiles is not None:
            self.profiles = self.profiles._filter_by_sample(canonical_lf)

        # Filter feature sets using built-in method
        for name, feature_set in list(self.feature_sets.items()):
            self.feature_sets[name] = feature_set.filter_samples(
                self._sample_ids  # type: ignore
            )

        # Align labels and groupings (left join to keep canonical samples)
        canonical_df = canonical_lf.collect()

        if self.labels is not None:
            self.labels = canonical_df.join(
                self.labels, on="sample", how="left", coalesce=True
            )

        if self.groupings is not None:
            self.groupings = canonical_df.join(
                self.groupings, on="sample", how="left", coalesce=True
            )

        # Filter splits (holdout and CV schemes in each SplitManager)
        if self.splits:
            for label, split_manager in self.splits.items():
                if split_manager.holdout is not None:
                    split_manager.holdout = canonical_df.join(
                        split_manager.holdout,
                        on="sample",
                        how="left",
                        coalesce=True,
                    )
                for scheme_name, cv_df in split_manager.cv_schemes.items():
                    split_manager.cv_schemes[scheme_name] = canonical_df.join(
                        cv_df, on="sample", how="left", coalesce=True
                    )

    def add_feature_set(
        self,
        features: Union[
            Dict[str, Union[str, Path, FeatureSet]], str, Path, FeatureSet
        ],
        name: Optional[str] = None,
        **kwargs: Any,
    ) -> "Dataset":
        """Add one or multiple feature sets.

        Args:
            features: Dict mapping names to sources, single file path, or FeatureSet instance
            name: Name for single feature set (required if features is not dict)
            **kwargs: Additional parameters passed to FeatureSet creation

        Returns:
            Self for chaining

        Examples:
            .add_feature_set({"kmers": "kmers.csv", "proteins": "proteins.csv"})
            .add_feature_set("features.csv", name="my_features")
            .add_feature_set(existing_featureset, name="existing")
        """
        if isinstance(features, dict):
            # Batch addition: dict mapping names to sources
            for fs_name, fs_source in features.items():
                if isinstance(fs_source, FeatureSet):
                    self.feature_sets[fs_name] = fs_source
                elif isinstance(fs_source, (str, Path)):
                    self.feature_sets[fs_name] = FeatureSet.load(fs_source)
                else:
                    raise ValueError(
                        f"Unsupported feature set source type for '{fs_name}': {type(fs_source)}"
                    )
        else:
            # Single addition
            if name is None:
                raise ValueError(
                    "name parameter required when adding single feature set"
                )

            if isinstance(features, FeatureSet):
                self.feature_sets[name] = features
            elif isinstance(features, (str, Path)):
                self.feature_sets[name] = FeatureSet.load(features)
            else:
                raise ValueError(
                    f"Unsupported feature set source type: {type(features)}"
                )

        self._sync_accessions()
        return self

    def _align_to_samples(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Left-join a sample-keyed table onto the canonical samples.

        Labels and groupings never narrow the sample set (only metadata,
        profiles and feature sets take part in the intersection), so
        adding one cannot change it. Aligning to the known samples gives
        what `_sync_accessions` would, without re-scanning the profiles
        to recompute the same intersection, which on a large profile
        table took ~15 minutes per label. With no canonical set yet the
        frame is kept as is; the next component's sync aligns it.
        """
        if not self._sample_ids:
            return frame
        return pl.DataFrame({"sample": self._sample_ids}).join(
            frame, on="sample", how="left", coalesce=True
        )

    def add_labels(
        self,
        labels: Union[
            Dict[str, Union[str, Path, pl.DataFrame]], str, Path, pl.DataFrame
        ],
        name: Optional[str] = None,
    ) -> "Dataset":
        """Add labels to the dataset.

        Merges into self.labels DataFrame.

        Args:
            labels: Dict mapping names to sources, single file path, or DataFrame
            name: Name for single label set (required if labels is not dict and has single value column)

        Returns:
            Self for chaining

        Examples:
            .add_labels({"temp": "temp.csv", "ph": "ph.csv"})
            .add_labels("labels.csv", name="target")
            .add_labels(df, name="my_labels")
        """
        if isinstance(labels, dict):
            # Batch addition: dict mapping names to sources
            for label_name, label_source in labels.items():
                self.add_labels(label_source, name=label_name)
            return self

        # Load
        if isinstance(labels, (str, Path)):
            new_df = pl.read_csv(labels)
        elif isinstance(labels, pl.DataFrame):
            new_df = labels
        else:
            raise ValueError(f"Unsupported label source type: {type(labels)}")

        if "sample" not in new_df.columns:
            raise ValueError("Labels must contain 'sample' column")

        # Rename if name provided and single value column
        value_cols = [c for c in new_df.columns if c != "sample"]
        if name:
            if len(value_cols) == 1:
                new_df = new_df.rename({value_cols[0]: name})
            elif name not in value_cols:
                pass

        if self.labels is None:
            self.labels = new_df
        else:
            # Check collisions
            new_cols = set(new_df.columns) - {"sample"}
            existing_cols = set(self.labels.columns) - {"sample"}
            overlap = new_cols.intersection(existing_cols)
            if overlap:
                raise ValueError(f"Duplicate label columns: {overlap}")
            self.labels = self.labels.join(
                new_df, on="sample", how="full", coalesce=True
            )

        self.labels = self._align_to_samples(self.labels)
        # Log the length and put the label without sample
        logger.info(
            "Labels component added with %d samples and columns %s",
            len(self.get_sample_ids()),
            list(self.labels.columns),
        )
        return self

    def add_groupings(
        self,
        groupings: Union[
            Dict[str, Union[str, Path, pl.DataFrame]], str, Path, pl.DataFrame
        ],
        name: Optional[str] = None,
    ) -> "Dataset":
        """Add groupings to the dataset.

        Merges into self.groupings DataFrame.

        Args:
            groupings: Dict mapping names to sources, single file path, or DataFrame
            name: Name for single grouping set (required if groupings is not dict and has single value column)

        Returns:
            Self for chaining
        """
        if isinstance(groupings, dict):
            # Batch addition: dict mapping names to sources
            for group_name, group_source in groupings.items():
                self.add_groupings(group_source, name=group_name)
            return self

        # Load
        if isinstance(groupings, (str, Path)):
            new_df = pl.read_csv(groupings)
        elif isinstance(groupings, pl.DataFrame):
            new_df = groupings
        else:
            raise ValueError(
                f"Unsupported grouping source type: {type(groupings)}"
            )

        if "sample" not in new_df.columns:
            raise ValueError("Groupings must contain 'sample' column")

        # Rename if name provided and single value column
        value_cols = [c for c in new_df.columns if c != "sample"]
        if name:
            if len(value_cols) == 1:
                new_df = new_df.rename({value_cols[0]: name})
            elif name not in value_cols:
                pass

        if self.groupings is None:
            self.groupings = new_df
        else:
            # Check collisions
            new_cols = set(new_df.columns) - {"sample"}
            existing_cols = set(self.groupings.columns) - {"sample"}
            overlap = new_cols.intersection(existing_cols)
            if overlap:
                raise ValueError(f"Duplicate grouping columns: {overlap}")

            self.groupings = self.groupings.join(
                new_df, on="sample", how="full", coalesce=True
            )

        self.groupings = self._align_to_samples(self.groupings)
        # Log the length
        logger.info(
            "Groupings component added with %d samples and columns %s",
            len(self.get_sample_ids()),
            list(self.groupings.columns),
        )
        return self

    def _grouping_pairs(self, column: str, setting: str) -> pl.DataFrame:
        """`{sample, column}` for a configured grouping column, or raise.

        Checked here rather than deep in the feature build so a typo in
        the config fails before the pivot, not hours into it.
        """
        groupings = self.groupings
        available = (
            [c for c in groupings.columns if c != "sample"]
            if groupings is not None
            else []
        )
        if groupings is None or column not in available:
            raise ValueError(
                f"{setting}='{column}' is not a grouping column. "
                f"Available: {sorted(available)}. Add it under "
                "groupings.columns."
            )
        return groupings.select(["sample", column]).drop_nulls()

    def add_taxonomic_features(
        self,
        ranks: Optional[List[Union[str, TaxonomicRanks]]] = None,
        prefix: str = "tax",
        all: bool = False,
        stream_dir: Optional[Union[str, Path]] = None,
        chunk_samples: int = 5000,
        labelled_only: bool = False,
        file_format: str = "csv",
        min_prevalence: Optional[float] = None,
        transform: str = "relabund",
        clr_pseudocount: float = 1e-6,
        presence_threshold: float = 0.0,
        prevalence_by: Optional[str] = None,
        icc_by: Optional[str] = None,
        max_icc: Optional[float] = None,
        icc_report_dir: Optional[Union[str, Path]] = None,
    ) -> "Dataset":
        """Generate FeatureSets from TaxonomicProfiles at specified ranks.

        Args:
            ranks: List of taxonomic ranks. Defaults to [TaxonomicRanks.CLASS] when
                   neither ``ranks`` nor ``all`` is specified.
            prefix: Prefix for generated feature set names (default: "tax")
            stream_dir: Build each rank a chunk of samples at a time and
                write it here as `<prefix>_<rank>.csv`, keeping a scan of
                that file instead of the wide table. Peak memory becomes
                chunk_samples x n_taxa. None builds in memory.
            chunk_samples: Samples per chunk when streaming.
            labelled_only: Build features only for samples that have a
                non-null value for at least one label. Nothing downstream
                uses an unlabelled sample's features.
            file_format: ``"csv"`` (default) or ``"parquet"`` for the
                streamed tables. Parquet keeps its dtypes, so a reload
                does not widen every zero to 8 bytes, and it compresses a
                sparse table to a fraction of the CSV.
            min_prevalence: Drop taxa present in fewer than this fraction
                of samples (0.01 = 1%). None keeps every taxon.
            transform: ``"relabund"`` (default), ``"clr"`` or
                ``"presence"``. Each gets its own name suffix
                (``_clr``, ``_pa``), so a transformed set sits beside the
                untransformed one rather than replacing it.
            clr_pseudocount: Added before the log; only used for ``clr``.
            presence_threshold: Relative abundance a taxon must exceed to
                count as present; only used for ``presence``.
            prevalence_by: Count prevalence across the distinct values of
                this grouping column (e.g. ``bioproject``) instead of
                across samples. Names the set ``..._bio``. None = count
                samples, the old behaviour.
            icc_by: Grouping column to compute each taxon's intraclass
                correlation against (e.g. ``bioproject``). Required by
                ``max_icc`` and ``icc_report_dir``.
            max_icc: Drop taxa whose ICC exceeds this. None = keep all.
            icc_report_dir: Write ``<feature set>_icc.tsv`` here, ranked
                by ICC. Works with ``max_icc`` unset, which is the
                intended first use.
            all: If True, run all standard ranks (phylum to species), ignoring
                 the ``ranks`` argument. Defaults to False.

        Returns:
            Self for chaining

        Examples:
            .add_taxonomic_features()  # Defaults to class rank
            .add_taxonomic_features(all=True)  # All ranks (phylum to species)
            .add_taxonomic_features(ranks=["genus", "family"])
            .add_taxonomic_features(ranks=[TaxonomicRanks.GENUS], prefix="rel")
        """
        if self.profiles is None:
            raise ValueError(
                "Profiles must be added before generating taxonomic features"
            )

        # Normalize ranks to a concrete list for logging/reuse
        if all:
            logger.info(
                "add_taxonomic_features: 'all=True' — running all standard ranks "
                "(phylum to species)"
            )
            ranks_list: List[TaxonomicRanks] = list(
                TaxonomicRanks.PHYLUM.iter_down()
            )
        elif ranks is None:
            logger.info(
                "add_taxonomic_features: no ranks provided — defaulting to class rank"
            )
            ranks_list = [TaxonomicRanks.CLASS]
        else:
            ranks_list = [
                TaxonomicRanks.from_name(rank)
                if isinstance(rank, str)
                else rank
                for rank in ranks
            ]

        added_ranks: List[str] = []

        # Only samples that are actually modelled, when asked: CV, the
        # trainer and SHAP all work from labelled samples.
        keep_samples: Optional[List[str]] = None
        if labelled_only:
            if self.labels is None:
                logger.warning(
                    "labelled_only=True but no labels are set; "
                    "building features for every sample"
                )
            else:
                value_cols = [c for c in self.labels.columns if c != "sample"]
                # Annotated: to_list() is Any, so without this mypy keeps
                # the declared Optional and flags the len() below.
                labelled: List[str] = (
                    self.labels.filter(
                        pl.any_horizontal(
                            [pl.col(c).is_not_null() for c in value_cols]
                        )
                    )
                    .get_column("sample")
                    .unique()
                    .to_list()
                )
                keep_samples = labelled
                logger.info(
                    "labelled_only: building features for %d of %d samples",
                    len(labelled),
                    self.labels.height,
                )

        # Generate feature sets for each requested rank
        fmt = str(file_format).strip().lower().lstrip(".")
        if fmt not in ("csv", "parquet"):
            raise ValueError(
                f"file_format must be 'csv' or 'parquet', got {fmt!r}"
            )

        # Prevalence counted by group needs the group of each sample, and
        # only the Dataset has the groupings table.
        prevalence_groups = None
        if prevalence_by:
            prevalence_groups = self._grouping_pairs(
                prevalence_by, "features.prevalence_by"
            )
            if not min_prevalence:
                logger.warning(
                    "features.prevalence_by='%s' has no effect without "
                    "features.min_prevalence",
                    prevalence_by,
                )

        icc_groups = None
        if icc_by:
            icc_groups = self._grouping_pairs(icc_by, "features.icc.group")
        elif max_icc is not None or icc_report_dir is not None:
            raise ValueError(
                "features.icc needs a group column: set features.icc."
                "group (e.g. bioproject)"
            )

        for rank in ranks_list:
            feature_name = feature_set_name(
                prefix, rank.name.lower(), transform, prevalence_by
            )
            stream_path = (
                Path(stream_dir) / f"{feature_name}.{fmt}"
                if stream_dir is not None
                else None
            )
            feature_set = self.profiles.create_features(
                rank,
                stream_path=stream_path,
                chunk_samples=chunk_samples,
                samples=keep_samples,
                min_prevalence=min_prevalence,
                transform=transform,
                clr_pseudocount=clr_pseudocount,
                presence_threshold=presence_threshold,
                prevalence_groups=prevalence_groups,
                icc_groups=icc_groups,
                max_icc=max_icc,
                icc_report=(
                    Path(icc_report_dir) / f"{feature_name}_icc.tsv"
                    if icc_report_dir is not None
                    else None
                ),
            )

            if not feature_set.feature_names:
                logger.warning(
                    "Skipping taxonomic rank %s (%s): no feature columns produced",
                    rank.name,
                    feature_name,
                )
                continue

            if not feature_set.accessions:
                logger.warning(
                    "Skipping taxonomic rank %s (%s): no samples available",
                    rank.name,
                    feature_name,
                )
                continue

            feature_set.name = feature_name
            self.feature_sets[feature_name] = feature_set
            added_ranks.append(rank.name.lower())

        if not added_ranks:
            logger.warning(
                "No taxonomic feature sets were added; all requested ranks yielded empty data"
            )
            return self

        self._sync_accessions()
        logger.info("Added taxonomic feature sets for ranks: %s", added_ranks)
        return self

    def add_shadow_features(
        self,
        sources: Optional[List[str]] = None,
        n_shadow: int = 200,
        seed: int = 0,
        mapping_dir: Optional[Union[str, Path]] = None,
    ) -> "Dataset":
        """Add a shadow-augmented copy of each named feature set.

        A shadow column is a real column shuffled across samples: same
        values, same sparsity, no relationship to any label. Including a
        sample of them in a run gives the importance table a measured
        noise floor, which is the one thing it currently lacks -- see
        wrangle/shadow.py.

        The clean set is left untouched; the augmented one is registered
        as ``<source>_shad`` and holds every real column *plus* the
        shadows, because the comparison only means anything within a
        single fit. Name it in ``cv.feature_set`` to use it.

        Args:
            sources: Feature sets to shadow. None takes every set that is
                not already a shadow set.
            n_shadow: How many shadow columns to add per set.
            seed: Fixes which columns are copied and how they shuffle.
            mapping_dir: Write ``<name>_shadow_map.tsv`` here, recording
                which real column each shadow was copied from.

        Returns:
            Self for chaining.
        """
        if sources is None:
            sources = [
                name
                for name in self.feature_sets
                if not name.endswith(f"_{SHADOW_SUFFIX}")
            ]
        added = []
        for source in sources:
            if source not in self.feature_sets:
                logger.warning(
                    "Cannot shadow '%s': no such feature set. Available: "
                    "%s",
                    source,
                    sorted(self.feature_sets),
                )
                continue
            original = self.feature_sets[source]
            frame = getattr(original, "features", None)
            if not isinstance(frame, pl.LazyFrame):
                frame = original.to_df().lazy()
            schema = frame.collect_schema().names()
            acc_col = next((c for c in ("sample", "acc") if c in schema), None)
            if acc_col is None:
                logger.warning(
                    "Cannot shadow '%s': no 'sample' or 'acc' column",
                    source,
                )
                continue

            name = f"{source}_{SHADOW_SUFFIX}"
            augmented, mapping = add_shadow_columns(
                frame,
                acc_col,
                [c for c in schema if c != acc_col],
                n_shadow=n_shadow,
                seed=seed,
            )
            if not mapping:
                logger.warning("No shadows added for '%s'; skipped", source)
                continue
            shadow_set = SampleFeatureSet.from_lf(augmented, name=name)
            # Derived, so there is no source file for Dataset.save to take
            # a format from; follow whatever the set we copied uses.
            source_path = getattr(original, "source_path", None)
            shadow_set.preferred_suffix = (
                Path(source_path).suffix if source_path else None
            )
            self.feature_sets[name] = shadow_set
            if mapping_dir is not None:
                target = Path(mapping_dir) / f"{name}_shadow_map.tsv"
                target.parent.mkdir(parents=True, exist_ok=True)
                pl.DataFrame(
                    {
                        "shadow": [m[0] for m in mapping],
                        "copied_from": [m[1] for m in mapping],
                    }
                ).write_csv(target, separator="	")
                logger.info("Wrote shadow mapping to %s", target)
            added.append(f"{name} (+{len(mapping)})")

        if not added:
            logger.warning("add_shadow_features added nothing")
            return self
        self._sync_accessions()
        logger.info("Added shadow feature set(s): %s", added)
        return self

    def create_default_groupings(
        self,
        groupings: Optional[List[str]] = None,
        force: bool = False,
        strict: bool = False,
    ) -> "Dataset":
        """Create grouping columns from metadata fields.

        Automatically extracts common grouping variables from metadata for use
        in train/test splitting and analysis. Fields are extracted as-is without
        transformation, and null values are preserved.

        Args:
            groupings: List of specific groupings to create. If None, creates all
                      available default groupings: ['bioproject', 'biome', 'domain',
                      'ecoregion', 'year', 'month', 'climate', 'season']
            force: If True, replace any existing groupings table. If False,
                   merge into it; fields already present are left untouched.
            strict: If True, raise ``ValueError`` when any requested field
                    cannot be found in the metadata (instead of skipping it
                    with a warning). Use this for user-specified groupings.

        Returns:
            Self for chaining

        Examples:
            # Create all available default groupings
            dataset.create_default_groupings()

            # Create only specific groupings
            dataset.create_default_groupings(groupings=['bioproject', 'biome'])

            # Add user columns on top of existing groupings; fail if missing
            dataset.create_default_groupings(
                groupings=['depth_category'], strict=True
            )

            # Overwrite existing groupings
            dataset.create_default_groupings(force=True)

        Raises:
            ValueError: If metadata is not available, or (with
                ``strict=True``) if a requested field is missing.
        """
        if self.metadata is None:
            raise ValueError(
                "Metadata must be added before creating default groupings"
            )

        # Define default groupings to attempt
        default_groupings = [
            "bioproject",
            "biome",
            "domain",
            "ecoregion",
            "year",
            "month",
            "climate",
            "season",
        ]

        # Use provided list or defaults
        fields_to_extract = list(
            groupings if groupings is not None else default_groupings
        )

        # When merging, leave fields that already exist alone so a user list
        # may overlap the defaults without tripping the duplicate check.
        if not force and self.groupings is not None:
            existing = set(self.groupings.columns) - {"sample"}
            already = [f for f in fields_to_extract if f in existing]
            if already:
                logger.info(
                    "Grouping field(s) already present, skipping: %s", already
                )
            fields_to_extract = [
                f for f in fields_to_extract if f not in existing
            ]
            if not fields_to_extract:
                return self

        # Try to extract each field; skip (or raise, if strict) if missing
        extracted_fields = []
        missing_fields: List[str] = []
        for wanted in fields_to_extract:
            try:
                # Use the new metadata API to get the field
                field_data = getattr(self.metadata, wanted)
                # Verify it has data by checking if we can collect at least one row
                if field_data.head(1).collect().height > 0:
                    extracted_fields.append(wanted)
                else:
                    missing_fields.append(wanted)
            except AttributeError:
                missing_fields.append(wanted)
                if not strict:
                    logger.warning(
                        f"Field '{wanted}' not found in metadata, skipping"
                    )
            except Exception as e:
                missing_fields.append(wanted)
                if not strict:
                    logger.warning(
                        f"Could not extract field '{wanted}' from metadata: {e}"
                    )

        if strict and missing_fields:
            available = self.metadata.get_available_fields()
            raise ValueError(
                f"Grouping field(s) not found in metadata: {missing_fields}. "
                f"Available metadata columns: {available.get('metadata')}; "
                f"attribute keys: {available.get('attributes')}"
            )

        if not extracted_fields:
            logger.warning(
                "No grouping fields could be extracted from metadata"
            )
            return self

        # Extract all available fields at once using the get() method
        groupings_data = self.metadata.get(*extracted_fields).collect()

        # Add or merge with existing groupings
        if self.groupings is None or force:
            self.groupings = groupings_data
        else:
            # Merge with existing groupings
            self.add_groupings(groupings_data)

        logger.info(f"Created default groupings: {extracted_fields}")

        return self

    def create_holdout_split(
        self,
        label: Optional[str] = None,
        test_size: float = 0.2,
        n_bins: int = 5,
        grouping: Optional[str] = None,
        random_state: int = 42,
        force: bool = False,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> "Dataset":
        """Create holdout train/test splits for one or all labels.

        Uses stratified sampling with optional group awareness.
        Handles both continuous (via binning) and categorical targets.

        Args:
            label: Specific label to split. If None, splits all labels.
            test_size: Fraction of samples for test set
            n_bins: Number of bins for continuous targets
            grouping: Optional grouping column to prevent leakage
            random_state: Random seed for reproducibility
            force: If True, overwrite existing splits
            output_dir: Optional directory. If given, each created holdout
                split is written to ``<output_dir>/<label>/holdout.csv``
                (see :meth:`save_holdout_splits`).

        Returns:
            Self for chaining
        """
        if self.labels is None:
            raise ValueError("Labels must be added before creating splits")

        # Get all label columns
        all_label_cols = [c for c in self.labels.columns if c != "sample"]
        if not all_label_cols:
            raise ValueError("No label columns found in labels DataFrame")

        # Determine which labels to process
        if label is not None:
            if label not in all_label_cols:
                logger.error("Requested label '%s' not found in labels", label)
                raise ValueError(f"Label '{label}' not found in labels")
            label_list = [label]
        else:
            label_list = all_label_cols

        metadata_df: Optional[pl.DataFrame] = None
        if self.metadata is not None:
            metadata_df = self.metadata.metadata.collect()

        # Create splits for each label
        for lbl in label_list:
            # Check if split already exists
            if lbl in self.splits and not force:
                logger.warning(
                    f"Split for '{lbl}' already exists. Use force=True to overwrite."
                )
                continue

            if grouping is not None:
                logger.info(
                    "Creating holdout split for label: %s, grouped by '%s' "
                    "(each %s value goes wholly to train or wholly to test)",
                    lbl,
                    grouping,
                    grouping,
                )
            else:
                logger.info(
                    "Creating holdout split for label: %s, stratified random "
                    "(no grouping; groups may appear in both train and test)",
                    lbl,
                )

            # Initialize SplitManager if needed
            if lbl not in self.splits:
                self.splits[lbl] = SplitManager(lbl)

            # Prepare data
            data = self.labels.select(["sample", lbl])

            if grouping is not None:
                if (
                    self.groupings is None
                    or grouping not in self.groupings.columns
                ):
                    raise ValueError(
                        f"Grouping '{grouping}' not found in groupings"
                    )
                groups = self.groupings.select(["sample", grouping])
                data = data.join(
                    groups, on="sample", how="left", coalesce=True
                )

            # Filter nulls
            initial_count = data.height
            null_cols = [lbl] if grouping is None else [lbl, grouping]
            data = data.drop_nulls(subset=null_cols)
            if data.height < initial_count:
                logger.warning(
                    f"Dropped {initial_count - data.height} samples with null values for {lbl}"
                )

            # Create holdout split
            self.splits[lbl].create_holdout(
                data=data,
                grouping=grouping,
                test_size=test_size,
                n_bins=n_bins,
                random_state=random_state,
                metadata=metadata_df,
            )

        if output_dir is not None:
            self.save_holdout_splits(output_dir, label=label)

        return self

    def create_spatial_holdout_split(
        self,
        label: Optional[str] = None,
        test_size: float = 0.2,
        n_bins: int = 5,
        random_state: int = 42,
        spatial: Optional[Any] = None,
        force: bool = False,
        output_dir: Optional[Union[str, Path]] = None,
        method: str = "cluster",
    ) -> "Dataset":
        """Holdout split in space, with a buffer, for one or all labels.

        Whole site clusters (method="cluster", the default) or grid cells
        (method="grid", deprecated) go to test -- at random, or to even out
        the label's bins with ``spatial.stratify`` -- and, for the grid,
        training samples within the buffer distance of any test sample get
        ``split = "buffer"`` (in neither set). Distances are haversine;
        cell size and buffer may be "auto" (from the label's variogram).
        A cluster holdout keeps ``spatial_cluster`` on every row, which
        :meth:`create_cv_folds` can use as its grouping. See
        :mod:`microbiome_ml.wrangle.spatial`.

        Args:
            label: Specific label to split. If None, splits all labels.
            test_size: Fraction of the labelled samples for the test set
                (the buffer only takes from training).
            n_bins: Number of bins for continuous targets
            random_state: Random seed
            spatial: The ``split.holdout.spatial`` mapping, or a
                :class:`~microbiome_ml.wrangle.spatial.SpatialSettings`.
            force: If True, overwrite existing splits
            output_dir: If given, writes ``<label>/holdout.csv`` there,
                plus ``spatial_report.tsv`` and ``spatial_variogram.tsv``.
            method: "cluster" (sites joined within a gap; oversize
                clusters stay in training whole) or "grid" (cells,
                deprecated).

        Returns:
            Self for chaining. The report and variogram are also kept on
            ``self.spatial_report`` and ``self.spatial_variogram``.
        """
        from microbiome_ml.wrangle import spatial as sp

        if self.labels is None:
            raise ValueError("Labels must be added before creating splits")
        if self.metadata is None:
            raise ValueError(
                "A spatial holdout needs metadata with sample coordinates"
            )
        settings = (
            spatial
            if isinstance(spatial, sp.SpatialSettings)
            else sp.SpatialSettings.from_config(spatial)
        )
        all_label_cols = [c for c in self.labels.columns if c != "sample"]
        if label is not None:
            if label not in all_label_cols:
                raise ValueError(f"Label '{label}' not found in labels")
            label_list = [label]
        else:
            label_list = all_label_cols

        metadata_df = self.metadata.metadata.collect()
        coords = sp.coordinates(
            metadata_df, settings.lat_column, settings.lon_column
        )
        reports: List[Dict[str, Any]] = []
        variograms: List[pl.DataFrame] = []
        for lbl in label_list:
            if lbl in self.splits and not force:
                logger.warning(
                    f"Split for '{lbl}' already exists. Use force=True to overwrite."
                )
                continue
            logger.info(
                "Creating spatial holdout split for label: %s (method %s)",
                lbl,
                method,
            )
            if lbl not in self.splits:
                self.splits[lbl] = SplitManager(lbl)
            report, vario = sp.spatial_holdout(
                self.splits[lbl],
                self.labels.select(["sample", lbl]),
                coords,
                settings,
                test_size=test_size,
                n_bins=n_bins,
                random_state=random_state,
                metadata=metadata_df,
                method=method,
            )
            reports.append(report)
            variograms.append(vario)

        self.spatial_report = sp.report_frame(reports)
        self.spatial_variogram = (
            pl.concat(variograms)
            if variograms
            else pl.DataFrame(schema=sp.VARIOGRAM_SCHEMA)
        )
        if output_dir is not None:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            self.save_holdout_splits(out, label=label)
            self.spatial_report.write_csv(
                out / "spatial_report.tsv", separator="\t"
            )
            self.spatial_variogram.write_csv(
                out / "spatial_variogram.tsv", separator="\t"
            )
        return self

    def _rank_feature_set(self, rank: TaxonomicRanks) -> str:
        """Name of the feature set holding *rank* (e.g. 'tax_family')."""
        wanted = rank.name.lower()
        # A set may carry build suffixes (tax_genus_clr_bio), so match on
        # the rank the name encodes rather than on how it ends.
        candidates = [
            name
            for name in self.feature_sets
            if rank_from_feature_set(name) == wanted
            or name.endswith(f"_{wanted}")
        ]
        if not candidates:
            raise ValueError(
                f"No feature set for rank '{rank.name.lower()}'. Available: "
                f"{sorted(self.feature_sets)}. Add it with "
                "add_taxonomic_features(ranks=[...]) before splitting."
            )
        return sorted(candidates)[0]

    def taxon_prevalence(
        self,
        rank: Union[str, TaxonomicRanks],
        samples: Optional[List[str]] = None,
        presence_threshold: float = 0.0,
    ) -> pl.DataFrame:
        """Prevalence of every taxon at *rank* across *samples*.

        Args:
            rank: Rank name ('family'), prefix ('f__'), or TaxonomicRanks.
            samples: Restrict to these samples (default: all in the set).
            presence_threshold: A taxon counts as present when its value is
                strictly greater than this (default: any non-zero value).

        Returns:
            DataFrame {taxon, n_present, n_samples, prevalence}, most
            prevalent first.
        """
        rank_enum = _as_rank(rank)
        feature_name = self._rank_feature_set(rank_enum)
        df = self.feature_sets[feature_name].to_df()
        if samples is not None:
            df = df.filter(pl.col("sample").is_in(samples))
        n_samples = df.height
        if n_samples == 0:
            raise ValueError(
                f"No samples left for rank '{rank_enum.name.lower()}'"
            )
        taxa = [c for c in df.columns if c != "sample"]
        # Cast defensively: a feature table read from CSV can carry String
        # columns where the values were empty in the inference window, and
        # comparing those to a float raises. Nulls stay null, so a null
        # never counts as present.
        counts = df.select(
            [
                (pl.col(c).cast(pl.Float64, strict=False) > presence_threshold)
                .sum()
                .alias(c)
                for c in taxa
            ]
        ).row(0)
        return (
            pl.DataFrame(
                {
                    "taxon": taxa,
                    "n_present": list(counts),
                }
            )
            .with_columns(
                pl.lit(n_samples).alias("n_samples"),
                (pl.col("n_present") / n_samples).alias("prevalence"),
            )
            .sort("prevalence", descending=True)
        )

    def _register_empty_holdout(
        self,
        label: str,
        data: pl.DataFrame,
        metadata: Optional[pl.DataFrame],
    ) -> None:
        """Record a zero-row holdout for a label that cannot be split.

        The metadata-based path always leaves a SplitManager behind (an
        all-null label yields a header-only holdout.csv), and
        ``create_cv_folds(use_holdout=True)`` relies on that: a missing
        SplitManager raises instead of skipping the label. Skipped taxon
        holdouts register the same empty frame so one unusable label does
        not abort the whole run.
        """
        if label not in self.splits:
            self.splits[label] = SplitManager(label)
        empty = data.head(0).select("sample", pl.lit("train").alias("split"))
        self.splits[label].holdout = self.splits[label]._enrich_holdout(
            holdout_df=empty,
            data=data,
            target_col=label,
            metadata=metadata,
            split_col_name="split",
        )

    def create_taxon_holdout_split(
        self,
        rank: Union[str, TaxonomicRanks],
        label: Optional[str] = None,
        test_size: float = 0.2,
        presence_threshold: float = 0.0,
        min_test_samples: int = 2,
        force: bool = False,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> "Dataset":
        """Hold out samples by presence/absence of one taxon at *rank*.

        Instead of splitting on a metadata column, the test set is defined by
        the community itself: the taxon at *rank* whose prevalence across the
        labelled samples is closest to ``test_size`` is chosen, and the
        samples carrying it (or lacking it, whichever lands nearer the
        target) become the holdout. Training therefore never sees a community
        containing that taxon, so the holdout asks whether the model
        generalises to communities defined by a different membership.

        Only samples with a non-null label are considered, so the profiles are
        effectively filtered to the labelled rows first.

        Args:
            rank: Rank to split on: 'family', 'f__', or TaxonomicRanks.FAMILY.
            label: Label to split. If None, splits every label separately
                (each may end up with a different taxon).
            test_size: Target fraction of samples in the holdout.
            presence_threshold: A taxon counts as present above this value.
            min_test_samples: Refuse a taxon that would leave fewer than this
                many samples on either side of the split.
            force: Overwrite an existing split for the label.
            output_dir: If given, write the split(s) with
                :meth:`save_holdout_splits`.

        Returns:
            Self for chaining.
        """
        if self.labels is None:
            raise ValueError("Labels must be added before creating splits")
        rank_enum = _as_rank(rank)
        feature_name = self._rank_feature_set(rank_enum)
        feature_df = self.feature_sets[feature_name].to_df()

        all_label_cols = [c for c in self.labels.columns if c != "sample"]
        if label is not None:
            if label not in all_label_cols:
                raise ValueError(f"Label '{label}' not found in labels")
            label_list = [label]
        else:
            label_list = all_label_cols

        metadata_df: Optional[pl.DataFrame] = None
        if self.metadata is not None:
            metadata_df = self.metadata.metadata.collect()

        for lbl in label_list:
            if lbl in self.splits and not force:
                logger.warning(
                    f"Split for '{lbl}' already exists. "
                    "Use force=True to overwrite."
                )
                continue

            # Labelled samples only, and only those with a profile.
            data = self.labels.select(["sample", lbl]).drop_nulls(subset=[lbl])
            data = data.filter(
                pl.col("sample").is_in(feature_df["sample"].to_list())
            )
            n_samples = data.height
            if n_samples < 2 * min_test_samples:
                logger.warning(
                    "Label '%s': only %d labelled samples with a profile; "
                    "skipping taxon holdout",
                    lbl,
                    n_samples,
                )
                self._register_empty_holdout(lbl, data, metadata_df)
                continue

            prevalence = self.taxon_prevalence(
                rank_enum,
                samples=data["sample"].to_list(),
                presence_threshold=presence_threshold,
            )
            # Presence -> test, or absence -> test: whichever prevalence puts
            # closest to the requested test_size while leaving both sides
            # above min_test_samples.
            usable = prevalence.with_columns(
                (pl.col("prevalence") - test_size).abs().alias("_d_present"),
                ((1 - pl.col("prevalence")) - test_size)
                .abs()
                .alias("_d_absent"),
            ).filter(
                (pl.col("n_present") >= min_test_samples)
                & (
                    pl.col("n_samples") - pl.col("n_present")
                    >= min_test_samples
                )
            )
            if usable.height == 0:
                logger.warning(
                    "Label '%s': no %s taxon splits the %d samples with at "
                    "least %d on each side; skipping taxon holdout",
                    lbl,
                    rank_enum.name.lower(),
                    n_samples,
                    min_test_samples,
                )
                self._register_empty_holdout(lbl, data, metadata_df)
                continue

            by_present = usable.sort(["_d_present", "taxon"]).row(
                0, named=True
            )
            by_absent = usable.sort(["_d_absent", "taxon"]).row(0, named=True)
            if by_present["_d_present"] <= by_absent["_d_absent"]:
                chosen, presence_is_test = by_present, True
                achieved = chosen["prevalence"]
            else:
                chosen, presence_is_test = by_absent, False
                achieved = 1.0 - chosen["prevalence"]

            taxon = chosen["taxon"]
            present = feature_df.filter(
                pl.col(taxon).cast(pl.Float64, strict=False)
                > presence_threshold
            )["sample"].to_list()
            in_test = pl.col("sample").is_in(present)
            if not presence_is_test:
                in_test = ~in_test

            logger.info(
                "Creating holdout split for label: %s, by %s taxon '%s' "
                "(%s -> test; %d/%d samples = %.1f%%, target %.1f%%)",
                lbl,
                rank_enum.name.lower(),
                taxon,
                "presence" if presence_is_test else "absence",
                round(achieved * n_samples),
                n_samples,
                achieved * 100,
                test_size * 100,
            )

            holdout_df = data.select(
                "sample",
                pl.when(in_test)
                .then(pl.lit("test"))
                .otherwise(pl.lit("train"))
                .alias("split"),
            )

            if lbl not in self.splits:
                self.splits[lbl] = SplitManager(lbl)
            enriched = self.splits[lbl]._enrich_holdout(
                holdout_df=holdout_df,
                data=data,
                target_col=lbl,
                metadata=metadata_df,
                split_col_name="split",
            )
            # _enrich_holdout selects a fixed column set, so record which
            # taxon produced the split afterwards. holdout_taxon_presence is
            # per sample: True when that sample carries the taxon. It is
            # therefore constant within each side of the split and opposite
            # between them, which is the whole point of the split.
            self.splits[lbl].holdout = enriched.with_columns(
                pl.lit(taxon).alias("holdout_taxon"),
                pl.lit(rank_enum.name.lower()).alias("holdout_rank"),
                pl.col("sample")
                .is_in(present)
                .alias("holdout_taxon_presence"),
            )

        if output_dir is not None:
            self.save_holdout_splits(output_dir, label=label)

        return self

    def save_holdout_splits(
        self,
        output_dir: Union[str, Path],
        label: Optional[str] = None,
    ) -> Dict[str, Path]:
        """Write holdout split(s) to ``<output_dir>/<label>/holdout.csv``.

        The CSV layout matches what :meth:`save` writes under ``splits/``,
        so a single holdout split can be persisted to a user-chosen
        location without saving the whole dataset.

        Args:
            output_dir: Directory to write into (created if missing)
            label: Specific label to write. If None, writes every label
                that has a holdout split.

        Returns:
            Mapping of label -> path of the written ``holdout.csv``

        Raises:
            ValueError: If *label* is given but has no holdout split, or if
                no holdout splits exist at all.
        """
        output_dir = Path(output_dir)

        to_write: Dict[str, pl.DataFrame] = {}
        if label is not None:
            split_manager = self._require_split_manager(label)
            if split_manager.holdout is None:
                raise ValueError(
                    f"Holdout split for '{label}' has not been created yet"
                )
            to_write[label] = split_manager.holdout
        else:
            for lbl, sm in self.splits.items():
                if sm.holdout is not None:
                    to_write[lbl] = sm.holdout
            if not to_write:
                raise ValueError(
                    "No holdout splits to save; "
                    "call create_holdout_split first"
                )

        written: Dict[str, Path] = {}
        for lbl, holdout_df in to_write.items():
            label_dir = output_dir / lbl
            label_dir.mkdir(parents=True, exist_ok=True)
            holdout_path = label_dir / "holdout.csv"
            holdout_df.write_csv(holdout_path)
            written[lbl] = holdout_path
            logger.info(
                "Saved holdout split for '%s' to %s", lbl, holdout_path
            )

        return written

    def save_cv_folds(
        self,
        output_dir: Union[str, Path],
        label: Optional[str] = None,
    ) -> Dict[str, Dict[str, Path]]:
        """Write CV fold tables to ``<output_dir>/<label>/cv_<scheme>.csv``.

        One CSV per scheme with columns ``sample, fold`` — the exact fold
        membership CV was run on (only holdout-train samples when the folds
        were created with ``use_holdout=True``). Same layout as
        :meth:`save` uses under ``splits/``.

        Args:
            output_dir: Directory to write into (created if missing)
            label: Specific label to write. If None, writes every label
                that has at least one CV scheme.

        Returns:
            Mapping of label -> {scheme -> path of the written CSV}

        Raises:
            ValueError: If *label* is given but has no CV folds, or if no
                CV folds exist at all.
        """
        output_dir = Path(output_dir)

        to_write: Dict[str, Dict[str, pl.DataFrame]] = {}
        if label is not None:
            split_manager = self._require_split_manager(label)
            if not split_manager.cv_schemes:
                raise ValueError(
                    f"CV folds for '{label}' have not been created yet"
                )
            to_write[label] = dict(split_manager.cv_schemes)
        else:
            for lbl, sm in self.splits.items():
                if sm.cv_schemes:
                    to_write[lbl] = dict(sm.cv_schemes)
            if not to_write:
                raise ValueError(
                    "No CV folds to save; call create_cv_folds first"
                )

        written: Dict[str, Dict[str, Path]] = {}
        for lbl, schemes in to_write.items():
            label_dir = output_dir / lbl
            label_dir.mkdir(parents=True, exist_ok=True)
            written[lbl] = {}
            for scheme_name, cv_df in schemes.items():
                cv_path = label_dir / f"cv_{scheme_name}.csv"
                cv_df.write_csv(cv_path)
                written[lbl][scheme_name] = cv_path
            logger.info(
                "Saved %d CV scheme(s) for '%s' to %s",
                len(schemes),
                lbl,
                label_dir,
            )

        return written

    def _require_split_manager(self, label: str) -> SplitManager:
        if label not in self.splits:
            raise ValueError(f"Holdout split for '{label}' not found")
        return self.splits[label]

    def get_train_samples(
        self, label: str, fold: Optional[str] = None, metadata: bool = True
    ) -> pl.DataFrame:
        """Return the training subset from the holdout split for *label*.

        Args:
            label: Name of the label with a created holdout split
            fold: Currently unused (reserved for CV extensions)
            metadata: If False, only the `sample` column is returned. When True (default),
                any metadata columns present in the split are preserved.
        Returns:
            Polars DataFrame of training samples for specified label
        """
        if fold is not None:
            raise NotImplementedError(
                "fold-based sampling is not yet implemented"
            )

        split_manager = self._require_split_manager(label)
        if split_manager.holdout is None:
            raise ValueError(
                f"Holdout split for '{label}' has not been created yet"
            )

        train_df = split_manager.holdout.filter(pl.col("split") == "train")
        if self.labels is not None and label in self.labels.columns:
            label_df = self.labels.select(["sample", label])
            train_df = train_df.join(
                label_df, on="sample", how="left", coalesce=True
            )
        elif label not in train_df.columns:
            raise ValueError(
                "Label column not available; add labels or regenerate the holdout split"
            )
        if metadata:
            return train_df
        return train_df.select("sample", "split", label)

    def get_test_samples(
        self, label: str, fold: Optional[str] = None, metadata: bool = True
    ) -> pl.DataFrame:
        """Return the test subset from the holdout split for *label*.

        Args:
            label: Name of the label with a created holdout split
            fold: Currently unused (reserved for CV extensions)
            metadata: If False, only the `sample` column is returned. When True (default),
                any metadata columns present in the split are preserved.
        Returns:
            Polars DataFrame of test samples for specified label
        """
        if fold is not None:
            raise NotImplementedError(
                "fold-based sampling is not yet implemented"
            )

        split_manager = self._require_split_manager(label)
        if split_manager.holdout is None:
            raise ValueError(
                f"Holdout split for '{label}' has not been created yet"
            )

        test_df = split_manager.holdout.filter(pl.col("split") == "test")
        if self.labels is not None and label in self.labels.columns:
            label_df = self.labels.select(["sample", label])
            test_df = test_df.join(
                label_df, on="sample", how="left", coalesce=True
            )
        elif label not in test_df.columns:
            raise ValueError(
                "Label column not available; add labels or regenerate the holdout split"
            )
        if metadata:
            return test_df
        return test_df.select("sample", "split", label)

    def get_xy(
        self,
        feature_set: str,
        label: str,
        split: str = "train",
        fillna: Optional[float] = 0.0,
        groupings: Optional[List[str]] = None,
    ) -> XY:
        """Return the arrays for one feature set and label.

        Args:
            feature_set: Name of a sample-level feature set.
            label: Label name. Samples without a value are dropped.
            split: ``"train"`` / ``"test"`` select the label's holdout split
                (it must exist); ``"all"`` takes every labelled sample.
            fillna: Value for missing (null or NaN) feature entries. ``None``
                keeps them as NaN (needed to judge how many samples a feature
                is present in, for example before feature selection).
            groupings: Grouping columns to return alongside (``groups``).

        Only the rows of the selected samples are read from the feature set,
        so a scan-backed feature set is never loaded whole.
        """
        if feature_set not in self.feature_sets:
            raise ValueError(f"Feature set '{feature_set}' not found")
        if self.labels is None or label not in self.labels.columns:
            raise ValueError(f"Label '{label}' not found")
        if split == "train":
            chosen = self.get_train_samples(label, metadata=False)
        elif split == "test":
            chosen = self.get_test_samples(label, metadata=False)
        elif split == "all":
            chosen = self.labels.select("sample", label)
        else:
            raise ValueError("split must be 'train', 'test' or 'all'")
        chosen = chosen.select("sample").unique(maintain_order=True)
        lab = self.labels.select("sample", label).drop_nulls(label)
        chosen = chosen.join(lab, on="sample", how="inner")

        feat = self.feature_sets[feature_set]
        feat_lf = getattr(feat, "features", None)
        if not isinstance(feat_lf, pl.LazyFrame):
            feat_lf = feat.collect().lazy()
        names = feat_lf.collect_schema().names()
        acc_col = next((c for c in ("sample", "acc") if c in names), None)
        if acc_col is None:
            raise ValueError(
                f"Feature set '{feature_set}' has no 'sample' or 'acc' column"
            )
        if acc_col != "sample":
            feat_lf = feat_lf.rename({acc_col: "sample"})
        cols = [c for c in names if c != acc_col]
        if not cols:
            raise ValueError(f"Feature set '{feature_set}' has no features")

        frame = (
            chosen.lazy()
            .join(feat_lf, on="sample", how="left")
            .with_columns(
                [
                    pl.col(c).cast(pl.Float64).fill_nan(None)
                    if fillna is None
                    else pl.col(c)
                    .cast(pl.Float64)
                    .fill_null(fillna)
                    .fill_nan(fillna)
                    for c in cols
                ]
            )
            .collect()
        )
        groups: Dict[str, List[Any]] = {}
        if groupings:
            if self.groupings is None:
                raise ValueError("No groupings on this dataset")
            missing = [g for g in groupings if g not in self.groupings.columns]
            if missing:
                raise ValueError(f"Groupings not found: {missing}")
            gframe = frame.select("sample").join(
                self.groupings.select(["sample"] + list(groupings)),
                on="sample",
                how="left",
            )
            groups = {g: gframe[g].to_list() for g in groupings}
        return XY(
            samples=frame["sample"].to_list(),
            feature_names=cols,
            X=frame.select(cols).to_numpy().astype(float),
            y=frame[label].to_numpy().astype(float),
            groups=groups,
        )

    def create_cv_folds(
        self,
        label: Optional[str] = None,
        n_folds: int = 5,
        n_bins: int = 5,
        grouping: Optional[
            str
        ] = "all",  # New default: "all" creates all schemes
        random_state: int = 42,
        use_holdout: bool = False,
        force: bool = False,
        strict: bool = False,
        methods: Union[str, List[str]] = "kfold",
        logo_max_groups: int = 50,
        spatial: Optional[Any] = None,
    ) -> "Dataset":
        """Create cross-validation splits for one or all labels.

        By default, creates CV folds for ALL available groupings plus a random baseline.
        Use grouping="random" to create only random splits, or specify a specific grouping.

        Args:
            label: Specific label to create folds for. If None, creates for all labels.
            n_folds: Number of folds
            n_bins: Number of bins for continuous targets
            grouping: Grouping strategy:
                - "all" (default): Create CV schemes for all groupings + random
                - "random": Create only random (no grouping) CV scheme
                - <column_name>: Create CV scheme for specific grouping column
                - "spatial_cluster": the clusters of a cluster spatial
                  holdout (:meth:`create_spatial_holdout_split` with
                  ``method="cluster"``), taken per label from its holdout
                  rather than from the groupings table. "all" adds it for
                  every label that has such a holdout. With ``spatial``
                  given, labels under any other holdout get clusters too.
                - None: Same as "random" (backward compatibility)
            random_state: Random seed for reproducibility
            force: If True, overwrite existing CV schemes
            strict: If True, skip and log a warning for any scheme where the data
                    produces fewer populated folds than ``n_folds``. If False
                    (default), the scheme is created with however many folds
                    have data. Applies to ``kfold`` only.
            methods: Which kind of fold to build, ``"kfold"`` (default),
                ``"logo"``, or both as a list. ``kfold`` packs the groups
                into ``n_folds`` stratified folds; ``logo`` gives each group
                a fold of its own (sklearn ``LeaveOneGroupOut``) and is named
                ``<grouping>_logo``. LOGO needs a grouping column, so the
                ``random`` baseline never gets a LOGO variant.
            logo_max_groups: Skip a LOGO scheme whose grouping has more than
                this many usable groups -- it would mean one CV iteration
                each.
            spatial: The ``split.holdout.spatial`` mapping (or
                :class:`~microbiome_ml.wrangle.spatial.SpatialSettings`).
                If given, a label without a cluster spatial holdout is
                clustered from the sample coordinates with these settings
                (the clusters a cluster holdout would make), so the
                ``spatial_cluster`` scheme works under a bioproject or
                random holdout too. None (default): clusters only come
                from a cluster holdout.

        Returns:
            Self for chaining

        Examples:
            # Create all CV schemes (random + all groupings) for all labels
            dataset.create_cv_folds()

            # k-fold and leave-one-group-out for every grouping
            dataset.create_cv_folds(methods=["kfold", "logo"])

            # only leave-one-group-out, on one grouping
            dataset.create_cv_folds(grouping="bioproject", methods="logo")

            # Create all CV schemes for specific label
            dataset.create_cv_folds(label="pH")

            # Create only random CV for all labels
            dataset.create_cv_folds(grouping="random")

            # Create only specific grouping for all labels
            dataset.create_cv_folds(grouping="bioproject")
        """
        if self.labels is None:
            raise ValueError("Labels must be added before creating CV folds")

        method_list = [methods] if isinstance(methods, str) else list(methods)
        method_list = [str(m).strip().lower() for m in method_list]
        unknown = [m for m in method_list if m not in ("kfold", "logo")]
        if unknown:
            raise ValueError(
                f"Unknown CV method(s) {unknown}; expected 'kfold' and/or "
                "'logo'"
            )
        if not method_list:
            raise ValueError("methods must name at least one of kfold, logo")

        # Get all label columns
        all_label_cols = [c for c in self.labels.columns if c != "sample"]
        if not all_label_cols:
            raise ValueError("No label columns found in labels DataFrame")

        # Determine which labels to process
        if label is not None:
            if label not in all_label_cols:
                logger.error("Requested label '%s' not found in labels", label)
                raise ValueError(f"Label '{label}' not found in labels")
            label_list = [label]
        else:
            label_list = all_label_cols

        # Spatial clusters are per label -- each label's labelled samples
        # were clustered on their own -- so they live on the label's
        # holdout, not in the groupings table.
        from microbiome_ml.wrangle import spatial as sp

        CLUSTER_COLUMN = sp.CLUSTER_COLUMN
        clusters: Dict[str, pl.DataFrame] = {}
        for lbl in label_list:
            held = self.splits[lbl].holdout if lbl in self.splits else None
            if held is not None and CLUSTER_COLUMN in held.columns:
                clusters[lbl] = held.select(["sample", CLUSTER_COLUMN])
        if spatial is not None and len(clusters) < len(label_list):
            # No cluster holdout for these labels: cluster their samples
            # the way a cluster holdout would, so CV can still group by
            # place.
            if self.metadata is None:
                raise ValueError(
                    "Spatial CV clusters need metadata with sample "
                    "coordinates"
                )
            settings = (
                spatial
                if isinstance(spatial, sp.SpatialSettings)
                else sp.SpatialSettings.from_config(spatial)
            )
            coords = sp.coordinates(
                self.metadata.metadata.collect(),
                settings.lat_column,
                settings.lon_column,
            )
            for lbl in label_list:
                if lbl in clusters:
                    continue
                frame, info = sp.label_clusters(
                    self.labels.select(["sample", lbl]), coords, settings
                )
                clusters[lbl] = frame
                logger.info(
                    "Spatial CV clusters for '%s': %d sample(s) with "
                    "coordinates, %d cluster(s) at gap %s km (%s), "
                    "largest %.1f%% of the samples",
                    lbl,
                    frame.height,
                    info["n_clusters"],
                    info["gap_km"],
                    info["gap_source"],
                    100 * (info["largest_cluster_share"] or 0.0),
                )
        cluster_labels = set(clusters)
        table_groupings = (
            [c for c in self.groupings.columns if c != "sample"]
            if self.groupings is not None
            else []
        )

        # Determine which groupings to use: (scheme name, grouping column)
        groupings_to_use: List[Tuple[str, Optional[str]]]
        if (
            grouping == CLUSTER_COLUMN
            and CLUSTER_COLUMN not in table_groupings
        ):
            missing = [lbl for lbl in label_list if lbl not in cluster_labels]
            if missing:
                raise ValueError(
                    f"grouping '{CLUSTER_COLUMN}' needs a cluster spatial "
                    f"holdout (holdout token spatial_cluster) or `spatial` "
                    f"settings for every label; none for {missing}"
                )
            groupings_to_use = [(CLUSTER_COLUMN, CLUSTER_COLUMN)]
        elif grouping == "all":
            # Get all available grouping columns
            if self.groupings is not None:
                available_groupings = [
                    c for c in self.groupings.columns if c != "sample"
                ]
            else:
                available_groupings = []

            # Create list: random + all groupings
            groupings_to_use = [("random", None)] + [
                (g, g) for g in available_groupings
            ]
            if cluster_labels and CLUSTER_COLUMN not in available_groupings:
                groupings_to_use.append((CLUSTER_COLUMN, CLUSTER_COLUMN))

            if not available_groupings and not cluster_labels:
                logger.warning(
                    "No groupings available, creating only random CV"
                )

        elif grouping == "random" or grouping is None:
            # Only random
            groupings_to_use = [("random", None)]

        else:
            # Specific grouping column
            if (
                self.groupings is None
                or grouping not in self.groupings.columns
            ):
                raise ValueError(
                    f"Grouping '{grouping}' not found in groupings"
                )
            groupings_to_use = [(grouping, grouping)]

        # One spec per grouping x method. LOGO without a grouping column
        # would put every sample in its own fold, so it is skipped there.
        scheme_specs: List[Tuple[str, Optional[str], str]] = []
        for scheme_name, grouping_col in groupings_to_use:
            if "kfold" in method_list:
                scheme_specs.append((scheme_name, grouping_col, "kfold"))
            if "logo" in method_list and grouping_col is not None:
                scheme_specs.append(
                    (f"{scheme_name}_logo", grouping_col, "logo")
                )
        if not scheme_specs:
            logger.warning(
                "No CV scheme to build: methods=%s with grouping=%r leaves "
                "nothing (leave-one-group-out needs a grouping column)",
                method_list,
                grouping,
            )
            return self

        # Create CV folds for each label × grouping combination
        for lbl in label_list:
            # Initialize SplitManager if needed
            if lbl not in self.splits:
                self.splits[lbl] = SplitManager(lbl)

            for scheme_name, grouping_col, method in scheme_specs:
                from_holdout = (
                    grouping_col == CLUSTER_COLUMN
                    and CLUSTER_COLUMN not in table_groupings
                )
                if from_holdout and lbl not in cluster_labels:
                    # Only reachable with grouping="all": another label
                    # had a cluster holdout and this one did not.
                    logger.warning(
                        "No cluster spatial holdout for '%s'; skipping CV "
                        "scheme '%s'",
                        lbl,
                        scheme_name,
                    )
                    continue
                # Check if scheme already exists
                if scheme_name in self.splits[lbl].cv_schemes and not force:
                    logger.warning(
                        f"CV scheme '{scheme_name}' for label '{lbl}' already exists. "
                        f"Use force=True to overwrite."
                    )
                    continue

                if method == "logo":
                    logger.info(
                        "Creating leave-one-group-out CV (scheme: %s) for "
                        "label: %s",
                        scheme_name,
                        lbl,
                    )
                else:
                    logger.info(
                        f"Creating {n_folds}-fold CV (scheme: {scheme_name}) for label: {lbl}"
                    )

                # Prepare data
                data = self.labels.select(["sample", lbl])

                if from_holdout:
                    groups = clusters[lbl]
                    data = data.join(
                        groups, on="sample", how="left", coalesce=True
                    )
                elif grouping_col is not None and self.groupings is not None:
                    groups = self.groupings.select(["sample", grouping_col])
                    data = data.join(
                        groups, on="sample", how="left", coalesce=True
                    )

                # and if use_holdout, merge holdout info and filter sample with split == train
                if use_holdout:
                    # Narrow the SplitManager and its holdout to local names so
                    # the type checker can reason that `holdout` is not None
                    # before calling DataFrame methods like `.filter()`.
                    if lbl not in self.splits:
                        raise ValueError(
                            f"Holdout split for label '{lbl}' not found. "
                            f"Create holdout split before using use_holdout=True."
                        )
                    split_manager = self.splits[lbl]
                    if split_manager.holdout is None:
                        raise ValueError(
                            f"Holdout split for label '{lbl}' not found. "
                            f"Create holdout split before using use_holdout=True."
                        )

                    holdout_df = split_manager.holdout.filter(
                        pl.col("split") == "train"
                    ).select("sample")

                    # Keep only samples present in the holdout TRAIN set.
                    # Use inner join here (not left) so non-holdout samples are removed.
                    data = data.join(
                        holdout_df, on="sample", how="inner", coalesce=True
                    )

                # Filter nulls
                initial_count = data.height
                null_cols = (
                    [lbl] if grouping_col is None else [lbl, grouping_col]
                )
                data = data.drop_nulls(subset=null_cols)
                if data.height < initial_count:
                    logger.warning(
                        f"Dropped {initial_count - data.height} samples with null values for {lbl}"
                    )

                # Create CV folds
                self.splits[lbl].create_cv_folds(
                    data=data,
                    grouping=grouping_col,
                    n_folds=n_folds,
                    n_bins=n_bins,
                    random_state=random_state,
                    scheme_name=scheme_name,
                    use_holdout=use_holdout,
                    strict=strict,
                    method=method,
                    max_groups=logo_max_groups,
                )

        return self

    def iter_cv_folds(
        self,
        label: Optional[str] = None,
        scheme_name: Optional[str] = None,
    ) -> Any:  # Returns generator
        """Iterate over CV folds across labels and schemes.

        Yields tuples of (label, scheme_name, cv_df) where cv_df has
        columns {sample, fold}.

        Args:
            label: Specific label to iterate over (all if None)
            scheme_name: Specific scheme to iterate over (all if None)

        Yields:
            Tuple of (label_name, scheme_name, cv_dataframe)
        """
        # Determine which labels to iterate
        if label is not None:
            if label not in self.splits:
                logger.warning(f"No splits found for label '{label}'")
                return
            label_list = [label]
        else:
            label_list = list(self.splits.keys())

        # Iterate over all label × scheme combinations
        for lbl in label_list:
            split_manager = self.splits[lbl]

            # Determine which schemes to iterate
            if scheme_name is not None:
                if scheme_name not in split_manager.cv_schemes:
                    logger.warning(
                        f"CV scheme '{scheme_name}' not found for label '{lbl}'"
                    )
                    continue
                scheme_list = [scheme_name]
            else:
                scheme_list = list(split_manager.cv_schemes.keys())

            # Yield each combination
            for scheme in scheme_list:
                cv_df = split_manager.cv_schemes[scheme]
                yield lbl, scheme, cv_df

    def apply_preprocessing(
        self,
        metadata_qc: bool = True,
        profiles_qc: bool = True,
        sync_after: bool = True,
        metadata_mbp_cutoff: int = 1000,
        profiles_cov_cutoff: float = 50.0,
        profiles_dominated_cutoff: float = 0.99,
        profiles_rank: Union[str, TaxonomicRanks] = TaxonomicRanks.ORDER,
    ) -> "Dataset":
        """Apply default QC methods from all internal classes.

        Steps:
        1. SampleMetadata QC (if metadata_qc=True):
           - Filters samples by sequencing depth (mbp_cutoff)

        2. TaxonomicProfiles QC (if profiles_qc=True):
           - Ensures filled format (fills if needed)
           - Converts to relative abundance (if needed)
           - Filters by coverage (cov_cutoff)
           - Filters dominated samples (dominated_cutoff at specified rank)

        3. Synchronize accessions across all components (if sync_after=True)

        Args:
            metadata_qc: Apply metadata quality control
            profiles_qc: Apply profiles quality control
            sync_after: Synchronize accessions after QC (recommended)
            metadata_mbp_cutoff: Minimum megabase pairs for metadata QC (default: 1000)
            profiles_cov_cutoff: Minimum coverage for profiles QC (default: 50.0)
            profiles_dominated_cutoff: Maximum single-group abundance (default: 0.99)
            profiles_rank: Taxonomic rank for domination check (default: ORDER)

        Returns:
            Self for chaining
        """
        # Log the settings
        logger.info(
            "Applying preprocessing with settings: metadata_qc=%s, profiles_qc=%s, sync_after=%s, metadata_mbp_cutoff=%.1f, profiles_cov_cutoff=%.1f, profiles_dominated_cutoff=%.2f, profiles_rank=%s",
            metadata_qc,
            profiles_qc,
            sync_after,
            metadata_mbp_cutoff,
            profiles_cov_cutoff,
            profiles_dominated_cutoff,
            profiles_rank,
        )

        # Apply metadata QC
        if (
            metadata_qc
            and self.metadata is not None
            and not self.metadata_qc_done
        ):
            height_before = self.metadata.metadata.collect().height
            self.metadata = self.metadata.default_qc(
                mbp_cutoff=metadata_mbp_cutoff
            )
            logger.info(
                "Metadata QC applied: filtered samples with < %d mbp",
                metadata_mbp_cutoff,
            )
            # log how many samples are gone
            height_after = self.metadata.metadata.collect().height
            logger.info(
                "Metadata QC removed %d samples", height_before - height_after
            )

            self.metadata_qc_done = True

        # Apply profiles QC
        if (
            profiles_qc
            and self.profiles is not None
            and not self.profiles_qc_done
        ):
            # Ensure profiles have root coverage data
            if self.profiles.root is None:
                self.profiles = self.profiles.create_root()

            # No fill: the total, the dominated-sample filter and the rank
            # features all read either layout as it is, and filling a
            # species-level table multiplies its rows by the rank count.

            # Convert to relative abundance if needed
            profiles_lf = self.profiles.profiles
            if "coverage" in profiles_lf.collect_schema().names():
                # Need to convert from coverage to relabund
                self.profiles.profiles = self.profiles._to_relabund_lf()

            # Apply default QC (coverage and domination filters)
            self.profiles = self.profiles.default_qc(
                cov_cutoff=profiles_cov_cutoff,
                dominated_cutoff=profiles_dominated_cutoff,
                rank=profiles_rank,
            )
            logger.info(
                "Profiles QC applied: coverage >= %.1f and dominated <= %.2f at rank %s",
                profiles_cov_cutoff,
                profiles_dominated_cutoff,
                profiles_rank,
            )
            logger.info(
                "Profiles QC removed %d samples",
                profiles_lf.collect().height
                - self.profiles.profiles.collect().height,
            )
            self.profiles_qc_done = True

        # Synchronize accessions after QC
        if sync_after:
            self._sync_accessions()

        return self

    def save(self, path: Union[Path, str], compress: bool = False) -> None:
        """Save Dataset to directory structure with human-readable CSV files.

        Directory Structure:
            dataset/
                metadata/
                    metadata.csv
                    attributes.csv
                    study_titles.csv (if exists)
                profiles/
                    profiles.csv
                    root.csv (if exists)
                features/
                    {name}.csv (for each feature set)
                labels/
                    {name}.csv (for each label set)
                manifest.json (component metadata and sample tracking)

        Args:
            path: Directory or tar.gz path to save dataset
            compress: If True, package directory into tar.gz archive
        """
        path = Path(path)

        # Determine working directory
        if compress and str(path).endswith(".tar.gz"):
            # Remove .tar.gz extension for working directory
            work_dir = Path(str(path)[:-7])
        elif compress:
            # Add .tar.gz if compress=True but not in path
            work_dir = path
            path = Path(str(path) + ".tar.gz")
        else:
            work_dir = path

        # Create directory structure
        work_dir.mkdir(parents=True, exist_ok=True)

        # Save components
        manifest: Dict[str, Any] = {
            "version": "1.0",
            "created": datetime.now().isoformat(),
            "components": {},
            "sample_ids": self._sample_ids if self._sample_ids else [],
        }

        # Save metadata
        if self.metadata is not None:
            metadata_dir = work_dir / "metadata"
            self.metadata.save(metadata_dir)
            metadata_lf = self.metadata.metadata
            n_samples = metadata_lf.select("sample").collect().height
            manifest["components"]["metadata"] = {
                "files": [
                    "metadata.csv",
                    "attributes.csv",
                    "study_titles.csv",
                ],
                "n_samples": n_samples,
            }

        # Save profiles
        if self.profiles is not None:
            profiles_dir = work_dir / "profiles"
            self.profiles.save(profiles_dir)
            manifest["components"]["profiles"] = {
                "files": (
                    ["profiles.csv", "root.csv"]
                    if self.profiles.root is not None
                    else ["profiles.csv"]
                ),
                "is_filled": self.profiles.is_filled,
                "layout": self.profiles.layout,
            }

        # Save feature sets
        if self.feature_sets:
            features_dir = work_dir / "features"
            features_dir.mkdir(parents=True, exist_ok=True)
            manifest["components"]["features"] = {}

            for name, feature_set in self.feature_sets.items():
                # Keep the format the set is already stored in, so a
                # parquet dataset is not silently rewritten as CSV. A
                # derived set (a shadow set, say) is a scan of nothing and
                # has no source to read a format from, so it carries a
                # hint instead -- defaulting a full-width table to CSV
                # turns a compact parquet dataset into gigabytes of text.
                src = getattr(feature_set, "source_path", None)
                suffix = (
                    Path(src).suffix
                    if src
                    else (
                        getattr(feature_set, "preferred_suffix", None)
                        or ".csv"
                    )
                )
                fs_path = features_dir / f"{name}{suffix or '.csv'}"
                source = getattr(feature_set, "source_path", None)
                same_file = False
                if source is not None:
                    try:
                        same_file = Path(source).resolve() == fs_path.resolve()
                    except OSError:
                        same_file = False
                if same_file:
                    # Streamed straight here during feature building;
                    # re-writing would read and overwrite the same file.
                    logger.debug(
                        "Feature set %s already at %s; not rewriting",
                        name,
                        fs_path,
                    )
                else:
                    feature_set.save(fs_path)
                manifest["components"]["features"][name] = {
                    "file": fs_path.name,
                    "n_samples": len(feature_set.accessions),
                    "n_features": len(feature_set.feature_names),
                }
                if not compress:
                    # Hand the in-memory table back: from here the feature
                    # set reads from the file just written, so a long-lived
                    # process does not keep every wide table resident.
                    # Skipped when compressing, since work_dir is deleted.
                    try:
                        self.feature_sets[name] = SampleFeatureSet.scan(
                            fs_path, name=name
                        )
                    except Exception as exc:  # pragma: no cover
                        logger.debug(
                            "Could not re-scan %s after saving (%s); "
                            "keeping the in-memory copy",
                            name,
                            exc,
                        )

        # Save labels
        if self.labels is not None:
            labels_dir = work_dir / "labels"
            labels_dir.mkdir(parents=True, exist_ok=True)

            labels_path = labels_dir / "labels.csv"
            self.labels.write_csv(labels_path)
            manifest["components"]["labels"] = {
                "file": "labels.csv",
                "n_samples": self.labels.height,
                "columns": [c for c in self.labels.columns if c != "sample"],
            }

        # Save groupings
        if self.groupings is not None:
            groupings_dir = work_dir / "groupings"
            groupings_dir.mkdir(parents=True, exist_ok=True)

            groupings_path = groupings_dir / "groupings.csv"
            self.groupings.write_csv(groupings_path)
            manifest["components"]["groupings"] = {
                "file": "groupings.csv",
                "n_samples": self.groupings.height,
                "columns": [
                    c for c in self.groupings.columns if c != "sample"
                ],
            }

        # Save splits (SplitManager structure)
        if self.splits:
            splits_dir = work_dir / "splits"
            splits_dir.mkdir(parents=True, exist_ok=True)
            manifest["components"]["splits"] = {}

            for label, split_manager in self.splits.items():
                label_dir = splits_dir / label
                label_dir.mkdir(parents=True, exist_ok=True)

                label_info: Dict[str, Any] = {
                    "holdout": None,
                    "cv_schemes": [],
                }

                # Save holdout split
                if split_manager.holdout is not None:
                    holdout_path = label_dir / "holdout.csv"
                    split_manager.holdout.write_csv(holdout_path)
                    label_info["holdout"] = "holdout.csv"

                # Save CV schemes
                cv_schemes_list: List[str] = []
                for scheme_name, cv_df in split_manager.cv_schemes.items():
                    cv_path = label_dir / f"cv_{scheme_name}.csv"
                    cv_df.write_csv(cv_path)
                    cv_schemes_list.append(scheme_name)
                label_info["cv_schemes"] = cv_schemes_list

                manifest["components"]["splits"][label] = label_info

        # Save manifest
        manifest_path = work_dir / "manifest.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

        # Compress if requested
        if compress:
            with tarfile.open(path, "w:gz") as tar:
                tar.add(work_dir, arcname=work_dir.name)

            # Clean up uncompressed directory
            import shutil

            shutil.rmtree(work_dir)

    @classmethod
    def load(cls, path: Union[Path, str], lazy: bool = True) -> "Dataset":
        """Load Dataset from directory or tar.gz archive.

        Args:
            path: Directory or tar.gz path containing saved dataset
            lazy: If True (default), scan components lazily; if False, read into memory

        Returns:
            Dataset instance with all components
        """
        path = Path(path)

        # Handle tar.gz extraction
        if str(path).endswith(".tar.gz") or (
            path.is_file() and tarfile.is_tarfile(path)
        ):
            import shutil
            import tempfile

            # Extract to temporary directory
            temp_dir = Path(tempfile.mkdtemp())
            with tarfile.open(path, "r:gz") as tar:
                tar.extractall(temp_dir)

            # Find the extracted directory
            extracted = list(temp_dir.iterdir())[0]

            # Load from extracted directory
            dataset = cls._load_from_directory(extracted, lazy=lazy)

            # Clean up
            shutil.rmtree(temp_dir)
            return dataset
        else:
            return cls._load_from_directory(path, lazy=lazy)

    @classmethod
    def _load_from_directory(cls, path: Path, lazy: bool = True) -> "Dataset":
        """Internal method to load from an uncompressed directory."""
        # Read manifest
        manifest_path = path / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"manifest.json not found in {path}")

        with open(manifest_path, "r") as f:
            manifest = json.load(f)

        # Create empty dataset
        dataset = cls()

        # Load metadata
        if "metadata" in manifest["components"]:
            metadata_dir = path / "metadata"
            if metadata_dir.exists():
                dataset.metadata = SampleMetadata.load(metadata_dir)

        # Load profiles
        if "profiles" in manifest["components"]:
            profiles_dir = path / "profiles"
            if profiles_dir.exists():
                # A manifest from before `layout` was saved carries only
                # is_filled, which the old check got wrong for one-row-
                # per-species profiles: detect again rather than trust it.
                info = manifest["components"]["profiles"]
                layout = info.get("layout", "auto")
                dataset.profiles = TaxonomicProfiles.load(
                    profiles_dir, check_filled=layout == "auto", layout=layout
                )

        # Load feature sets
        if "features" in manifest["components"]:
            features_dir = path / "features"
            for name, info in manifest["components"]["features"].items():
                fs_path = features_dir / info["file"]
                if fs_path.exists():
                    if lazy:
                        dataset.feature_sets[name] = FeatureSet.scan(
                            fs_path, name=name
                        )
                    else:
                        dataset.feature_sets[name] = FeatureSet.load(fs_path)
                        dataset.feature_sets[name].name = name

        # Load labels
        if "labels" in manifest["components"]:
            labels_info = manifest["components"]["labels"]
            labels_dir = path / "labels"

            # Check if new format (single file) or legacy (dict of files)
            if "file" in labels_info:
                # New format
                label_path = labels_dir / labels_info["file"]
                if label_path.exists():
                    if lazy:
                        dataset.labels = pl.scan_csv(label_path).collect()
                    else:
                        dataset.labels = pl.read_csv(label_path)
            else:
                # Legacy format
                for name, info in labels_info.items():
                    label_path = labels_dir / info["file"]
                    if label_path.exists():
                        # Use add_labels to merge legacy files
                        dataset.add_labels(label_path, name=name)

        # Load groupings
        if "groupings" in manifest["components"]:
            groupings_info = manifest["components"]["groupings"]
            groupings_dir = path / "groupings"

            if "file" in groupings_info:
                groupings_path = groupings_dir / groupings_info["file"]
                if groupings_path.exists():
                    if lazy:
                        dataset.groupings = pl.scan_csv(
                            groupings_path
                        ).collect()
                    else:
                        dataset.groupings = pl.read_csv(groupings_path)

        # Load splits (SplitManager structure)
        if "splits" in manifest["components"]:
            splits_info = manifest["components"]["splits"]
            splits_dir = path / "splits"

            # Check if new SplitManager format (dict of labels) or legacy format
            if isinstance(splits_info, dict) and "file" not in splits_info:
                # New format: Dict[label, {holdout, cv_schemes}]
                for label, label_info in splits_info.items():
                    label_dir = splits_dir / label
                    if not label_dir.exists():
                        continue

                    # Create SplitManager
                    split_manager = SplitManager(label)

                    # Load holdout
                    if label_info.get("holdout"):
                        holdout_path = label_dir / label_info["holdout"]
                        if holdout_path.exists():
                            if lazy:
                                split_manager.holdout = pl.scan_csv(
                                    holdout_path
                                ).collect()
                            else:
                                split_manager.holdout = pl.read_csv(
                                    holdout_path
                                )

                    # Load CV schemes
                    for scheme_name in label_info.get("cv_schemes", []):
                        cv_path = label_dir / f"cv_{scheme_name}.csv"
                        if cv_path.exists():
                            if lazy:
                                split_manager.cv_schemes[
                                    scheme_name
                                ] = pl.scan_csv(cv_path).collect()
                            else:
                                split_manager.cv_schemes[
                                    scheme_name
                                ] = pl.read_csv(cv_path)

                    dataset.splits[label] = split_manager

            elif "file" in splits_info:
                # Legacy format: single splits.csv file
                # Convert to new format by treating each column as a separate label's holdout
                splits_path = splits_dir / splits_info["file"]
                if splits_path.exists():
                    if lazy:
                        legacy_splits = pl.scan_csv(splits_path).collect()
                    else:
                        legacy_splits = pl.read_csv(splits_path)

                    # Each column (except 'sample') becomes a label's holdout split
                    for col in legacy_splits.columns:
                        if col == "sample":
                            continue
                        # Extract label name (remove '_split' suffix if present)
                        label = (
                            col.replace("_split", "")
                            if col.endswith("_split")
                            else col
                        )
                        split_manager = SplitManager(label)
                        split_manager.holdout = legacy_splits.select(
                            ["sample", col]
                        ).rename({col: "split"})
                        dataset.splits[label] = split_manager

        # Restore canonical sample IDs
        dataset._sample_ids = manifest.get("sample_ids", None)

        return dataset

    @classmethod
    def scan(cls, path: Union[Path, str]) -> "Dataset":
        """Lazy-load Dataset from directory or tar.gz without materializing
        data.

        Equivalent to load(path, lazy=True).

        Args:
            path: Directory or tar.gz path containing saved dataset

        Returns:
            Dataset instance with all components in lazy mode
        """
        return cls.load(path, lazy=True)
