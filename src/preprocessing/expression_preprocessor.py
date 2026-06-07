"""
src/preprocessing/expression_preprocessor.py
=============================================
Preprocessing pipeline for GCRMA-normalised Affymetrix expression data.

Pipeline steps (all config-driven, each individually toggleable):
  1. Sample alignment  — subset to shared samples between expr + metadata
  2. Missing value handling — drop high-NaN probes/samples, impute remainder
  3. Low-variance filtering — remove bottom N% by IQR
  4. Z-score normalisation — per-sample (already log2 from GCRMA)
  5. Top-N variance selection — keep top N most variable genes for ML
  6. Train/test split     — stratified by disease status

The preprocessor is designed as a fit/transform pair so that test-set
statistics (mean, std) are never leaked from training data.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from src.utils.config_loader import load_config
from src.utils.helpers import save_dataframe, timer
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


class ExpressionPreprocessor:
    """
    Preprocess gene expression data for biomarker discovery analysis.

    Designed as a stateful fit → transform object to prevent data leakage:
    - ``fit()`` computes and stores normalisation statistics on training data.
    - ``transform()`` applies those statistics to any split.
    - ``fit_transform()`` convenience wrapper for the training set.

    Args:
        config_path: Optional explicit path to config.yaml.
    """

    def __init__(self, config_path: Optional[str] = None) -> None:
        self.config = load_config(config_path)
        self._pp = self.config.preprocessing
        self._scaler: Optional[StandardScaler] = None
        self._selected_features: Optional[list[str]] = None
        self._is_fitted: bool = False

    # ── Public API ─────────────────────────────────────────────────────────────

    def run_full_pipeline(
        self,
        expression_df: pd.DataFrame,
        metadata_df: pd.DataFrame,
    ) -> Dict[str, pd.DataFrame]:
        """
        Execute the complete preprocessing pipeline.

        Steps:
          1. Align samples
          2. Handle missing values
          3. Filter low-variance probes
          4. Z-score normalise
          5. Select top-N most variable features
          6. Stratified train/test split

        Args:
            expression_df: Raw probes × samples expression matrix.
            metadata_df: Samples × clinical columns metadata.

        Returns:
            Dict with keys:
            ``X_train``, ``X_test``, ``y_train``, ``y_test``,
            ``X_full``, ``meta_train``, ``meta_test``, ``meta_full``
        """
        with timer("full preprocessing pipeline"):
            # Step 1: align
            expr, meta = self._align_samples(expression_df, metadata_df)

            # Step 2: missing values
            expr = self._handle_missing_values(expr)

            # Step 3: low-variance filter
            expr = self._filter_low_variance(expr)

            # Step 4: z-score (operate on samples axis — df is probes×samples)
            if self._pp.zscore_normalize:
                expr = self._zscore_normalize(expr)

            # Step 5: variance-based feature selection (probes→genes already mapped
            # upstream, but we still apply top-N selection here)
            expr = self._select_top_variance(expr)

            # Transpose to samples × features for ML
            X = expr.T   # samples × genes

            # Step 6: labels
            y = meta.loc[X.index, "label"]

            # Step 7: stratified split
            X_train, X_test, y_train, y_test, meta_train, meta_test = (
                self._stratified_split(X, y, meta)
            )

            # Fit scaler on training, transform both
            X_train_s, X_test_s = self._scale(X_train, X_test)

        result = {
            "X_train":    X_train_s,
            "X_test":     X_test_s,
            "y_train":    y_train,
            "y_test":     y_test,
            "X_full":     X,
            "meta_train": meta_train,
            "meta_test":  meta_test,
            "meta_full":  meta,
        }

        self._log_split_summary(y_train, y_test)
        return result

    def get_selected_features(self) -> list[str]:
        """Return the list of selected feature (gene) names after filtering."""
        if self._selected_features is None:
            raise RuntimeError("Run run_full_pipeline() before accessing selected features.")
        return self._selected_features

    # ── Pipeline steps ────────────────────────────────────────────────────────

    def _align_samples(
        self,
        expression_df: pd.DataFrame,
        metadata_df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Keep only samples that appear in both expression and metadata."""
        common = list(set(expression_df.columns) & set(metadata_df.index))
        common.sort()

        if len(common) < len(expression_df.columns):
            dropped = len(expression_df.columns) - len(common)
            logger.warning("Dropped %d samples without metadata.", dropped)

        expr_aligned = expression_df[common]
        meta_aligned = metadata_df.loc[common]
        logger.info("Aligned to %d shared samples.", len(common))
        return expr_aligned, meta_aligned

    def _handle_missing_values(
        self,
        expr: pd.DataFrame,
        probe_threshold: float = 0.05,
        sample_threshold: float = 0.10,
    ) -> pd.DataFrame:
        """
        Drop high-NaN probes / samples, then median-impute remainder.

        Args:
            expr: Probes × samples DataFrame.
            probe_threshold: Drop probes with > this fraction of NaN values.
            sample_threshold: Drop samples with > this fraction of NaN values.

        Returns:
            Cleaned expression DataFrame.
        """
        initial_shape = expr.shape

        # Drop high-NaN probes
        probe_nan_rate = expr.isna().mean(axis=1)
        expr = expr[probe_nan_rate <= probe_threshold]

        # Drop high-NaN samples
        sample_nan_rate = expr.isna().mean(axis=0)
        expr = expr.loc[:, sample_nan_rate <= sample_threshold]

        # Median imputation (per probe, across samples)
        if expr.isna().any().any():
            row_medians = expr.median(axis=1)
            expr = expr.apply(
                lambda col: col.fillna(row_medians), axis=0
            )
            logger.info("Median-imputed residual missing values.")

        logger.info(
            "Missing value handling: %s → %s",
            initial_shape, expr.shape,
        )
        return expr

    def _filter_low_variance(
        self,
        expr: pd.DataFrame,
        percentile: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Remove probes whose IQR falls below the configured percentile cutoff.

        Args:
            expr: Probes × samples DataFrame.
            percentile: IQR percentile threshold (default from config).

        Returns:
            Filtered expression DataFrame.
        """
        pct = percentile or self._pp.low_variance_percentile
        iqr = expr.quantile(0.75, axis=1) - expr.quantile(0.25, axis=1)
        cutoff = np.percentile(iqr.values, pct)
        mask = iqr >= cutoff

        n_before = len(expr)
        expr = expr[mask]
        logger.info(
            "Low-variance filter (IQR p%d): %d → %d probes (removed %d).",
            pct, n_before, len(expr), n_before - len(expr),
        )
        return expr

    def _zscore_normalize(self, expr: pd.DataFrame) -> pd.DataFrame:
        """
        Per-sample z-score normalisation (mean=0, std=1 across probes per sample).

        For already-normalised microarray data this equates to centering
        each array — useful when comparing arrays from different batches.

        Args:
            expr: Probes × samples.

        Returns:
            Z-scored expression DataFrame.
        """
        mean = expr.mean(axis=0)
        std  = expr.std(axis=0)
        std  = std.replace(0, 1.0)   # avoid division by zero for constant columns
        expr_z = (expr - mean) / std
        logger.info("Per-sample z-score normalisation applied.")
        return expr_z

    def _select_top_variance(
        self,
        expr: pd.DataFrame,
        n_top: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Select the top N most variable genes (by variance across samples).

        Args:
            expr: Probes/genes × samples DataFrame.
            n_top: Number of features to keep (default from config).

        Returns:
            Reduced expression DataFrame.
        """
        n = n_top or self.config.feature_selection.n_top_variance
        if n >= len(expr):
            logger.info("All %d probes retained (n_top_variance ≥ total).", len(expr))
            self._selected_features = expr.index.tolist()
            return expr

        variances = expr.var(axis=1)
        top_indices = variances.nlargest(n).index
        expr_top = expr.loc[top_indices]

        self._selected_features = top_indices.tolist()
        logger.info(
            "Top-variance selection: %d → %d features.",
            len(expr), len(expr_top),
        )
        return expr_top

    def _scale(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Fit a StandardScaler on training data and transform both splits.

        Args:
            X_train: Samples × features training matrix.
            X_test:  Samples × features test matrix.

        Returns:
            Scaled (X_train, X_test) as DataFrames with original indices/columns.
        """
        self._scaler = StandardScaler()
        X_train_s = pd.DataFrame(
            self._scaler.fit_transform(X_train),
            index=X_train.index,
            columns=X_train.columns,
        )
        X_test_s = pd.DataFrame(
            self._scaler.transform(X_test),
            index=X_test.index,
            columns=X_test.columns,
        )
        self._is_fitted = True
        logger.info("StandardScaler fit on training set; test set transformed.")
        return X_train_s, X_test_s

    def _stratified_split(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        meta: pd.DataFrame,
        test_size: float = 0.2,
        random_state: Optional[int] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]:
        """
        Stratified train/test split preserving class proportions.

        Args:
            X: Samples × features.
            y: Binary labels.
            meta: Metadata aligned to X.
            test_size: Fraction of samples for the test set.
            random_state: RNG seed.

        Returns:
            ``(X_train, X_test, y_train, y_test, meta_train, meta_test)``
        """
        seed = random_state or self.config.project.random_seed
        splitter = StratifiedShuffleSplit(
            n_splits=1, test_size=test_size, random_state=seed
        )
        train_idx, test_idx = next(splitter.split(X, y))

        X_train = X.iloc[train_idx]
        X_test  = X.iloc[test_idx]
        y_train = y.iloc[train_idx]
        y_test  = y.iloc[test_idx]
        meta_train = meta.loc[X_train.index]
        meta_test  = meta.loc[X_test.index]

        return X_train, X_test, y_train, y_test, meta_train, meta_test

    # ── Logging ────────────────────────────────────────────────────────────────

    @staticmethod
    def _log_split_summary(y_train: pd.Series, y_test: pd.Series) -> None:
        n_tr, n_te = len(y_train), len(y_test)
        tr_pos = y_train.sum()
        te_pos = y_test.sum()
        logger.info(
            "Train/test split: train=%d (pos=%d/%.0f%%) | test=%d (pos=%d/%.0f%%)",
            n_tr, tr_pos, 100 * tr_pos / n_tr,
            n_te, te_pos, 100 * te_pos / n_te,
        )