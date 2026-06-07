"""
main.py — EndoInsight Phase 1 Main Entry Point
===============================================
Phase 1: Data Loading, Validation, and Preprocessing

Workflow:
  1. Load configuration from configs/config.yaml
  2. Set up logging
  3. Attempt to load real GEO data (if available)
  4. Validate dataset integrity
  5. Map probes to genes and aggregate
  6. Apply low-variance filtering
  7. Run preprocessing pipeline (train/test split, feature selection, normalization)
  8. Save processed outputs
  9. Print summary statistics
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from src.utils.config_loader import load_config, get_path
from src.utils.helpers import ensure_dir, save_dataframe, timer, set_global_seed
from src.utils.logging_setup import get_logger
from src.data.dataset_validator import validate_dataset
from src.data.geo_loader import load_geo_dataset
from src.data.probe_mapper import ProbeMapper
from src.preprocessing.expression_preprocessor import ExpressionPreprocessor

logger = get_logger(__name__)


def filter_low_variance_features(expression_df, percentile=20):
    """
    Remove low-variance probes/genes (bottom N percentile by variance).
    
    Args:
        expression_df: DataFrame with shape (features, samples)
        percentile: Bottom percentile to remove (default: 20 = remove bottom 20%)
    
    Returns:
        Filtered DataFrame with high-variance features only
    """
    variances = expression_df.var(axis=1)
    threshold = variances.quantile(percentile / 100.0)
    high_var_features = variances[variances > threshold].index
    filtered_df = expression_df.loc[high_var_features]
    logger.info(
        "Low-variance filtering: %d → %d features (removed bottom %.1f%%)",
        len(expression_df), len(filtered_df), percentile,
    )
    return filtered_df


def main():
    """Execute Phase 1 pipeline."""
    logger.info("=" * 70)
    logger.info("EndoInsight Phase 1: Data Loading, Validation & Preprocessing")
    logger.info("=" * 70)

    try:
        # Resolve project root
        project_root = Path(os.path.dirname(os.path.abspath(__file__)))
        logger.info("Project root: %s", project_root)

        # Load config
        cfg = load_config()
        logger.info("Configuration loaded: %s v%s", cfg.project.name, cfg.project.version)

        # Set global random seed for reproducibility
        set_global_seed(cfg.project.random_seed)
        logger.info("Random seed set to %d", cfg.project.random_seed)

        # ── Step 1: Load data ─────────────────────────────────────────────────
        logger.info("-" * 70)
        logger.info("STEP 1: Loading GEO dataset")
        logger.info("-" * 70)

        try:
            with timer("Total load time"):
                expression_df, metadata_df, series_info = load_geo_dataset()
            logger.info("✓ Dataset loaded successfully")
        except FileNotFoundError as e:
            logger.error("✗ Failed to load GEO data: %s", e)
            logger.warning("Running demo mode instead...")
            return demo_mode()

        # ── Step 2: Validate dataset ──────────────────────────────────────────
        logger.info("-" * 70)
        logger.info("STEP 2: Validating dataset integrity")
        logger.info("-" * 70)

        report = validate_dataset(expression_df, metadata_df, strict=False)

        if report.passed:
            logger.info("✓ Dataset validation passed")
        else:
            logger.warning("✗ Validation issues detected:")
            for error in report.errors:
                logger.warning("  • %s", error)

        if report.warnings:
            logger.warning("Warnings:")
            for warning in report.warnings:
                logger.warning("  • %s", warning)

        # Print validation stats
        logger.info("-" * 70)
        logger.info("Dataset Statistics:")
        for key, value in report.stats.items():
            logger.info("  %s: %s", key, value)

        # ── Step 3: Probe-to-gene mapping ──────────────────────────────────────
        logger.info("-" * 70)
        logger.info("STEP 3: Probe-to-gene mapping")
        logger.info("-" * 70)

        mapper = ProbeMapper()
        expression_df = mapper.aggregate_to_genes(
            expression_df,
            strategy=cfg.preprocessing.probe_aggregation,
        )
        logger.info("✓ Aggregated probes to genes")

        # ── Step 4: Low-variance filtering ─────────────────────────────────────
        logger.info("-" * 70)
        logger.info("STEP 4: Low-variance feature filtering")
        logger.info("-" * 70)

        low_var_percentile = cfg.preprocessing.low_variance_percentile
        expression_df = filter_low_variance_features(expression_df, low_var_percentile)
        logger.info("✓ Low-variance filtering complete")

        # ── Step 5: Preprocess data (split, normalize) ──────────────────────────
        logger.info("-" * 70)
        logger.info("STEP 5: Running preprocessing pipeline")
        logger.info("-" * 70)

        with timer("Preprocessing"):
            preprocessor = ExpressionPreprocessor()
            # Expression matrix is (genes, samples) — pass directly
            splits = preprocessor.run_full_pipeline(expression_df, metadata_df)

        logger.info("✓ Preprocessing complete")
        logger.info("  Train set: %d samples × %d features", *splits["X_train"].shape)
        logger.info("  Test set:  %d samples × %d features", *splits["X_test"].shape)

        # Check class distribution
        n_train_endo = (splits["y_train"] == 1).sum()
        n_train_non = (splits["y_train"] == 0).sum()
        n_test_endo = (splits["y_test"] == 1).sum()
        n_test_non = (splits["y_test"] == 0).sum()

        logger.info("Train class distribution:")
        logger.info("  Endometriosis:     %d (%.1f%%)", n_train_endo,
                   100 * n_train_endo / len(splits["y_train"]))
        logger.info("  Non-Endometriosis: %d (%.1f%%)", n_train_non,
                   100 * n_train_non / len(splits["y_train"]))

        logger.info("Test class distribution:")
        logger.info("  Endometriosis:     %d (%.1f%%)", n_test_endo,
                   100 * n_test_endo / len(splits["y_test"]))
        logger.info("  Non-Endometriosis: %d (%.1f%%)", n_test_non,
                   100 * n_test_non / len(splits["y_test"]))

        # ── Step 6: Save outputs ───────────────────────────────────────────────
        logger.info("-" * 70)
        logger.info("STEP 6: Saving processed data")
        logger.info("-" * 70)

        processed_dir = Path(os.path.abspath(project_root)) / "outputs" / "processed"
        ensure_dir(processed_dir)

        # Save training and test sets (samples × features format)
        save_dataframe(splits["X_train"], processed_dir / "X_train.parquet", fmt="parquet")
        save_dataframe(splits["X_test"], processed_dir / "X_test.parquet", fmt="parquet")

        # Convert Series to DataFrame before saving
        y_train_df = splits["y_train"].to_frame(name="label")
        y_test_df = splits["y_test"].to_frame(name="label")
        save_dataframe(y_train_df, processed_dir / "y_train.parquet", fmt="parquet")
        save_dataframe(y_test_df, processed_dir / "y_test.parquet", fmt="parquet")

        # Save metadata for reference
        save_dataframe(metadata_df, processed_dir / "metadata.parquet", fmt="parquet")

        # Save feature names
        feature_names_df = pd.DataFrame({
            "feature_index": range(len(splits["X_train"].columns)),
            "feature_name": splits["X_train"].columns,
        })
        save_dataframe(feature_names_df, processed_dir / "feature_names.parquet", fmt="parquet")

        logger.info("Processed data saved to %s", processed_dir)

        # ── Final summary ─────────────────────────────────────────────────────
        logger.info("=" * 70)
        logger.info("Phase 1 Pipeline Complete ✓")
        logger.info("=" * 70)
        logger.info("Outputs:")
        logger.info("  • %s/X_train.parquet", processed_dir)
        logger.info("  • %s/X_test.parquet", processed_dir)
        logger.info("  • %s/y_train.parquet", processed_dir)
        logger.info("  • %s/y_test.parquet", processed_dir)
        logger.info("  • %s/metadata.parquet", processed_dir)
        logger.info("  • %s/feature_names.parquet", processed_dir)
        logger.info("=" * 70)
        logger.info("Next Steps:")
        logger.info("  • Phase 2: Biomarker Discovery & Feature Selection")
        logger.info("  • Phase 3: Explainability (SHAP, attention maps)")
        logger.info("  • Phase 4: Pathway Enrichment & Interpretation")
        logger.info("  • Phase 5: Interactive Dashboard & Reporting")
        logger.info("=" * 70)

        return 0

    except Exception as e:
        logger.error("Fatal error in Phase 1:", exc_info=True)
        return 1


def demo_mode():
    """
    Fallback demo mode when real data is unavailable.
    Shows structure of outputs without actual data.
    """
    logger.info("Demo Mode: Showing expected output structure")
    logger.info("-" * 70)
    logger.info("Expected outputs would be saved to:")
    logger.info("  • outputs/processed/X_train.parquet")
    logger.info("  • outputs/processed/X_test.parquet")
    logger.info("  • outputs/processed/y_train.parquet")
    logger.info("  • outputs/processed/y_test.parquet")
    logger.info("  • outputs/processed/metadata.parquet")
    logger.info("  • outputs/processed/feature_names.parquet")
    logger.info("-" * 70)
    logger.info("To run with real data:")
    logger.info("  1. Download GSE51981 series matrix from GEO")
    logger.info("  2. Place at: src/data/raw/GSE51981_series_matrix.txt")
    logger.info("  3. Re-run: python main.py")
    logger.info("-" * 70)
    return 0


if __name__ == "__main__":
    import pandas as pd
    sys.exit(main())
