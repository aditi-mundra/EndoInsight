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
import pandas as pd  # Moved to top level for clean global execution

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

import argparse  # Add this import at the top of your file if it isn't there

def main():
    """Execute EndoInsight Multi-Phase Orchestrator Engine."""
    parser = argparse.ArgumentParser(description="EndoInsight Pipeline Orchestrator")
    parser.add_argument(
        "--phase", 
        type=int, 
        default=1, 
        choices=[1, 2], 
        help="Pipeline phase execution target: 1 = Preprocessing, 2 = ML & Analysis Stack"
    )
    args = parser.parse_args()

    # Resolve project root
    project_root = Path(os.path.dirname(os.path.abspath(__file__)))
    cfg = load_config()
    set_global_seed(cfg.project.random_seed)

    # ── PHASE 1 EXECUTION ───────────────────────────────────────────────────
    if args.phase == 1:
        logger.info("=" * 70)
        logger.info("EndoInsight Phase 1: Data Loading, Validation & Preprocessing")
        logger.info("=" * 70)
        
        try:
            logger.info("Project root: %s", project_root)
            logger.info("Configuration loaded: %s v%s", cfg.project.name, cfg.project.version)
            logger.info("Random seed set to %d", cfg.project.random_seed)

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

            logger.info("-" * 70)
            logger.info("STEP 2: Validating dataset integrity")
            logger.info("-" * 70)
            report = validate_dataset(expression_df, metadata_df, strict=False)
            if report.passed:
                logger.info("✓ Dataset validation passed")
            else:
                logger.warning("✗ Validation issues detected.")

            logger.info("-" * 70)
            logger.info("STEP 3: Probe-to-gene mapping")
            logger.info("-" * 70)
            mapper = ProbeMapper()
            expression_df = mapper.aggregate_to_genes(expression_df, strategy=cfg.preprocessing.probe_aggregation)
            logger.info("✓ Aggregated probes to genes")

            logger.info("-" * 70)
            logger.info("STEP 4: Low-variance feature filtering")
            logger.info("-" * 70)
            low_var_percentile = cfg.preprocessing.low_variance_percentile
            expression_df = filter_low_variance_features(expression_df, low_var_percentile)
            logger.info("✓ Low-variance filtering complete")

            logger.info("-" * 70)
            logger.info("STEP 5: Running preprocessing pipeline")
            logger.info("-" * 70)
            with timer("Preprocessing"):
                preprocessor = ExpressionPreprocessor()
                splits = preprocessor.run_full_pipeline(expression_df, metadata_df)
            logger.info("✓ Preprocessing complete")

            logger.info("-" * 70)
            logger.info("STEP 6: Saving processed data")
            logger.info("-" * 70)
            processed_dir = Path(os.path.abspath(project_root)) / "outputs" / "processed"
            ensure_dir(processed_dir)

            save_dataframe(splits["X_train"], processed_dir / "X_train.parquet", fmt="parquet")
            save_dataframe(splits["X_test"], processed_dir / "X_test.parquet", fmt="parquet")
            
            y_train_df = splits["y_train"].to_frame(name="label")
            y_test_df = splits["y_test"].to_frame(name="label")
            save_dataframe(y_train_df, processed_dir / "y_train.parquet", fmt="parquet")
            save_dataframe(y_test_df, processed_dir / "y_test.parquet", fmt="parquet")
            save_dataframe(metadata_df, processed_dir / "metadata.parquet", fmt="parquet")

            feature_names_df = pd.DataFrame({
                "feature_index": range(len(splits["X_train"].columns)),
                "feature_name": splits["X_train"].columns,
            })
            save_dataframe(feature_names_df, processed_dir / "feature_names.parquet", fmt="parquet")
            logger.info("Processed data saved to %s", processed_dir)
            logger.info("Phase 1 Pipeline Complete ✓")
            return 0
        except Exception as e:
            logger.error("Fatal error in Phase 1:", exc_info=True)
            return 1

    # ── PHASE 2 EXECUTION ───────────────────────────────────────────────────
    elif args.phase == 2:
        logger.info("=" * 70)
        logger.info("EndoInsight Phase 2: ML Stack, Embeddings & Biomarker Selection")
        logger.info("=" * 70)
        
        try:
            # 1. Imports inside execution block to prevent circular import traps
            from src.dimensionality_reduction.dimensionality_reduction import DimensionalityReducer
            from src.biomarker_discovery.biomarker_ranker import BiomarkerRanker
            from src.biomarker_discovery.consensus_scorer import ConsensusScorer
            # If you have your shap explainer class ready, import it here:
            # from src.explainability.shap_explainer import BioSHAPExplainer

            processed_dir = Path(os.path.abspath(project_root)) / "outputs" / "processed"
            
            # 2. Check if Phase 1 data files are generated and ready
            if not (processed_dir / "X_train.parquet").exists():
                logger.error("✗ Processed training data files not found. Please execute Phase 1 first!")
                return 1

            logger.info("Loading processed dataset partitions from Phase 1...")
            X_train = pd.read_parquet(processed_dir / "X_train.parquet")
            X_test = pd.read_parquet(processed_dir / "X_test.parquet")
            y_train = pd.read_parquet(processed_dir / "y_train.parquet")["label"]
            y_test = pd.read_parquet(processed_dir / "y_test.parquet")["label"]

            # 3. Execute Dimensionality Reduction
            logger.info("-" * 70)
            logger.info("Executing Dimensionality Reduction (PCA & UMAP)...")
            logger.info("-" * 70)
            reducer = DimensionalityReducer(cfg)
            embeddings = reducer.fit_transform(X_train, y_train)
            test_embeddings = reducer.transform_test(X_test)

            # Save coordinates
            save_dataframe(embeddings["pca_train"], processed_dir / "pca_train.parquet", fmt="parquet")
            save_dataframe(embeddings["umap_train"], processed_dir / "umap_train.parquet", fmt="parquet")
            save_dataframe(test_embeddings["pca_test"], processed_dir / "pca_test.parquet", fmt="parquet")
            save_dataframe(test_embeddings["umap_test"], processed_dir / "umap_test.parquet", fmt="parquet")
            save_dataframe(embeddings["pca_variance"], processed_dir / "pca_variance.parquet", fmt="parquet")
            logger.info("✓ Dimensionality reduction coordinates written successfully.")

            # 4. Execute Biomarker Selection Engine
            logger.info("-" * 70)
            logger.info("Executing Statistical & Machine Learning Model Ensembles...")
            logger.info("-" * 70)
            ranker = BiomarkerRanker(cfg)
            raw_rankings = ranker.compute_rankings(X_train, y_train)

            # 5. Execute Consensus Scoring
            scorer = ConsensusScorer(cfg)
            final_consensus_rankings = scorer.calculate_consensus(raw_rankings)
            save_dataframe(final_consensus_rankings, processed_dir / "consensus_rankings.parquet", fmt="parquet")
            logger.info("✓ Consensus selection matrix generated and saved.")

            logger.info("=" * 70)
            logger.info("Phase 2 Pipeline Complete ✓")
            logger.info("=" * 70)
            return 0
        except Exception as e:
            logger.error("Fatal error in Phase 2 execution loop:", exc_info=True)
            return 1


def demo_mode():
    """Fallback demo mode when real data is unavailable."""
    logger.info("Demo Mode: Showing expected output structure")
    return 0

if __name__ == "__main__":
    sys.exit(main())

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
    sys.exit(main())