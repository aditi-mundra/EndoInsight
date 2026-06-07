"""
main.py — EndoInsight Multi-Phase Orchestrator
===============================================
Central execution engine supporting Phase 1 and Phase 2 workflows with smart caching.

Phase 1: Data Loading, Validation, and Preprocessing
Phase 2: ML Stack, Explainability, Pathways, and Reports

Usage:
    python main.py                 # Run Phase 1 (default)
    python main.py --phase 1       # Run Phase 1 explicitly
    python main.py --phase 2       # Run Phase 2 (ML & Analysis with caching)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from src.utils.config_loader import load_config, get_path
from src.utils.helpers import ensure_dir, save_dataframe, timer, set_global_seed
from src.utils.logging_setup import get_logger
from src.data.dataset_validator import validate_dataset
from src.data.geo_loader import load_geo_dataset
from src.data.probe_mapper import ProbeMapper
from src.preprocessing.expression_preprocessor import ExpressionPreprocessor

logger = get_logger(__name__)


def filter_low_variance_features(expression_df, percentile=20):
    """Remove low-variance probes/genes (bottom N percentile by variance)."""
    variances = expression_df.var(axis=1)
    threshold = variances.quantile(percentile / 100.0)
    high_var_features = variances[variances > threshold].index
    filtered_df = expression_df.loc[high_var_features]
    logger.info(
        "Low-variance filtering: %d -> %d features (removed bottom %.1f%%)",
        len(expression_df), len(filtered_df), percentile,
    )
    return filtered_df


def run_phase_1(project_root, cfg):
    """Execute Phase 1: Data Loading, Validation, and Preprocessing."""
    logger.info("=" * 70)
    logger.info("EndoInsight Phase 1: Data Loading, Validation & Preprocessing")
    logger.info("=" * 70)

    try:
        logger.info("Project root: %s", project_root)
        logger.info("Configuration loaded: %s v%s", cfg.project.name, cfg.project.version)
        logger.info("Random seed set to %d", cfg.project.random_seed)

        # ── STEP 1: Load data ─────────────────────────────────────────────────
        logger.info("-" * 70)
        logger.info("STEP 1: Loading GEO dataset")
        logger.info("-" * 70)

        try:
            with timer("Total load time"):
                expression_df, metadata_df, series_info = load_geo_dataset()
            logger.info("[OK] Dataset loaded successfully")
        except FileNotFoundError as e:
            logger.error("✗ Failed to load GEO data: %s", e)
            logger.warning("Running demo mode instead...")
            return demo_mode()

        # ── STEP 2: Validate dataset ──────────────────────────────────────────
        logger.info("-" * 70)
        logger.info("STEP 2: Validating dataset integrity")
        logger.info("-" * 70)

        report = validate_dataset(expression_df, metadata_df, strict=False)

        if report.passed:
            logger.info("[OK] Dataset validation passed")
        else:
            logger.warning("[ISSUES] Validation issues detected:")
            for error in report.errors:
                logger.warning("  • %s", error)

        if report.warnings:
            logger.warning("Warnings:")
            for warning in report.warnings:
                logger.warning("  • %s", warning)

        logger.info("-" * 70)
        logger.info("Dataset Statistics:")
        for key, value in report.stats.items():
            logger.info("  %s: %s", key, value)

        # ── STEP 3: Probe-to-gene mapping ──────────────────────────────────────
        logger.info("-" * 70)
        logger.info("STEP 3: Probe-to-gene mapping")
        logger.info("-" * 70)

        mapper = ProbeMapper()
        expression_df = mapper.aggregate_to_genes(
            expression_df,
            strategy=cfg.preprocessing.probe_aggregation,
        )
        logger.info("[OK] Aggregated probes to genes")

        # ── STEP 4: Low-variance filtering ─────────────────────────────────────
        logger.info("-" * 70)
        logger.info("STEP 4: Low-variance feature filtering")
        logger.info("-" * 70)

        low_var_percentile = cfg.preprocessing.low_variance_percentile
        expression_df = filter_low_variance_features(expression_df, low_var_percentile)
        logger.info("[OK] Low-variance filtering complete")

        # ── STEP 5: Preprocess data ───────────────────────────────────────────
        logger.info("-" * 70)
        logger.info("STEP 5: Running preprocessing pipeline")
        logger.info("-" * 70)

        with timer("Preprocessing"):
            preprocessor = ExpressionPreprocessor()
            splits = preprocessor.run_full_pipeline(expression_df, metadata_df)

        logger.info("[OK] Preprocessing complete")
        logger.info("  Train set: %d samples × %d features", *splits["X_train"].shape)
        logger.info("  Test set:  %d samples × %d features", *splits["X_test"].shape)

        # ── STEP 6: Save outputs ──────────────────────────────────────────────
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
        logger.info("=" * 70)
        logger.info("Phase 1 Pipeline Complete")
        logger.info("=" * 70)
        return 0

    except Exception as e:
        logger.error("Fatal error in Phase 1:", exc_info=True)
        return 1


def run_phase_2(project_root, cfg):
    """Execute Phase 2 with Smart Caching / Checkpointing per Step."""
    logger.info("=" * 70)
    logger.info("EndoInsight Phase 2: ML Stack, Explainability & Reporting Engine")
    logger.info("=" * 70)

    try:
        logger.info("Loading Phase 2 analysis modules...")
        from src.dimensionality_reduction.dimensionality_reduction import DimensionalityReducer
        from src.biomarker_discovery.biomarker_ranker import BiomarkerRanker
        from src.biomarker_discovery.consensus_scorer import ConsensusScorer
        from src.explainability.shap_explainer import BioSHAPExplainer
        from src.pathway_analysis.pathway_analysis import PathwayAnalyzer
        from src.report_generator.report_generator import ExecutiveReportGenerator

        processed_dir = Path(os.path.abspath(project_root)) / "outputs" / "processed"
        reports_out_dir = Path(os.path.abspath(project_root)) / "outputs" / "reports"
        ensure_dir(reports_out_dir)

        # ── Verify Phase 1 artifacts exist ────────────────────────────────────
        required_files = ["X_train.parquet", "X_test.parquet", "y_train.parquet", "y_test.parquet"]
        if any(not (processed_dir / f).exists() for f in required_files):
            logger.error("Missing critical Phase 1 datasets. Please run Phase 1 first.")
            return 1

        # Load shared base data frames
        X_train = pd.read_parquet(processed_dir / "X_train.parquet")
        X_test = pd.read_parquet(processed_dir / "X_test.parquet")
        y_train = pd.read_parquet(processed_dir / "y_train.parquet")["label"]
        y_test = pd.read_parquet(processed_dir / "y_test.parquet")["label"]

        # ── STEP 1: Dimensionality Reduction ──────────────────────────────────
        logger.info("-" * 70)
        logger.info("STEP 1: Computing Manifold Coordinates (PCA & UMAP)")
        logger.info("-" * 70)
        
        step1_files = ["pca_train.parquet", "umap_train.parquet", "pca_test.parquet", "umap_test.parquet", "pca_variance.parquet"]
        if all((processed_dir / f).exists() for f in step1_files):
            logger.info("[SKIP] Manifold embedding profiles found on disk. Loading cached structures.")
        else:
            with timer("Dimensionality reduction"):
                reducer = DimensionalityReducer(cfg)
                embeddings = reducer.fit_transform(X_train, y_train)
                test_embeddings = reducer.transform_test(X_test)

            save_dataframe(embeddings["pca_train"], processed_dir / "pca_train.parquet", fmt="parquet")
            save_dataframe(embeddings["umap_train"], processed_dir / "umap_train.parquet", fmt="parquet")
            save_dataframe(test_embeddings["pca_test"], processed_dir / "pca_test.parquet", fmt="parquet")
            save_dataframe(test_embeddings["umap_test"], processed_dir / "umap_test.parquet", fmt="parquet")
            save_dataframe(embeddings["pca_variance"], processed_dir / "pca_variance.parquet", fmt="parquet")
            logger.info("[OK] Dimensionality reduction profiles computed and saved.")

        # ── STEP 2: Biomarker Ranking & Consensus Scoring ─────────────────────
        logger.info("-" * 70)
        logger.info("STEP 2: Running Biomarker Selection Models")
        logger.info("-" * 70)

        consensus_path = processed_dir / "consensus_rankings.parquet"
        if consensus_path.exists():
            logger.info("[SKIP] Consensus rankings found on disk. Loading cached matrix.")
            final_consensus_rankings = pd.read_parquet(consensus_path)
        else:
            with timer("Biomarker ranking"):
                ranker = BiomarkerRanker(cfg)
                raw_rankings = ranker.compute_rankings(X_train, y_train)

            with timer("Consensus scoring"):
                scorer = ConsensusScorer(cfg)
                final_consensus_rankings = scorer.calculate_consensus(raw_rankings)

            save_dataframe(final_consensus_rankings, consensus_path, fmt="parquet")
            logger.info("[OK] Cross-validated consensus feature matrix saved.")

        # ── STEP 3: Explainability (SHAP) ─────────────────────────────────────
        logger.info("-" * 70)
        logger.info("STEP 3: Running Model Explainability Pipeline (SHAP)")
        logger.info("-" * 70)

        shap_files = ["shap_values_train.parquet", "shap_values_test.parquet"]
        if all((processed_dir / f).exists() for f in shap_files):
            logger.info("[SKIP] SHAP explainability calculation found on disk. Skipping step.")
        else:
            with timer("SHAP value computation"):
                explainer = BioSHAPExplainer(cfg)
                shap_data = explainer.fit_explain(X_train, y_train, X_test)

            save_dataframe(shap_data["values_train"], processed_dir / "shap_values_train.parquet", fmt="parquet")
            save_dataframe(shap_data["values_test"], processed_dir / "shap_values_test.parquet", fmt="parquet")
            logger.info("[OK] SHAP matrices successfully generated.")

        # ── STEP 4: Pathway Enrichment ────────────────────────────────────────
        logger.info("-" * 70)
        logger.info("STEP 4: Executing Functional Pathway Enrichment Analysis")
        logger.info("-" * 70)

        pathway_files = ["pathway_kegg_results.parquet", "pathway_go_bp_results.parquet"]
        if all((processed_dir / f).exists() for f in pathway_files):
            logger.info("[SKIP] Functional biological pathway profiles found on disk. Skipping step.")
        else:
            with timer("Pathway enrichment"):
                analyzer = PathwayAnalyzer(cfg)
                pathway_results = analyzer.run(final_consensus_rankings)

            # 1. Safely extract dataframes from the EnrichmentReport dataclass object attribute dictionary.
            # We check for 'KEGG_local' first (fallback), then standard 'KEGG', and default to an empty DataFrame.
            kegg_df     = pathway_results.results.get("KEGG_local", pathway_results.results.get("KEGG", pd.DataFrame()))
            go_bp_df    = pathway_results.results.get("GO_BP", pd.DataFrame())
            reactome_df = pathway_results.results.get("Reactome", pd.DataFrame())
            hallmark_df = pathway_results.results.get("Hallmark", pd.DataFrame())

            # 2. Serialize dataframes to disk via parquet format
            save_dataframe(kegg_df, processed_dir / "pathway_kegg_results.parquet", fmt="parquet")
            save_dataframe(go_bp_df, processed_dir / "pathway_go_bp_results.parquet", fmt="parquet")
            save_dataframe(reactome_df, processed_dir / "pathway_reactome_results.parquet", fmt="parquet")
            save_dataframe(hallmark_df, processed_dir / "pathway_hallmark_results.parquet", fmt="parquet")
            
            logger.info("[OK] Pathway enrichment profiles compiled successfully.")

        # ── STEP 5: Report Generation ─────────────────────────────────────────
        logger.info("-" * 70)
        logger.info("STEP 5: Compiling Executive Diagnostics Report")
        logger.info("-" * 70)

        # Report generation is left uncached on purpose so adjustments to your visual report script execute immediately!
        with timer("Report generation"):
            reporter = ExecutiveReportGenerator(cfg)
            report_path = reporter.generate_html_report(
                processed_dir=processed_dir,
                output_dir=reports_out_dir
            )

        logger.info("[OK] Analytics compilation engine complete.")
        logger.info("=" * 70)
        logger.info("Phase 2 Analytical Sequence Complete ✓")
        logger.info("Final Diagnostic Report Ready At: %s", report_path)
        logger.info("=" * 70)
        return 0

    except Exception as e:
        logger.error("Fatal error in Phase 2:", exc_info=True)
        return 1


def demo_mode():
    """Fallback demo mode template when data asset matrices are missing."""
    logger.info("Demo Mode Active: Setup local files inside src/data/raw/ to use real paths.")
    return 0


def main():
    """Parse runtime phase switches."""
    parser = argparse.ArgumentParser(description="EndoInsight Pipeline Orchestrator")
    parser.add_argument(
        "--phase",
        type=int,
        default=1,
        choices=[1, 2],
        help="Pipeline phase to execute (1 = Preprocessing, 2 = Core Analysis Analytics)"
    )

    args = parser.parse_args()
    project_root = Path(os.path.dirname(os.path.abspath(__file__)))
    cfg = load_config()
    set_global_seed(cfg.project.random_seed)

    if args.phase == 1:
        return run_phase_1(project_root, cfg)
    elif args.phase == 2:
        return run_phase_2(project_root, cfg)


if __name__ == "__main__":
    sys.exit(main())