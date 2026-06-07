import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

class ConsensusScorer:
    def __init__(self, config: dict):
        self.config = config
        self.consensus_methods = config.get("biomarker_ranking", {}).get("consensus_methods", [])
        self.n_top_consensus = config.get("biomarker_ranking", {}).get("n_top_consensus", 50)

    def calculate_consensus(self, metrics_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates a normalized consensus biomarker score using fractional percentile ranking.
        
        Parameters:
        -----------
        metrics_df : pd.DataFrame
            A dataframe where rows are Gene Symbols / Probe IDs and columns contain 
            the individual raw scores or p-values from different selectors.
        """
        logger.info("Initializing consensus scoring engine...")
        
        # Ensure we have columns to score against
        if metrics_df.empty:
            raise ValueError("Input metrics DataFrame is empty. Cannot compute consensus.")

        percentile_df = pd.DataFrame(index=metrics_df.index)
        methods_counted = 0

        # 1. Handle Parametric T-Test
        if "t_test" in self.consensus_methods and "t_test_p_value" in metrics_df.columns:
            logger.info("Ranking features via inverted T-test p-values...")
            # Low p-values mean high significance, so we invert the rank
            percentile_df["rank_t_test"] = metrics_df["t_test_p_value"].rank(pct=True, ascending=False)
            methods_counted += 1

        # 2. Handle Non-Parametric Mann-Whitney U
        if "mann_whitney" in self.consensus_methods and "mann_whitney_p_value" in metrics_df.columns:
            logger.info("Ranking features via inverted Mann-Whitney U p-values...")
            percentile_df["rank_mwu"] = metrics_df["mann_whitney_p_value"].rank(pct=True, ascending=False)
            methods_counted += 1

        # 3. Handle Random Forest Gini Importance
        if "random_forest" in self.consensus_methods and "random_forest_score" in metrics_df.columns:
            logger.info("Ranking features via Random Forest Gini importances...")
            percentile_df["rank_rf"] = metrics_df["random_forest_score"].rank(pct=True, ascending=True)
            methods_counted += 1

        # 4. Handle XGBoost Feature Importance
        if "xgboost" in self.consensus_methods and "xgboost_score" in metrics_df.columns:
            logger.info("Ranking features via XGBoost gain metrics...")
            percentile_df["rank_xgb"] = metrics_df["xgboost_score"].rank(pct=True, ascending=True)
            methods_counted += 1

        # 5. Handle LASSO Absolute Coefficients
        if "lasso" in self.consensus_methods and "lasso_score" in metrics_df.columns:
            logger.info("Ranking features via absolute LASSO weights...")
            percentile_df["rank_lasso"] = metrics_df["lasso_score"].rank(pct=True, ascending=True)
            methods_counted += 1

        if methods_counted == 0:
            raise KeyError("No valid matching score columns were found matching your consensus_methods configuration.")

        # Calculate the final consensus score (Mean of all fractional percentile ranks)
        logger.info(f"Aggregating {methods_counted} feature ranking metrics into global Consensus Score...")
        metrics_df["consensus_score"] = percentile_df.mean(axis=1)
        
        # Sort features so the strongest biomarkers rise to the top
        metrics_df = metrics_df.sort_values(by="consensus_score", ascending=False)
        
        # Add a clear categorical column flag for your top biomarkers
        metrics_df["is_top_biomarker"] = False
        metrics_df.iloc[:self.n_top_consensus, metrics_df.columns.get_loc("is_top_biomarker")] = True
        
        logger.info(f"Consensus scoring complete. Identified top {self.n_top_consensus} biomarkers.")
        return metrics_df