import logging
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)

class BiomarkerRanker:
    def __init__(self, config: dict):
        self.config = config
        self.methods = config.get("feature_selection", {}).get("methods", ["t_test", "random_forest", "xgboost", "lasso"])
        self.seed = config.get("project", {}).get("random_seed", 42)
        self.ranked_features_df = None

    def compute_rankings(self, X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
        """Executes statistical and mathematical model ensembles to extract feature imports."""
        logger.info(f"Starting Biomarker Feature Selection using methods: {self.methods}")
        
        # Binary target conversion (0/1) for algorithmic handling
        unique_classes = np.unique(y_train)
        class_map = {classname: idx for idx, classname in enumerate(unique_classes)}
        y_encoded = y_train.map(class_map)
        
        # Initialize an extraction master dataframe to store pure ranking metrics
        master_rankings = pd.DataFrame(index=X_train.columns)
        
        # Group observations by clinical binary target label for pure statistical tests
        group0 = X_train[y_encoded == 0]
        group1 = X_train[y_encoded == 1]

        # 1. Parametric Testing: Welch's T-Test
        if "t_test" in self.methods:
            logger.info("Calculating parametric Welch T-Test p-values...")
            t_stats, p_vals = stats.ttest_ind(group0, group1, equal_var=False, axis=0)
            master_rankings["t_test_p_value"] = p_vals
            master_rankings["t_test_score"] = -np.log10(p_vals + 1e-15)

        # 2. Non-Parametric Testing: Mann-Whitney U Test
        if "mann_whitney" in self.methods:
            logger.info("Calculating non-parametric Mann-Whitney U p-values...")
            mwu_p_vals = []
            for col in X_train.columns:
                _, p = stats.mannwhitneyu(group0[col], group1[col], alternative='two-sided')
                mwu_p_vals.append(p)
            master_rankings["mann_whitney_p_value"] = mwu_p_vals
            master_rankings["mann_whitney_score"] = -np.log10(np.array(mwu_p_vals) + 1e-15)

        # 3. Machine Learning Ensemble: Random Forest
        if "random_forest" in self.methods:
            logger.info("Training Random Forest Classifier for Gini importance extraction...")
            rf_params = self.config.get("random_forest", {})
            rf = RandomForestClassifier(
                n_estimators=rf_params.get("n_estimators", 500),
                max_depth=rf_params.get("max_depth", None),
                min_samples_leaf=rf_params.get("min_samples_leaf", 2),
                random_state=self.seed,
                n_jobs=-1
            )
            rf.fit(X_train, y_encoded)
            master_rankings["random_forest_score"] = rf.feature_importances_

        # 4. Machine Learning Ensemble: XGBoost Gradient Boosting
        if "xgboost" in self.methods:
            logger.info("Training XGBoost Classifier for gain-based metric extraction...")
            xgb_params = self.config.get("xgboost", {})
            xgb = XGBClassifier(
                n_estimators=xgb_params.get("n_estimators", 300),
                max_depth=xgb_params.get("max_depth", 4),
                learning_rate=xgb_params.get("learning_rate", 0.05),
                subsample=xgb_params.get("subsample", 0.8),
                colsample_bytree=xgb_params.get("colsample_bytree", 0.8),
                random_state=self.seed,
                n_jobs=-1,
                eval_metric="logloss"
            )
            xgb.fit(X_train, y_encoded)
            master_rankings["xgboost_score"] = xgb.feature_importances_

        # 5. Regularization: LASSO (L1-Penalized Logistic Regression)
        if "lasso" in self.methods:
            logger.info("Training scaled L1-Penalized Logistic Regression (LASSO)...")
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_train)
            
            lasso = LogisticRegression(
                penalty='l1',
                solver='liblinear',
                C=0.5, # Regularization strength
                random_state=self.seed
            )
            lasso.fit(X_scaled, y_encoded)
            master_rankings["lasso_score"] = np.abs(lasso.coef_[0])

        # Generate Consensus Scores via Fractional Percentile Ranking (Robust Scaling)
        logger.info("Fusing mathematical feature vectors into cross-method Consensus Scores...")
        score_cols = [c for c in master_rankings.columns if c.endswith("_score")]
        
        percentile_df = pd.DataFrame(index=master_rankings.index)
        for col in score_cols:
            percentile_df[col] = master_rankings[col].rank(pct=True)
            
        master_rankings["consensus_score"] = percentile_df.mean(axis=1)
        master_rankings = master_rankings.sort_values(by="consensus_score", ascending=False)
        
        self.ranked_features_df = master_rankings
        return master_rankings