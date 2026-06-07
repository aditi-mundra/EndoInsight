"""
src/explainability/shap_explainer.py
=====================================
SHAP-based explainability for the XGBoost and Random Forest biomarker models.

Provides:
  - Global SHAP summary (mean |SHAP| per feature)
  - Per-sample local SHAP values
  - SHAP dependence data for top features
  - Severity-stratified SHAP comparison
  - Plot-ready DataFrames for Plotly (no matplotlib dependency in this module)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.config_loader import load_config
from src.utils.helpers import timer
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class SHAPResult:
    """All SHAP outputs for one model."""

    model_name: str
    shap_values: np.ndarray           # shape: (n_samples, n_features)
    expected_value: float
    feature_names: List[str]
    sample_ids: List[str]

    # Derived summaries (populated by SHAPExplainer)
    global_importance: pd.DataFrame = field(default_factory=pd.DataFrame)
    # columns: feature, mean_abs_shap, mean_shap, std_shap, rank

    dependence_data: Dict[str, pd.DataFrame] = field(default_factory=dict)
    # {feature_name → DataFrame with columns [feature_value, shap_value, sample_id]}

    @property
    def shap_df(self) -> pd.DataFrame:
        """SHAP values as a DataFrame (samples × features)."""
        return pd.DataFrame(
            self.shap_values,
            index=self.sample_ids,
            columns=self.feature_names,
        )


# ── SHAP Explainer ────────────────────────────────────────────────────────────

class SHAPExplainer:
    """
    Compute SHAP explanations for a fitted tree-based model.

    Wraps ``shap.TreeExplainer`` and produces structured DataFrames rather
    than raw numpy arrays so downstream code (dashboard, reports) stays
    model-agnostic.

    Args:
        model: A fitted XGBoostClassifier or RandomForestClassifier.
        model_name: Human-readable label for this model.
        n_background: Number of samples used for background distribution
                      in TreeExplainer (0 = use all training data as
                      interventional baseline).
        config_path: Optional path to config.yaml.
    """

    def __init__(
        self,
        model,
        model_name: str = "model",
        n_background: int = 100,
        config_path: Optional[str] = None,
    ) -> None:
        try:
            import shap
            self._shap = shap
        except ImportError as exc:
            raise ImportError("shap is required: pip install shap") from exc

        self.model = model
        self.model_name = model_name
        self.n_background = n_background
        self.cfg = load_config(config_path)
        self._explainer = None
        self._result: Optional[SHAPResult] = None

    # ── Public API ─────────────────────────────────────────────────────────────

    def explain(
        self,
        X: pd.DataFrame,
        background: Optional[pd.DataFrame] = None,
        n_top_dependence: int = 15,
    ) -> SHAPResult:
        """
        Compute SHAP values for all samples in X.

        Args:
            X: Samples × features matrix (same feature space as training).
            background: Optional background dataset for TreeExplainer.  If
                        None, ``n_background`` samples are sampled from X.
            n_top_dependence: Number of top features for which dependence
                              data is pre-computed.

        Returns:
            Populated :class:`SHAPResult`.
        """
        if background is None:
            n_bg = min(self.n_background, len(X))
            bg_idx = np.random.choice(len(X), n_bg, replace=False)
            background = X.iloc[bg_idx]

        with timer(f"SHAP explain [{self.model_name}]"):
            self._explainer = self._shap.TreeExplainer(
                self.model,
                data=background,
                feature_perturbation="interventional",
            )
            raw = self._explainer.shap_values(X.values)

        # Handle all tree-model SHAP output shapes:
        # - XGBoost binary: 2D (n_samples, n_features)
        # - RF binary (sklearn): 3D (n_samples, n_features, n_classes) OR list of 2D
        if isinstance(raw, list):
            shap_vals = raw[1]          # list[class_0_array, class_1_array]
        elif raw.ndim == 3:
            shap_vals = raw[:, :, 1]    # (n_samples, n_features, 2) → class 1
        else:
            shap_vals = raw             # already (n_samples, n_features)

        expected = (
            float(self._explainer.expected_value[1])
            if isinstance(self._explainer.expected_value, (list, np.ndarray))
            else float(self._explainer.expected_value)
        )

        result = SHAPResult(
            model_name=self.model_name,
            shap_values=shap_vals,
            expected_value=expected,
            feature_names=X.columns.tolist(),
            sample_ids=X.index.tolist(),
        )

        result.global_importance = self._compute_global_importance(shap_vals, X.columns)
        result.dependence_data   = self._compute_dependence_data(
            shap_vals, X, n_top=n_top_dependence
        )

        self._result = result
        logger.info(
            "SHAP explain done | model=%s | samples=%d | top5=%s",
            self.model_name,
            len(X),
            result.global_importance.head(5)["feature"].tolist(),
        )
        return result

    def explain_sample(self, sample: pd.Series) -> pd.Series:
        """
        Return SHAP values for a single sample.

        Args:
            sample: A Series with the same index as training features.

        Returns:
            Series of SHAP values indexed by feature name.
        """
        if self._explainer is None:
            raise RuntimeError("Call explain() before explain_sample().")
        raw = self._explainer.shap_values(sample.values.reshape(1, -1))
        # Mirror the same 3-way dispatch used in explain()
        if isinstance(raw, list):
            vals = raw[1][0]        # sklearn RF: list[class0, class1], each (1, n_feat)
        elif raw.ndim == 3:
            vals = raw[0, :, 1]     # newer sklearn RF: (1, n_feat, n_classes)
        else:
            vals = raw[0]           # XGBoost / other: (1, n_feat)
        return pd.Series(vals, index=sample.index)

    # ── Severity-stratified SHAP ─────────────────────────────────────────────

    def stratified_shap_comparison(
        self,
        X: pd.DataFrame,
        metadata: pd.DataFrame,
        severity_col: str = "severity",
        groups: Optional[List[str]] = None,
        n_top: int = 20,
    ) -> pd.DataFrame:
        """
        Compare mean |SHAP| values across severity groups.

        Args:
            X: Samples × features.
            metadata: Must contain ``severity_col``.
            severity_col: Column in metadata containing severity labels.
            groups: Severity groups to compare.  Defaults to Minimal/Mild
                    and Moderate/Severe.
            n_top: Number of top features from global importance to compare.

        Returns:
            DataFrame with features as rows and groups as columns (mean |SHAP|).
        """
        if self._result is None:
            raise RuntimeError("Call explain() before stratified_shap_comparison().")

        groups = groups or ["Minimal/Mild", "Moderate/Severe"]
        shap_df = self._result.shap_df

        # Restrict to features in global top-N
        top_features = self._result.global_importance.head(n_top)["feature"].tolist()
        shap_top = shap_df[top_features]

        rows = []
        for grp in groups:
            mask = metadata.loc[shap_df.index, severity_col] == grp
            grp_abs = shap_top.loc[mask].abs().mean()
            grp_abs.name = grp
            rows.append(grp_abs)

        comparison = pd.DataFrame(rows).T
        comparison.index.name = "feature"
        logger.info("Stratified SHAP comparison: groups=%s | features=%d", groups, n_top)
        return comparison

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _compute_global_importance(
        shap_vals: np.ndarray,
        feature_names: pd.Index,
    ) -> pd.DataFrame:
        """Compute mean |SHAP|, mean SHAP, std SHAP per feature."""
        mean_abs = np.abs(shap_vals).mean(axis=0)
        mean_raw = shap_vals.mean(axis=0)
        std_raw  = shap_vals.std(axis=0)

        df = pd.DataFrame({
            "feature":       feature_names,
            "mean_abs_shap": mean_abs,
            "mean_shap":     mean_raw,
            "std_shap":      std_raw,
        })
        df = df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        df["rank"] = df.index + 1
        return df

    @staticmethod
    def _compute_dependence_data(
        shap_vals: np.ndarray,
        X: pd.DataFrame,
        n_top: int = 15,
    ) -> Dict[str, pd.DataFrame]:
        """
        For each of the top-N features, build a DataFrame pairing
        feature values with SHAP values (for dependence scatter plots).
        """
        mean_abs = np.abs(shap_vals).mean(axis=0)
        top_idx  = np.argsort(mean_abs)[::-1][:n_top]

        dep: Dict[str, pd.DataFrame] = {}
        for i in top_idx:
            feat = X.columns[i]
            dep[feat] = pd.DataFrame({
                "sample_id":     X.index,
                "feature_value": X.iloc[:, i].values,
                "shap_value":    shap_vals[:, i],
            })
        return dep


# ── Batch explainer for multiple models ──────────────────────────────────────

class MultiModelSHAPExplainer:
    """
    Run SHAPExplainer on multiple fitted models and aggregate results.

    Args:
        models: Dict of ``{name: fitted_model}``.
        config_path: Optional config path.
    """

    def __init__(
        self,
        models: Dict,
        config_path: Optional[str] = None,
    ) -> None:
        self.models = models
        self.cfg = load_config(config_path)
        self._results: Dict[str, SHAPResult] = {}

    def explain_all(
        self,
        X: pd.DataFrame,
        background: Optional[pd.DataFrame] = None,
    ) -> Dict[str, SHAPResult]:
        """Compute SHAP for every model in ``self.models``."""
        n_bg = self.cfg.shap.n_background_samples
        for name, model in self.models.items():
            explainer = SHAPExplainer(
                model, model_name=name, n_background=n_bg
            )
            self._results[name] = explainer.explain(X, background=background)
        logger.info("MultiModelSHAP done | models=%s", list(self._results))
        return self._results

    def combined_global_importance(self, n_top: int = 50) -> pd.DataFrame:
        """
        Average mean |SHAP| across all models for each feature.

        Returns:
            DataFrame with columns ``feature``, ``mean_abs_shap_avg``,
            one column per model's ``mean_abs_shap``, and ``consensus_rank``.
        """
        if not self._results:
            raise RuntimeError("Call explain_all() first.")

        series_list = []
        for name, res in self._results.items():
            g = res.global_importance.set_index("feature")["mean_abs_shap"].rename(name)
            series_list.append(g)

        # Concat as columns — all series share the same feature index
        df = pd.concat(series_list, axis=1)
        df["mean_abs_shap_avg"] = df.mean(axis=1)
        df = df.sort_values("mean_abs_shap_avg", ascending=False).head(n_top)
        df.index.name = "feature"
        df = df.reset_index()
        df["consensus_rank"] = df.index + 1
        return df


# ── Bridge Interface for main.py Orchestration ─────────────────────────────

class BioSHAPExplainer:
    """
    Pipeline integration class matching main.py requirements.
    Trains underlying baseline tree assemblies and uses the native SHAPExplainer
    to generate data-frame matrix representations.
    """
    def __init__(self, config: dict) -> None:
        self.config = config

    def fit_explain(self, X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame) -> dict[str, pd.DataFrame]:
        from sklearn.ensemble import RandomForestClassifier

        logger.info("BioSHAPExplainer: Initializing tree baseline estimation...")
        # Fits a robust tree ensemble to act as the primary estimator for TreeSHAP tracking
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Instantiate native pipeline SHAP architecture seamlessly
        explainer = SHAPExplainer(model=model, model_name="RandomForest_Ensemble")

        logger.info("BioSHAPExplainer: Processing training attribution structures...")
        train_result = explainer.explain(X_train)

        logger.info("BioSHAPExplainer: Processing validation out-of-sample structures...")
        test_result = explainer.explain(X_test)

        # Return extracted matrix representations matching the expected keys in main.py
        return {
            "values_train": train_result.shap_df,
            "values_test": test_result.shap_df
        }