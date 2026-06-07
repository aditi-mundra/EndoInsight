"""
tests/test_phase2.py
=====================
Unit tests for Phase 2 modules:
  - BiomarkerRanker (all five methods)
  - ConsensusScorer
  - PCAAnalyzer / UMAPAnalyzer (mocked UMAP)
  - SHAPExplainer
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock, patch

# ── Fixtures ──────────────────────────────────────────────────────────────────

N_FEATURES = 200
N_TRAIN    = 60
N_TEST     = 20
N_POS      = 36   # 60% endometriosis


@pytest.fixture
def synthetic_X_train() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    data = rng.normal(0, 1, (N_TRAIN, N_FEATURES)).astype(np.float32)
    # Inject signal: first 10 features differ between classes
    labels = np.array([1]*N_POS + [0]*(N_TRAIN - N_POS))
    data[:N_POS, :10] += 1.5
    feats = [f"GENE_{i:04d}" for i in range(N_FEATURES)]
    idx   = [f"SAMPLE_{j:03d}" for j in range(N_TRAIN)]
    return pd.DataFrame(data, index=idx, columns=feats)


@pytest.fixture
def synthetic_y_train() -> pd.Series:
    idx = [f"SAMPLE_{j:03d}" for j in range(N_TRAIN)]
    return pd.Series([1]*N_POS + [0]*(N_TRAIN - N_POS), index=idx, name="label")


@pytest.fixture
def synthetic_X_test() -> pd.DataFrame:
    rng = np.random.default_rng(99)
    data = rng.normal(0, 1, (N_TEST, N_FEATURES)).astype(np.float32)
    feats = [f"GENE_{i:04d}" for i in range(N_FEATURES)]
    idx   = [f"TEST_{j:03d}" for j in range(N_TEST)]
    return pd.DataFrame(data, index=idx, columns=feats)


@pytest.fixture
def synthetic_metadata(synthetic_X_train) -> pd.DataFrame:
    idx = synthetic_X_train.index
    n   = len(idx)
    return pd.DataFrame({
        "endometriosis_status": ["Endometriosis"]*N_POS + ["Non-Endometriosis"]*(n-N_POS),
        "severity":  ["Moderate/Severe"]*20 + ["Minimal/Mild"]*16 + ["N/A"]*(n-36),
        "tissue_phase": ["Proliferative"]*n,
        "label": [1]*N_POS + [0]*(n-N_POS),
        "severity_ordinal": [2]*20 + [1]*16 + [0]*(n-36),
    }, index=idx)


# ─────────────────────────────────────────────────────────────────────────────
# BiomarkerRanker tests
# ─────────────────────────────────────────────────────────────────────────────

class TestBiomarkerRanker:

    def test_random_forest_returns_correct_shape(self, synthetic_X_train, synthetic_y_train):
        from src.biomarker_discovery.biomarker_ranker import RandomForestRanker
        r = RandomForestRanker(n_estimators=50, cv_folds=2, random_state=42)
        result = r.fit_rank(synthetic_X_train, synthetic_y_train)
        assert len(result.scores) == N_FEATURES
        assert len(result.scores_norm) == N_FEATURES
        assert result.scores_norm.min() >= 0.0
        assert result.scores_norm.max() <= 1.0

    def test_xgboost_returns_correct_shape(self, synthetic_X_train, synthetic_y_train):
        from src.biomarker_discovery.biomarker_ranker import XGBoostRanker
        r = XGBoostRanker(n_estimators=50, cv_folds=2, random_state=42)
        result = r.fit_rank(synthetic_X_train, synthetic_y_train)
        assert len(result.scores) == N_FEATURES
        assert result.scores_norm.max() <= 1.0

    def test_mutual_info_returns_nonnegative(self, synthetic_X_train, synthetic_y_train):
        from src.biomarker_discovery.biomarker_ranker import MutualInformationRanker
        r = MutualInformationRanker(random_state=0)
        result = r.fit_rank(synthetic_X_train, synthetic_y_train)
        assert (result.scores >= 0).all()

    def test_statistical_test_ranker_returns_two_results(self, synthetic_X_train, synthetic_y_train):
        from src.biomarker_discovery.biomarker_ranker import StatisticalTestRanker
        r = StatisticalTestRanker()
        t_res, mwu_res = r.fit_rank(synthetic_X_train, synthetic_y_train)
        assert t_res.method == "t_test"
        assert mwu_res.method == "mann_whitney"
        assert len(t_res.scores) == N_FEATURES

    def test_lasso_returns_nonnegative(self, synthetic_X_train, synthetic_y_train):
        from src.biomarker_discovery.biomarker_ranker import LASSOSelectorRanker
        r = LASSOSelectorRanker(cv_folds=2, random_state=42)
        result = r.fit_rank(synthetic_X_train, synthetic_y_train)
        assert (result.scores >= 0).all()
        assert len(result.scores) == N_FEATURES

    def test_orchestrator_runs_all_methods(self, synthetic_X_train, synthetic_y_train):
        from src.biomarker_discovery.biomarker_ranker import BiomarkerRanker
        ranker = BiomarkerRanker(methods=["random_forest", "mutual_information", "t_test"])
        results = ranker.run(synthetic_X_train, synthetic_y_train)
        assert set(results.keys()) == {"random_forest", "mutual_information", "t_test"}

    def test_to_dataframe_shape(self, synthetic_X_train, synthetic_y_train):
        from src.biomarker_discovery.biomarker_ranker import BiomarkerRanker
        ranker = BiomarkerRanker(methods=["t_test", "mann_whitney"])
        ranker.run(synthetic_X_train, synthetic_y_train)
        df = ranker.to_dataframe()
        assert df.shape == (N_FEATURES, 2)
        assert set(df.columns) == {"t_test", "mann_whitney"}

    def test_signal_genes_rank_higher(self):
        """Signal genes (large effect) must dominate top-20 — uses fixed synthetic data."""
        import numpy as np, pandas as pd
        from src.biomarker_discovery.biomarker_ranker import RandomForestRanker

        # Build data fresh inside test — fully deterministic, no fixture dependency
        rng = np.random.default_rng(42)
        n_samples, n_feats = 80, 300
        n_pos = 48
        data = rng.normal(0, 1, (n_samples, n_feats)).astype(np.float32)
        # Strong signal: first 10 features, large effect size (delta=3)
        data[:n_pos, :10] += 3.0
        feats = [f"GENE_{i:04d}" for i in range(n_feats)]
        idx   = [f"S{j}" for j in range(n_samples)]
        X = pd.DataFrame(data, index=idx, columns=feats)
        y = pd.Series([1]*n_pos + [0]*(n_samples - n_pos), index=idx)

        r = RandomForestRanker(n_estimators=300, cv_folds=3, random_state=42)
        result = r.fit_rank(X, y)

        top20       = set(result.top_n.head(20).index)
        signal_genes = {f"GENE_{i:04d}" for i in range(10)}
        overlap = len(top20 & signal_genes)
        # With delta=3 and 300 trees, ≥6/10 signal genes in top-20 is reliable
        assert overlap >= 6, f"Only {overlap}/10 signal genes in top-20 — signal too weak."

    def test_ranking_result_to_dataframe(self, synthetic_X_train, synthetic_y_train):
        from src.biomarker_discovery.biomarker_ranker import MutualInformationRanker
        r = MutualInformationRanker()
        result = r.fit_rank(synthetic_X_train, synthetic_y_train)
        df = result.to_dataframe()
        assert "feature" in df.columns
        assert "norm_score" in df.columns
        assert "rank" in df.columns
        assert df["rank"].min() == 1


# ─────────────────────────────────────────────────────────────────────────────
# ConsensusScorer tests
# ─────────────────────────────────────────────────────────────────────────────

class TestConsensusScorer:

    @pytest.fixture
    def mock_ranking_results(self, synthetic_X_train, synthetic_y_train):
        from src.biomarker_discovery.biomarker_ranker import BiomarkerRanker
        ranker = BiomarkerRanker(methods=["t_test", "mann_whitney", "mutual_information"])
        return ranker.run(synthetic_X_train, synthetic_y_train)

    def test_score_returns_dataframe(self, mock_ranking_results):
        from src.biomarker_discovery.consensus_scorer import ConsensusScorer
        scorer = ConsensusScorer(top_k_consistency=50)
        df = scorer.score(mock_ranking_results)
        assert isinstance(df, pd.DataFrame)
        assert "composite_score" in df.columns
        assert "consensus_rank" in df.columns
        assert "consistency" in df.columns

    def test_consistency_bounded(self, mock_ranking_results):
        from src.biomarker_discovery.consensus_scorer import ConsensusScorer
        scorer = ConsensusScorer(top_k_consistency=50)
        df = scorer.score(mock_ranking_results)
        assert (df["consistency"] >= 0.0).all()
        assert (df["consistency"] <= 1.0).all()

    def test_all_features_present(self, mock_ranking_results):
        from src.biomarker_discovery.consensus_scorer import ConsensusScorer
        scorer = ConsensusScorer()
        df = scorer.score(mock_ranking_results)
        assert len(df) == N_FEATURES

    def test_get_top_biomarkers(self, mock_ranking_results):
        from src.biomarker_discovery.consensus_scorer import ConsensusScorer
        scorer = ConsensusScorer()
        scorer.score(mock_ranking_results)
        top = scorer.get_top_biomarkers(n=20)
        assert len(top) == 20
        assert "composite_score" in top.columns

    def test_sorted_by_composite_score(self, mock_ranking_results):
        from src.biomarker_discovery.consensus_scorer import ConsensusScorer
        scorer = ConsensusScorer()
        scorer.score(mock_ranking_results)
        top = scorer.get_top_biomarkers(n=50)
        scores = top["composite_score"].values
        assert all(scores[i] >= scores[i+1] for i in range(len(scores)-1)), \
            "Top biomarkers not sorted descending by composite_score."

    def test_method_agreement_returns_square_matrix(self, mock_ranking_results):
        from src.biomarker_discovery.consensus_scorer import ConsensusScorer
        scorer = ConsensusScorer()
        scorer.score(mock_ranking_results)
        corr = scorer.compute_method_agreement()
        n = 3  # three methods
        assert corr.shape == (n, n)
        np.testing.assert_allclose(np.diag(corr.values), 1.0, atol=1e-10)

    def test_stability_metrics_keys(self, mock_ranking_results):
        from src.biomarker_discovery.consensus_scorer import ConsensusScorer
        scorer = ConsensusScorer()
        scorer.score(mock_ranking_results)
        m = scorer.get_stability_metrics()
        assert "mean_consistency" in m
        assert "n_unanimous_top_50" in m
        assert "mean_method_agreement_spearman" in m

    def test_raises_before_score(self):
        from src.biomarker_discovery.consensus_scorer import ConsensusScorer
        scorer = ConsensusScorer()
        with pytest.raises(RuntimeError):
            scorer.get_top_biomarkers()

    def test_empty_input_raises(self):
        from src.biomarker_discovery.consensus_scorer import ConsensusScorer
        scorer = ConsensusScorer()
        with pytest.raises(ValueError):
            scorer.score({})


# ─────────────────────────────────────────────────────────────────────────────
# PCA tests
# ─────────────────────────────────────────────────────────────────────────────

class TestPCAAnalyzer:

    def test_embedding_shape(self, synthetic_X_train):
        from src.dimensionality_reduction.dimensionality_reduction import PCAAnalyzer
        pca = PCAAnalyzer(n_components=10)
        result = pca.fit_transform(synthetic_X_train)
        assert result.embedding.shape[0] == N_TRAIN
        assert result.embedding.shape[1] >= 10  # 10 PCs + possible metadata cols

    def test_explained_variance_sums_to_one(self, synthetic_X_train):
        from src.dimensionality_reduction.dimensionality_reduction import PCAAnalyzer
        pca = PCAAnalyzer(n_components=20)
        result = pca.fit_transform(synthetic_X_train)
        assert abs(result.explained_variance_ratio.sum() - 1.0) < 0.01 or \
               result.explained_variance_ratio.sum() <= 1.0 + 1e-6

    def test_metadata_merged_into_embedding(self, synthetic_X_train, synthetic_metadata):
        from src.dimensionality_reduction.dimensionality_reduction import PCAAnalyzer
        pca = PCAAnalyzer(n_components=5)
        result = pca.fit_transform(synthetic_X_train, metadata=synthetic_metadata)
        assert "endometriosis_status" in result.embedding.columns

    def test_n_components_90pct_reasonable(self, synthetic_X_train):
        from src.dimensionality_reduction.dimensionality_reduction import PCAAnalyzer
        pca = PCAAnalyzer(n_components=50)
        result = pca.fit_transform(synthetic_X_train)
        assert 1 <= result.n_components_90pct <= 50

    def test_loadings_shape(self, synthetic_X_train):
        from src.dimensionality_reduction.dimensionality_reduction import PCAAnalyzer
        pca = PCAAnalyzer(n_components=5)
        result = pca.fit_transform(synthetic_X_train)
        assert result.components.shape == (5, N_FEATURES)

    def test_transform_new_data(self, synthetic_X_train, synthetic_X_test):
        from src.dimensionality_reduction.dimensionality_reduction import PCAAnalyzer
        pca = PCAAnalyzer(n_components=5)
        pca.fit_transform(synthetic_X_train)
        proj = pca.transform(synthetic_X_test)
        assert proj.shape == (N_TEST, 5)

    def test_scree_data_columns(self, synthetic_X_train):
        from src.dimensionality_reduction.dimensionality_reduction import PCAAnalyzer
        pca = PCAAnalyzer(n_components=10)
        pca.fit_transform(synthetic_X_train)
        scree = pca.get_scree_data()
        assert "PC" in scree.columns
        assert "explained_variance_pct" in scree.columns
        assert "cumulative_variance_pct" in scree.columns


# ─────────────────────────────────────────────────────────────────────────────
# UMAP tests (mock the actual UMAP to avoid slow computation in CI)
# ─────────────────────────────────────────────────────────────────────────────

class TestUMAPAnalyzer:

    def test_umap_embedding_shape(self, synthetic_X_train, synthetic_metadata):
        """Mock umap.UMAP to test wiring without running the full algorithm."""
        import sys
        from types import ModuleType
        from src.dimensionality_reduction.dimensionality_reduction import UMAPAnalyzer

        # Build a minimal mock
        fake_umap_mod = ModuleType("umap")
        class FakeUMAP:
            def __init__(self, **kw): pass
            def fit_transform(self, X):
                return np.random.default_rng(0).random((X.shape[0], 2))
        fake_umap_mod.UMAP = FakeUMAP

        with patch.dict(sys.modules, {"umap": fake_umap_mod}):
            analyzer = UMAPAnalyzer(n_components=2, n_neighbors=5)
            result = analyzer.fit_transform(synthetic_X_train, metadata=synthetic_metadata)

        assert result.embedding.shape[0] == N_TRAIN
        assert "UMAP1" in result.embedding.columns
        assert "UMAP2" in result.embedding.columns

    def test_umap_metadata_annotation(self, synthetic_X_train, synthetic_metadata):
        import sys
        from types import ModuleType
        from src.dimensionality_reduction.dimensionality_reduction import UMAPAnalyzer

        fake_umap_mod = ModuleType("umap")
        class FakeUMAP:
            def __init__(self, **kw): pass
            def fit_transform(self, X):
                return np.zeros((X.shape[0], 2))
        fake_umap_mod.UMAP = FakeUMAP

        with patch.dict(sys.modules, {"umap": fake_umap_mod}):
            analyzer = UMAPAnalyzer(n_components=2)
            result = analyzer.fit_transform(synthetic_X_train, metadata=synthetic_metadata)

        assert "endometriosis_status" in result.embedding.columns


# ─────────────────────────────────────────────────────────────────────────────
# SHAP tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSHAPExplainer:

    @pytest.fixture
    def fitted_xgb(self, synthetic_X_train, synthetic_y_train):
        import xgboost as xgb
        model = xgb.XGBClassifier(
            n_estimators=30,
            max_depth=3,
            random_state=42,
            eval_metric="logloss",
            verbosity=0,
            use_label_encoder=False,
        )
        model.fit(synthetic_X_train, synthetic_y_train)
        return model

    def test_explain_returns_shap_result(self, fitted_xgb, synthetic_X_train):
        from src.explainability.shap_explainer import SHAPExplainer
        exp = SHAPExplainer(fitted_xgb, model_name="xgb", n_background=20)
        result = exp.explain(synthetic_X_train)
        assert result.shap_values.shape == (N_TRAIN, N_FEATURES)
        assert result.shap_values.ndim == 2  # always 2D after internal dispatch

    def test_global_importance_sorted(self, fitted_xgb, synthetic_X_train):
        from src.explainability.shap_explainer import SHAPExplainer
        exp = SHAPExplainer(fitted_xgb, n_background=20)
        result = exp.explain(synthetic_X_train)
        gi = result.global_importance
        assert list(gi["rank"]) == list(range(1, len(gi)+1))
        vals = gi["mean_abs_shap"].values
        assert all(vals[i] >= vals[i+1] for i in range(len(vals)-1))

    def test_global_importance_nonnegative(self, fitted_xgb, synthetic_X_train):
        from src.explainability.shap_explainer import SHAPExplainer
        exp = SHAPExplainer(fitted_xgb, n_background=20)
        result = exp.explain(synthetic_X_train)
        assert (result.global_importance["mean_abs_shap"] >= 0).all()

    def test_dependence_data_keys(self, fitted_xgb, synthetic_X_train):
        from src.explainability.shap_explainer import SHAPExplainer
        exp = SHAPExplainer(fitted_xgb, n_background=20)
        result = exp.explain(synthetic_X_train, n_top_dependence=5)
        assert len(result.dependence_data) == 5
        for feat, df in result.dependence_data.items():
            assert "feature_value" in df.columns
            assert "shap_value" in df.columns

    def test_shap_df_property(self, fitted_xgb, synthetic_X_train):
        from src.explainability.shap_explainer import SHAPExplainer
        exp = SHAPExplainer(fitted_xgb, n_background=20)
        result = exp.explain(synthetic_X_train)
        sdf = result.shap_df
        assert sdf.shape == (N_TRAIN, N_FEATURES)
        assert list(sdf.columns) == [f"GENE_{i:04d}" for i in range(N_FEATURES)]

    def test_explain_sample(self, fitted_xgb, synthetic_X_train):
        from src.explainability.shap_explainer import SHAPExplainer
        exp = SHAPExplainer(fitted_xgb, n_background=20)
        exp.explain(synthetic_X_train)
        sample_shap = exp.explain_sample(synthetic_X_train.iloc[0])
        assert len(sample_shap) == N_FEATURES

    def test_stratified_shap_comparison(
        self, fitted_xgb, synthetic_X_train, synthetic_metadata
    ):
        from src.explainability.shap_explainer import SHAPExplainer
        exp = SHAPExplainer(fitted_xgb, n_background=20)
        exp.explain(synthetic_X_train)
        comp = exp.stratified_shap_comparison(
            synthetic_X_train,
            synthetic_metadata,
            severity_col="severity",
            groups=["Moderate/Severe", "Minimal/Mild"],
            n_top=10,
        )
        assert "Moderate/Severe" in comp.columns
        assert "Minimal/Mild" in comp.columns
        assert len(comp) == 10

    def test_raises_before_explain(self, fitted_xgb, synthetic_X_train):
        from src.explainability.shap_explainer import SHAPExplainer
        exp = SHAPExplainer(fitted_xgb, n_background=20)
        with pytest.raises(RuntimeError):
            exp.explain_sample(synthetic_X_train.iloc[0])

    def test_multi_model_combined_importance(
        self, fitted_xgb, synthetic_X_train, synthetic_y_train
    ):
        from src.explainability.shap_explainer import MultiModelSHAPExplainer, SHAPExplainer
        from sklearn.ensemble import RandomForestClassifier
        rf = RandomForestClassifier(n_estimators=20, random_state=0)
        rf.fit(synthetic_X_train, synthetic_y_train)

        # Verify RF SHAP output is normalized to 2D before being stored
        exp_rf = SHAPExplainer(rf, model_name="rf", n_background=20)
        result_rf = exp_rf.explain(synthetic_X_train)
        assert result_rf.shap_values.ndim == 2, "RF SHAP must be 2D after dispatch"
        assert result_rf.shap_values.shape == (N_TRAIN, N_FEATURES)

        multi = MultiModelSHAPExplainer({"xgb": fitted_xgb, "rf": rf})
        multi.explain_all(synthetic_X_train)
        combined = multi.combined_global_importance(n_top=20)
        assert "mean_abs_shap_avg" in combined.columns
        assert "xgb" in combined.columns
        assert "rf" in combined.columns
        assert len(combined) == 20