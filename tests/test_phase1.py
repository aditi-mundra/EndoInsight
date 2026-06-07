"""
tests/test_phase1.py
=====================
Unit and integration tests for Phase 1 (data loading, validation, preprocessing).

Tests use synthetic mini-datasets to avoid dependency on the full 93 MB file
during CI.  Tests that require the real data are marked with
``@pytest.mark.integration`` and skipped unless ``RUN_INTEGRATION=1`` is set.
"""

from __future__ import annotations

import os
import pytest
import numpy as np
import pandas as pd

# ── Test fixtures ─────────────────────────────────────────────────────────────

N_PROBES   = 500
N_SAMPLES  = 30
N_ENDO     = 18   # ~60% endometriosis
N_NON_ENDO = 12


@pytest.fixture
def synthetic_expression() -> pd.DataFrame:
    """Synthetic probes × samples expression matrix (float32, log2 scale)."""
    rng = np.random.default_rng(42)
    probe_ids = [f"probe_{i:04d}_at" for i in range(N_PROBES)]
    sample_ids = [f"GSM_TEST_{j:03d}" for j in range(N_SAMPLES)]
    data = rng.uniform(3.0, 14.0, size=(N_PROBES, N_SAMPLES)).astype(np.float32)
    return pd.DataFrame(data, index=probe_ids, columns=sample_ids)


@pytest.fixture
def synthetic_metadata() -> pd.DataFrame:
    """Synthetic clinical metadata aligned to synthetic_expression."""
    sample_ids = [f"GSM_TEST_{j:03d}" for j in range(N_SAMPLES)]
    status = (
        ["Endometriosis"] * N_ENDO
        + ["Non-Endometriosis"] * N_NON_ENDO
    )
    severity = (
        ["Moderate/Severe"] * 10
        + ["Minimal/Mild"] * 8
        + ["N/A"] * N_NON_ENDO
    )
    tissue = ["Proliferative Endometrial tissue"] * N_SAMPLES

    df = pd.DataFrame({
        "endometriosis_status": status,
        "severity": severity,
        "tissue_phase": tissue,
        "source_name": [f"Source_{s}" for s in status],
        "pelvic_pathology": ["Unknown"] * N_SAMPLES,
        "label": [1 if s == "Endometriosis" else 0 for s in status],
        "severity_ordinal": [2] * 10 + [1] * 8 + [0] * N_NON_ENDO,
    }, index=sample_ids)
    df.index.name = "gsm_id"
    return df


# ── Config loader tests ────────────────────────────────────────────────────────

class TestConfigLoader:
    def test_dotdict_access(self):
        from src.utils.config_loader import DotDict
        d = DotDict({"a": 1, "b": {"c": 2}})
        assert d.a == 1
        assert d.b.c == 2

    def test_dotdict_keyerror(self):
        from src.utils.config_loader import DotDict
        d = DotDict({"x": 1})
        with pytest.raises(AttributeError):
            _ = d.nonexistent


# ── Helper tests ──────────────────────────────────────────────────────────────

class TestHelpers:
    def test_set_global_seed(self):
        from src.utils.helpers import set_global_seed
        set_global_seed(99)
        a = np.random.rand()
        set_global_seed(99)
        b = np.random.rand()
        assert a == b, "Same seed should produce same random values."

    def test_ensure_dir(self, tmp_path):
        from src.utils.helpers import ensure_dir
        target = tmp_path / "nested" / "deep" / "dir"
        result = ensure_dir(target)
        assert result.exists()
        assert result.is_dir()

    def test_save_and_load_parquet(self, tmp_path):
        from src.utils.helpers import save_dataframe, load_dataframe
        df = pd.DataFrame({"a": [1, 2, 3], "b": [4.0, 5.0, 6.0]})
        path = tmp_path / "test.parquet"
        save_dataframe(df, path, fmt="parquet")
        loaded = load_dataframe(path, fmt="parquet")
        pd.testing.assert_frame_equal(df, loaded)

    def test_save_and_load_csv(self, tmp_path):
        from src.utils.helpers import save_dataframe, load_dataframe
        df = pd.DataFrame({"x": [10, 20], "y": [30, 40]})
        path = tmp_path / "test.csv"
        save_dataframe(df, path, fmt="csv")
        loaded = load_dataframe(path, fmt="csv")
        pd.testing.assert_frame_equal(df, loaded)

    def test_timer(self, capsys):
        from src.utils.helpers import timer
        import time
        with timer("unit_test_block"):
            time.sleep(0.01)
        # Just check it doesn't raise

    def test_check_dataframe_valid(self):
        from src.utils.helpers import check_dataframe
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        check_dataframe(df, "test", require_columns=["a", "b"])  # should not raise

    def test_check_dataframe_missing_col(self):
        from src.utils.helpers import check_dataframe
        df = pd.DataFrame({"a": [1, 2]})
        with pytest.raises(ValueError, match="missing columns"):
            check_dataframe(df, "test", require_columns=["a", "b"])

    def test_memory_usage(self, synthetic_expression):
        from src.utils.helpers import memory_usage_mb
        mb = memory_usage_mb(synthetic_expression)
        assert mb > 0.0
        assert mb < 100.0  # should be tiny for synthetic data


# ── Dataset validation tests ──────────────────────────────────────────────────

class TestDatasetValidator:
    def test_passes_clean_data(self, synthetic_expression, synthetic_metadata):
        from src.data.dataset_validator import validate_dataset
        report = validate_dataset(synthetic_expression, synthetic_metadata)
        assert report.passed
        assert len(report.errors) == 0

    def test_detects_missing_label_column(self, synthetic_expression, synthetic_metadata):
        from src.data.dataset_validator import validate_dataset
        bad_meta = synthetic_metadata.drop(columns=["label"])
        report = validate_dataset(synthetic_expression, bad_meta)
        assert not report.passed
        assert any("label" in e for e in report.errors)

    def test_detects_sample_misalignment(self, synthetic_expression, synthetic_metadata):
        from src.data.dataset_validator import validate_dataset
        # Add an extra sample to expression that is not in metadata
        extra = synthetic_expression.copy()
        extra["ORPHAN_SAMPLE"] = 5.0
        report = validate_dataset(extra, synthetic_metadata)
        # Should warn but not fail hard
        assert any("ORPHAN_SAMPLE" in w or "lack metadata" in w for w in report.warnings)

    def test_detects_duplicate_samples(self, synthetic_expression, synthetic_metadata):
        from src.data.dataset_validator import validate_dataset
        dup_expr = pd.concat(
            [synthetic_expression, synthetic_expression.iloc[:, :1].rename(
                columns={synthetic_expression.columns[0]: synthetic_expression.columns[1]}
            )],
            axis=1,
        )
        report = validate_dataset(dup_expr, synthetic_metadata)
        assert any("duplicate" in e.lower() for e in report.errors)

    def test_label_integrity(self, synthetic_expression, synthetic_metadata):
        from src.data.dataset_validator import validate_dataset
        # Flip one label to create mismatch
        bad_meta = synthetic_metadata.copy()
        bad_meta.loc[bad_meta.index[0], "label"] = (
            1 - bad_meta.loc[bad_meta.index[0], "label"]
        )
        report = validate_dataset(synthetic_expression, bad_meta)
        assert not report.passed
        assert any("inconsistent" in e.lower() for e in report.errors)

    def test_strict_mode_raises(self, synthetic_expression, synthetic_metadata):
        from src.data.dataset_validator import validate_dataset
        bad_meta = synthetic_metadata.drop(columns=["label"])
        with pytest.raises(ValueError, match="validation failed"):
            validate_dataset(synthetic_expression, bad_meta, strict=True)

    def test_stats_populated(self, synthetic_expression, synthetic_metadata):
        from src.data.dataset_validator import validate_dataset
        report = validate_dataset(synthetic_expression, synthetic_metadata)
        assert "n_probes" in report.stats
        assert report.stats["n_probes"] == N_PROBES
        assert report.stats["n_samples"] == N_SAMPLES


# ── Preprocessor tests ────────────────────────────────────────────────────────

class TestExpressionPreprocessor:
    def test_pipeline_runs(self, synthetic_expression, synthetic_metadata):
        from src.preprocessing.expression_preprocessor import ExpressionPreprocessor
        pp = ExpressionPreprocessor()
        splits = pp.run_full_pipeline(synthetic_expression, synthetic_metadata)
        assert "X_train" in splits
        assert "X_test" in splits
        assert "y_train" in splits
        assert "y_test" in splits

    def test_no_data_leakage(self, synthetic_expression, synthetic_metadata):
        """Test samples do not appear in both train and test."""
        from src.preprocessing.expression_preprocessor import ExpressionPreprocessor
        pp = ExpressionPreprocessor()
        splits = pp.run_full_pipeline(synthetic_expression, synthetic_metadata)
        train_idx = set(splits["X_train"].index)
        test_idx  = set(splits["X_test"].index)
        assert train_idx.isdisjoint(test_idx), "Train/test overlap detected!"

    def test_stratified_split(self, synthetic_expression, synthetic_metadata):
        """Both train and test should contain both classes."""
        from src.preprocessing.expression_preprocessor import ExpressionPreprocessor
        pp = ExpressionPreprocessor()
        splits = pp.run_full_pipeline(synthetic_expression, synthetic_metadata)
        assert splits["y_train"].sum() > 0, "Train set has no positive cases."
        assert splits["y_test"].sum() > 0,  "Test set has no positive cases."
        assert (splits["y_train"] == 0).any(), "Train set has no negative cases."
        assert (splits["y_test"] == 0).any(),  "Test set has no negative cases."

    def test_feature_shape_consistency(self, synthetic_expression, synthetic_metadata):
        """Train and test must have the same feature columns."""
        from src.preprocessing.expression_preprocessor import ExpressionPreprocessor
        pp = ExpressionPreprocessor()
        splits = pp.run_full_pipeline(synthetic_expression, synthetic_metadata)
        assert list(splits["X_train"].columns) == list(splits["X_test"].columns)

    def test_selected_features_accessible(self, synthetic_expression, synthetic_metadata):
        from src.preprocessing.expression_preprocessor import ExpressionPreprocessor
        pp = ExpressionPreprocessor()
        pp.run_full_pipeline(synthetic_expression, synthetic_metadata)
        features = pp.get_selected_features()
        assert len(features) > 0

    def test_no_nans_after_preprocessing(self, synthetic_expression, synthetic_metadata):
        from src.preprocessing.expression_preprocessor import ExpressionPreprocessor
        pp = ExpressionPreprocessor()
        splits = pp.run_full_pipeline(synthetic_expression, synthetic_metadata)
        assert not splits["X_train"].isna().any().any(), "NaNs in X_train."
        assert not splits["X_test"].isna().any().any(),  "NaNs in X_test."

    def test_missing_value_injection(self, synthetic_expression, synthetic_metadata):
        """Preprocessor should handle injected NaNs gracefully."""
        from src.preprocessing.expression_preprocessor import ExpressionPreprocessor
        expr_with_nan = synthetic_expression.copy().astype(float)
        # Inject 2% NaNs randomly
        rng = np.random.default_rng(0)
        mask = rng.random(expr_with_nan.shape) < 0.02
        expr_with_nan[mask] = np.nan

        pp = ExpressionPreprocessor()
        splits = pp.run_full_pipeline(expr_with_nan, synthetic_metadata)
        assert not splits["X_train"].isna().any().any()


# ── Probe mapper tests (unit, no network) ────────────────────────────────────

class TestProbeMapper:
    def test_fallback_when_no_annotation(self, synthetic_expression, tmp_path):
        """When annotation file is absent and network fails, use probe IDs."""
        from src.data.probe_mapper import ProbeMapper
        mapper = ProbeMapper(annotation_path=str(tmp_path / "nonexistent.csv"))
        probe_ids = synthetic_expression.index.tolist()[:10]
        mapping = mapper.map_probes_to_genes(probe_ids)
        assert len(mapping) == 10
        # All probes should be in mapping (fallback to probe ID itself)
        for pid in probe_ids:
            assert pid in mapping

    def test_aggregate_to_genes_max(self, synthetic_expression, tmp_path):
        """Aggregation should reduce or equal the number of probes."""
        from src.data.probe_mapper import ProbeMapper
        mapper = ProbeMapper(annotation_path=str(tmp_path / "nonexistent.csv"))
        gene_df = mapper.aggregate_to_genes(synthetic_expression, strategy="max")
        assert len(gene_df) <= len(synthetic_expression)
        assert gene_df.shape[1] == synthetic_expression.shape[1]


# ── Integration test (real data) ─────────────────────────────────────────────

@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("RUN_INTEGRATION") != "1",
    reason="Set RUN_INTEGRATION=1 to run integration tests with real data.",
)
class TestIntegrationRealData:
    def test_load_real_geo_file(self):
        from src.data.geo_loader import load_geo_dataset
        expression_df, metadata_df, series_info = load_geo_dataset()
        assert len(expression_df) > 50000
        assert expression_df.shape[1] == 148
        assert series_info["accession"] == "GSE51981"

    def test_real_class_distribution(self):
        from src.data.geo_loader import load_geo_dataset
        _, metadata_df, _ = load_geo_dataset()
        counts = metadata_df["endometriosis_status"].value_counts()
        assert counts["Endometriosis"] == 77
        assert counts["Non-Endometriosis"] == 71