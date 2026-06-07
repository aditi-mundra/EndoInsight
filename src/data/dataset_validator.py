"""
src/data/dataset_validator.py
==============================
Dataset validation for EndoInsight.

Runs a battery of data-quality checks on the raw expression matrix and
clinical metadata immediately after loading — before any preprocessing.

Checks performed:
  1. Shape consistency (expression ↔ metadata sample alignment)
  2. Missing value audit (per-probe and per-sample)
  3. Expression value range plausibility (log2 scale sanity)
  4. Class balance audit
  5. Duplicate probe / duplicate sample detection
  6. Constant / near-constant probe detection
  7. Metadata completeness (required columns present and non-null)
  8. Label integrity (binary label consistency with status column)

A structured ValidationReport is returned.  Warnings are logged but do NOT
raise exceptions unless ``strict=True``.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


# ── Report dataclass ─────────────────────────────────────────────────────────

@dataclasses.dataclass
class ValidationReport:
    """Container for the outcome of all validation checks."""

    passed: bool = True
    warnings: List[str] = dataclasses.field(default_factory=list)
    errors: List[str]   = dataclasses.field(default_factory=list)
    stats: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)
        logger.warning("[VALIDATION WARNING] %s", msg)

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)
        self.passed = False
        logger.error("[VALIDATION ERROR] %s", msg)

    def summary(self) -> str:
        lines = [
            "=" * 60,
            f"Validation {'PASSED' if self.passed else 'FAILED'}",
            f"  Warnings : {len(self.warnings)}",
            f"  Errors   : {len(self.errors)}",
            "-" * 60,
        ]
        for w in self.warnings:
            lines.append(f"  ⚠  {w}")
        for e in self.errors:
            lines.append(f"  ✗  {e}")
        lines.append("=" * 60)
        return "\n".join(lines)


# ── Validator class ──────────────────────────────────────────────────────────

class DatasetValidator:
    """
    Validate expression matrix and clinical metadata for EndoInsight.

    Args:
        expression_df: Probes × samples expression matrix.
        metadata_df: Samples × clinical columns metadata table.
        strict: If ``True``, raise :class:`ValueError` on any error.
    """

    # Required clinical columns
    REQUIRED_META_COLS = [
        "endometriosis_status",
        "severity",
        "tissue_phase",
        "label",
        "source_name",
    ]

    # Expected value sets
    VALID_DISEASE_STATUS = {"Endometriosis", "Non-Endometriosis"}
    VALID_SEVERITIES = {
        "Minimal/Mild",
        "Moderate/Severe",
        "Severity Not Available",
        "N/A",
        "",
    }

    # Sanity bounds for GCRMA-normalised log2 expression
    MIN_EXPR_VALUE = 0.0
    MAX_EXPR_VALUE = 20.0

    def __init__(
        self,
        expression_df: pd.DataFrame,
        metadata_df: pd.DataFrame,
        strict: bool = False,
    ) -> None:
        self.expression_df = expression_df
        self.metadata_df = metadata_df
        self.strict = strict
        self._report = ValidationReport()

    # ── Public entry point ────────────────────────────────────────────────────

    def validate(self) -> ValidationReport:
        """
        Run all validation checks.

        Returns:
            A :class:`ValidationReport` with full details.
        """
        logger.info("Starting dataset validation…")

        self._check_sample_alignment()
        self._check_missing_values()
        self._check_expression_range()
        self._check_duplicate_probes()
        self._check_duplicate_samples()
        self._check_constant_probes()
        self._check_metadata_completeness()
        self._check_class_balance()
        self._check_label_integrity()
        self._collect_summary_stats()

        logger.info(self._report.summary())

        if self.strict and not self._report.passed:
            raise ValueError(
                f"Dataset validation failed with {len(self._report.errors)} error(s). "
                "See logs for details."
            )

        return self._report

    # ── Checks ────────────────────────────────────────────────────────────────

    def _check_sample_alignment(self) -> None:
        """Verify the same sample IDs appear in both expression and metadata."""
        expr_samples = set(self.expression_df.columns)
        meta_samples = set(self.metadata_df.index)

        only_expr = expr_samples - meta_samples
        only_meta = meta_samples - expr_samples

        if only_expr:
            self._report.add_warning(
                f"{len(only_expr)} samples in expression matrix lack metadata: "
                f"{sorted(only_expr)[:5]}…"
            )
        if only_meta:
            self._report.add_warning(
                f"{len(only_meta)} samples in metadata lack expression data: "
                f"{sorted(only_meta)[:5]}…"
            )

        common = expr_samples & meta_samples
        self._report.stats["n_aligned_samples"] = len(common)
        logger.info("Sample alignment: %d/%d shared.", len(common), len(expr_samples))

    def _check_missing_values(self) -> None:
        """Audit missing values in expression matrix."""
        total_cells = self.expression_df.size
        missing_cells = self.expression_df.isna().sum().sum()
        missing_pct = 100.0 * missing_cells / total_cells if total_cells else 0.0

        # Per-probe missing
        probe_missing = self.expression_df.isna().mean(axis=1)
        high_missing_probes = (probe_missing > 0.05).sum()

        # Per-sample missing
        sample_missing = self.expression_df.isna().mean(axis=0)
        high_missing_samples = (sample_missing > 0.10).sum()

        self._report.stats["missing_pct"] = round(missing_pct, 4)
        self._report.stats["probes_with_5pct_missing"] = int(high_missing_probes)
        self._report.stats["samples_with_10pct_missing"] = int(high_missing_samples)

        if missing_pct > 5.0:
            self._report.add_warning(
                f"{missing_pct:.2f}% of expression values are missing "
                f"({missing_cells:,}/{total_cells:,})."
            )
        else:
            logger.info("Missing values: %.4f%% — acceptable.", missing_pct)

        if high_missing_probes > 0:
            self._report.add_warning(
                f"{high_missing_probes} probes have >5% missing values."
            )
        if high_missing_samples > 0:
            self._report.add_warning(
                f"{high_missing_samples} samples have >10% missing values."
            )

    def _check_expression_range(self) -> None:
        """Check that expression values are in a plausible range for log2 data."""
        flat = self.expression_df.values.ravel()
        valid = flat[~np.isnan(flat)]

        if len(valid) == 0:
            self._report.add_error("Expression matrix contains no valid numeric values.")
            return

        expr_min = float(np.min(valid))
        expr_max = float(np.max(valid))
        expr_mean = float(np.mean(valid))
        expr_std = float(np.std(valid))

        self._report.stats.update({
            "expr_min": round(expr_min, 3),
            "expr_max": round(expr_max, 3),
            "expr_mean": round(expr_mean, 3),
            "expr_std": round(expr_std, 3),
        })

        logger.info(
            "Expression range: [%.3f, %.3f] | mean=%.3f | std=%.3f",
            expr_min, expr_max, expr_mean, expr_std,
        )

        if expr_min < self.MIN_EXPR_VALUE:
            self._report.add_warning(
                f"Minimum expression value ({expr_min:.3f}) is below expected "
                f"log2 floor ({self.MIN_EXPR_VALUE})."
            )
        if expr_max > self.MAX_EXPR_VALUE:
            self._report.add_warning(
                f"Maximum expression value ({expr_max:.3f}) is above expected "
                f"log2 ceiling ({self.MAX_EXPR_VALUE})."
            )

    def _check_duplicate_probes(self) -> None:
        """Detect duplicate probe IDs in the expression matrix index."""
        dup_count = self.expression_df.index.duplicated().sum()
        self._report.stats["duplicate_probes"] = int(dup_count)
        if dup_count > 0:
            self._report.add_warning(f"{dup_count} duplicate probe IDs detected.")
        else:
            logger.info("Probe IDs: all unique.")

    def _check_duplicate_samples(self) -> None:
        """Detect duplicate sample (column) names."""
        dup_count = self.expression_df.columns.duplicated().sum()
        self._report.stats["duplicate_samples"] = int(dup_count)
        if dup_count > 0:
            self._report.add_error(
                f"{dup_count} duplicate sample column names in expression matrix."
            )
        else:
            logger.info("Sample columns: all unique.")

    def _check_constant_probes(self, var_threshold: float = 1e-6) -> None:
        """Flag probes with near-zero variance (carry no information)."""
        variances = self.expression_df.var(axis=1)
        const_probes = (variances < var_threshold).sum()
        self._report.stats["constant_probes"] = int(const_probes)
        if const_probes > 100:
            self._report.add_warning(
                f"{const_probes:,} probes have near-zero variance "
                f"(threshold={var_threshold}) — will be filtered in preprocessing."
            )
        else:
            logger.info("Constant probes: %d — within tolerance.", const_probes)

    def _check_metadata_completeness(self) -> None:
        """Verify required metadata columns exist and have acceptable null rates."""
        missing_cols = [c for c in self.REQUIRED_META_COLS if c not in self.metadata_df.columns]
        if missing_cols:
            self._report.add_error(
                f"Metadata is missing required columns: {missing_cols}"
            )
            return

        for col in self.REQUIRED_META_COLS:
            null_count = self.metadata_df[col].isna().sum()
            null_pct = 100.0 * null_count / len(self.metadata_df)
            if null_pct > 10.0:
                self._report.add_warning(
                    f"Metadata column '{col}' has {null_count} nulls ({null_pct:.1f}%)."
                )

        logger.info("Metadata columns: all required columns present.")

    def _check_class_balance(self) -> None:
        """Log and warn on severe class imbalance."""
        if "endometriosis_status" not in self.metadata_df.columns:
            return

        counts = self.metadata_df["endometriosis_status"].value_counts()
        self._report.stats["class_counts"] = counts.to_dict()

        n_total = counts.sum()
        for cls, cnt in counts.items():
            pct = 100.0 * cnt / n_total
            logger.info("  Class %-35s : %4d (%5.1f%%)", cls, cnt, pct)

        min_pct = 100.0 * counts.min() / n_total
        if min_pct < 15.0:
            self._report.add_warning(
                f"Minority class has only {min_pct:.1f}% of samples — "
                "consider stratified splits or class weighting."
            )

    def _check_label_integrity(self) -> None:
        """Verify binary label is consistent with endometriosis_status."""
        if not {"label", "endometriosis_status"}.issubset(self.metadata_df.columns):
            return

        expected = (
            self.metadata_df["endometriosis_status"]
            .map({"Endometriosis": 1, "Non-Endometriosis": 0})
        )
        actual = self.metadata_df["label"]

        mismatches = (expected != actual).sum()
        self._report.stats["label_mismatches"] = int(mismatches)

        if mismatches > 0:
            self._report.add_error(
                f"{mismatches} samples have inconsistent binary labels vs status column."
            )
        else:
            logger.info("Label integrity: all %d binary labels consistent.", len(actual))

    def _collect_summary_stats(self) -> None:
        """Add top-level summary statistics to the report."""
        self._report.stats.update({
            "n_probes": int(len(self.expression_df)),
            "n_samples": int(self.expression_df.shape[1]),
            "n_metadata_rows": int(len(self.metadata_df)),
        })
        logger.info(
            "Validation complete | probes=%d | samples=%d | warnings=%d | errors=%d",
            self._report.stats["n_probes"],
            self._report.stats["n_samples"],
            len(self._report.warnings),
            len(self._report.errors),
        )


# ── Convenience function ──────────────────────────────────────────────────────

def validate_dataset(
    expression_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    strict: bool = False,
) -> ValidationReport:
    """
    Convenience wrapper: run all validation checks.

    Args:
        expression_df: Probes × samples expression matrix.
        metadata_df: Samples × clinical fields.
        strict: Raise on errors if True.

    Returns:
        :class:`ValidationReport`
    """
    validator = DatasetValidator(expression_df, metadata_df, strict=strict)
    return validator.validate()