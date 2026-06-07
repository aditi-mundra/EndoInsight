"""
src/data/geo_loader.py
=======================
GEO Series Matrix Loader for EndoInsight.

Parses an Affymetrix GEO series matrix file (GSE51981_series_matrix.txt)
and returns:
  - expression_df  : probes × samples (float32, already GCRMA-normalised)
  - metadata_df    : samples × clinical fields (parsed from !Sample_*)
  - series_info    : dict of top-level series metadata

The loader is designed to be memory-efficient (streaming header parse,
float32 cast) and to produce clean, properly-typed outputs for downstream
preprocessing.

Key design decisions:
  - Header lines (!) are streamed without loading the full matrix.
  - The expression matrix is read directly into pandas with the correct
    skiprows — no re-parsing.
  - All label extraction uses a single-pass dict so the header is traversed
    only once.
"""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.utils.config_loader import load_config
from src.utils.helpers import memory_usage_mb, timer
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


# ── Public types ─────────────────────────────────────────────────────────────

ExpressionMatrix = pd.DataFrame   # index=probe_ids, columns=GSM_accessions
MetadataTable = pd.DataFrame      # index=GSM_accessions, columns=clinical vars
SeriesInfo = Dict[str, Any]


# ── Constants ────────────────────────────────────────────────────────────────

# Regex patterns for metadata field names we care about
_META_PATTERNS: Dict[str, str] = {
    "geo_accession":    r"!Sample_geo_accession",
    "sample_title":     r"!Sample_title",
    "source_name":      r"!Sample_source_name_ch1",
    "tissue_phase":     r"!Sample_characteristics_ch1",  # first occurrence → tissue
    "disease_char":     r"!Sample_characteristics_ch1",  # second occurrence → disease
    "severity_char":    r"!Sample_characteristics_ch1",  # third occurrence → severity
}

_SERIES_PATTERNS: Dict[str, str] = {
    "title":       r"!Series_title",
    "accession":   r"!Series_geo_accession",
    "platform_id": r"!Series_platform_id",
    "pubmed_id":   r"!Series_pubmed_id",
    "summary":     r"!Series_summary",
}

_TABLE_BEGIN = "!series_matrix_table_begin"
_TABLE_END   = "!series_matrix_table_end"


# ── Internal helpers ─────────────────────────────────────────────────────────

def _strip_quotes(s: str) -> str:
    """Remove surrounding double-quotes from a TSV cell value."""
    return s.strip().strip('"')


def _parse_tsv_line(line: str) -> list[str]:
    """Split a tab-separated metadata line and strip quotes from each field."""
    return [_strip_quotes(v) for v in line.rstrip("\n").split("\t")]


def _parse_characteristics(value: str) -> Tuple[str, str]:
    """
    Parse a GEO !Sample_characteristics_ch1 value like
    ``'tissue: Proliferative Endometrial tissue'``
    into a (key, value) tuple.

    Returns:
        Tuple ``(field_name, field_value)``, or ``('unknown', value)`` if
        the pattern does not match.
    """
    if ": " in value:
        key, _, val = value.partition(": ")
        return key.strip().lower().replace(" ", "_"), val.strip()
    return "unknown", value


# ── Core loader ──────────────────────────────────────────────────────────────

class GEOSeriesMatrixLoader:
    """
    Parse a GEO Series Matrix file into tidy Python objects.

    Attributes:
        filepath: Absolute path to the series matrix .txt file.
        config: Project configuration (loaded from config.yaml).
    """

    def __init__(self, filepath: Optional[str] = None) -> None:
        self.config = load_config()
        if filepath is None:
            from src.utils.config_loader import get_path
            filepath = str(get_path("raw_data"))
        self.filepath = Path(filepath).resolve()
        if not self.filepath.exists():
            raise FileNotFoundError(
                f"Series matrix not found: {self.filepath}\n"
                "Place the raw data in data/raw/ and update configs/config.yaml."
            )
        logger.info("GEOSeriesMatrixLoader initialised | file=%s", self.filepath)

    # ── Public API ────────────────────────────────────────────────────────────

    def load(self) -> Tuple[ExpressionMatrix, MetadataTable, SeriesInfo]:
        """
        Parse the series matrix file.

        Returns:
            Tuple of:
            - **expression_df** (probes × samples, float32)
            - **metadata_df** (samples × clinical columns)
            - **series_info** (dict with series-level metadata)
        """
        with timer("GEO load"):
            header_lines, data_start_line = self._scan_header()
            series_info = self._extract_series_info(header_lines)
            raw_meta = self._extract_sample_metadata(header_lines)
            expression_df = self._load_expression_matrix(data_start_line)
            metadata_df = self._build_metadata_dataframe(raw_meta)

        self._log_summary(expression_df, metadata_df, series_info)
        return expression_df, metadata_df, series_info

    # ── Private: header parsing ───────────────────────────────────────────────

    def _scan_header(self) -> Tuple[list[str], int]:
        """
        Stream the file to collect header (!) lines and find the data start
        line number.

        Returns:
            (list_of_header_lines, line_index_of_table_begin)
        """
        header_lines: list[str] = []
        data_start: int = 0

        with open(self.filepath, "r", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                stripped = line.strip().lower()
                if stripped == _TABLE_BEGIN:
                    data_start = i + 1   # next line is the header row
                    break
                if line.startswith("!"):
                    header_lines.append(line.rstrip("\n"))

        logger.debug("Header lines: %d | Data starts at line: %d", len(header_lines), data_start)
        return header_lines, data_start

    def _extract_series_info(self, header_lines: list[str]) -> SeriesInfo:
        """Extract series-level metadata (title, accession, platform, etc.)."""
        info: SeriesInfo = {}
        for line in header_lines:
            for key, pattern in _SERIES_PATTERNS.items():
                if line.startswith(pattern):
                    parts = _parse_tsv_line(line)
                    if len(parts) >= 2:
                        info[key] = parts[1]
                    break
        logger.debug("Series info extracted: %s", list(info.keys()))
        return info

    def _extract_sample_metadata(self, header_lines: list[str]) -> Dict[str, list[str]]:
        """
        Extract per-sample metadata fields into a raw dict.

        Because !Sample_characteristics_ch1 appears multiple times (once per
        characteristic), we collect all occurrences and post-process them.

        Returns:
            Dict mapping field_tag → list[str] (one value per sample).
        """
        raw: Dict[str, list[str]] = {}
        characteristics_rows: list[list[str]] = []

        for line in header_lines:
            if line.startswith("!Sample_geo_accession"):
                raw["geo_accession"] = _parse_tsv_line(line)[1:]
            elif line.startswith("!Sample_title"):
                raw["sample_title"] = _parse_tsv_line(line)[1:]
            elif line.startswith("!Sample_source_name_ch1"):
                raw["source_name"] = _parse_tsv_line(line)[1:]
            elif line.startswith("!Sample_characteristics_ch1"):
                characteristics_rows.append(_parse_tsv_line(line)[1:])

        # Parse each characteristics row into named fields
        # Rows are indexed; we parse the first cell of each row to get the key
        for row in characteristics_rows:
            if not row:
                continue
            # Determine the field name from the first non-empty value
            sample_key, _ = _parse_characteristics(row[0]) if row[0] else ("unknown", "")
            raw[f"char_{sample_key}"] = [
                _parse_characteristics(v)[1] if v else "" for v in row
            ]

        logger.debug("Raw metadata keys: %s", list(raw.keys()))
        return raw

    # ── Private: expression matrix loading ───────────────────────────────────

    def _load_expression_matrix(self, data_start_line: int) -> ExpressionMatrix:
        """
        Read the tab-separated expression matrix starting at ``data_start_line``.
        
        Loads data as strings initially to handle textual probe IDs safely,
        then converts expression values to float32 after cleanup.

        Returns:
            DataFrame with probe IDs as index and GSM accessions as columns,
            dtype float32.
        """
        logger.info("Loading expression matrix (this may take a few seconds)…")

        with timer("expression matrix read"):
            # Load as strings to handle probe IDs and footer safely
            df = pd.read_csv(
                self.filepath,
                sep="\t",
                skiprows=data_start_line,
                index_col=0,
                dtype=str,  # Load as strings initially
                na_values=["null", "NULL", "NA", ""],
            )

        # Remove footer rows (sentinel markers starting with "!")
        df = df[~df.index.astype(str).str.startswith("!")]

        # Strip surrounding quotes from index and column names
        df.index = df.index.str.strip('"')
        df.columns = df.columns.str.strip('"')

        # Drop any remaining footer markers
        footer_markers = ["!series_matrix_table_end", "!series_matrix_table_end\""]
        df = df.drop(index=[m for m in footer_markers if m in df.index], errors="ignore")

        # Now cast all data columns to float32
        for col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)
            except Exception as e:
                logger.warning("Failed to convert column %s to float32: %s", col, e)

        logger.info(
            "Expression matrix loaded: %d probes × %d samples | "
            "memory=%.1f MB",
            len(df), df.shape[1], memory_usage_mb(df),
        )
        return df

    # ── Private: metadata DataFrame assembly ─────────────────────────────────

    def _build_metadata_dataframe(self, raw_meta: Dict[str, list[str]]) -> MetadataTable:
        """
        Assemble the per-sample metadata into a clean DataFrame with
        harmonised column names.

        Derived columns added here:
        - ``endometriosis_status`` : binary "Endometriosis" / "Non-Endometriosis"
        - ``severity``             : "Minimal/Mild", "Moderate/Severe", or "N/A"
        - ``tissue_phase``         : cycle phase from tissue characteristic
        - ``pelvic_pathology``     : presence of uterine/pelvic pathology

        Returns:
            DataFrame indexed by GSM accession (one row per sample).
        """
        gsm_ids = raw_meta.get("geo_accession", [])
        if not gsm_ids:
            raise ValueError("No !Sample_geo_accession found in series matrix header.")

        n = len(gsm_ids)
        data: Dict[str, list] = {"gsm_id": gsm_ids}

        # Sample title and source name
        data["sample_title"] = raw_meta.get("sample_title", [""] * n)
        data["source_name"]  = raw_meta.get("source_name",  [""] * n)

        # ── Tissue / cycle phase ──────────────────────────────────────────
        data["tissue_phase"] = raw_meta.get("char_tissue", ["Unknown"] * n)

        # ── Disease status ────────────────────────────────────────────────
        # Key from parsed characteristics: "endometriosis/no_endometriosis"
        endo_key = next(
            (k for k in raw_meta if "endometriosis" in k and "no_endometriosis" not in k
             and k.startswith("char_")),
            None,
        )
        endo_raw = raw_meta.get(
            "char_endometriosis/no_endometriosis",
            raw_meta.get(endo_key or "__missing__", [""] * n),
        )
        data["endometriosis_status"] = [
            "Endometriosis" if "Endometriosis" in v and "Non" not in v
            else "Non-Endometriosis"
            if "Non-Endometriosis" in v
            else v
            for v in endo_raw
        ]

        # ── Severity ──────────────────────────────────────────────────────
        sev_raw = raw_meta.get("char_endometriosis_severity", [""] * n)
        # Also harvest from source_name when severity char is empty
        def _resolve_severity(sev: str, src: str) -> str:
            if sev and sev.lower() not in ("", "n/a", "na"):
                return sev
            if "Minimal/Mild" in src:
                return "Minimal/Mild"
            if "Moderate/Severe" in src:
                return "Moderate/Severe"
            if "Severity Not Available" in src:
                return "Severity Not Available"
            return "N/A"

        data["severity"] = [
            _resolve_severity(s, src)
            for s, src in zip(sev_raw, data["source_name"])
        ]

        # ── Pelvic pathology ──────────────────────────────────────────────
        # Key: "presence_or_absence_of_uterine/pelvic_pathology"
        pelv_raw = raw_meta.get(
            "char_presence_or_absence_of_uterine/pelvic_pathology",
            [""] * n,
        )
        data["pelvic_pathology"] = [
            v if v else "Unknown" for v in pelv_raw
        ]

        # ── Binary label for ML ───────────────────────────────────────────
        data["label"] = [
            1 if s == "Endometriosis" else 0
            for s in data["endometriosis_status"]
        ]

        # ── Severity numeric ordinal ──────────────────────────────────────
        severity_order = {
            "N/A": 0,
            "Severity Not Available": 0,
            "Minimal/Mild": 1,
            "Moderate/Severe": 2,
        }
        data["severity_ordinal"] = [
            severity_order.get(s, 0) for s in data["severity"]
        ]

        df = pd.DataFrame(data).set_index("gsm_id")
        df.index.name = "gsm_id"

        logger.info(
            "Metadata assembled: %d samples | columns=%s",
            len(df), list(df.columns),
        )
        return df

    # ── Summary ───────────────────────────────────────────────────────────────

    def _log_summary(
        self,
        expression_df: ExpressionMatrix,
        metadata_df: MetadataTable,
        series_info: SeriesInfo,
    ) -> None:
        """Print a structured summary to the logger."""
        logger.info("=" * 60)
        logger.info("Dataset: %s — %s", series_info.get("accession"), series_info.get("title"))
        logger.info("Platform: %s", series_info.get("platform_id"))
        logger.info("PubMed: %s", series_info.get("pubmed_id"))
        logger.info("-" * 60)
        logger.info("Samples : %d", len(metadata_df))
        logger.info("Probes  : %d", len(expression_df))
        logger.info("-" * 60)

        # Class distribution
        if "endometriosis_status" in metadata_df.columns:
            counts = metadata_df["endometriosis_status"].value_counts()
            for cls, cnt in counts.items():
                logger.info("  %-35s : %d", cls, cnt)

        logger.info("-" * 60)

        # Severity distribution
        if "severity" in metadata_df.columns:
            sev = metadata_df["severity"].value_counts()
            for sev_cls, cnt in sev.items():
                logger.info("  Severity %-27s : %d", sev_cls, cnt)

        logger.info("-" * 60)

        # Tissue phase distribution
        if "tissue_phase" in metadata_df.columns:
            phases = metadata_df["tissue_phase"].value_counts()
            for phase, cnt in phases.items():
                logger.info("  Phase %-30s : %d", phase, cnt)

        logger.info("=" * 60)


# ── Convenience function ──────────────────────────────────────────────────────

def load_geo_dataset(
    filepath: Optional[str] = None,
) -> Tuple[ExpressionMatrix, MetadataTable, SeriesInfo]:
    """
    Convenience wrapper: instantiate :class:`GEOSeriesMatrixLoader` and
    call :meth:`load`.

    Args:
        filepath: Optional explicit path to series matrix file.

    Returns:
        ``(expression_df, metadata_df, series_info)``
    """
    loader = GEOSeriesMatrixLoader(filepath)
    return loader.load()