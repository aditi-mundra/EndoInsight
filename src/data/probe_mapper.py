"""
src/data/probe_mapper.py
=========================
Probe-to-gene mapping for Affymetrix HG-U133 Plus 2.0 (GPL570).

Maps raw Affymetrix probe IDs → HGNC gene symbols + Entrez IDs.

Strategy (in order of preference):
  1. Load from a local annotation CSV (if provided and exists).
  2. Fetch the GPL570 platform annotation from GEO FTP via ``requests``.
  3. Return probe IDs unchanged as a fallback (no crash).

The mapping is cached in ``data/raw/hgu133plus2_annotation.csv`` after
the first network fetch so subsequent runs work offline.

Output columns in the annotation table:
  - probe_id      : Affymetrix probe set ID (e.g. "1007_s_at")
  - gene_symbol   : HGNC symbol (e.g. "DDR1"), or empty if unmapped
  - entrez_id     : NCBI Entrez gene ID (integer string), or empty
  - gene_description : text description
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import requests

from src.utils.config_loader import load_config, get_path
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)


# ── Constants ─────────────────────────────────────────────────────────────────

# GEO soft file URL for GPL570 platform
_GPL570_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL570nnn/"
    "GPL570/soft/GPL570-tbl-1.txt.gz"
)

# Minimum expected rows in a valid annotation table
_MIN_ANNOTATION_ROWS = 50_000


class ProbeMapper:
    """
    Map Affymetrix HG-U133 Plus 2.0 probe IDs to gene symbols.

    Args:
        annotation_path: Path to a pre-built annotation CSV.  If ``None``,
                         will attempt to load the path from config, then
                         fall back to fetching from GEO.
    """

    def __init__(self, annotation_path: Optional[str] = None) -> None:
        self.config = load_config()
        self._annotation_df: Optional[pd.DataFrame] = None

        if annotation_path:
            self._local_path = Path(annotation_path)
        else:
            pm_cfg = self.config.probe_mapping
            try:
                self._local_path = get_path("raw_data").parent / pm_cfg.annotation_file.split("/")[-1]
            except Exception:
                self._local_path = Path("data/raw/hgu133plus2_annotation.csv")

        logger.info("ProbeMapper initialised | local_path=%s", self._local_path)

    # ── Public API ─────────────────────────────────────────────────────────────

    def get_annotation(self, probe_ids: Optional[list[str]] = None) -> pd.DataFrame:
        """
        Return the full annotation table, loading or fetching it as needed.

        Args:
            probe_ids: Optional list of probe IDs to filter to.
                       If ``None``, returns the full annotation.

        Returns:
            DataFrame with columns:
            ``[probe_id, gene_symbol, entrez_id, gene_description]``
        """
        if self._annotation_df is None:
            self._annotation_df = self._load_annotation()

        if probe_ids is not None:
            mask = self._annotation_df["probe_id"].isin(probe_ids)
            return self._annotation_df[mask].copy()

        return self._annotation_df.copy()

    def map_probes_to_genes(self, probe_ids: list[str]) -> Dict[str, str]:
        """
        Return a dict mapping ``probe_id → gene_symbol`` for a list of probes.

        Unmapped probes get their probe ID as the fallback symbol.

        Args:
            probe_ids: List of Affymetrix probe set IDs.

        Returns:
            ``{probe_id: gene_symbol}``
        """
        ann = self.get_annotation(probe_ids)
        mapping: Dict[str, str] = {}

        for _, row in ann.iterrows():
            pid = str(row["probe_id"])
            symbol = str(row.get("gene_symbol", "")).strip()
            mapping[pid] = symbol if symbol and symbol.lower() not in ("", "nan", "---") else pid

        # Fill any unmapped probes with their own ID
        for pid in probe_ids:
            if pid not in mapping:
                mapping[pid] = pid

        mapped = sum(1 for v in mapping.values() if not v.startswith("probe_") and "_at" not in v)
        logger.info(
            "Probe mapping: %d probes → %d unique gene symbols",
            len(probe_ids),
            len(set(mapping.values())),
        )
        return mapping

    def aggregate_to_genes(
        self,
        expression_df: pd.DataFrame,
        strategy: str = "max",
    ) -> pd.DataFrame:
        """
        Collapse probe-level expression to gene-level by grouping probes that
        map to the same gene symbol.

        Args:
            expression_df: Probes × samples DataFrame (index = probe IDs).
            strategy: Aggregation strategy — ``'max'`` (most expressed probe,
                      informative for detection) or ``'mean'``.

        Returns:
            Genes × samples DataFrame with gene symbols as index.
            Unmapped probes retain their probe ID as gene name.
        """
        if strategy not in ("max", "mean"):
            raise ValueError(f"strategy must be 'max' or 'mean', got '{strategy}'.")

        probe_ids = expression_df.index.tolist()
        mapping = self.map_probes_to_genes(probe_ids)

        df = expression_df.copy()
        df.index = df.index.map(lambda pid: mapping.get(pid, pid))

        if strategy == "max":
            gene_df = df.groupby(df.index).max()
        else:
            gene_df = df.groupby(df.index).mean()

        logger.info(
            "Aggregated %d probes → %d genes (strategy=%s)",
            len(expression_df), len(gene_df), strategy,
        )
        return gene_df

    # ── Private: annotation loading ───────────────────────────────────────────

    def _load_annotation(self) -> pd.DataFrame:
        """Load annotation from local CSV, or fetch + cache from GEO."""
        if self._local_path.exists():
            df = self._load_from_csv()
            if len(df) >= _MIN_ANNOTATION_ROWS:
                return df
            logger.warning(
                "Local annotation has only %d rows — may be incomplete.", len(df)
            )

        logger.info("Fetching GPL570 annotation from NCBI GEO FTP…")
        try:
            df = self._fetch_from_geo()
            self._save_annotation(df)
            return df
        except Exception as exc:
            logger.warning(
                "Could not fetch annotation from GEO (%s). "
                "Using probe IDs as gene names. "
                "Download hgu133plus2_annotation.csv manually for better results.",
                exc,
            )
            return self._empty_annotation()

    def _load_from_csv(self) -> pd.DataFrame:
        """Load annotation from local CSV file."""
        logger.info("Loading annotation from %s", self._local_path)
        df = pd.read_csv(self._local_path, dtype=str)
        # Normalise column names
        df.columns = [c.lower().strip() for c in df.columns]
        # Map possible column name variants
        col_map = {
            "id": "probe_id",
            "gene symbol": "gene_symbol",
            "genesymbol": "gene_symbol",
            "gene_assignment": "gene_symbol",
            "entrez gene": "entrez_id",
            "entrezid": "entrez_id",
            "entrez_id": "entrez_id",
            "gene title": "gene_description",
            "description": "gene_description",
        }
        df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
        # Ensure minimum columns
        for col in ("probe_id", "gene_symbol"):
            if col not in df.columns:
                df[col] = ""
        return df[["probe_id", "gene_symbol",
                   *(c for c in ["entrez_id", "gene_description"] if c in df.columns)]]

    def _fetch_from_geo(self) -> pd.DataFrame:
        """
        Download GPL570 platform annotation from NCBI GEO.

        The file is tab-separated with a comment header; we skip lines
        starting with '#' and parse the remainder.
        """
        response = requests.get(_GPL570_URL, timeout=120, stream=True)
        response.raise_for_status()

        import gzip
        with gzip.open(io.BytesIO(response.content), "rt", encoding="utf-8", errors="replace") as fh:
            lines = [l for l in fh if not l.startswith("#")]

        df = pd.read_csv(io.StringIO("".join(lines)), sep="\t", dtype=str)
        df.columns = [c.strip().lower() for c in df.columns]

        # Rename standard GPL570 columns
        rename = {
            "id": "probe_id",
            "gene symbol": "gene_symbol",
            "gene title": "gene_description",
            "entrez gene id": "entrez_id",
        }
        df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

        # Keep only first gene symbol when multiple are listed (// separated)
        if "gene_symbol" in df.columns:
            df["gene_symbol"] = df["gene_symbol"].apply(
                lambda x: x.split("///")[0].strip() if isinstance(x, str) else x
            )

        required = ["probe_id", "gene_symbol"]
        for col in required:
            if col not in df.columns:
                df[col] = ""

        logger.info("Fetched GPL570 annotation: %d probes", len(df))
        return df

    def _save_annotation(self, df: pd.DataFrame) -> None:
        """Cache annotation to local CSV for offline use."""
        self._local_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self._local_path, index=False)
        logger.info("Annotation cached to %s", self._local_path)

    @staticmethod
    def _empty_annotation() -> pd.DataFrame:
        """Return an empty annotation DataFrame as fallback."""
        return pd.DataFrame(columns=["probe_id", "gene_symbol", "entrez_id", "gene_description"])