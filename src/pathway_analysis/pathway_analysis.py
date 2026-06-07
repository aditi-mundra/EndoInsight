"""
src/pathway_analysis/pathway_analysis.py
=========================================
Pathway enrichment analysis (ORA) targeting endometriosis-relevant biology.

Strategy:
  1. Submit gene list to Enrichr API (KEGG, GO BP, Reactome, Hallmark).
  2. On network failure, fall back to a curated local gene-set library
     seeded with pathways known to be dysregulated in endometriosis
     (inflammation, immune, estrogen, thyroid, ECM, angiogenesis, apoptosis).
  3. Apply BH FDR correction, tag biology categories, rank results.
  4. Write final CSV to data/processed/ for zero-compute dashboard loading.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.utils.config_loader import load_config
from src.utils.helpers import ensure_dir, timer
from src.utils.logging_setup import get_logger

logger = get_logger(__name__)

# ── Enrichr ───────────────────────────────────────────────────────────────────
_ENRICHR_BASE = "https://maayanlab.cloud/Enrichr"
_ADD_LIST_URL  = f"{_ENRICHR_BASE}/addList"
_ENRICH_URL    = f"{_ENRICHR_BASE}/enrich"

ENRICHR_LIBRARIES: Dict[str, str] = {
    "KEGG_2021_Human":            "KEGG",
    "GO_Biological_Process_2023": "GO_BP",
    "Reactome_2022":              "Reactome",
    "MSigDB_Hallmark_2020":       "Hallmark",
}

# ── Biology tag keywords ──────────────────────────────────────────────────────
_BIO_TAGS: Dict[str, List[str]] = {
    "immune_inflammation": [
        "immune","inflammat","cytokine","interleukin","nf-kb","toll","interferon",
        "complement","macrophage","t cell","b cell","nk cell","neutrophil","chemokine",
        "innate","adaptive","lymphocyte",
    ],
    "estrogen_hormone": [
        "estrogen","progesterone","androgen","steroid","nuclear receptor",
        "hormone","estradiol","glucocorticoid","sex hormone",
    ],
    "thyroid_signaling": [
        "thyroid","thyroxine","triiodothyronine","tsh","hypothyroid","hyperthyroid",
    ],
    "cell_proliferation": [
        "cell cycle","proliferation","dna replication","mitosis","g1/s","g2/m",
        "checkpoint","cdk","cyclin","s phase",
    ],
    "apoptosis_survival": [
        "apoptosis","p53","bcl","caspase","survival","programmed cell death",
        "anti-apoptot","pro-apoptot",
    ],
    "angiogenesis": [
        "angiogenesis","vegf","vascular","endothelial","hypoxia","hif","neovascular",
    ],
    "ecm_invasion": [
        "extracellular matrix","ecm","collagen","fibronectin","integrin",
        "mmp","matrix metalloprotein","invasion","migration","adhesion","laminin",
    ],
    "metabolism": [
        "metabolism","oxidative phosphorylation","glycolysis","fatty acid",
        "lipid","tca cycle","mitochondr","citric acid",
    ],
    "signaling": [
        "mapk","pi3k","akt","wnt","notch","tgf","egfr","jak","stat",
        "mtor","ras","erk","signaling pathway","signal transduction",
    ],
    "epigenetics": [
        "epigenetic","histone","methylation","acetylation","chromatin","dna methylation",
    ],
}


def tag_pathway_biology(pathway_name: str) -> str:
    """Return semicolon-joined biology tags for a pathway name."""
    name_lower = pathway_name.lower()
    tags = [
        tag for tag, kws in _BIO_TAGS.items()
        if any(kw in name_lower for kw in kws)
    ]
    return "; ".join(tags) if tags else "other"


# ── Result containers ─────────────────────────────────────────────────────────

@dataclass
class EnrichmentReport:
    gene_list:       List[str]
    background_size: int
    results:         Dict[str, pd.DataFrame] = field(default_factory=dict)

    def all_results(self) -> pd.DataFrame:
        frames = []
        for lib, df in self.results.items():
            if df.empty:
                continue
            d = df.copy()
            d.insert(0, "library", lib)
            frames.append(d)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def significant(self, fdr: float = 0.05) -> pd.DataFrame:
        all_ = self.all_results()
        if all_.empty or "adj_p" not in all_.columns:
            return all_
        return all_[all_["adj_p"] <= fdr].sort_values("adj_p")


# ── Enrichr client ────────────────────────────────────────────────────────────

class EnrichrClient:
    def __init__(self, timeout: int = 30) -> None:
        self.timeout = timeout

    def submit(self, genes: List[str], description: str = "EndoInsight") -> str:
        r = requests.post(
            _ADD_LIST_URL,
            data={"list": "\n".join(genes), "description": description},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return str(r.json()["userListId"])

    def fetch(self, list_id: str, library: str) -> List:
        r = requests.get(
            _ENRICH_URL,
            params={"userListId": list_id, "backgroundType": library},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json().get(library, [])

    def parse(self, raw: List, library_label: str) -> pd.DataFrame:
        """
        Enrichr row format:
        [rank, term, p_val, z_score, combined_score, genes[], adj_p, ...]
        """
        records = []
        for row in raw:
            if len(row) < 7:
                continue
            overlap_genes = row[5] if isinstance(row[5], list) else []
            records.append({
                "pathway":        str(row[1]),
                "p_value":        float(row[2]),
                "z_score":        float(row[3]),
                "combined_score": float(row[4]),
                "overlap_genes":  overlap_genes,
                "adj_p":          float(row[6]),
                "overlap":        len(overlap_genes),
            })
        if not records:
            return pd.DataFrame()
        df = pd.DataFrame(records)
        df["library"]          = library_label
        df["neg_log10_adj_p"]  = -np.log10(np.clip(df["adj_p"], np.finfo(float).tiny, 1.0))
        df["biology_tags"]     = df["pathway"].apply(tag_pathway_biology)
        return df.sort_values("adj_p").reset_index(drop=True)


# ── Local ORA fallback ────────────────────────────────────────────────────────

# Curated endometriosis-relevant gene sets (KEGG/Hallmark-derived)
_LOCAL_GENE_SETS: Dict[str, List[str]] = {
    "KEGG: Cell cycle": [
        "CDK1","CDK2","CDK4","CDK6","CCNA2","CCNB1","CCND1","CCNE1","E2F1","RB1",
        "CDKN1A","CDKN2A","TP53","BUB1","MAD2L1","CDC20","WEE1","PLK1","AURKA",
        "AURKB","CHEK1","CHEK2","ATM","ATR","PCNA","MCM2","MCM7","CDC6","ORC1",
    ],
    "KEGG: PI3K-Akt signaling": [
        "PIK3CA","PIK3CB","PIK3R1","AKT1","AKT2","PTEN","MTOR","RPS6KB1","EIF4EBP1",
        "FOXO1","GSK3B","MDM2","BCL2","CCND1","CDK4","VEGFA","PDK1","TSC1","TSC2",
        "RHEB","RAPTOR","RICTOR","PRKCZ","SGK1","BAD","CASP9","IRS1","INSR",
    ],
    "KEGG: TGF-beta signaling": [
        "TGFB1","TGFB2","TGFB3","SMAD2","SMAD3","SMAD4","SMAD7","TGFBR1","TGFBR2",
        "BMP4","BMP7","ACVRL1","BMPR1A","BMPR2","ID1","ID2","ID3","LTBP1","FURIN",
        "SKI","SKIL","SMURF1","SMURF2","NEDD4L","PPM1A","SARA","BAMBI",
    ],
    "KEGG: MAPK signaling": [
        "EGFR","KRAS","BRAF","RAF1","MAP2K1","MAP2K2","MAPK1","MAPK3","MAPK8",
        "MAPK9","MAPK14","MAP3K1","MAP3K5","NRAS","HRAS","MAP2K4","MAP2K6",
        "MAP2K3","DUSP1","DUSP6","ELK1","JUN","FOS","MYC","RELA","NF1",
    ],
    "KEGG: Focal adhesion": [
        "ITGA1","ITGB1","ITGAV","ITGB3","FN1","COL1A1","COL4A1","VIM","PTK2",
        "SRC","PXN","VCAM1","TALIN1","ILK","VASP","ARHGEF1","RHOA","RAC1",
        "CDC42","ACTN1","MYH9","PARVA","LIMS1","TLN1","FERMT2",
    ],
    "KEGG: Cytokine-cytokine receptor": [
        "IL6","IL1B","IL2","IL4","IL10","IL12A","IL17A","IL18","IL21","TNF",
        "TNFRSF1A","IFNG","IFNA1","CXCL8","CXCL10","CXCL12","CCL2","CCL5",
        "VEGFA","CSF1","CSF2","TGFB1","LIF","LEPR","IL6R","IL2RA","TNFRSF9",
    ],
    "KEGG: p53 signaling": [
        "TP53","MDM2","CDKN1A","GADD45A","BBC3","BAX","PUMA","NOXA","PERP",
        "FAS","APAF1","CASP3","CASP9","ATM","CHEK1","CHEK2","CDKN2A",
        "SERPINE1","CCNG1","PTEN","RRM2B","SESN1","SESN2","PIDD1",
    ],
    "KEGG: Apoptosis": [
        "BCL2","BCL2L1","BAX","BAD","BID","CASP3","CASP8","CASP9","FADD","FAS",
        "FASLG","TNFSF10","APAF1","CYCS","DIABLO","XIAP","BIRC2","BIRC3",
        "MCL1","CFLAR","TRADD","RIPK1","TNFRSF10A","TNFRSF10B","PARP1",
    ],
    "KEGG: Estrogen signaling pathway": [
        "ESR1","ESR2","GPER1","SP1","MYC","CCND1","FOXA1","GATA3","PGR",
        "NCOA1","NCOA3","EP300","CREBBP","SRC","MAPK1","MAPK3","AKT1",
        "PIK3CA","HSP90AA1","HSPA4","PRLR","AR","NR3C1","ERBB2",
    ],
    "KEGG: Wnt signaling": [
        "WNT3A","WNT5A","CTNNB1","APC","AXIN1","GSK3B","DVL1","FZD1","LRP5",
        "LRP6","CCND1","MYC","TCF7","TCF7L2","LEF1","SFRP1","DKK1","RORB",
        "WIF1","CER1","NOTUM","PORCN","RSPO1","RNF43","ZNRF3",
    ],
    "KEGG: JAK-STAT signaling": [
        "JAK1","JAK2","JAK3","TYK2","STAT1","STAT2","STAT3","STAT5A","STAT5B",
        "STAT6","IL6","IL2","IL4","IFNG","IFNA1","EPO","GH1","SOCS1","SOCS3",
        "PTPN2","PTPN6","PIAS1","PIK3R1","CBL","STAM","AKT1",
    ],
    "KEGG: ECM-receptor interaction": [
        "COL1A1","COL1A2","COL2A1","COL4A1","FN1","LAMA1","LAMA2","LAMB1",
        "LAMC1","TNC","THBS1","VTN","HSPG2","CD44","SDC1","ITGA1","ITGA2",
        "ITGAV","ITGB1","ITGB3","ITGB4","ITGB6","DAG1","RELN","AGRN",
    ],
    "KEGG: VEGF signaling": [
        "VEGFA","VEGFB","VEGFC","FLT1","KDR","FLT4","NRP1","HRAS","PIK3R1",
        "AKT1","MAPK1","MAPK3","PLCG1","PTPN11","SRC","PTK2","NOS3",
        "SPHK1","SPHK2","CDC42","RAC1","CALN1","CALM1","PPP3CA",
    ],
    "KEGG: Complement and coagulation": [
        "C1QA","C1QB","C1QC","C2","C3","C4A","C4B","C5","C6","C7","C8A","C9",
        "CFB","CFD","CFH","CFI","MASP1","MBL2","F2","F3","F5","F7","F8","F9",
        "F10","F13A1","PROS1","PROC","THBD","PLAT","PLAU","PLAUR",
    ],
    "Hallmark: Inflammatory response": [
        "IL6","TNF","CXCL8","IL1B","PTGS2","CCL2","ICAM1","VCAM1","SELE",
        "MMP1","MMP3","MMP9","NFKB1","RELA","IRF1","STAT1","IL6ST","IL10",
        "TGFB1","IL23A","IL12B","CXCL10","CCL5","CXCL1","CXCL2","CXCL3",
    ],
    "Hallmark: Estrogen response early": [
        "ESR1","GREB1","PGR","TFF1","MYB","CCND1","BCL2","MUC1","PRLR",
        "IGFBP4","IGFBP5","AGR2","FOXA1","AREG","WISP2","AP1B1","ERBB2",
        "SLC22A5","KRT13","CELSR2","RHOU","PREX1","PTPRM","EGR3",
    ],
    "Hallmark: Estrogen response late": [
        "ESR1","GREB1","TFF1","PGR","MYB","CCND1","BCL2","PRLR","IGFBP4",
        "SLC22A5","FOXA1","AREG","SERPINA3","PTPRT","CELSR2","RHOU","PREX1",
        "KRT13","ERBB2","WISP2","AP1B1","AGR2","MUC1","IGFBP5",
    ],
    "Hallmark: Hypoxia": [
        "VEGFA","HIF1A","LDHA","PGK1","ENO1","ALDOA","PFKL","TPI1","GAPDH",
        "PKM","BNIP3","BNIP3L","ADM","SLC2A1","SLC2A3","CA9","ANGPTL4",
        "P4HA1","MXI1","EGFR","NDRG1","DDIT4","PLAU","HMOX1","PLOD2",
    ],
    "KEGG: Thyroid hormone signaling": [
        "THRA","THRB","RXRA","RXRB","NCOA1","NCOA2","NCOR1","NCOR2","EP300",
        "CREBBP","MED1","HDAC3","ATP1A1","ATP1B1","ATP1B3","SLC16A2","DIO1",
        "DIO2","DIO3","TG","TPO","TSHR","NKX2-1","PAX8","HHEX","FOXA2",
    ],
    "KEGG: Progesterone-mediated oocyte maturation": [
        "PGR","PGRC1","PGRC2","GNRHR","FSHR","LHCGR","CYP19A1","CYP11A1",
        "HSD3B1","HSD3B2","HSD17B1","HSD17B7","STAR","MAPK1","MAPK3",
        "CCNB1","CDK1","CDC25C","WEE2","MOS","MAP2K1","CPEB1","MOS",
    ],
    "KEGG: Toll-like receptor signaling": [
        "TLR1","TLR2","TLR3","TLR4","TLR5","TLR6","TLR7","TLR8","TLR9",
        "MYD88","TICAM1","IRAK1","IRAK4","TRAF6","NFKB1","IRF3","IRF5",
        "IRF7","MAPK8","MAPK9","MAP3K7","IKBKE","TBK1","CXCL8","IL6","TNF",
    ],
}


class LocalORAEngine:
    """Fisher's exact test ORA using the curated endometriosis gene-set library."""

    def run(
        self,
        gene_list: List[str],
        background_size: int = 20000,
        fdr_cutoff: float = 0.05,
    ) -> pd.DataFrame:
        query = {g.upper() for g in gene_list}
        records = []

        for pathway, genes in _LOCAL_GENE_SETS.items():
            gene_set = {g.upper() for g in genes}
            overlap  = sorted(query & gene_set)
            k = len(overlap)
            if k == 0:
                continue
            K = len(gene_set)
            n = len(query)
            N = background_size
            _, p = stats.fisher_exact(
                [[k, K - k], [max(n - k, 0), max(N - n - K + k, 0)]],
                alternative="greater",
            )
            odds = (k / max(n - k, 1)) / (K / max(N - K, 1))
            records.append({
                "pathway":        pathway,
                "p_value":        float(p),
                "z_score":        0.0,
                "combined_score": -np.log10(max(p, 1e-300)) * odds,
                "overlap_genes":  overlap,
                "overlap":        k,
                "gene_set_size":  K,
                "odds_ratio":     float(odds),
            })

        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records)
        _, adj_p, _, _ = multipletests(df["p_value"].values, method="fdr_bh")
        df["adj_p"]           = adj_p
        df["neg_log10_adj_p"] = -np.log10(np.clip(adj_p, np.finfo(float).tiny, 1.0))
        df["library"]         = "KEGG_local"
        df["biology_tags"]    = df["pathway"].apply(tag_pathway_biology)
        return df.sort_values("adj_p").reset_index(drop=True)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _apply_fdr_and_rank(df: pd.DataFrame, fdr_cutoff: float) -> pd.DataFrame:
    """Add pathway_rank and filter. Returns full df sorted by adj_p."""
    if df.empty:
        return df
    if "adj_p" not in df.columns and "p_value" in df.columns:
        _, adj, _, _ = multipletests(df["p_value"].values, method="fdr_bh")
        df["adj_p"] = adj
    if "neg_log10_adj_p" not in df.columns and "adj_p" in df.columns:
        df["neg_log10_adj_p"] = -np.log10(np.clip(df["adj_p"], np.finfo(float).tiny, 1.0))
    if "biology_tags" not in df.columns:
        df["biology_tags"] = df["pathway"].apply(tag_pathway_biology)
    df = df.sort_values("adj_p").reset_index(drop=True)
    df["pathway_rank"] = df.index + 1
    return df


def build_gene_pathway_matrix(
    df: pd.DataFrame,
    top_n: int = 20,
) -> pd.DataFrame:
    """Binary genes × pathways membership matrix for heatmap."""
    top = df.head(top_n).copy()
    all_genes: List[str] = []
    for g in top["overlap_genes"]:
        if isinstance(g, list):
            all_genes.extend(g)
    genes = sorted(set(all_genes))
    mat = pd.DataFrame(0, index=genes, columns=top["pathway"].tolist())
    for _, row in top.iterrows():
        gl = row["overlap_genes"] if isinstance(row["overlap_genes"], list) else []
        for g in gl:
            if g in mat.index:
                mat.loc[g, row["pathway"]] = 1
    return mat


# ── Main orchestrator ─────────────────────────────────────────────────────────

class PathwayAnalyzer:
    """
    Run ORA for a gene list. Tries Enrichr (multi-library); falls back to
    the curated local engine. Saves all results to static CSV files.

    Args:
        config_path: Optional path to config.yaml.
        libraries:   Enrichr library names to query.
    """

    DEFAULT_LIBRARIES = [
        "KEGG_2021_Human",
        "GO_Biological_Process_2023",
        "Reactome_2022",
        "MSigDB_Hallmark_2020",
    ]

    def __init__(
        self,
        config_path: Optional[str] = None,
        libraries: Optional[List[str]] = None,
    ) -> None:
        # Handle cases where an already-loaded DotDict/dict is passed instead of a path string
        if type(config_path).__name__ == 'DotDict' or isinstance(config_path, dict):
            self.cfg = config_path
        else:
            self.cfg = load_config(config_path)
        self.pe_cfg   = self.cfg.pathway_enrichment
        self.libraries = libraries or self.DEFAULT_LIBRARIES
        self._client  = EnrichrClient(timeout=30)
        self._local   = LocalORAEngine()

    def run(
        self,
        gene_list: List[str],
        background_size: int = 20000,
        description: str = "EndoInsight_biomarkers",
    ) -> EnrichmentReport:
        """Run enrichment. Returns EnrichmentReport with results per library."""
        logger.info(
            "PathwayAnalyzer.run() | n_genes=%d | libraries=%s",
            len(gene_list), self.libraries,
        )
        report = EnrichmentReport(gene_list=gene_list, background_size=background_size)

        try:
            with timer("Enrichr enrichment"):
                list_id = self._client.submit(gene_list, description)
                time.sleep(0.5)
                for lib in self.libraries:
                    label = ENRICHR_LIBRARIES.get(lib, lib)
                    raw   = self._client.fetch(list_id, lib)
                    df    = self._client.parse(raw, label)
                    df    = _apply_fdr_and_rank(df, self.pe_cfg.p_value_cutoff)
                    report.results[label] = df
                    n_sig = int((df["adj_p"] <= self.pe_cfg.p_value_cutoff).sum()) if not df.empty else 0
                    logger.info("  %s: %d rows | %d significant", label, len(df), n_sig)

        except Exception as exc:
            logger.warning("Enrichr unavailable (%s) — using local ORA.", exc)
            with timer("Local ORA"):
                df_local = self._local.run(
                    gene_list,
                    background_size=background_size,
                    fdr_cutoff=self.pe_cfg.p_value_cutoff,
                )
                df_local = _apply_fdr_and_rank(df_local, self.pe_cfg.p_value_cutoff)
                report.results["KEGG_local"] = df_local
                n_sig = int((df_local["adj_p"] <= self.pe_cfg.p_value_cutoff).sum()) if not df_local.empty else 0
                logger.info("Local ORA: %d rows | %d significant", len(df_local), n_sig)

        return report

    def run_severity_comparison(
        self,
        mild_genes: List[str],
        severe_genes: List[str],
        background_size: int = 20000,
    ) -> Tuple[EnrichmentReport, EnrichmentReport]:
        logger.info("Severity-stratified pathway analysis.")
        mild_r  = self.run(mild_genes,   background_size, "EndoInsight_mild")
        sev_r   = self.run(severe_genes, background_size, "EndoInsight_severe")
        return mild_r, sev_r

    def summarise(
        self,
        report: EnrichmentReport,
        n_top: int = 30,
        fdr_cutoff: Optional[float] = None,
    ) -> pd.DataFrame:
        """Flat de-duplicated summary of top pathways across all libraries."""
        fdr = fdr_cutoff or self.pe_cfg.p_value_cutoff
        all_df = report.all_results()
        if all_df.empty:
            return pd.DataFrame()

        keep = [c for c in [
            "library","pathway","adj_p","neg_log10_adj_p","p_value",
            "combined_score","z_score","overlap","gene_set_size",
            "overlap_genes","biology_tags","pathway_rank","odds_ratio",
        ] if c in all_df.columns]

        sig = all_df[all_df["adj_p"] <= fdr][keep] if "adj_p" in all_df.columns else all_df[keep]
        # De-duplicate by pathway name keeping best adj_p
        sig = (
            sig.sort_values("adj_p")
            .drop_duplicates(subset=["pathway"], keep="first")
            .head(n_top)
            .reset_index(drop=True)
        )
        sig["pathway_rank"] = sig.index + 1
        return sig

    def save_outputs(
        self,
        report: EnrichmentReport,
        out_dir: str,
        prefix: str = "",
    ) -> Dict[str, str]:
        """
        Save all enrichment outputs as static CSV files.

        Returns dict of {label: filepath}.
        """
        out = ensure_dir(out_dir)
        saved: Dict[str, str] = {}

        # Per-library files
        for lib, df in report.results.items():
            if df.empty:
                continue
            # Serialize overlap_genes list to JSON string for CSV storage
            df_save = df.copy()
            if "overlap_genes" in df_save.columns:
                df_save["overlap_genes"] = df_save["overlap_genes"].apply(
                    lambda x: json.dumps(x) if isinstance(x, list) else x
                )
            fname = f"{prefix}pathway_{lib.lower().replace(' ','_')}.csv"
            fpath = str(out / fname)
            df_save.to_csv(fpath, index=False)
            saved[lib] = fpath
            logger.info("Saved %s → %s", lib, fpath)

        # Summary file
        summary = self.summarise(report)
        if not summary.empty:
            df_sum = summary.copy()
            if "overlap_genes" in df_sum.columns:
                df_sum["overlap_genes"] = df_sum["overlap_genes"].apply(
                    lambda x: json.dumps(x) if isinstance(x, list) else x
                )
            sum_path = str(out / f"{prefix}pathway_summary.csv")
            df_sum.to_csv(sum_path, index=False)
            saved["summary"] = sum_path
            logger.info("Pathway summary → %s", sum_path)

        # Gene–pathway matrix
        if not summary.empty and "overlap_genes" in summary.columns:
            try:
                mat = build_gene_pathway_matrix(summary, top_n=15)
                mat_path = str(out / f"{prefix}gene_pathway_matrix.csv")
                mat.to_csv(mat_path)
                saved["gene_pathway_matrix"] = mat_path
            except Exception as exc:
                logger.warning("Could not build gene-pathway matrix: %s", exc)

        return saved