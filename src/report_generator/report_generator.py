"""
src/report_generator/report_generator.py
=========================================
Reads all static pipeline outputs and generates:
  1. outputs/reports/executive_summary.md   — Markdown executive summary
  2. outputs/reports/analysis_report.html   — Full styled HTML report
  3. outputs/reports/analysis_report.json   — Machine-readable JSON
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── HTML template ─────────────────────────────────────────────────────────────
_HTML_CSS = """
<style>
body{font-family:'Inter',Arial,sans-serif;max-width:1100px;margin:0 auto;
     padding:2rem;color:#2D2D2D;line-height:1.6;background:#fff}
h1{color:#1e3c72;border-bottom:3px solid #1e3c72;padding-bottom:.5rem}
h2{color:#457B9D;margin-top:2rem}
h3{color:#555}
.kpi-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin:1.5rem 0}
.kpi{background:#f8f9fa;border-left:4px solid #2a5298;padding:1rem;border-radius:4px}
.kpi .val{font-size:1.8rem;font-weight:bold;color:#2a5298}
.kpi .lbl{font-size:.85rem;color:#666}
table{width:100%;border-collapse:collapse;margin:1rem 0;font-size:.9rem}
th{background:#457B9D;color:#fff;padding:.5rem .75rem;text-align:left}
td{padding:.4rem .75rem;border-bottom:1px solid #e0e0e0}
tr:nth-child(even){background:#f8f9fa}
.warn{background:#fff3cd;border-left:4px solid #ffc107;padding:.75rem;
      border-radius:4px;margin:.5rem 0}
.footer{margin-top:3rem;padding-top:1rem;border-top:1px solid #e0e0e0;
        color:#888;font-size:.8rem}
</style>
"""


class ExecutiveReportGenerator:
    """
    Compile a full analysis report from static pipeline output files.
    All heavy computation is assumed complete; this class only reads
    parquet/CSV files and formats them into clean presentation layers.
    """

    def __init__(self, config: dict) -> None:
        self.config = config
        
        # Pull required project naming parameters safely from dictionary configuration
        project_cfg = config.get("project", {})
        self.project_name = project_cfg.get("name", "EndoInsight")
        self.version = project_cfg.get("version", "1.0.0")
        self.geo_accession = project_cfg.get("geo_accession", "GSE51981")
        
        # Set up dictionary memory layer
        self._d: Dict[str, Any] = {}

    # ── Orchestrator Hook Method ──────────────────────────────────────────────

    def generate_html_report(self, processed_dir: Path, output_dir: Path) -> Path:
        """
        Orchestrator entry method used by main.py to pull calculated matrices 
        and render them to disk.
        """
        self.proc_dir = Path(processed_dir)
        self.rep_dir = Path(output_dir)
        
        # Ensure directories exist structural-wise before execution run
        self.rep_dir.mkdir(parents=True, exist_ok=True)
        
        # Run loader loop
        self.load_all()
        
        # Generate all three analytical artifacts downstream
        self.generate_markdown()
        self.generate_json()
        
        return self.generate_html()

    # ── Loader ────────────────────────────────────────────────────────────────

    def load_all(self) -> ExecutiveReportGenerator:
        """Load every available pipeline artifact into self._d."""

        def _pq(name: str) -> pd.DataFrame:
            p = self.proc_dir / f"{name}.parquet"
            return pd.read_parquet(p) if p.exists() else pd.DataFrame()

        def _csv(name: str) -> pd.DataFrame:
            p = self.rep_dir / f"{name}.csv"
            if p.exists():
                return pd.read_csv(p)
            p2 = self.proc_dir / f"{name}.csv"
            return pd.read_csv(p2) if p2.exists() else pd.DataFrame()

        def _txt(name: str) -> str:
            p = self.rep_dir / name
            return p.read_text(encoding="utf-8") if p.exists() else ""

        # Load matrices from data sink structures safely
        self._d = {
            "meta":          _pq("metadata"), # Re-aligned map key to match target outputs
            "X_train":       _pq("X_train"),
            "consensus":     _pq("consensus_scores"),
            "shap_global":   _csv("shap_global_importance"),
            "pathways":      _csv("pathway_summary"),
            "top_bm":        _csv("top_biomarkers"),
            "scree":         _csv("pca_scree"),
            "rankings":      _pq("biomarker_rankings"),
            "validation":    _txt("validation_report.txt"),
        }

        # Handle backward compatibility transformations if meta matrix was named meta_full
        if self._d["meta"].empty:
            self._d["meta"] = _pq("meta_full")

        # Derive top biomarkers if dedicated file missing
        if self._d["top_bm"].empty and not self._d["consensus"].empty:
            c = self._d["consensus"]
            score_col = "composite_score" if "composite_score" in c.columns else c.columns[0]
            self._d["top_bm"] = c.nlargest(50, score_col).reset_index()

        logger.info("ExecutiveReportGenerator successfully loaded all analytical variables.")
        return self

    # ── Markdown ──────────────────────────────────────────────────────────────

    def generate_markdown(self, filename: str = "executive_summary.md") -> Path:
        lines: list[str] = []

        lines += [
            f"# {self.project_name} Analysis Report — {self.geo_accession}",
            f"**Version:** {self.version}  ",
            f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}  ",
            f"**Platform:** Affymetrix HG-U133 Plus 2.0 (GPL570)  ",
            "",
            "> ⚠️ Research use only. Not a clinical or diagnostic tool.",
            "",
        ]

        # Dataset Summary Section
        meta = self._d["meta"]
        lines += ["## Dataset Summary", ""]
        if not meta.empty:
            lines.append(f"| Property | Value |")
            lines.append(f"|----------|-------|")
            lines.append(f"| Total Samples | {len(meta)} |")
            if "endometriosis_status" in meta.columns:
                for cls, n in meta["endometriosis_status"].value_counts().items():
                    lines.append(f"| {cls} | {n} ({100*n/len(meta):.1f}%) |")
            if "severity" in meta.columns:
                for sev, n in meta["severity"].value_counts().items():
                    lines.append(f"| Severity: {sev} | {n} |")
            if "tissue_phase" in meta.columns:
                lines.append(f"| Distinct tissue phases | {meta['tissue_phase'].nunique()} |")
        lines.append("")

        # Dimensionality reduction
        scree = self._d["scree"]
        lines += ["## Dimensionality Reduction", ""]
        if not scree.empty and "explained_variance_pct" in scree.columns:
            pc1 = scree.iloc[0]["explained_variance_pct"]
            pc2 = scree.iloc[1]["explained_variance_pct"] if len(scree) > 1 else 0
            n90 = int(np.searchsorted(scree["cumulative_variance_pct"].values, 90)) + 1 \
                if "cumulative_variance_pct" in scree.columns else "—"
            lines += [
                f"- **PC1** explains **{pc1:.1f}%** of variance",
                f"- **PC2** explains **{pc2:.1f}%** of variance",
                f"- **{n90} PCs** needed to capture ≥90% of total variance",
                "",
            ]

        # Top biomarkers
        tb = self._d["top_bm"]
        lines += ["## Top 20 Consensus Biomarkers", ""]
        if not tb.empty:
            gene_c  = next((c for c in ["gene","feature"] if c in tb.columns), None)
            score_c = "composite_score" if "composite_score" in tb.columns else tb.columns[0]
            cons_c  = "consistency" if "consistency" in tb.columns else None
            tm_c    = "top_method" if "top_method" in tb.columns else None

            header = "| Rank | Gene | Score | Consistency | Top Method |"
            sep    = "|------|------|-------|-------------|------------|"
            lines += [header, sep]
            for i, (_, row) in enumerate(tb.head(20).iterrows()):
                gene  = row[gene_c] if gene_c else str(row.name)
                score = f"{row[score_c]:.4f}" if score_c in row.index and isinstance(row[score_c], float) else "—"
                cons  = f"{row[cons_c]:.2f}"  if cons_c and cons_c in row.index and isinstance(row[cons_c], float) else "—"
                tm    = row[tm_c] if tm_c and tm_c in row.index else "—"
                lines.append(f"| {i+1} | **{gene}** | {score} | {cons} | {tm} |")
        lines.append("")

        # SHAP
        shap = self._d["shap_global"]
        lines += ["## SHAP Feature Importance (Top 15)", ""]
        if not shap.empty:
            lines += ["| Rank | Gene | Mean \\|SHAP\\| | Direction |", "|------|------|-------------|-----------|"]
            for _, row in shap.head(15).iterrows():
                direction = "↑ Endo" if row.get("mean_shap", 0) > 0 else "↓ Endo"
                lines.append(
                    f"| {int(row['rank'])} | **{row['feature']}** "
                    f"| {row['mean_abs_shap']:.5f} | {direction} |"
                )
        lines.append("")

        # Pathways
        pw = self._d["pathways"]
        lines += ["## Pathway Enrichment", ""]
        if not pw.empty:
            n_sig = int((pw["adj_p"] <= 0.05).sum()) if "adj_p" in pw.columns else len(pw)
            lines.append(f"**{n_sig} significant pathways** (FDR < 0.05)")
            lines.append("")
            lines += ["| Pathway | Library | adj. p | Overlap | Biology |",
                      "|---------|---------|--------|---------|---------|"]
            for _, row in pw.head(20).iterrows():
                p_str = f"{row['adj_p']:.2e}" if "adj_p" in row else "—"
                lib   = row.get("library","—")
                ovlp  = row.get("overlap","—")
                bio   = row.get("biology_tags","—")
                pw_name = str(row.get("pathway","—"))[:55]
                lines.append(f"| {pw_name} | {lib} | {p_str} | {ovlp} | {bio} |")
        else:
            lines.append("_Pathway results not available. Run Phase 3._")
        lines.append("")

        # Methods Mapping Meta Data Block
        lines += [
            "## Methods",
            "",
            "| Step | Method |",
            "|------|--------|",
            "| Preprocessing | IQR variance filter · per-sample z-score |",
            "| Probe mapping | Affymetrix GPL570 · max-probe aggregation |",
            "| Dim. reduction | PCA → UMAP (umap-learn) |",
            "| Biomarker ranking | RF · XGBoost · MI · t-test · Mann-Whitney · LASSO |",
            "| Consensus scoring | Borda count + weighted rank aggregation |",
            "| Explainability | TreeSHAP (XGBoost, interventional) |",
            "| Pathway enrichment | Enrichr ORA (KEGG · GO BP · Reactome · Hallmark) · BH FDR |",
            "",
            "---",
            f"_{self.project_name} identifies statistical gene expression associations._",
            "_All findings require independent experimental validation._",
        ]

        out = self.rep_dir / filename
        out.write_text("\n".join(lines), encoding="utf-8")
        logger.info("Markdown executive report successfully rendered to disk.")
        return out

    # ── HTML ──────────────────────────────────────────────────────────────────

    def generate_html(self, filename: str = "analysis_report.html") -> Path:
        meta  = self._d["meta"]
        tb    = self._d["top_bm"]
        shap  = self._d["shap_global"]
        pw    = self._d["pathways"]
        scree = self._d["scree"]

        n_endo = int((meta["endometriosis_status"] == "Endometriosis").sum()) \
            if not meta.empty and "endometriosis_status" in meta.columns else "—"
        n_non  = int((meta["endometriosis_status"] == "Non-Endometriosis").sum()) \
            if not meta.empty and "endometriosis_status" in meta.columns else "—"
        n_bm   = len(tb)
        n_pw   = int((pw["adj_p"] <= 0.05).sum()) if not pw.empty and "adj_p" in pw.columns else len(pw)

        # KPI cards Grid Layout
        kpis = f"""
<div class="kpi-grid">
  <div class="kpi"><div class="val">{len(meta) if not meta.empty else '—'}</div><div class="lbl">Total Samples</div></div>
  <div class="kpi"><div class="val">{n_endo}</div><div class="lbl">Endometriosis</div></div>
  <div class="kpi"><div class="val">{n_bm}</div><div class="lbl">Consensus Biomarkers</div></div>
  <div class="kpi"><div class="val">{n_pw}</div><div class="lbl">Enriched Pathways</div></div>
</div>"""

        # Biomarker table
        bm_rows = ""
        if not tb.empty:
            gene_c  = next((c for c in ["gene","feature"] if c in tb.columns), None)
            score_c = "composite_score" if "composite_score" in tb.columns else tb.columns[0]
            cons_c  = "consistency" if "consistency" in tb.columns else None
            tm_c    = "top_method" if "top_method" in tb.columns else None
            for i, (_, row) in enumerate(tb.head(20).iterrows()):
                gene  = row[gene_c] if gene_c else str(row.name)
                score = f"{row[score_c]:.4f}" if isinstance(row.get(score_c), float) else "—"
                cons  = f"{row[cons_c]:.2f}"  if cons_c and isinstance(row.get(cons_c), float) else "—"
                tm    = row.get(tm_c, "—") if tm_c else "—"
                bm_rows += f"<tr><td>{i+1}</td><td><b>{gene}</b></td><td>{score}</td><td>{cons}</td><td>{tm}</td></tr>"

        bm_table = f"""
<h2>Top 20 Consensus Biomarkers</h2>
<table><thead><tr><th>#</th><th>Gene</th><th>Composite Score</th>
<th>Consistency</th><th>Top Method</th></tr></thead>
<tbody>{bm_rows}</tbody></table>"""

        # SHAP table
        shap_rows = ""
        if not shap.empty:
            for _, row in shap.head(15).iterrows():
                direction = "↑ Endo" if row.get("mean_shap", 0) > 0 else "↓ Endo"
                shap_rows += (
                    f"<tr><td>{int(row['rank'])}</td><td><b>{row['feature']}</b></td>"
                    f"<td>{row['mean_abs_shap']:.5f}</td><td>{direction}</td></tr>"
                )
        shap_table = f"""
<h2>SHAP Feature Importance (Top 15)</h2>
<table><thead><tr><th>Rank</th><th>Gene</th><th>Mean |SHAP|</th><th>Direction</th></tr></thead>
<tbody>{shap_rows}</tbody></table>"""

        # Pathway table
        pw_rows = ""
        if not pw.empty:
            for _, row in pw.head(20).iterrows():
                p_str  = f"{row['adj_p']:.2e}" if "adj_p" in row else "—"
                pw_name = str(row.get("pathway","—"))[:60]
                pw_rows += (
                    f"<tr><td>{pw_name}</td><td>{row.get('library','—')}</td>"
                    f"<td>{p_str}</td><td>{row.get('overlap','—')}</td>"
                    f"<td>{row.get('biology_tags','—')}</td></tr>"
                )
        pw_table = f"""
<h2>Pathway Enrichment (FDR &lt; 0.05)</h2>
{"<p><em>No results — run Phase 3.</em></p>" if pw.empty else
 f"<table><thead><tr><th>Pathway</th><th>Library</th><th>adj. p</th><th>Overlap</th><th>Biology</th></tr></thead>"
 f"<tbody>{pw_rows}</tbody></table>"}"""

        # PCA summary
        pca_summary = ""
        if not scree.empty and "explained_variance_pct" in scree.columns:
            pc1 = scree.iloc[0]["explained_variance_pct"]
            pc2 = scree.iloc[1]["explained_variance_pct"] if len(scree) > 1 else 0
            n90 = int(np.searchsorted(scree["cumulative_variance_pct"].values, 90)) + 1 \
                if "cumulative_variance_pct" in scree.columns else "—"
            pca_summary = (
                f"<h2>Dimensionality Reduction</h2>"
                f"<p>PC1: <b>{pc1:.1f}%</b> &nbsp;|&nbsp; PC2: <b>{pc2:.1f}%</b> &nbsp;|&nbsp;"
                f" <b>{n90} PCs</b> to explain ≥90% variance.</p>"
            )

        methods = """
<h2>Methods</h2>
<table><thead><tr><th>Step</th><th>Approach</th></tr></thead><tbody>
<tr><td>Preprocessing</td><td>IQR variance filter · z-score normalisation · top-5000 feature selection</td></tr>
<tr><td>Probe mapping</td><td>Affymetrix GPL570 annotation · max-probe aggregation per gene</td></tr>
<tr><td>Dim. reduction</td><td>PCA (sklearn) → UMAP (umap-learn)</td></tr>
<tr><td>Biomarker ranking</td><td>Random Forest · XGBoost (gain) · Mutual Information · t-test · Mann-Whitney U · LASSO</td></tr>
<tr><td>Consensus scoring</td><td>Borda count + weighted rank aggregation + consistency metric</td></tr>
<tr><td>Explainability</td><td>TreeSHAP — interventional, XGBoost model</td></tr>
<tr><td>Pathway enrichment</td><td>Enrichr ORA (KEGG · GO BP · Reactome · Hallmark) · BH FDR correction</td></tr>
</tbody></table>"""

        disclaimer = f"""
<div class="warn">
<b>⚠️ Research Use Only</b><br>
{self.project_name} identifies statistical gene expression associations with endometriosis.
It is NOT a clinical or diagnostic tool. All biomarker associations require
independent experimental validation before any biological or clinical conclusions
can be drawn.
</div>"""

        body = (
            f"<h1>🔬 {self.project_name} Analysis Report</h1>"
            f"<p><b>Dataset:</b> {self.geo_accession} &nbsp;|&nbsp;"
            f" <b>Platform:</b> Affymetrix HG-U133 Plus 2.0 &nbsp;|&nbsp;"
            f" <b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>"
            f"{kpis}{pca_summary}{bm_table}{shap_table}{pw_table}{methods}{disclaimer}"
            f"<div class='footer'>{self.project_name} v{self.version} · "
            f"{self.geo_accession} · Research use only.</div>"
        )

        html = (
            "<!DOCTYPE html><html lang='en'><head>"
            f"<meta charset='UTF-8'><title>{self.project_name} Report</title>"
            f"{_HTML_CSS}</head><body>{body}</body></html>"
        )
        out = self.rep_dir / filename
        out.write_text(html, encoding="utf-8")
        logger.info("HTML interactive summary report successfully compiled to disk.")
        return out

    # ── JSON ──────────────────────────────────────────────────────────────────

    def generate_json(self, filename: str = "analysis_report.json") -> Path:
        meta = self._d["meta"]
        tb   = self._d["top_bm"]
        shap = self._d["shap_global"]
        pw   = self._d["pathways"]

        gene_c  = next((c for c in ["gene","feature"] if c in tb.columns), None) if not tb.empty else None
        score_c = "composite_score" if not tb.empty and "composite_score" in tb.columns else (tb.columns[0] if not tb.empty else None)

        report: Dict[str, Any] = {
            "metadata": {
                "project":   self.project_name,
                "version":   self.version,
                "accession": self.geo_accession,
                "generated": datetime.now().isoformat(),
            },
            "dataset": {
                "n_samples":  int(len(meta)) if not meta.empty else 0,
                "class_dist": (
                    meta["endometriosis_status"].value_counts().to_dict()
                    if not meta.empty and "endometriosis_status" in meta.columns else {}
                ),
                "severity": (
                    meta["severity"].value_counts().to_dict()
                    if not meta.empty and "severity" in meta.columns else {}
                ),
            },
            "top_biomarkers": [],
            "shap_top15":     [],
            "pathway_top20":  [],
        }

        # Biomarkers
        if not tb.empty and gene_c and score_c:
            for _, row in tb.head(50).iterrows():
                entry: Dict[str, Any] = {"gene": str(row[gene_c])}
                for col in [score_c, "consistency", "top_method", "composite_rank"]:
                    if col in row.index:
                        val = row[col]
                        entry[col] = float(val) if isinstance(val, (float, np.floating)) else val
                report["top_biomarkers"].append(entry)

        # SHAP
        if not shap.empty:
            for _, row in shap.head(15).iterrows():
                report["shap_top15"].append({
                    "rank":          int(row["rank"]),
                    "feature":       str(row["feature"]),
                    "mean_abs_shap": float(row["mean_abs_shap"]),
                    "mean_shap":     float(row.get("mean_shap", 0.0)),
                })

        # Pathways
        if not pw.empty:
            for _, row in pw.head(20).iterrows():
                entry = {}
                for col in ["pathway","library","adj_p","overlap","gene_set_size","biology_tags"]:
                    if col in row.index:
                        val = row[col]
                        entry[col] = float(val) if isinstance(val, (float, np.floating)) else val
                report["pathway_top20"].append(entry)

        out = self.rep_dir / filename
        out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        logger.info("JSON analytical machine schema structure written successfully.")
        return out