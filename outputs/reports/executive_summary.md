# EndoInsight Analysis Report — GSE51981
**Version:** 1.0.0  
**Generated:** 2026-06-07 15:59  
**Platform:** Affymetrix HG-U133 Plus 2.0 (GPL570)  

> ⚠️ Research use only. Not a clinical or diagnostic tool.

## Dataset Summary

| Property | Value |
|----------|-------|
| Total Samples | 148 |
| Endometriosis | 77 (52.0%) |
| Non-Endometriosis | 71 (48.0%) |
| Severity: Moderate/Severe | 49 |
| Severity: Uterine Pelvic Pathology | 37 |
| Severity: No Uterine Pelvic Pathology | 34 |
| Severity: Minimal/Mild | 28 |
| Distinct tissue phases | 5 |

## Dimensionality Reduction

## Top 20 Consensus Biomarkers


## SHAP Feature Importance (Top 15)


## Pathway Enrichment

_Pathway results not available. Run Phase 3._

## Methods

| Step | Method |
|------|--------|
| Preprocessing | IQR variance filter · per-sample z-score |
| Probe mapping | Affymetrix GPL570 · max-probe aggregation |
| Dim. reduction | PCA → UMAP (umap-learn) |
| Biomarker ranking | RF · XGBoost · MI · t-test · Mann-Whitney · LASSO |
| Consensus scoring | Borda count + weighted rank aggregation |
| Explainability | TreeSHAP (XGBoost, interventional) |
| Pathway enrichment | Enrichr ORA (KEGG · GO BP · Reactome · Hallmark) · BH FDR |

---
_EndoInsight identifies statistical gene expression associations._
_All findings require independent experimental validation._