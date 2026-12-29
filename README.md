# Radiographic Endpoints Poorly Predict Survival Across Phase III Hepatocellular Carcinoma Trials: A Registry and Regulatory Audit

> **Important Scope & Naming Clarification (`-ipd-` Legacy Slug):** The token `-ipd-` in this repository's legacy URL slug (`hcc-phase3-ipd-nph-surrogate-audit`) reflects an early project naming convention retained solely to preserve link permanence. **This study uses zero individual-patient data (IPD) and zero graphical Kaplan–Meier curve digitization.** All analyses rely strictly on publicly accessible aggregate trial-level registry records (ClinicalTrials.gov API v2), US FDA Drugs@FDA / openFDA labels, EU EMA EPAR dossiers, ESMO-MCBS v2.0 scorecards, and peer-reviewed publications.

Reproducible Python (`3.10.20`) and R (`4.5.3`) meta-epidemiological audit of radiographic surrogate endpoints across all four Phase III hepatocellular carcinoma (HCC) settings (curative adjuvant, locoregional TACE + immunotherapy, first-line systemic, and second-line systemic) through December 11, 2026.

## Key Verification Highlights
- **Dual-Engine Parity:** **800/800** independent Python 3.10.20 × R 4.5.3 (`digits = NA`) primary and sensitivity checks pass at machine precision (`max_abs_diff = 7.07 × 10⁻⁹`, `< 1 × 10⁻⁸`, `0 NaN`), with single-step `Decimal ROUND_HALF_UP` rounding (`results/stats_ledger.json`).
- **Surrogacy & External Calibration:** 19 core paired landmark trials (ITT N = 12,538; 28 all-era ITT N = 16,284), internal leave-one-out cross-validation (`Q² = 0.066`), 9 held-out registry-native external test calibration (`Q²_ext = 0.121`), superiority-only (`k = 17`, `R² = 0.305`), uniform RECIST 1.1 (`k = 18`, `R² = 0.219`), correlated-error `β_EIV(ρ)`, and formal line-adjusted REML–HK meta-regression (`P = 0.0085`).
- **Fréchet–Hoeffding-Bounded Same-Cut mRECIST vs RECIST 1.1 Audit:** Exact per-trial correlation upper bounds `ρ_max,i`, truncated sensitivity `ρ_eff,i = min(ρ_target, ρ_max,i)` (`ρ_target ∈ {0.30, 0.50}`), normalized concordance `κ ∈ {0.50, 0.70, 1.00}`, control-arm ORR ratio (`1.64×`, `P = 0.005`), and between-arm relative response ratio (`RRR = 0.965`, `P = 0.60`; nested `0.996`, `P = 0.95`).
- **Registry-Wide Dropout & Two-Tier Informative-Censoring Stress Scenarios (`λ*`):** Deterministic 44-trial ClinicalTrials.gov flow mapping with 4-component non-administrative closure (`ΔAE`, `ΔWithdrawal`, `ΔLTFU`, `ΔPhys./Prot.`), Tier A imaging-censoring-derived vs Tier B unbounded proxy stratification, variance-factor sensitivity grid `c ∈ {0.0, 0.25, 0.50, 1.00}` (invariant `3/12` primary fragility), and KEYNOTE-394 FDA-label HBV+ 2-arm sensitivity.
- **Exact Transatlantic Regulatory Calendar Lags & Etiology Sensitivity:** Exact Drugs@FDA and European Commission decision calendar lags across 7 contemporary shared regular Phase III indications (`median +83 days`, `IQR −15.0 to +112.0 days`; `results/regulatory_lags_exact.csv`), plus side-by-side untruncated HK vs modified Knapp–Hartung (`mKH`) etiology inference (`Non-viral OS HR 0.882`: HK `P = 0.036` vs mKH `0.768–1.013`, `P = 0.069`).

> **Versioning note:** The immutable `v1.0-submitted` tag preserves the initial submission snapshot, while the `main` branch provides the updated reproducible analysis suite and frozen aggregate results.

## Contents

### `code/`
- `code/reproduce_from_frozen_csv.sh` — One-command zero-network standalone verification (`800/800` R × Python checks + all 6 figures) directly from frozen aggregate CSVs in `results/`
- `code/01_fetch_stage1_data.py` — Live ClinicalTrials.gov v2, FDA/openFDA, EMA EPAR, and ESMO-MCBS v2.0 fetcher
- `code/01b_fetch_etiology_subgroups.py` / `code/01b_fetch_pmc_etiology_oa.py` — Etiology subgroup extraction utilities
- `code/02_run_analysis.py` — Stage-1 registry curation and screening pipeline
- `code/02b_run_censoring_and_surrogacy_audit.py` — Full-precision Python 3.10 primary & sensitivity analytical engine
- `code/02c_independent_verify_R453.R` — Independent R 4.5.3 full-precision verification engine (`digits = NA`)
- `code/02d_cross_verify_py_r.py` — Machine-precision Python × R cross-verifier (`800/800` checks) & `Decimal ROUND_HALF_UP` ledger generator
- `code/03_generate_figures.py` — Publication-grade vector PDF (`Figure_1..3.pdf`) and 300-DPI PNG (`Figure_S1..S3.png`) generator
- `code/pubmed_utils.py` / `code/trial_registry.py` — Metadata & PubMed verification helpers

### `results/` (Frozen Full-Precision Aggregate Outputs)
- `results/all_28_paired_fullprec.csv`
- `results/etiology_fullprec.csv`
- `results/mrecist_orr_fullprec.csv`
- `results/mrecist_pfs_fullprec.csv`
- `results/participant_flow_fullprec.csv`
- `results/tipping_point_fullprec.csv`
- `results/regulatory_lags_exact.csv`
- `results/python_fullprec_raw.json`
- `results/r453_independent_verify.json`
- `results/stats_ledger.json`
- Stage-1 reference tables: `all_paired_hr_hcc_rcts.csv`, `ctgov_phase3_hcc_flow_mapped.csv`, `esmo_mcbs_hcc_scorecards.csv`, `etiology_viral_vs_nonviral.csv`, `landmark_20_hcc_rcts.csv`, `master_results.json`

### `environment/`
- `environment/manifest_sha256.json` — SHA-256 cryptographic manifest of every script and frozen result file
- `environment/python_environment.txt` — Python 3.10.20 package versions
- `environment/r_session_info.txt` — R 4.5.3 session metadata

## Quick Reproduction (Zero-Network Frozen-CSV Entrypoint)

Verify all **800/800** Python × R checks (`< 1 × 10⁻⁸`) and regenerate all 6 figures directly from the frozen aggregate CSVs in under 10 seconds:

```bash
bash code/reproduce_from_frozen_csv.sh
```

Or run the full end-to-end live-fetch pipeline from public APIs (requires internet access):

```bash
python3 code/01_fetch_stage1_data.py
python3 code/01b_fetch_etiology_subgroups.py
python3 code/02_run_analysis.py
python3 code/02b_run_censoring_and_surrogacy_audit.py
Rscript code/02c_independent_verify_R453.R results
python3 code/02d_cross_verify_py_r.py results
python3 code/03_generate_figures.py results figures_repro
```

## License

Released under the MIT License (see `LICENSE`).
