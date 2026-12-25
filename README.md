# Radiographic Endpoints Poorly Predict Survival Across Phase III Hepatocellular Carcinoma Trials: A Registry and Regulatory Audit

Reproducible Python (3.10) and R (4.5.3) meta-epidemiological audit of radiographic surrogate endpoints, trial-level surrogacy attenuation, participant-flow asymmetric attrition, unit-consistent two-tier informative-censoring tipping-point stress bounds, non-proportional hazards, viral versus non-viral immunotherapy etiology subgroups, full-precision dual-engine R 4.5.3 cross-verification (`digits = NA`, 524/524 checks), vector figure generation, and frozen aggregate outputs across Phase III hepatocellular carcinoma randomized controlled trials.

> **Versioning note:** The immutable `v1.0-submitted` tag preserves the initial submission snapshot, while the `main` branch provides the updated reproducible analysis suite and frozen aggregate results.

## Contents

### `code/`
- `code/01_fetch_stage1_data.py`
- `code/01b_fetch_etiology_subgroups.py`
- `code/01b_fetch_pmc_etiology_oa.py`
- `code/02_run_analysis.py`
- `code/02b_run_censoring_and_surrogacy_audit.py`
- `code/02c_independent_verify_R453.R`
- `code/02d_cross_verify_py_r.py`
- `code/03_generate_figures.py`
- `code/pubmed_utils.py`
- `code/trial_registry.py`

### `results/`
- `results/all_28_paired_fullprec.csv`
- `results/all_paired_hr_hcc_rcts.csv`
- `results/ctgov_phase3_hcc_flow_mapped.csv`
- `results/esmo_mcbs_hcc_scorecards.csv`
- `results/etiology_fullprec.csv`
- `results/etiology_viral_vs_nonviral.csv`
- `results/landmark_20_hcc_rcts.csv`
- `results/master_results.json`
- `results/mrecist_orr_fullprec.csv`
- `results/mrecist_pfs_fullprec.csv`
- `results/participant_flow_fullprec.csv`
- `results/python_fullprec_raw.json`
- `results/r453_independent_verify.json`
- `results/stats_ledger.json`
- `results/tipping_point_fullprec.csv`
- `results/tipping_point_hcc_trials.csv`

### `environment/`
- `environment/manifest_sha256.json`
- `environment/python_environment.txt`
- `environment/r_session_info.txt`

## Public Data Access

All analyses rely exclusively on open-access public sources: ClinicalTrials.gov API v2 participant-flow and outcome registries, US FDA Drugs@FDA / EMA EPAR regulatory dossiers, ESMO-MCBS scorecards, and open-access PubMed / Europe PMC trial publications.

## Reproduction

1. Install Python 3.10 and R 4.5.3 dependencies recorded in `environment/python_environment.txt` and `environment/r_session_info.txt`.
2. Verify SHA-256 integrity of all scripts and frozen aggregate outputs against `environment/manifest_sha256.json`.
3. Execute the analytical, independent R 4.5.3 cross-verification, and figure-generation scripts in order:

```bash
python code/01_fetch_stage1_data.py
python code/01b_fetch_etiology_subgroups.py
python code/02_run_analysis.py
python code/02b_run_censoring_and_surrogacy_audit.py
Rscript code/02c_independent_verify_R453.R
python code/02d_cross_verify_py_r.py
python code/03_generate_figures.py
```

## License

Released under the MIT License (see `LICENSE`).
