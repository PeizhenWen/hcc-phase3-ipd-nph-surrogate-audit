# Radiographic Endpoints Poorly Predict Survival Across Phase III Hepatocellular Carcinoma Trials: A Registry and Regulatory Audit

Analytical scripts, sensitivity analyses, figure-generation routines, and derived summary tables for the study above, using publicly available datasets.

## Contents

### `code/`
- `code/01_fetch_stage1_data.py`
- `code/01b_fetch_etiology_subgroups.py`
- `code/01b_fetch_pmc_etiology_oa.py`
- `code/02_run_analysis.py`
- `code/03_generate_figures.py`
- `code/tnr_nogrid_mpl.py`
- `code/trial_registry.py`

### `results/`
- `results/all_paired_hr_hcc_rcts.csv`
- `results/ctgov_phase3_hcc_flow_mapped.csv`
- `results/esmo_mcbs_hcc_scorecards.csv`
- `results/etiology_viral_vs_nonviral.csv`
- `results/landmark_20_hcc_rcts.csv`
- `results/master_results.json`
- `results/tipping_point_hcc_trials.csv`

### `environment/`
- `environment/raw_data_sha256.json`
- `environment/python_requirements.lock`
- `environment/r_session_info.txt`

## Reproduction

1. Install the Python and/or R dependencies listed in `environment/`.
2. Retrieve the public source datasets using the acquisition scripts in `code/`.
3. Execute the analytical and statistical scripts in `code/` to regenerate `results/master_results.json` and derived summary tables.
4. Run the figure-generation script(s) in `code/` to reproduce the publication figures in `figures/`.
