#!/usr/bin/env bash
# Standalone zero-network reproduction directly from frozen aggregate CSVs in results/
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
RSCRIPT_BIN="${RSCRIPT_BIN:-Rscript}"
FIG_OUT="${1:-${REPO_DIR}/figures_repro}"

echo "[1/3] Running independent R 4.5.3 verification from frozen CSVs..."
"${RSCRIPT_BIN}" "${REPO_DIR}/code/02c_independent_verify_R453.R" "${REPO_DIR}/results"

echo "[2/3] Running Python x R machine-precision cross-verification (800/800 checks)..."
"${PYTHON_BIN}" "${REPO_DIR}/code/02d_cross_verify_py_r.py" "${REPO_DIR}/results"

echo "[3/3] Regenerating all 3 vector main figures + 3 supplementary figures -> ${FIG_OUT} ..."
"${PYTHON_BIN}" "${REPO_DIR}/code/03_generate_figures.py" "${REPO_DIR}/results" "${FIG_OUT}"

echo "=== FROZEN-CSV STANDALONE REPRODUCTION COMPLETE ==="
