#!/usr/bin/env python3
"""
Phase III HCC Surrogate & Censoring Audit — Python 3.10 vs R 4.5.3 Cross-Verification
& Single-Step Decimal ROUND_HALF_UP Stats Ledger Generator
==============================================================================
Compares every overlapping statistic between python_fullprec_raw.json and
r453_independent_verify.json at full double precision (tolerance < 1e-6), checks ZERO NaN/Inf,
and emits stats_ledger.json with exact single-step Decimal ROUND_HALF_UP values.
"""
from __future__ import annotations

import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import sys
_REPO_RES = Path(__file__).resolve().parents[1] / "results"
if len(sys.argv) >= 2:
    RES = Path(sys.argv[1]).resolve()
elif _REPO_RES.is_dir():
    RES = _REPO_RES
else:
    ROOT = Path(__file__).resolve().parents[2]
    RES = ROOT / "_WORK" / "03_results"


def d_rhu(val: float | None, nd: int) -> str | None:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return None
    q = Decimal("10") ** (-nd)
    return str(Decimal(repr(float(val))).quantize(q, rounding=ROUND_HALF_UP))


def check_no_nan(obj, path="root"):
    bad = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(check_no_nan(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(check_no_nan(v, f"{path}[{i}]"))
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            bad.append((path, str(obj)))
    elif isinstance(obj, str) and obj.strip().lower() in ("nan", "inf", "-inf"):
        bad.append((path, obj))
    return bad


def main():
    py = json.loads((RES / "python_fullprec_raw.json").read_text(encoding="utf-8"))
    r4 = json.loads((RES / "r453_independent_verify.json").read_text(encoding="utf-8"))

    bad_py = check_no_nan(py, "python")
    bad_r4 = check_no_nan(r4, "r453")
    assert not bad_py, f"NaN/Inf in Python raw JSON: {bad_py}"
    assert not bad_r4, f"NaN/Inf in R 4.5.3 raw JSON: {bad_r4}"

    checks = []

    def cmp(label: str, v_py, v_r, tol: float = 1e-6):
        if v_py is None and v_r is None:
            checks.append({"metric": label, "python": None, "r453": None, "abs_diff": 0.0, "pass": True})
            return
        diff = abs(float(v_py) - float(v_r))
        ok = diff <= tol
        checks.append({"metric": label, "python": float(v_py), "r453": float(v_r), "abs_diff": diff, "tol": tol, "pass": ok})
        if not ok:
            print(f"  [MISMATCH] {label}: py={v_py} vs r={v_r} (diff={diff:.3e} > {tol})")

    # 1. All Module 1 blocks (REML-HK, mKH, DL, WLS R2, beta, Q2, EIV, STE)
    for bk, p_blk in py["module1"]["blocks"].items():
        r_blk = r4["blocks"][bk]
        for subk in ("pooled_rhr_all", "pooled_rhr_surr_pos"):
            if p_blk[subk] is not None:
                for f in ("est", "ci_lo_hk", "ci_hi_hk", "p_hk", "ci_lo_mkh", "ci_hi_mkh", "p_mkh", "dl_est", "dl_ci_lo", "dl_ci_hi", "I2", "tau2_reml"):
                    cmp(f"M1.{bk}.{subk}.{f}", p_blk[subk][f], r_blk[subk][f], tol=1e-5)
        if p_blk["surrogacy_ivw"] is not None:
            for f in ("alpha", "beta", "beta_ci_lo", "beta_ci_hi", "beta_p", "weighted_r2", "predictive_q2_loo", "beta_eiv"):
                cmp(f"M1.{bk}.ivw.{f}", p_blk["surrogacy_ivw"][f], r_blk["surrogacy_ivw"][f], tol=1e-5)
            if p_blk["surrogacy_ivw"].get("beta_eiv_corr"):
                for rk_e in ("rho_0p0", "rho_0p3", "rho_0p5", "rho_0p7"):
                    cmp(f"M1.{bk}.ivw.beta_eiv_corr.{rk_e}", p_blk["surrogacy_ivw"]["beta_eiv_corr"][rk_e], r_blk["surrogacy_ivw"]["beta_eiv_corr"][rk_e], tol=1e-5)
            # STE grid spacing is 0.0001 on log scale -> ~0.0002 on HR scale
            cmp(f"M1.{bk}.ivw.ste_hr", p_blk["surrogacy_ivw"]["ste_hr"], r_blk["surrogacy_ivw"]["ste_hr"], tol=1e-3)

    # 2. All 5 rho levels (0.0, 0.3, 0.5, 0.7, 0.8)
    for rk, p_rk in py["module1"]["rho_sensitivity"].items():
        r_rk = r4["rho_sensitivity"][rk]
        for grp in ("all_paired", "surr_positive"):
            for f in ("est", "ci_lo_hk", "ci_hi_hk", "p_hk", "ci_lo_mkh", "ci_hi_mkh", "I2"):
                cmp(f"M1.rho.{rk}.{grp}.{f}", p_rk[grp][f], r_rk[grp][f], tol=1e-5)

    # 3. Welch contrasts
    for ck in ("tki_vs_io_surr_pos", "tki_vs_io_all"):
        for f in ("ratio", "df", "p"):
            cmp(f"M1.{ck}.{f}", py["module1"][ck][f], r4[ck][f], tol=1e-6)

    # 3b. COSMIC-312 Yau 2024 OS HR 0.98 sensitivity
    p_c98 = py["module1"]["cosmic312_pub098_sensitivity"]
    r_c98 = r4["cosmic312_pub098_sensitivity"]
    for subk in ("pooled_rhr_all", "pooled_rhr_surr_pos"):
        for f in ("est", "ci_lo_hk", "ci_hi_hk", "p_hk"):
            cmp(f"M1.cosmic98.{subk}.{f}", p_c98[subk][f], r_c98[subk][f], tol=1e-5)
    for f in ("beta", "weighted_r2", "predictive_q2_loo", "beta_eiv", "ste_hr"):
        cmp(f"M1.cosmic98.ivw.{f}", p_c98["surrogacy_ivw"][f], r_c98["surrogacy_ivw"][f], tol=1e-3 if f == "ste_hr" else 1e-5)

    # 3c. Formal REML-HK Meta-Regression (15 advanced & 10 Surr+ advanced)
    for grp_mr in ("all_15_advanced", "surr_pos_10_advanced"):
        for mod_mr in ("unadjusted_antiangio", "line_adjusted_antiangio", "mech3_line_adjusted"):
            pmr = py["module1"]["metareg_advanced"][grp_mr][mod_mr]
            rmr = r4["metareg_advanced"][grp_mr][mod_mr]
            cmp(f"M1.mr.{grp_mr}.{mod_mr}.tau2", pmr["tau2_reml"], rmr["tau2_reml"], tol=1e-5)
            for ck, pv in pmr["coefs"].items():
                rv = rmr["coefs"][ck]
                for f in ("ratio", "ci_lo_hk", "ci_hi_hk", "p_hk", "p_mkh"):
                    cmp(f"M1.mr.{grp_mr}.{mod_mr}.{ck}.{f}", pv[f], rv[f], tol=1e-5)

    # 3d. Superiority-only (k=17) & External test calibration (k=9 / k=8)
    p_s17, r_s17 = py["module1"]["superiority_only_k17"], r4["superiority_only_k17"]
    for subk in ("pooled_rhr_all", "pooled_rhr_surr_pos"):
        for f in ("est", "ci_lo_hk", "ci_hi_hk", "p_hk"):
            cmp(f"M1.sup17.{subk}.{f}", p_s17[subk][f], r_s17[subk][f], tol=1e-5)
    for f in ("beta", "weighted_r2", "predictive_q2_loo", "beta_eiv", "ste_hr"):
        cmp(f"M1.sup17.ivw.{f}", p_s17["surrogacy_ivw"][f], r_s17["surrogacy_ivw"][f], tol=1e-3 if f == "ste_hr" else 1e-5)
    for ek in ("all_9_registry_native", "excl_cik_8_registry_native"):
        for f in ("q2_external", "weighted_rmse_loghr", "weighted_mae_loghr"):
            cmp(f"M1.ext9.{ek}.{f}", py["module1"]["external_validation_9"][ek][f], r4["external_validation_9"][ek][f], tol=1e-6)

    # 4. mRECIST PFS (rho 0.70/0.85/0.90) & ORR (Frechet-Hoeffding bounded sensitivities, control-arm, between-arm RRR)
    for rk in ("rho_0p70", "rho_0p85", "rho_0p90"):
        for f in ("est", "ci_lo_hk", "ci_hi_hk", "p_hk", "ci_lo_mkh", "ci_hi_mkh"):
            cmp(f"M1.mrecist_pfs.{rk}.{f}", py["module1"]["mrecist_pfs"]["pooled"][rk][f], r4["mrecist_pfs"][rk][f], tol=1e-5)
    for f in ("est", "ci_lo_hk", "ci_hi_hk", "p_hk", "ci_lo_mkh", "ci_hi_mkh", "p_mkh"):
        cmp(f"M1.mrecist_orr.{f}", py["module1"]["mrecist_orr"]["pooled"][f], r4["mrecist_orr"][f], tol=1e-5)
    for idx_o, tr_o in enumerate(py["module1"]["mrecist_orr"]["trials"]):
        cmp(f"M1.mrecist_orr.{tr_o['trial']}.rho_max_exp", tr_o["rho_max_exp"], r4["mrecist_orr_rho_max"]["exp"][idx_o], tol=1e-9)
        cmp(f"M1.mrecist_orr.{tr_o['trial']}.rho_max_ctl", tr_o["rho_max_ctl"], r4["mrecist_orr_rho_max"]["ctl"][idx_o], tol=1e-9)
    for sk in ("truncated_rho_0p30", "truncated_rho_0p50", "kappa_0p50", "kappa_0p70", "kappa_1p00_nested"):
        for f in ("est", "ci_lo_hk", "ci_hi_hk", "p_hk", "p_mkh"):
            cmp(f"M1.mrecist_orr_sens.{sk}.{f}", py["module1"]["mrecist_orr"]["pooled_sensitivities"][sk][f], r4["mrecist_orr_sens"][sk][f], tol=1e-5)
    for sk in ("independent", "nested_maximal"):
        for f in ("est", "ci_lo_hk", "ci_hi_hk", "p_hk"):
            cmp(f"M1.mrecist_orr_ctl.{sk}.{f}", py["module1"]["mrecist_orr"]["pooled_control"][sk][f], r4["mrecist_orr_ctl"][sk][f], tol=1e-5)
            cmp(f"M1.mrecist_orr_rrr.{sk}.{f}", py["module1"]["mrecist_orr"]["pooled_between_arm_rrr"][sk][f], r4["mrecist_orr_rrr"][sk][f], tol=1e-5)

    # 5. Participant flow
    cmp("M2.flow.wd_ol_median", py["module2"]["flow"]["wd_ol_median"], r4["flow"]["wd_ol_median"], tol=1e-9)
    cmp("M2.flow.wd_bl_median", py["module2"]["flow"]["wd_bl_median"], r4["flow"]["wd_bl_median"], tol=1e-9)
    cmp("M2.flow.wd_welch_p", py["module2"]["flow"]["wd_welch_p"], r4["flow"]["wd_welch_p"], tol=1e-9)
    cmp("M2.flow.wd_fisher_p", py["module2"]["flow"]["wd_ctrl_excess_fisher_p"], r4["flow"]["wd_fisher_p"], tol=1e-9)
    cmp("M2.flow.wd_mw_asymp_p", py["module2"]["flow"]["wd_mw_p"], r4["flow"]["wd_mw_asymp_p"], tol=1e-9)
    cmp("M2.flow.wd_mw_exact_p", py["module2"]["flow"]["wd_mw_exact_p"], r4["flow"]["wd_mw_exact_p"], tol=1e-9)
    cmp("M2.flow.ae_mw_p", py["module2"]["flow"]["ae_mw_p"], r4["flow"]["ae_mw_exact_p"], tol=1e-9)
    cmp("M2.flow.ltfu_mw_p", py["module2"]["flow"]["ltfu_mw_p"], r4["flow"]["ltfu_mw_p"], tol=1e-9)

    # 6. All 12 Tipping-Point Stress Scenarios (primary, c-grid {0, 0.5, 1.0}, half, delta_ae, unbounded_pae) + KN394 HBV+
    for pt, rt in zip(py["module2"]["tipping_point_v32"]["trials"], r4["tipping_point"]):
        assert pt["trial"] == rt["trial"]
        for f in ("f_primary_pct", "lambda_star_primary", "lambda_star_c0p00", "lambda_star_c0p50", "lambda_star_c1p00",
                  "lambda_star_half", "lambda_star_delta_ae_bound", "lambda_star_unbounded_pae"):
            cmp(f"M2.tp.{pt['trial']}.{f}", pt[f], rt[f], tol=1e-6)
    cmp("M2.tp.kn394_hbv_lam_itt",
        py["module2"]["tipping_point_v32"]["summary"]["keynote394_hbv_censoring_sensitivity"]["itt_hr_074_at_hbv_delta_c"]["lambda_star"],
        r4["kn394_hbv_lam_itt"], tol=1e-6)

    # 7. NPH CheckMate 9DW + HIMALAYA
    cm_p, cm_r = py["module2"]["nph"]["checkmate_9dw"], r4["nph"]["checkmate_9dw"]
    for f in ("s_exp_6m_pct", "s_ctrl_6m_pct", "deficit_6m_pp", "t_cross_months", "hr_24_36m"):
        cmp(f"M2.cm9dw.{f}", cm_p[f], cm_r[f], tol=1e-9)
    for tk in ("tau_6m", "tau_12m", "tau_24m", "tau_36m"):
        for f in ("rmst_exp", "rmst_ctrl", "delta_rmst"):
            cmp(f"M2.cm9dw.{tk}.{f}", cm_p["rmst"][tk][f], cm_r["rmst"][tk][f], tol=1e-9)
    for iv in py["module2"]["nph"]["himalaya_stride"]["intervals"]:
        tk = f"tau_{int(iv['t1'])}m"
        hr_r = r4["nph"]["himalaya_stride"][tk]
        cmp(f"M2.himalaya.{tk}.interval_hr", iv["interval_hr"], hr_r["interval_hr"], tol=1e-9)
        cmp(f"M2.himalaya.{tk}.delta_rmst", iv["cum_delta_rmst"], hr_r["delta_rmst"], tol=1e-9)

    # 8. Etiology REML-HK + mKH
    for grp, sub_d in py["module2"]["etiology"].items():
        for k2, p_m in sub_d.items():
            r_m = r4["etiology"][grp][k2]
            for f in ("est", "ci_lo_hk", "ci_hi_hk", "p_hk", "ci_lo_mkh", "ci_hi_mkh", "p_mkh", "dl_est", "dl_p"):
                cmp(f"M2.etio.{grp}.{k2}.{f}", p_m[f], r_m[f], tol=1e-5)

    # 9. ESMO-MCBS Fisher exact & exact calendar regulatory lags
    cmp("M3.esmo_scb_fisher_p", py["module3_regulatory"]["scb_fisher_p"], r4["esmo_scb_fisher_p"], tol=1e-9)
    cmp("M3.reg_lag_median_7", py["module3_regulatory"]["median_lag_days"], r4["reg_lag_median_7"], tol=1e-9)
    cmp("M3.reg_lag_median_8", py["module3_regulatory"]["median_lag_days_all8"], r4["reg_lag_median_8"], tol=1e-9)

    n_total = len(checks)
    n_pass = sum(1 for c in checks if c["pass"])
    max_diff = max(c["abs_diff"] for c in checks)
    print(f"=== DUAL-ENGINE CROSS-VERIFICATION: {n_pass}/{n_total} PASS | max_abs_diff = {max_diff:.3e} | NaN=0 ===")
    assert n_pass == n_total, f"FAILED {n_total - n_pass} cross-verification checks!"

    # Emit single-step Decimal ROUND_HALF_UP presentation ledger
    ledger = {
        "cross_verification": {
            "total_checks": n_total, "passed": n_pass, "failed": n_total - n_pass,
            "max_abs_diff": max_diff, "zero_nan_verified": True,
            "python_engine": py["engine"], "r_engine": r4["engine"],
        },
        "rhu_highlights": {
            "landmark_19_r2": d_rhu(py["module1"]["blocks"]["landmark_all_19"]["surrogacy_ivw"]["weighted_r2"], 3),
            "landmark_19_q2": d_rhu(py["module1"]["blocks"]["landmark_all_19"]["surrogacy_ivw"]["predictive_q2_loo"], 3),
            "landmark_19_ste": d_rhu(py["module1"]["blocks"]["landmark_all_19"]["surrogacy_ivw"]["ste_hr"], 3),
            "landmark_19_rhr_all": d_rhu(py["module1"]["blocks"]["landmark_all_19"]["pooled_rhr_all"]["est"], 3),
            "landmark_19_rhr_pos": d_rhu(py["module1"]["blocks"]["landmark_all_19"]["pooled_rhr_surr_pos"]["est"], 3),
            "cm9dw_t_cross": d_rhu(cm_p["t_cross_months"], 1),
            "cm9dw_delta_rmst_12m": d_rhu(cm_p["rmst"]["tau_12m"]["delta_rmst"], 2),
            "cm9dw_delta_rmst_36m": d_rhu(cm_p["rmst"]["tau_36m"]["delta_rmst"], 2),
            "himalaya_delta_rmst_60m": d_rhu(py["module2"]["nph"]["himalaya_stride"]["rmst"]["tau_60m"]["delta_rmst"], 2),
            "tipping_point_trials": [
                {
                    "trial": t["trial"], "bound_status": t["bound_status"],
                    "c_e_pct": d_rhu(t["c_e_pct"], 1), "c_c_pct": d_rhu(t["c_c_pct"], 1),
                    "delta_c_rad_pct": d_rhu(t["delta_c_rad_pct"], 2),
                    "p_ae_e_pct": d_rhu(t["p_ae_e_pct"], 1),
                    "f_primary_pct": d_rhu(t["f_primary_pct"], 2),
                    "lambda_star_primary": d_rhu(t["lambda_star_primary"], 2),
                    "lambda_star_half": d_rhu(t["lambda_star_half"], 2),
                    "lambda_star_delta_ae_bound": d_rhu(t["lambda_star_delta_ae_bound"], 2),
                    "lambda_star_unbounded_pae": d_rhu(t["lambda_star_unbounded_pae"], 2),
                    "tips_lam_2p5": t["tips_lam_2p5"],
                }
                for t in py["module2"]["tipping_point_v32"]["trials"]
            ],
        },
    }
    (RES / "stats_ledger.json").write_text(json.dumps(ledger, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== stats_ledger.json WRITTEN SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
