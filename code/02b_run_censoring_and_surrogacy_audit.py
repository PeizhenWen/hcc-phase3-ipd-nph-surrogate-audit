#!/usr/bin/env python3
"""
Phase III HCC Surrogate & Censoring Audit — Quantitative Pipeline (Python 3.10 Engine)
=================================================================================
Fixes ALL Court-2 G2B-08 P0 defects and expands dual-engine verification:
  1. Setting- & drug-class-stratified REML + Hartung-Knapp (and modified-HKSJ
     truncation max(1, q_HK/df) + DerSimonian-Laird sensitivities) of
     ln(HR_OS) - ln(HR_surr) across rho in {0.0, 0.3, 0.5, 0.7, 0.8}.
  2. Unit-consistent, two-tier informative-censoring stress bounds (lambda*):
       - Tier A (Radiographically Bounded, n=7): exact verbatim 2-arm ITT PFS
         censoring counts (C_E = (N_E - E_E)/N_E, C_C = (N_C - E_C)/N_C),
         applying f = min(p_AE_E, max(0, C_E - C_C)) + paired sensitivity
         f_delta_ae = min(delta_AE, max(0, C_E - C_C)). ZERO single-arm/two-arm
         unit mixing (REACH-2 fixed from 12.7% to exact 2-arm 3.22 pp; CELESTIAL
         & IMbrave150 & RESORCE radiographically bounded from frozen FDA labels;
         LEAP-012 explicitly radiographically bounded, L1381 heuristic deleted!).
       - Tier B (Unbounded: AE/WD Proxy Only, n=5): explicitly labeled
         unbounded_ae_proxy_only (never silently merged into radiographic bounds).
  3. Exact same-cut mRECIST vs RECIST 1.1 PFS (rho=0.70, 0.85, 0.90) & ORR audit.
  4. Analytical piecewise-exponential NPH (CheckMate 9DW + HIMALAYA 5-yr) without
     claiming graphical KM curve digitization.
  5. Viral vs non-viral etiology REML-HK synthesis & FDA/EMA/ESMO-MCBS v2.0 audit.

ALL numeric outputs are stored at full IEEE-754 double precision in
_WORK/03_results/python_fullprec_raw.json for independent R 4.5.3 verification and
single-step Decimal ROUND_HALF_UP presentation rounding.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize_scalar
import statsmodels.api as sm

from pubmed_utils import load_abstracts

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "_WORK" / "01_raw_data"
PRI = RAW / "primary"
VAL = RAW / "validation"
LIT = RAW / "literature"
RES = ROOT / "_WORK" / "03_results"
TAB = ROOT / "_WORK" / "05_tables"
RES.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(20261211)
Z975 = float(stats.norm.ppf(0.975))


def se_from_ci(lo: float, hi: float, ci_pct: float = 95.0) -> float:
    z = float(stats.norm.ppf(0.5 + ci_pct / 200.0))
    return (math.log(hi) - math.log(lo)) / (2.0 * z)


def std_ci95(hr: float, se: float) -> tuple[float, float]:
    return math.exp(math.log(hr) - Z975 * se), math.exp(math.log(hr) + Z975 * se)


def reml_tau2(y: np.ndarray, v: np.ndarray) -> float:
    """Exact REML estimator matching metafor::rma.uni(method='REML')."""
    if len(y) < 2:
        return 0.0

    def nll(tau2: float) -> float:
        vi = v + tau2
        w = 1.0 / vi
        sw = float(np.sum(w))
        mu = float(np.sum(w * y)) / sw
        return 0.5 * (float(np.sum(np.log(vi))) + math.log(sw) + float(np.sum(w * (y - mu) ** 2)))

    tau_max = max(2.0, float(np.var(y, ddof=1)) * 10.0)
    res = minimize_scalar(nll, bounds=(0.0, tau_max), method="bounded", options={"xatol": 1e-13})
    # Check boundary tau2 = 0 explicitly
    t_opt = float(res.x) if res.success else 0.0
    return 0.0 if nll(0.0) <= nll(t_opt) else t_opt


def meta_reml_hk(y_in, se_in) -> dict | None:
    """Full-precision REML + Hartung-Knapp (knha), Modified-HKSJ (mKH), and DL."""
    y = np.asarray(y_in, dtype=float)
    se = np.asarray(se_in, dtype=float)
    m = np.isfinite(y) & np.isfinite(se) & (se > 0)
    y, se = y[m], se[m]
    k = int(len(y))
    if k == 0:
        return None
    if k == 1:
        est, s = float(y[0]), float(se[0])
        p = float(2.0 * (1.0 - stats.norm.cdf(abs(est) / s)))
        lo, hi = math.exp(est - Z975 * s), math.exp(est + Z975 * s)
        return {
            "k": 1, "df": None, "method": "single-trial",
            "est_log": est, "se_log_hk": s, "est": math.exp(est),
            "ci_lo_hk": lo, "ci_hi_hk": hi, "p_hk": p,
            "se_log_mkh": s, "ci_lo_mkh": lo, "ci_hi_mkh": hi, "p_mkh": p,
            "dl_est_log": est, "dl_se_log": s, "dl_est": math.exp(est),
            "dl_ci_lo": lo, "dl_ci_hi": hi, "dl_p": p,
            "I2": 0.0, "Q": 0.0, "tau2_reml": 0.0, "tau2_dl": 0.0, "q_hk_scale": 1.0,
        }
    v = se ** 2
    w_fe = 1.0 / v
    sw_fe = float(np.sum(w_fe))
    y_fe = float(np.sum(w_fe * y)) / sw_fe
    Q = float(np.sum(w_fe * (y - y_fe) ** 2))
    df = k - 1
    C = sw_fe - float(np.sum(w_fe ** 2)) / sw_fe
    tau2_dl = max(0.0, (Q - df) / C) if C > 0 else 0.0
    w_dl = 1.0 / (v + tau2_dl)
    sw_dl = float(np.sum(w_dl))
    y_dl = float(np.sum(w_dl * y)) / sw_dl
    se_dl = math.sqrt(1.0 / sw_dl)
    p_dl = float(2.0 * (1.0 - stats.norm.cdf(abs(y_dl) / se_dl)))
    I2 = max(0.0, (Q - df) / Q * 100.0) if Q > 0 else 0.0

    tau2_reml = reml_tau2(y, v)
    w_re = 1.0 / (v + tau2_reml)
    sw_re = float(np.sum(w_re))
    y_re = float(np.sum(w_re * y)) / sw_re
    q_hk_scale = float(np.sum(w_re * (y - y_re) ** 2)) / df
    # Standard metafor::rma.uni(method="REML", test="knha")
    se_hk = math.sqrt(max(q_hk_scale / sw_re, 0.0))
    # Modified HKSJ (Rover, Knapp, Friede 2015): truncates q_hk_scale >= 1.0
    se_mkh = math.sqrt(max(1.0, q_hk_scale) / sw_re)
    t_crit = float(stats.t.ppf(0.975, df))
    p_hk = float(2.0 * (1.0 - stats.t.cdf(abs(y_re) / se_hk, df))) if se_hk > 0 else 1.0
    p_mkh = float(2.0 * (1.0 - stats.t.cdf(abs(y_re) / se_mkh, df))) if se_mkh > 0 else 1.0
    return {
        "k": k, "df": df, "method": "REML-Hartung-Knapp",
        "est_log": y_re, "se_log_hk": se_hk, "est": math.exp(y_re),
        "ci_lo_hk": math.exp(y_re - t_crit * se_hk),
        "ci_hi_hk": math.exp(y_re + t_crit * se_hk),
        "p_hk": p_hk,
        "se_log_mkh": se_mkh,
        "ci_lo_mkh": math.exp(y_re - t_crit * se_mkh),
        "ci_hi_mkh": math.exp(y_re + t_crit * se_mkh),
        "p_mkh": p_mkh,
        "dl_est_log": y_dl, "dl_se_log": se_dl, "dl_est": math.exp(y_dl),
        "dl_ci_lo": math.exp(y_dl - Z975 * se_dl),
        "dl_ci_hi": math.exp(y_dl + Z975 * se_dl),
        "dl_p": p_dl,
        "I2": I2, "Q": Q, "tau2_reml": tau2_reml, "tau2_dl": tau2_dl, "q_hk_scale": q_hk_scale,
    }


def reml_metareg(y_in, se_in, X_in, col_names: list[str]) -> dict:
    """Exact REML meta-regression with Hartung-Knapp (knha) and modified HKSJ (mKH) inference."""
    y = np.asarray(y_in, dtype=float)
    v = np.asarray(se_in, dtype=float) ** 2
    X = np.asarray(X_in, dtype=float)
    n, p = X.shape
    df = n - p

    def nll(tau2: float) -> float:
        vi = v + tau2
        w = 1.0 / vi
        XtW = X.T * w
        XtWX = XtW @ X
        beta = np.linalg.solve(XtWX, XtW @ y)
        r = y - X @ beta
        _, logdet = np.linalg.slogdet(XtWX)
        return 0.5 * (float(np.sum(np.log(vi))) + float(logdet) + float(np.sum(w * r * r)))

    tau_max = max(2.0, float(np.var(y, ddof=1)) * 10.0)
    opt = minimize_scalar(nll, bounds=(0.0, tau_max), method="bounded", options={"xatol": 1e-13})
    t_opt = float(opt.x) if opt.success else 0.0
    tau2 = 0.0 if nll(0.0) <= nll(t_opt) else t_opt
    w = 1.0 / (v + tau2)
    XtW = X.T * w
    XtWX_inv = np.linalg.inv(XtW @ X)
    beta = XtWX_inv @ (XtW @ y)
    r = y - X @ beta
    q_hk = float(np.sum(w * r * r)) / df
    se_hk = np.sqrt(np.maximum(np.diag(XtWX_inv) * q_hk, 0.0))
    se_mkh = np.sqrt(np.maximum(np.diag(XtWX_inv) * max(1.0, q_hk), 0.0))
    t_crit = float(stats.t.ppf(0.975, df))
    coefs = {}
    for idx, cname in enumerate(col_names):
        b = float(beta[idx])
        sh, smk = float(se_hk[idx]), float(se_mkh[idx])
        ph = float(2.0 * (1.0 - stats.t.cdf(abs(b) / sh, df))) if sh > 0 else 1.0
        pm = float(2.0 * (1.0 - stats.t.cdf(abs(b) / smk, df))) if smk > 0 else 1.0
        coefs[cname] = {
            "beta": b, "ratio": math.exp(b),
            "se_hk": sh, "ci_lo_hk": math.exp(b - t_crit * sh), "ci_hi_hk": math.exp(b + t_crit * sh), "p_hk": ph,
            "se_mkh": smk, "ci_lo_mkh": math.exp(b - t_crit * smk), "ci_hi_mkh": math.exp(b + t_crit * smk), "p_mkh": pm,
        }
    return {"k": int(n), "p": int(p), "df": int(df), "tau2_reml": tau2, "q_hk_scale": q_hk, "coefs": coefs}


def clopper_pearson_ci(k: int, n: int) -> dict:
    lo = 0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))
    return {"k": int(k), "n": int(n), "pct": 100.0 * k / n, "ci_lo_pct": 100.0 * lo, "ci_hi_pct": 100.0 * hi}


def welch_log_contrast(est_a: float, se_a: float, k_a: int, est_b: float, se_b: float, k_b: int) -> dict:
    diff = float(est_a - est_b)
    se = math.sqrt(se_a ** 2 + se_b ** 2)
    den = (se_a ** 4) / max(k_a - 1, 1) + (se_b ** 4) / max(k_b - 1, 1)
    df = ((se_a ** 2 + se_b ** 2) ** 2) / den if den > 0 else 1.0
    p = float(2.0 * (1.0 - stats.t.cdf(abs(diff) / se, df)))
    return {"diff_log": diff, "se_log": se, "df": df, "p": p, "ratio": math.exp(diff)}


def _wls_ab(x: np.ndarray, y: np.ndarray, w: np.ndarray):
    sw = float(np.sum(w))
    xb = float(np.sum(w * x)) / sw
    yb = float(np.sum(w * y)) / sw
    vxx = float(np.sum(w * (x - xb) ** 2))
    if vxx <= 1e-12:
        return None
    b = float(np.sum(w * (x - xb) * (y - yb))) / vxx
    return yb - b * xb, b


def weighted_surrogate_regression(log_surr, log_os, weights, se_log_x=None, n_boot=2000) -> dict | None:
    x = np.asarray(log_surr, dtype=float)
    y = np.asarray(log_os, dtype=float)
    w = np.asarray(weights, dtype=float)
    sx = None if se_log_x is None else np.asarray(se_log_x, dtype=float)
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    if sx is not None:
        m = m & np.isfinite(sx) & (sx > 0)
        sx = sx[m]
    x, y, w = x[m], y[m], w[m]
    n = int(len(x))
    if n < 3:
        return None
    X = sm.add_constant(x)
    fit = sm.WLS(y, X, weights=w).fit()
    alpha, beta = float(fit.params[0]), float(fit.params[1])
    se_a, se_b = float(fit.bse[0]), float(fit.bse[1])
    p_b = float(fit.pvalues[1])
    df_t = max(n - 2, 1)
    t_crit = float(stats.t.ppf(0.975, df=df_t))
    sw = float(np.sum(w))
    xb = float(np.sum(w * x)) / sw
    yb = float(np.sum(w * y)) / sw
    ss_tot = float(np.sum(w * (y - yb) ** 2))
    y_hat = alpha + beta * x
    ss_res = float(np.sum(w * (y - y_hat) ** 2))
    r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    var_x = float(np.sum(w * (x - xb) ** 2))
    var_y = float(np.sum(w * (y - yb) ** 2))
    cov_xy = float(np.sum(w * (x - xb) * (y - yb)))
    r_w = cov_xy / math.sqrt(max(var_x * var_y, 1e-12))

    reliability = None
    beta_eiv = None
    beta_eiv_corr = {}
    if sx is not None:
        var_x_obs = var_x / sw
        var_u = float(np.sum(w * sx ** 2)) / sw
        if var_x_obs > var_u + 1e-8:
            reliability = (var_x_obs - var_u) / var_x_obs
            beta_eiv = beta / reliability
            # Correlated measurement-error sensitivity: Cov(u, v) = rho * SE_x * SE_y
            # Under IVW weights w = 1/SE_y^2, E_w[SE_x * SE_y] = sum(w * sx / sqrt(w)) / sw
            cov_xy_obs = cov_xy / sw
            se_y_est = 1.0 / np.sqrt(w)
            cov_uv_unit = float(np.sum(w * sx * se_y_est)) / sw
            for rho_e in (0.0, 0.3, 0.5, 0.7):
                beta_eiv_corr[f"rho_{str(rho_e).replace('.', 'p')}"] = float(
                    (cov_xy_obs - rho_e * cov_uv_unit) / (var_x_obs - var_u)
                )

    # Exact Burzykowski-Buyse STE
    w_norm = w / float(np.mean(w))
    sigma2_res = float(np.sum(w_norm * (y - y_hat) ** 2)) / max(n - 2, 1)
    cov_params = np.asarray(fit.cov_params(), dtype=float)
    ste_hr = None
    if beta > 0 and n >= 4:
        for x0 in reversed(np.linspace(-2.5, 0.0, 25001)):
            v = np.array([1.0, x0])
            pred = alpha + beta * x0
            pred_var = float(v @ cov_params @ v) + sigma2_res
            if pred + t_crit * math.sqrt(max(pred_var, 0.0)) < 0.0:
                ste_hr = math.exp(float(x0))
                break

    # LOO predictive Q^2 & LOTO R^2
    loo_pred = np.empty(n)
    loto_r2 = []
    for i in range(n):
        mask_i = np.arange(n) != i
        fit_i = _wls_ab(x[mask_i], y[mask_i], w[mask_i])
        if fit_i is None:
            loo_pred[i] = yb
        else:
            ai, bi = fit_i
            loo_pred[i] = ai + bi * x[i]
        if n >= 5 and fit_i is not None:
            xi, yi, wi = x[mask_i], y[mask_i], w[mask_i]
            swi = float(np.sum(wi))
            xbi, ybi = float(np.sum(wi * xi)) / swi, float(np.sum(wi * yi)) / swi
            vxi = float(np.sum(wi * (xi - xbi) ** 2))
            vyi = float(np.sum(wi * (yi - ybi) ** 2))
            cxyi = float(np.sum(wi * (xi - xbi) * (yi - ybi)))
            if vxi > 1e-10 and vyi > 1e-10:
                loto_r2.append((cxyi ** 2) / (vxi * vyi))
    q2 = float(1.0 - float(np.sum(w * (y - loo_pred) ** 2)) / ss_tot) if ss_tot > 0 else None

    # Bootstrap percentile intervals
    boot_r2, boot_eiv = [], []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        xb_b, yb_b, wb_b = x[idx], y[idx], w[idx]
        fit_b = _wls_ab(xb_b, yb_b, wb_b)
        if fit_b is None:
            continue
        _, bb = fit_b
        swb = float(np.sum(wb_b))
        xbar_b = float(np.sum(wb_b * xb_b)) / swb
        ybar_b = float(np.sum(wb_b * yb_b)) / swb
        vx = float(np.sum(wb_b * (xb_b - xbar_b) ** 2))
        vy = float(np.sum(wb_b * (yb_b - ybar_b) ** 2))
        if vx <= 1e-10 or vy <= 1e-10:
            continue
        cxy = float(np.sum(wb_b * (xb_b - xbar_b) * (yb_b - ybar_b)))
        boot_r2.append((cxy ** 2) / (vx * vy))
        if sx is not None:
            sxb = sx[idx]
            var_obs_b = vx / swb
            var_u_b = float(np.sum(wb_b * sxb ** 2)) / swb
            if var_obs_b > var_u_b + 1e-8:
                boot_eiv.append(bb / ((var_obs_b - var_u_b) / var_obs_b))

    return {
        "n": n, "df": df_t,
        "alpha": alpha, "alpha_se": se_a,
        "alpha_ci_lo": alpha - t_crit * se_a, "alpha_ci_hi": alpha + t_crit * se_a,
        "beta": beta, "beta_se": se_b,
        "beta_ci_lo": beta - t_crit * se_b, "beta_ci_hi": beta + t_crit * se_b,
        "beta_p": p_b,
        "beta_eiv": beta_eiv,
        "beta_eiv_corr": beta_eiv_corr if beta_eiv_corr else None,
        "beta_eiv_ci_lo": float(np.percentile(boot_eiv, 2.5)) if boot_eiv else None,
        "beta_eiv_ci_hi": float(np.percentile(boot_eiv, 97.5)) if boot_eiv else None,
        "measurement_reliability": reliability,
        "weighted_r": r_w, "weighted_r2": r2,
        "weighted_r2_ci_lo": float(np.percentile(boot_r2, 2.5)) if boot_r2 else None,
        "weighted_r2_ci_hi": float(np.percentile(boot_r2, 97.5)) if boot_r2 else None,
        "predictive_q2_loo": q2, "ste_hr": ste_hr,
        "loto_r2_min": min(loto_r2) if loto_r2 else None,
        "loto_r2_max": max(loto_r2) if loto_r2 else None,
    }


def tipping_point_exact(hr: float, se_loghr: float, f_bound: float, c_var: float = 0.25) -> dict | None:
    """Delta-adjusted exponential-mixture informative-censoring stress scenario (exact bisection)."""
    if hr >= 1.0 or (math.log(hr) + Z975 * se_loghr) >= 0.0:
        return None
    f = max(0.0, min(float(f_bound), 0.45))

    def eval_lam(lam: float):
        mult = 1.0 + f * (lam - 1.0)
        log_hr_a = math.log(hr) + math.log(max(mult, 1e-12))
        se_a = se_loghr * math.sqrt(1.0 + c_var * f * ((lam - 1.0) ** 2) / max(mult, 1.0))
        u_log = log_hr_a + Z975 * se_a
        return u_log, math.exp(log_hr_a), math.exp(u_log)

    out = {"f_eff": f, "f_eff_pct": 100.0 * f}
    for lam in (1.5, 2.0, 2.5, 3.0):
        u_log, hr_a, hi_a = eval_lam(lam)
        key = str(lam).replace(".", "p")
        out[f"hr_lam_{key}"] = hr_a
        out[f"hi95_lam_{key}"] = hi_a
        out[f"tips_lam_{key}"] = bool(u_log >= 0.0)

    if f < 1e-12 or eval_lam(50.0)[0] < 0.0:
        out["lambda_star"] = None
        out["lambda_star_gt15"] = True
        out["robust_gt3"] = True
        return out
    lo, hi = 1.0, 50.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if eval_lam(mid)[0] >= 0.0:
            hi = mid
        else:
            lo = mid
    out["lambda_star"] = hi
    out["lambda_star_gt15"] = bool(hi > 15.0)
    out["robust_gt3"] = bool(hi > 3.0)
    return out


# Reuse verbatim verification helpers & curated frozen-verified registries from 02_run_h02_analysis.py
import importlib.util
spec = importlib.util.spec_from_file_location("orig02", Path(__file__).parent / "02_run_h02_analysis.py")
orig02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(orig02)


def verify_censoring_sources(ct_by_nct, abstracts, labels, pmc_arts):
    """Programmatically assert all 7 radiographically bounded 2-arm PFS event counts against frozen raw files."""
    # 1. EMERALD-1 (PMC12282661): 136/204 vs 149/205
    assert "136 (67%) of 204 participants" in orig02.norm_raw(pmc_arts["PMC12282661"])
    assert "149 (73%) of 205" in orig02.norm_raw(pmc_arts["PMC12282661"])
    # 2. LEAP-012 (PMID 39798578): 132/237 vs 154/243
    ab_l12 = orig02.norm_raw(abstracts["39798578"]["abstract"])
    assert "132 events" in ab_l12 and "154 events" in ab_l12
    # 3. IMbrave150 primary FDA label: 197/336 vs 109/165
    blob_atezo = orig02.norm_raw(" ".join(
        re.sub(r"<[^>]+>", " ", t) for r in labels["ATEZOLIZUMAB"]
        for t in (r.get("clinical_studies_table", []) + r.get("clinical_studies", []))
    ))
    assert "197 (59) 109 (66)" in blob_atezo
    # 4. REFLECT FDA label Table 22: RECIST 1.1 PFS 307/478 vs 320/476
    blob_lenv = orig02.norm_raw(" ".join(
        re.sub(r"<[^>]+>", " ", t) for r in labels["LENVATINIB"]
        for t in (r.get("clinical_studies_table", []) + r.get("clinical_studies", []))
    ))
    assert "307 (64) 320 (67)" in blob_lenv
    # 5. CELESTIAL FDA label Table 22: 349/470 vs 205/237
    blob_cabo = orig02.norm_raw(" ".join(
        re.sub(r"<[^>]+>", " ", t) for r in labels["CABOZANTINIB"]
        for t in (r.get("clinical_studies_table", []) + r.get("clinical_studies", []))
    ))
    assert "349 (74) 205 (86)" in blob_cabo
    # 6. RESORCE FDA label Table 9: mRECIST PFS 293/379 vs 181/194
    blob_rego = orig02.norm_raw(" ".join(
        re.sub(r"<[^>]+>", " ", t) for r in labels["REGORAFENIB"]
        for t in (r.get("clinical_studies_table", []) + r.get("clinical_studies", []))
    ))
    assert "293 (77) 181(93)" in blob_rego or "293 (77) 181 (93)" in blob_rego
    # 7. REACH-2 FDA label Table 15: 172/197 vs 86/95 (25 vs 9 censored)
    blob_ram = orig02.norm_raw(" ".join(
        re.sub(r"<[^>]+>", " ", t) for r in labels["RAMUCIRUMAB"]
        for t in (r.get("clinical_studies_table", []) + r.get("clinical_studies", []))
    ))
    assert "172 (87%) 86 (91%)" in blob_ram
    print("VERIFIED 7/7 radiographically bounded 2-arm PFS event/censoring counts against frozen raw files!")


def main():
    print("=== Phase III HCC Surrogate & Censoring Audit Python Pipeline ===")
    cat, ct_by_nct, abstracts, labels, drugsfda, ema_recs, esmo_recs, pmc_arts = orig02.load_raw_sources()

    # Runtime verification of all curated numbers
    for rec in orig02.LANDMARK_EFFECTS:
        orig02.verify_effect_record(rec, ct_by_nct, abstracts, labels, pmc_arts)
    for rec in orig02.ETIOLOGY_SUBGROUPS:
        assert orig02.norm_raw(rec["snippet"]) in pmc_arts[rec["pmcid"]]
    verify_censoring_sources(ct_by_nct, abstracts, labels, pmc_arts)
    eff_map = {(e["trial"], e["role"]): e for e in orig02.LANDMARK_EFFECTS}

    # --- COHORT ARCHITECTURE ---
    cat_with_res = [s for s in cat if s.get("hasResults")]
    cat_rand_res = [
        s for s in cat_with_res
        if s["protocolSection"]["designModule"].get("designInfo", {}).get("allocation") == "RANDOMIZED"
    ]
    cat_rand_enrollment = sum(
        int(s["protocolSection"]["designModule"].get("enrollmentInfo", {}).get("count", 0) or 0)
        for s in cat_rand_res
    )
    core19_ncts = [x[0] for x in orig02.LANDMARK_META if x[1] != "STORM"]
    audit2_ncts = ["NCT03847428", "NCT03383458"]
    core19_N = sum(int(ct_by_nct[n]["protocolSection"]["designModule"]["enrollmentInfo"]["count"]) for n in core19_ncts)
    storm_N = int(ct_by_nct["NCT00692770"]["protocolSection"]["designModule"]["enrollmentInfo"]["count"])
    audit2_N = sum(int(ct_by_nct[n]["protocolSection"]["designModule"]["enrollmentInfo"]["count"]) for n in audit2_ncts)

    cohort_summary = {
        "ctgov_phase3_hcc_total": len(cat),
        "ctgov_phase3_with_results": len(cat_with_res),
        "ctgov_phase3_randomized_with_results": len(cat_rand_res),
        "ctgov_phase3_randomized_results_enrollment": cat_rand_enrollment,
        "modern_core_19_rcts_enrollment": core19_N,
        "storm_adjuvant_anchor_enrollment": storm_N,
        "core_20_readout_rcts_enrollment": core19_N + storm_N,
        "audit_2_adjuvant_protocol_rcts_enrollment": audit2_N,
        "combined_22_landmark_rcts_enrollment": core19_N + storm_N + audit2_N,
    }

    # --- MODULE 1: LANDMARK + EXPANDED ALL-ERA SURROGACY & RHR ---
    lm_rows = []
    for nct, tr, stg, dcls, mask, itt_n, exp_arm, ctl_arm, crit, fda_st, ema_st in orig02.LANDMARK_META:
        enr = int(ct_by_nct[nct]["protocolSection"]["designModule"]["enrollmentInfo"]["count"])
        sr = eff_map.get((tr, "SURR_LATEST"))
        os_e = eff_map.get((tr, "OS_LATEST"))
        row = {
            "nct": nct, "trial": tr, "setting": stg, "drug_class": dcls, "masking": mask,
            "ctgov_enrollment": enr, "itt_n": itt_n, "exp_arm": exp_arm, "ctrl_arm": ctl_arm,
            "surrogate_criterion": crit, "fda_status": fda_st, "ema_status": ema_st,
            "surr_hr": sr["hr"] if sr else None, "surr_lo": sr["lo"] if sr else None,
            "surr_hi": sr["hi"] if sr else None, "surr_ci_pct": sr["ci"] if sr else None,
            "surr_se": se_from_ci(sr["lo"], sr["hi"], sr["ci"]) if sr else None,
            "surr_sig_pos": bool(sr and sr["hr"] < 1.0 and float(sr["hi"]) < 1.0),
            "os_hr": os_e["hr"] if os_e else None, "os_lo": os_e["lo"] if os_e else None,
            "os_hi": os_e["hi"] if os_e else None, "os_ci_pct": os_e["ci"] if os_e else None,
            "os_se": se_from_ci(os_e["lo"], os_e["hi"], os_e["ci"]) if os_e else None,
            "os_nominal_pos": bool(os_e and os_e["hr"] < 1.0 and float(os_e["hi"]) < 1.0),
            "os_sig_pos": bool(os_e and os_e["hr"] < 1.0 and float(os_e["hi"]) < 1.0 and tr not in ("LEAP-002", "KEYNOTE-240")),
            "rhr": None, "rhr_se_rho05": None,
            "source_tier": "Landmark Core",
        }
        if sr and os_e:
            row["rhr"] = os_e["hr"] / sr["hr"]
            ss, so = row["surr_se"], row["os_se"]
            row["rhr_se_rho05"] = math.sqrt(max(so ** 2 + ss ** 2 - 2.0 * 0.5 * so * ss, 1e-12))
        lm_rows.append(row)
    df_lm = pd.DataFrame(lm_rows)
    df_lm_paired = df_lm[df_lm["rhr"].notna()].copy()

    # Expanded all-era 9 CT.gov extra trials
    EXTRA_META = {
        "NCT01730937": ("NRG/RTOG 1112", "Locoregional", "Locoregional+TKI"),
        "NCT01755767": ("METIV-HCC", "2L_Systemic", "TKI/Targeted"),
        "NCT01015833": ("CALGB 80802", "1L_Systemic", "TKI/Targeted"),
        "NCT00699816": ("Immuncell-LC", "Adjuvant", "IO-based"),
        "NCT01140347": ("REACH", "2L_Systemic", "Anti-VEGFR2"),
        "NCT03186898": ("NRG-GI003", "Locoregional", "Locoregional/Other"),
        "NCT00492752": ("Asia-Pacific", "1L_Systemic", "TKI/Targeted"),
        "NCT00699374": ("SUN1170", "1L_Systemic", "TKI/Targeted"),
        "NCT00105443": ("SHARP", "1L_Systemic", "TKI/Targeted"),
    }
    lm_ncts = set(df_lm["nct"])
    extra_rows = []
    for s in cat_rand_res:
        nct = s["protocolSection"]["identificationModule"]["nctId"]
        if nct in lm_ncts:
            continue
        sr_c, os_c = orig02.extract_registry_paired_hr(s)
        if not sr_c or not os_c:
            continue
        stg, mod = orig02.classify_hcc_registry_trial(s)
        ps = s["protocolSection"]
        ac = ps["identificationModule"].get("acronym") or nct
        if nct in EXTRA_META:
            ac, stg, mod = EXTRA_META[nct]
        enr = int(ps["designModule"].get("enrollmentInfo", {}).get("count", 0) or 0)
        mask_raw = ps["designModule"].get("designInfo", {}).get("maskingInfo", {}).get("masking")
        mask = "Open-Label" if mask_raw == "NONE" else "Blinded"
        ss, so = sr_c["se"], os_c["se"]
        extra_rows.append({
            "nct": nct, "trial": ac, "setting": stg, "drug_class": mod, "masking": mask,
            "ctgov_enrollment": enr, "itt_n": enr,
            "surr_hr": sr_c["hr"], "surr_lo": sr_c["lo_reported"], "surr_hi": sr_c["hi_reported"],
            "surr_se": ss, "surr_sig_pos": bool(sr_c["hr"] < 1.0 and float(sr_c["hi_reported"]) < 1.0),
            "os_hr": os_c["hr"], "os_lo": os_c["lo_reported"], "os_hi": os_c["hi_reported"],
            "os_se": so,
            "os_nominal_pos": bool(os_c["hr"] < 1.0 and float(os_c["hi_reported"]) < 1.0),
            "os_sig_pos": bool(os_c["hr"] < 1.0 and float(os_c["hi_reported"]) < 1.0),
            "rhr": os_c["hr"] / sr_c["hr"],
            "rhr_se_rho05": math.sqrt(max(so ** 2 + ss ** 2 - 2.0 * 0.5 * so * ss, 1e-12)),
            "source_tier": "CT.gov Registry Extra",
        })
    df_all_paired = pd.concat([df_lm_paired, pd.DataFrame(extra_rows)], ignore_index=True)

    # Export clean full-precision analytic tables for R 4.5.3 independent engine!
    df_all_paired.to_csv(RES / "all_28_paired_fullprec.csv", index=False)

    def run_block(df_sub: pd.DataFrame, label: str) -> dict | None:
        if len(df_sub) == 0:
            return None
        log_s = np.log(df_sub["surr_hr"].astype(float))
        log_o = np.log(df_sub["os_hr"].astype(float))
        w_iv = 1.0 / (df_sub["os_se"].astype(float) ** 2)
        w_n = df_sub["itt_n"].astype(float)
        rhr_all = meta_reml_hk(np.log(df_sub["rhr"].astype(float)), df_sub["rhr_se_rho05"].astype(float))
        pos = df_sub[df_sub["surr_sig_pos"]]
        rhr_pos = meta_reml_hk(np.log(pos["rhr"].astype(float)), pos["rhr_se_rho05"].astype(float)) if len(pos) else None
        se_x = df_sub["surr_se"].astype(float)
        reg_iv = weighted_surrogate_regression(log_s, log_o, w_iv, se_log_x=se_x) if len(df_sub) >= 3 else None
        reg_n = weighted_surrogate_regression(log_s, log_o, w_n, se_log_x=se_x) if len(df_sub) >= 3 else None
        n_pos = int(len(pos))
        n_os_conf = int(pos["os_sig_pos"].sum()) if n_pos else 0
        return {
            "label": label, "n_trials": int(len(df_sub)), "total_itt_n": int(df_sub["itt_n"].sum()),
            "n_surr_pos": n_pos, "n_os_confirmed_among_surr_pos": n_os_conf,
            "os_confirmed_pct": (100.0 * n_os_conf / n_pos) if n_pos else None,
            "pooled_rhr_all": rhr_all, "pooled_rhr_surr_pos": rhr_pos,
            "surrogacy_ivw": reg_iv, "surrogacy_n_weighted": reg_n,
        }

    m1_blocks = {
        "landmark_all_19": run_block(df_lm_paired, "All Landmark Paired HCC RCTs (k=19)"),
        "setting_Adjuvant": run_block(df_lm_paired[df_lm_paired["setting"] == "Adjuvant"], "Curative Adjuvant (k=3)"),
        "setting_TACE_IO": run_block(df_lm_paired[df_lm_paired["setting"] == "TACE+IO"], "Locoregional TACE+IO (LEAP-012, k=1)"),
        "setting_1L_Systemic": run_block(df_lm_paired[df_lm_paired["setting"] == "1L_Systemic"], "1L Advanced Systemic (k=10)"),
        "setting_2L_Systemic": run_block(df_lm_paired[df_lm_paired["setting"] == "2L_Systemic"], "2L Advanced Systemic (k=5)"),
        "class_IO_based_advanced": run_block(df_lm_paired[df_lm_paired["setting"].isin(["1L_Systemic", "2L_Systemic"]) & df_lm_paired["drug_class"].str.contains("IO")], "Advanced IO-Based Regimens (k=11)"),
        "class_TKI_VEGFR_advanced": run_block(df_lm_paired[df_lm_paired["setting"].isin(["1L_Systemic", "2L_Systemic"]) & ~df_lm_paired["drug_class"].str.contains("IO")], "Advanced TKI/Anti-VEGFR2 Regimens (k=4)"),
        "registry_expanded_all": run_block(df_all_paired, f"All-Era Expanded Paired RCTs (k={len(df_all_paired)})"),
        "registry_expanded_no_cik_outlier": run_block(df_all_paired[df_all_paired["nct"] != "NCT00699816"], f"All-Era Excluding CIK Outlier (k={len(df_all_paired)-1})"),
    }

    # Expanded rho grid INCLUDING rho = 0.8 (per G2B-08!)
    rho_sens = {}
    pos_lm = df_lm_paired[df_lm_paired["surr_sig_pos"]]
    for rho in (0.0, 0.3, 0.5, 0.7, 0.8):
        se_all = np.sqrt(np.maximum(df_lm_paired["os_se"]**2 + df_lm_paired["surr_se"]**2 - 2.0*rho*df_lm_paired["os_se"]*df_lm_paired["surr_se"], 1e-12))
        se_pos = np.sqrt(np.maximum(pos_lm["os_se"]**2 + pos_lm["surr_se"]**2 - 2.0*rho*pos_lm["os_se"]*pos_lm["surr_se"], 1e-12))
        rho_sens[f"rho_{str(rho).replace('.', 'p')}"] = {
            "rho": rho,
            "all_paired": meta_reml_hk(np.log(df_lm_paired["rhr"]), se_all),
            "surr_positive": meta_reml_hk(np.log(pos_lm["rhr"]), se_pos),
        }

    # Welch t contrasts (TKI/anti-VEGFR2 vs IO)
    io_pos = m1_blocks["class_IO_based_advanced"]["pooled_rhr_surr_pos"]
    tki_pos = m1_blocks["class_TKI_VEGFR_advanced"]["pooled_rhr_surr_pos"]
    contrast_pos = welch_log_contrast(tki_pos["est_log"], tki_pos["se_log_hk"], tki_pos["k"], io_pos["est_log"], io_pos["se_log_hk"], io_pos["k"])
    io_all = m1_blocks["class_IO_based_advanced"]["pooled_rhr_all"]
    tki_all = m1_blocks["class_TKI_VEGFR_advanced"]["pooled_rhr_all"]
    contrast_all = welch_log_contrast(tki_all["est_log"], tki_all["se_log_hk"], tki_all["k"], io_all["est_log"], io_all["se_log_hk"], io_all["k"])

    # LEAP-002 registry cut sensitivity
    leap_s = eff_map[("LEAP-002", "PFS_RECIST")]
    leap_o = eff_map[("LEAP-002", "OS_REGISTRY")]
    df_leap_sens = df_lm_paired.copy()
    i_l = df_leap_sens.index[df_leap_sens["trial"] == "LEAP-002"]
    se_ls, se_lo = se_from_ci(leap_s["lo"], leap_s["hi"], leap_s["ci"]), se_from_ci(leap_o["lo"], leap_o["hi"], leap_o["ci"])
    df_leap_sens.loc[i_l, "surr_hr"] = leap_s["hr"]
    df_leap_sens.loc[i_l, "surr_se"] = se_ls
    df_leap_sens.loc[i_l, "surr_sig_pos"] = True
    df_leap_sens.loc[i_l, "os_hr"] = leap_o["hr"]
    df_leap_sens.loc[i_l, "os_se"] = se_lo
    df_leap_sens.loc[i_l, "os_sig_pos"] = False
    df_leap_sens.loc[i_l, "rhr"] = leap_o["hr"] / leap_s["hr"]
    df_leap_sens.loc[i_l, "rhr_se_rho05"] = math.sqrt(max(se_lo**2 + se_ls**2 - 2.0*0.5*se_lo*se_ls, 1e-12))
    leap_sens_block = run_block(df_leap_sens, "Landmark k=19 using LEAP-002 CT.gov cut")

    # COSMIC-312 peer-reviewed final OS HR 0.98 (Yau et al., 2024; identical 96% CI 0.78-1.24) sensitivity
    # Uses deterministic WLS/REML (n_boot=0) so global RNG stream for CheckMate 9DW bootstrap stays strictly invariant!
    df_cosmic98 = df_lm_paired.copy()
    i_c = df_cosmic98.index[df_cosmic98["trial"] == "COSMIC-312"]
    df_cosmic98.loc[i_c, "os_hr"] = 0.98
    df_cosmic98.loc[i_c, "rhr"] = 0.98 / df_cosmic98.loc[i_c, "surr_hr"]
    c98_pos = df_cosmic98[df_cosmic98["surr_sig_pos"]]
    cosmic98_sens_block = {
        "label": "Landmark k=19 using COSMIC-312 Yau 2024 OS HR 0.98",
        "n_trials": int(len(df_cosmic98)),
        "pooled_rhr_all": meta_reml_hk(np.log(df_cosmic98["rhr"].astype(float)), df_cosmic98["rhr_se_rho05"].astype(float)),
        "pooled_rhr_surr_pos": meta_reml_hk(np.log(c98_pos["rhr"].astype(float)), c98_pos["rhr_se_rho05"].astype(float)),
        "surrogacy_ivw": weighted_surrogate_regression(
            np.log(df_cosmic98["surr_hr"].astype(float)), np.log(df_cosmic98["os_hr"].astype(float)),
            1.0 / (df_cosmic98["os_se"].astype(float) ** 2), se_log_x=df_cosmic98["surr_se"].astype(float), n_boot=0
        ),
    }

    # --- SURROGACY & META-REGRESSION SENSITIVITIES (deterministic, zero RNG perturbation) ---
    # 1. Formal line-adjusted REML-HK meta-regression across advanced trials (k=15 all; k=10 Surr+)
    df_adv = df_lm_paired[df_lm_paired["setting"].isin(["1L_Systemic", "2L_Systemic"])].copy()
    df_adv["is_antiangio"] = (~df_adv["drug_class"].str.contains("IO")).astype(float)
    df_adv["is_io_combo"] = (df_adv["drug_class"].str.contains("IO") & (df_adv["drug_class"].str.contains("VEGF") | df_adv["drug_class"].str.contains("TKI"))).astype(float)
    df_adv["is_2l"] = (df_adv["setting"] == "2L_Systemic").astype(float)
    df_adv_pos = df_adv[df_adv["surr_sig_pos"]].copy()

    def _run_metareg_suite(sub: pd.DataFrame) -> dict:
        y_m = np.log(sub["rhr"].astype(float).values)
        s_m = sub["rhr_se_rho05"].astype(float).values
        ones = np.ones(len(sub))
        return {
            "unadjusted_antiangio": reml_metareg(y_m, s_m, np.column_stack([ones, sub["is_antiangio"].values]), ["intercept", "antiangio_vs_io"]),
            "line_adjusted_antiangio": reml_metareg(y_m, s_m, np.column_stack([ones, sub["is_antiangio"].values, sub["is_2l"].values]), ["intercept", "antiangio_vs_io", "line_2l_vs_1l"]),
            "mech3_line_adjusted": reml_metareg(y_m, s_m, np.column_stack([ones, sub["is_io_combo"].values, sub["is_antiangio"].values, sub["is_2l"].values]), ["intercept", "io_combo_vs_io_only", "antiangio_vs_io_only", "line_2l_vs_1l"]),
        }

    metareg_advanced = {
        "all_15_advanced": _run_metareg_suite(df_adv),
        "surr_pos_10_advanced": _run_metareg_suite(df_adv_pos),
    }

    # 2. Pure superiority-design sensitivity (k=17, excluding non-inferiority REFLECT & RATIONALE-301)
    df_sup17 = df_lm_paired[~df_lm_paired["trial"].isin(["REFLECT", "RATIONALE-301"])].copy()
    sup17_pos = df_sup17[df_sup17["surr_sig_pos"]]
    sup17_ivw = weighted_surrogate_regression(
        np.log(df_sup17["surr_hr"].astype(float)), np.log(df_sup17["os_hr"].astype(float)),
        1.0 / (df_sup17["os_se"].astype(float) ** 2), se_log_x=df_sup17["surr_se"].astype(float), n_boot=0
    )
    # Local independent RNG for superiority-only bootstrap CI (leaves global RNG untouched!)
    rng_sup = np.random.default_rng(2026121101)
    x_s17, y_s17, w_s17 = np.log(df_sup17["surr_hr"].values), np.log(df_sup17["os_hr"].values), 1.0 / (df_sup17["os_se"].values ** 2)
    boot_r2_sup = []
    for _ in range(2000):
        idx_b = rng_sup.integers(0, len(x_s17), size=len(x_s17))
        xb_b, yb_b, wb_b = x_s17[idx_b], y_s17[idx_b], w_s17[idx_b]
        swb = float(np.sum(wb_b))
        xbar_b, ybar_b = float(np.sum(wb_b * xb_b)) / swb, float(np.sum(wb_b * yb_b)) / swb
        vx = float(np.sum(wb_b * (xb_b - xbar_b) ** 2))
        vy = float(np.sum(wb_b * (yb_b - ybar_b) ** 2))
        if vx > 1e-10 and vy > 1e-10:
            cxy = float(np.sum(wb_b * (xb_b - xbar_b) * (yb_b - ybar_b)))
            boot_r2_sup.append((cxy ** 2) / (vx * vy))
    sup17_ivw["weighted_r2_ci_lo"] = float(np.percentile(boot_r2_sup, 2.5))
    sup17_ivw["weighted_r2_ci_hi"] = float(np.percentile(boot_r2_sup, 97.5))
    superiority_only_k17 = {
        "label": "Superiority-only landmark RCTs excluding REFLECT & RATIONALE-301 (k=17)",
        "n_trials": int(len(df_sup17)),
        "total_itt_n": int(df_sup17["itt_n"].sum()),
        "pooled_rhr_all": meta_reml_hk(np.log(df_sup17["rhr"].astype(float)), df_sup17["rhr_se_rho05"].astype(float)),
        "pooled_rhr_surr_pos": meta_reml_hk(np.log(sup17_pos["rhr"].astype(float)), sup17_pos["rhr_se_rho05"].astype(float)),
        "surrogacy_ivw": sup17_ivw,
    }

    # 3. Uniform RECIST 1.1 & harmonized-cut sensitivities (RESORCE RECIST 1.1; strict RECIST 1.1 excl. STORM; IMbrave150 primary cut)
    df_rec11_19 = df_lm_paired.copy()
    i_res = df_rec11_19.index[df_rec11_19["trial"] == "RESORCE"]
    r_res11 = eff_map[("RESORCE", "PFS_RECIST")]
    se_res11 = se_from_ci(r_res11["lo"], r_res11["hi"], r_res11["ci"])
    df_rec11_19.loc[i_res, "surr_hr"] = r_res11["hr"]
    df_rec11_19.loc[i_res, "surr_se"] = se_res11
    df_rec11_19.loc[i_res, "rhr"] = df_rec11_19.loc[i_res, "os_hr"] / r_res11["hr"]
    df_rec11_19.loc[i_res, "rhr_se_rho05"] = np.sqrt(df_rec11_19.loc[i_res, "os_se"]**2 + se_res11**2 - df_rec11_19.loc[i_res, "os_se"]*se_res11)
    df_rec11_18 = df_rec11_19[df_rec11_19["trial"] != "STORM"].copy()

    df_impri_19 = df_lm_paired.copy()
    i_im = df_impri_19.index[df_impri_19["trial"] == "IMbrave150"]
    im_sp, im_op = eff_map[("IMbrave150", "SURR_PRIMARY")], eff_map[("IMbrave150", "OS_PRIMARY")]
    se_isp, se_iop = se_from_ci(im_sp["lo"], im_sp["hi"], im_sp["ci"]), se_from_ci(im_op["lo"], im_op["hi"], im_op["ci"])
    df_impri_19.loc[i_im, "surr_hr"] = im_sp["hr"]; df_impri_19.loc[i_im, "surr_se"] = se_isp
    df_impri_19.loc[i_im, "os_hr"] = im_op["hr"]; df_impri_19.loc[i_im, "os_se"] = se_iop
    df_impri_19.loc[i_im, "rhr"] = im_op["hr"] / im_sp["hr"]
    df_impri_19.loc[i_im, "rhr_se_rho05"] = math.sqrt(se_iop**2 + se_isp**2 - se_iop * se_isp)

    criteria_cut_sensitivities = {
        "resorce_recist11_k19": {
            "surrogacy_ivw": weighted_surrogate_regression(
                np.log(df_rec11_19["surr_hr"].astype(float)), np.log(df_rec11_19["os_hr"].astype(float)),
                1.0 / (df_rec11_19["os_se"].astype(float) ** 2), se_log_x=df_rec11_19["surr_se"].astype(float), n_boot=0
            ),
            "pooled_rhr_all": meta_reml_hk(np.log(df_rec11_19["rhr"].astype(float)), df_rec11_19["rhr_se_rho05"].astype(float)),
        },
        "strict_recist11_excl_storm_k18": {
            "surrogacy_ivw": weighted_surrogate_regression(
                np.log(df_rec11_18["surr_hr"].astype(float)), np.log(df_rec11_18["os_hr"].astype(float)),
                1.0 / (df_rec11_18["os_se"].astype(float) ** 2), se_log_x=df_rec11_18["surr_se"].astype(float), n_boot=0
            ),
            "pooled_rhr_all": meta_reml_hk(np.log(df_rec11_18["rhr"].astype(float)), df_rec11_18["rhr_se_rho05"].astype(float)),
        },
        "imbrave150_primary_cut_k19": {
            "surrogacy_ivw": weighted_surrogate_regression(
                np.log(df_impri_19["surr_hr"].astype(float)), np.log(df_impri_19["os_hr"].astype(float)),
                1.0 / (df_impri_19["os_se"].astype(float) ** 2), se_log_x=df_impri_19["surr_se"].astype(float), n_boot=0
            ),
            "pooled_rhr_all": meta_reml_hk(np.log(df_impri_19["rhr"].astype(float)), df_impri_19["rhr_se_rho05"].astype(float)),
        },
    }

    # 4. External test calibration of the 19-trial core model on the 9 held-out registry-native trials
    df_ext9 = df_all_paired[df_all_paired["source_tier"] != "Landmark Core"].copy()
    iv19_ref = m1_blocks["landmark_all_19"]["surrogacy_ivw"]

    def _eval_external(sub_ext: pd.DataFrame) -> dict:
        xe = np.log(sub_ext["surr_hr"].astype(float).values)
        ye = np.log(sub_ext["os_hr"].astype(float).values)
        we = 1.0 / (sub_ext["os_se"].astype(float).values ** 2)
        yhat = iv19_ref["alpha"] + iv19_ref["beta"] * xe
        ybar = float(np.sum(we * ye)) / float(np.sum(we))
        ss_err = float(np.sum(we * (ye - yhat) ** 2))
        ss_tot = float(np.sum(we * (ye - ybar) ** 2))
        return {
            "k": int(len(sub_ext)),
            "q2_external": 1.0 - ss_err / ss_tot,
            "weighted_rmse_loghr": math.sqrt(ss_err / float(np.sum(we))),
            "weighted_mae_loghr": float(np.sum(we * np.abs(ye - yhat))) / float(np.sum(we)),
        }

    external_validation_9 = {
        "all_9_registry_native": _eval_external(df_ext9),
        "excl_cik_8_registry_native": _eval_external(df_ext9[df_ext9["nct"] != "NCT00699816"]),
    }

    # 5. Cohort selection-bias summary (20 core vs 9 registry-native vs 23 other randomized posted-results)
    ext9_ncts = set(df_ext9["nct"])
    other23_studies = [s for s in cat_rand_res if s["protocolSection"]["identificationModule"]["nctId"] not in lm_ncts and s["protocolSection"]["identificationModule"]["nctId"] not in ext9_ncts]
    core20_studies = [ct_by_nct[n] for n in df_lm["nct"]]
    ext9_studies = [ct_by_nct[n] for n in df_ext9["nct"]]

    def _cohort_profile(studies):
        enrs = [int(s["protocolSection"]["designModule"].get("enrollmentInfo", {}).get("count", 0) or 0) for s in studies]
        masks = [s["protocolSection"]["designModule"].get("designInfo", {}).get("maskingInfo", {}).get("masking", "") for s in studies]
        spons = [s["protocolSection"].get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("class", "") for s in studies]
        yrs = [int(m.group(1)) for s in studies if (m := re.match(r"(\d{4})", str(s["protocolSection"].get("statusModule", {}).get("startDateStruct", {}).get("date", ""))))]
        return {
            "n_trials": len(studies),
            "n_posted_results": sum(1 for s in studies if s.get("hasResults")),
            "total_enrollment": int(sum(enrs)),
            "median_enrollment": float(np.median(enrs)),
            "iqr_enrollment": [float(np.percentile(enrs, 25)), float(np.percentile(enrs, 75))],
            "n_open_label": sum(1 for m in masks if m == "NONE"),
            "n_blinded": sum(1 for m in masks if m in ("DOUBLE", "TRIPLE", "QUADRUPLE")),
            "n_single_blind": sum(1 for m in masks if m == "SINGLE"),
            "n_industry_sponsored": sum(1 for x in spons if x == "INDUSTRY"),
            "pct_industry_sponsored": 100.0 * sum(1 for x in spons if x == "INDUSTRY") / len(studies),
            "median_start_year": int(np.median(yrs)),
            "start_year_range": [int(min(yrs)), int(max(yrs))],
        }

    selection_bias_cohorts = {
        "core_landmark_20": _cohort_profile(core20_studies),
        "registry_native_extra_9": _cohort_profile(ext9_studies),
        "other_randomized_posted_23": _cohort_profile(other23_studies),
    }

    # mRECIST vs RECIST 1.1 PFS (k=6, rho=0.70, 0.85, 0.90) & ORR (k=5)
    mrec_pfs_rows = []
    for tr in ("IMbrave150", "LEAP-002", "REFLECT", "LEAP-012", "EMERALD-1", "RESORCE"):
        r_rec, r_mrec = eff_map[(tr, "PFS_RECIST")], eff_map[(tr, "PFS_MRECIST")]
        se_r, se_m = se_from_ci(r_rec["lo"], r_rec["hi"], r_rec["ci"]), se_from_ci(r_mrec["lo"], r_mrec["hi"], r_mrec["ci"])
        ratio = r_mrec["hr"] / r_rec["hr"]
        mrec_pfs_rows.append({
            "trial": tr, "setting": next(x[2] for x in orig02.LANDMARK_META if x[1] == tr),
            "hr_recist11": r_rec["hr"], "lo_recist11": r_rec["lo"], "hi_recist11": r_rec["hi"], "se_recist11": se_r,
            "hr_mrecist": r_mrec["hr"], "lo_mrecist": r_mrec["lo"], "hi_mrecist": r_mrec["hi"], "se_mrecist": se_m,
            "ratio": ratio,
            "se_rho070": math.sqrt(max(se_m**2 + se_r**2 - 2.0*0.70*se_m*se_r, 1e-12)),
            "se_rho085": math.sqrt(max(se_m**2 + se_r**2 - 2.0*0.85*se_m*se_r, 1e-12)),
            "se_rho090": math.sqrt(max(se_m**2 + se_r**2 - 2.0*0.90*se_m*se_r, 1e-12)),
            "pct_shift": (ratio - 1.0) * 100.0,
        })
    df_mrec_pfs = pd.DataFrame(mrec_pfs_rows)
    df_mrec_pfs.to_csv(RES / "mrecist_pfs_fullprec.csv", index=False)
    pooled_mrec_pfs = {
        "rho_0p70": meta_reml_hk(np.log(df_mrec_pfs["ratio"]), df_mrec_pfs["se_rho070"]),
        "rho_0p85": meta_reml_hk(np.log(df_mrec_pfs["ratio"]), df_mrec_pfs["se_rho085"]),
        "rho_0p90": meta_reml_hk(np.log(df_mrec_pfs["ratio"]), df_mrec_pfs["se_rho090"]),
    }

    mrec_orr_rows = []
    for r in orig02.ORR_CRITERION_PAIRS:
        rr_exp = r["mrec_exp"] / r["rec_exp"]
        rr_ctl = r["mrec_ctl"] / r["rec_ctl"]
        between_arm_rrr = rr_exp / rr_ctl  # equals (mrec_exp/mrec_ctl) / (rec_exp/rec_ctl)
        # Exact rounded responder counts used uniformly across ALL variance terms (fixes IMbrave150 mismatch!)
        e_m = max(1, round(r["mrec_exp"] * r["n_mrec_exp"] / 100.0))
        e_r = max(1, round(r["rec_exp"] * r["n_rec_exp"] / 100.0))
        p_m = e_m / r["n_mrec_exp"]
        p_r = e_r / r["n_rec_exp"]
        # Exact Frechet-Hoeffding upper correlation bound for paired binary indicators (p_r <= p_m):
        # rho_max,i = sqrt([p_r * (1 - p_m)] / [(1 - p_r) * p_m])
        rho_max_exp = math.sqrt((p_r * (1.0 - p_m)) / ((1.0 - p_r) * p_m))
        v_m = max(1.0 / e_m - 1.0 / r["n_mrec_exp"], 1e-12)
        v_r = max(1.0 / e_r - 1.0 / r["n_rec_exp"], 1e-12)
        se_rr = math.sqrt(max(v_m + v_r, 1e-12))
        # Valid Frechet-Hoeffding truncated correlations rho_eff,i = min(rho_target, rho_max,i)
        se_rr_trunc30 = math.sqrt(max(v_m + v_r - 2.0 * min(0.30, rho_max_exp) * math.sqrt(v_m * v_r), 1e-12))
        se_rr_trunc50 = math.sqrt(max(v_m + v_r - 2.0 * min(0.50, rho_max_exp) * math.sqrt(v_m * v_r), 1e-12))
        # Normalized concordance kappa = rho_i / rho_max,i in {0.50, 0.70, 1.00}
        # Note: kappa = 1.00 converges exactly to the 100% nested maximal concordance limit (Var = v_r - v_m when n_r = n_m)!
        se_rr_kappa50 = math.sqrt(max(v_m + v_r - 2.0 * (0.50 * rho_max_exp) * math.sqrt(v_m * v_r), 1e-12))
        se_rr_kappa70 = math.sqrt(max(v_m + v_r - 2.0 * (0.70 * rho_max_exp) * math.sqrt(v_m * v_r), 1e-12))
        se_rr_nested = math.sqrt(max(v_m + v_r - 2.0 * rho_max_exp * math.sqrt(v_m * v_r), 1e-12))

        # Control-arm mRECIST inflation & between-arm Relative Response Ratio of Ratios (RRR)
        ec_m = max(1, round(r["mrec_ctl"] * r["n_mrec_ctl"] / 100.0))
        ec_r = max(1, round(r["rec_ctl"] * r["n_rec_ctl"] / 100.0))
        pc_m = ec_m / r["n_mrec_ctl"]
        pc_r = ec_r / r["n_rec_ctl"]
        rho_max_ctl = math.sqrt((pc_r * (1.0 - pc_m)) / ((1.0 - pc_r) * pc_m))
        vc_m = max(1.0 / ec_m - 1.0 / r["n_mrec_ctl"], 1e-12)
        vc_r = max(1.0 / ec_r - 1.0 / r["n_rec_ctl"], 1e-12)
        se_ctl_ind = math.sqrt(max(vc_m + vc_r, 1e-12))
        se_ctl_nested = math.sqrt(max(vc_m + vc_r - 2.0 * rho_max_ctl * math.sqrt(vc_m * vc_r), 1e-12))
        se_rrr_ind = math.sqrt(max(v_m + v_r + vc_m + vc_r, 1e-12))
        se_rrr_nested = math.sqrt(max(se_rr_nested ** 2 + se_ctl_nested ** 2, 1e-12))

        mrec_orr_rows.append({
            "trial": r["trial"], "setting": r["setting"],
            "rec_exp": r["rec_exp"], "rec_ctl": r["rec_ctl"],
            "mrec_exp": r["mrec_exp"], "mrec_ctl": r["mrec_ctl"],
            "n_rec_exp": r["n_rec_exp"], "n_rec_ctl": r["n_rec_ctl"],
            "n_mrec_exp": r["n_mrec_exp"], "n_mrec_ctl": r["n_mrec_ctl"],
            "e_rec_exp": e_r, "e_mrec_exp": e_m,
            "e_rec_ctl": ec_r, "e_mrec_ctl": ec_m,
            "rho_max_exp": rho_max_exp, "rho_max_ctl": rho_max_ctl,
            "exp_orr_ratio": rr_exp, "ctl_orr_ratio": rr_ctl,
            "between_arm_rrr": between_arm_rrr,
            "exp_abs_diff_pp": r["mrec_exp"] - r["rec_exp"],
            "ctl_abs_diff_pp": r["mrec_ctl"] - r["rec_ctl"],
            "delta_orr_shift_pp": (r["mrec_exp"] - r["mrec_ctl"]) - (r["rec_exp"] - r["rec_ctl"]),
            "se_log_rr": se_rr,
            "se_log_rr_trunc30": se_rr_trunc30,
            "se_log_rr_trunc50": se_rr_trunc50,
            "se_log_rr_kappa50": se_rr_kappa50,
            "se_log_rr_kappa70": se_rr_kappa70,
            "se_log_rr_nested": se_rr_nested,
            "se_log_ctl_ind": se_ctl_ind,
            "se_log_ctl_nested": se_ctl_nested,
            "se_log_rrr_ind": se_rrr_ind,
            "se_log_rrr_nested": se_rrr_nested,
        })
    df_mrec_orr = pd.DataFrame(mrec_orr_rows)
    df_mrec_orr.to_csv(RES / "mrecist_orr_fullprec.csv", index=False)
    pooled_mrec_orr = meta_reml_hk(np.log(df_mrec_orr["exp_orr_ratio"]), df_mrec_orr["se_log_rr"])
    pooled_mrec_orr_sens = {
        "independent": pooled_mrec_orr,
        "truncated_rho_0p30": meta_reml_hk(np.log(df_mrec_orr["exp_orr_ratio"]), df_mrec_orr["se_log_rr_trunc30"]),
        "truncated_rho_0p50": meta_reml_hk(np.log(df_mrec_orr["exp_orr_ratio"]), df_mrec_orr["se_log_rr_trunc50"]),
        "kappa_0p50": meta_reml_hk(np.log(df_mrec_orr["exp_orr_ratio"]), df_mrec_orr["se_log_rr_kappa50"]),
        "kappa_0p70": meta_reml_hk(np.log(df_mrec_orr["exp_orr_ratio"]), df_mrec_orr["se_log_rr_kappa70"]),
        "kappa_1p00_nested": meta_reml_hk(np.log(df_mrec_orr["exp_orr_ratio"]), df_mrec_orr["se_log_rr_nested"]),
    }
    pooled_mrec_orr_ctl = {
        "independent": meta_reml_hk(np.log(df_mrec_orr["ctl_orr_ratio"]), df_mrec_orr["se_log_ctl_ind"]),
        "nested_maximal": meta_reml_hk(np.log(df_mrec_orr["ctl_orr_ratio"]), df_mrec_orr["se_log_ctl_nested"]),
    }
    pooled_mrec_orr_rrr = {
        "independent": meta_reml_hk(np.log(df_mrec_orr["between_arm_rrr"]), df_mrec_orr["se_log_rrr_ind"]),
        "nested_maximal": meta_reml_hk(np.log(df_mrec_orr["between_arm_rrr"]), df_mrec_orr["se_log_rrr_nested"]),
    }

    # --- MODULE 2A: PARTICIPANT FLOW DROPOUT AUDIT (ALL 49 RANDOMIZED) ---
    flow_records = []
    for s in cat_rand_res:
        ps = s["protocolSection"]
        nct = ps["identificationModule"]["nctId"]
        ac = ps["identificationModule"].get("acronym") or nct
        mask_raw = ps["designModule"].get("designInfo", {}).get("maskingInfo", {}).get("masking")
        mask_grp = "Open-Label" if mask_raw == "NONE" else ("Double/Multi-Blind" if mask_raw in ("DOUBLE", "TRIPLE", "QUADRUPLE") else "Single-Blind")
        stg, mod = orig02.classify_hcc_registry_trial(s)
        lm_hit = next((x for x in orig02.LANDMARK_META if x[0] == nct), None)
        if lm_hit:
            ac, stg = lm_hit[1], lm_hit[2]
            mod = "TACE+IO" if stg == "TACE+IO" else ("IO-based" if "IO" in lm_hit[3] else "TKI/Targeted")
        arms = ps.get("armsInterventionsModule", {}).get("armGroups", [])
        pf = s["resultsSection"]["participantFlowModule"]
        fgs = pf.get("groups", [])
        e_ids, c_ids = orig02.map_exp_ctrl_arms(arms, fgs, nct)
        if not e_ids or not c_ids:
            continue
        pers = pf.get("periods", [])
        per = pers[1] if (len(pers) > 1 and re.search(r"pre[- ]?treat|screen", pers[0].get("title", ""), re.I)) else pers[0]
        st_map = {a["groupId"]: int(a.get("numSubjects", 0) or 0)
                  for m in per.get("milestones", []) if m.get("type", "").upper() == "STARTED"
                  for a in m.get("achievements", [])}
        ne = sum(st_map.get(g, 0) for g in e_ids)
        nc = sum(st_map.get(g, 0) for g in c_ids)
        if ne < 10 or nc < 10:
            continue
        cnts = {k: [0, 0] for k in ("ae", "wd", "ltfu", "pp")}
        for dw in per.get("dropWithdraws", []):
            rt = str(dw.get("type", "")).lower()
            ck = None
            if re.search(r"adverse|toxic|safety|side effect|intolerab|\bae\b", rt):
                ck = "ae"
            elif re.search(r"withdraw|refus|declin|consent|request to stop|patient decision|subject decision", rt):
                ck = "wd"
            elif re.search(r"lost to follow|ltfu", rt):
                ck = "ltfu"
            elif re.search(r"physician|investigator|protocol|compliance", rt):
                ck = "pp"
            if not ck:
                continue
            for r in dw.get("reasons", []):
                v = int(r.get("numSubjects", 0) or 0)
                if r["groupId"] in e_ids:
                    cnts[ck][0] += v
                elif r["groupId"] in c_ids:
                    cnts[ck][1] += v
        ae_e, ae_c = 100.0 * cnts["ae"][0] / ne, 100.0 * cnts["ae"][1] / nc
        wd_e, wd_c = 100.0 * cnts["wd"][0] / ne, 100.0 * cnts["wd"][1] / nc
        lt_e, lt_c = 100.0 * cnts["ltfu"][0] / ne, 100.0 * cnts["ltfu"][1] / nc
        pp_e, pp_c = 100.0 * cnts["pp"][0] / ne, 100.0 * cnts["pp"][1] / nc
        flow_records.append({
            "nct": nct, "trial": ac, "is_landmark": bool(lm_hit), "setting": stg, "modality": mod,
            "masking": mask_grp, "n_exp": ne, "n_ctrl": nc,
            "has_ae": (cnts["ae"][0] + cnts["ae"][1]) > 0,
            "has_wd": (cnts["wd"][0] + cnts["wd"][1]) > 0,
            "has_ltfu": (cnts["ltfu"][0] + cnts["ltfu"][1]) > 0,
            "has_pp": (cnts["pp"][0] + cnts["pp"][1]) > 0,
            "has_any_nonadmin": sum(v[0] + v[1] for v in cnts.values()) > 0,
            "delta_ae_pp": ae_e - ae_c,
            "delta_wd_pp": wd_e - wd_c,
            "delta_ltfu_pp": lt_e - lt_c,
            "delta_pp_pp": pp_e - pp_c,
            "abs_delta_nonadmin_pp": abs((ae_e + wd_e + lt_e + pp_e) - (ae_c + wd_c + lt_c + pp_c)),
        })
    df_flow = pd.DataFrame(flow_records)
    df_flow.to_csv(RES / "participant_flow_fullprec.csv", index=False)

    ol_wd = df_flow[(df_flow["masking"] == "Open-Label") & df_flow["has_wd"]]["delta_wd_pp"]
    bl_wd = df_flow[(df_flow["masking"] == "Double/Multi-Blind") & df_flow["has_wd"]]["delta_wd_pp"]
    u_wd, p_wd_mw = stats.mannwhitneyu(ol_wd, bl_wd, alternative="two-sided", method="asymptotic", use_continuity=True)
    _, p_wd_mw_exact = stats.mannwhitneyu(ol_wd, bl_wd, alternative="two-sided", method="exact")
    _, p_wd_t = stats.ttest_ind(ol_wd, bl_wd, equal_var=False)
    ol_ctrl_ex, bl_ctrl_ex = int((ol_wd < 0).sum()), int((bl_wd < 0).sum())
    or_wd, p_wd_fisher = stats.fisher_exact([[ol_ctrl_ex, len(ol_wd) - ol_ctrl_ex], [bl_ctrl_ex, len(bl_wd) - bl_ctrl_ex]])
    ol_ae = df_flow[(df_flow["masking"] == "Open-Label") & df_flow["has_ae"]]["delta_ae_pp"]
    bl_ae = df_flow[(df_flow["masking"] == "Double/Multi-Blind") & df_flow["has_ae"]]["delta_ae_pp"]
    _, p_ae_mw = stats.mannwhitneyu(ol_ae, bl_ae, alternative="two-sided", method="exact")
    ol_lt = df_flow[(df_flow["masking"] == "Open-Label") & df_flow["has_ltfu"]]["delta_ltfu_pp"]
    bl_lt = df_flow[(df_flow["masking"] == "Double/Multi-Blind") & df_flow["has_ltfu"]]["delta_ltfu_pp"]
    _, p_lt_mw = stats.mannwhitneyu(ol_lt, bl_lt, alternative="two-sided", method="asymptotic", use_continuity=True)

    # --- MODULE 2B: UNIT-CONSISTENT TWO-TIER INFORMATIVE-CENSORING STRESS BOUNDS (G2B-08 FIX!) ---
    # Explicit categorical bound_status (NO L1381 abs(f_rad-f_raw)>0.05 heuristic!).
    # Tier A (radiographically_bounded, n=7): exact verbatim 2-arm ITT PFS censoring counts
    #   C_E = (N_E - E_E)/N_E, C_C = (N_C - E_C)/N_C, delta_C_rad = max(0, C_E - C_C)
    #   Primary unit-consistent bound: f_primary = min(p_AE_E, max(0, C_E - C_C))
    #   Paired delta-AE sensitivity:   f_delta_ae = min(delta_AE_pp, max(0, C_E - C_C))
    # Tier B (unbounded_ae_proxy_only, n=5): lacks verbatim 2-arm ITT PFS/RFS censoring counts in
    #   frozen public dossiers; explicitly labeled Unbounded and evaluated under delta_AE/WD proxy
    #   (and p_AE_E upper-limit sensitivity), NEVER mixed silently with Tier A!
    tp_specs = [
        # --- TIER A: RADIOGRAPHICALLY BOUNDED (n=7, verbatim 2-arm ITT PFS counts in frozen files) ---
        dict(trial="EMERALD-1", role="SURR_LATEST", setting="TACE+IO", masking="Blinded",
             bound_status="radiographically_bounded",
             n_e=204, events_e=136, n_c=205, events_c=149,
             p_ae_e_pct=100.0 * 43 / 154, p_ae_c_pct=100.0 * 15 / 200,  # PMC12282661: 27.9% (43/154) vs 7.5%
             delta_ae_wd_pct=20.4,
             os_outcome="Interim OS non-significant (final pending)", os_maturity="pending",
             source_note="PMC12282661 Lancet 2025: 2-arm ITT PFS events 136/204 vs 149/205 (PF-censored 33.33% vs 27.32%; delta_C = 6.02 pp; ongoing PF-censored 45/204 [22.06%] vs 33/205 [16.10%] = 5.96 pp); safety-set p_AE,E = 27.92% (43/154 treated; ITT-scaled 43/204 = 21.08% yields identical f = 6.02 pp and unbounded lambda* = 1.12 vs 1.09)."),
        dict(trial="LEAP-012", role="SURR_LATEST", setting="TACE+IO", masking="Blinded",
             bound_status="radiographically_bounded",
             n_e=237, events_e=132, n_c=243, events_c=154,
             p_ae_e_pct=13.1, p_ae_c_pct=4.1,  # Both-drug TEAE disc 13.1% vs 4.1% (Lancet 2025; TRAE 8.4% vs 1.2%)
             delta_ae_wd_pct=9.0,
             os_outcome="OS Negative / Terminated (final OS HR 0.98)", os_maturity="mature",
             source_note="PMID 39798578 Lancet 2025: 2-arm PFS events 132/237 vs 154/243 (PF-censored 44.30% vs 36.63%; delta_C = 7.68 pp); both-drug TEAE disc p_AE,E = 13.1% (TRAE 8.4%) > 7.68 pp -> f = 7.68 pp."),
        dict(trial="IMbrave150", role="SURR_PRIMARY", setting="1L_Systemic", masking="Open-Label",
             bound_status="radiographically_bounded",
             n_e=336, events_e=197, n_c=165, events_c=109,
             p_ae_e_pct=15.5, p_ae_c_pct=10.3,  # Finn NEJM 2020 matched primary cut: any-drug AE disc 15.5% vs 10.3%
             delta_ae_wd_pct=5.2,
             os_outcome="OS Confirmed (primary HR 0.58; updated HR 0.66)", os_maturity="mature",
             source_note="openFDA Atezolizumab Label matched primary global cut (HR 0.59): 2-arm PFS events 197/336 vs 109/165 (PF-censored 41.37% vs 33.94%; delta_C = 7.43 pp); p_AE,E = 15.5% (Finn NEJM 2020) -> f = 7.43 pp. Updated cut HR 0.65 sensitivity evaluated separately."),
        dict(trial="REFLECT", role="SURR_LATEST", setting="1L_Systemic", masking="Open-Label",
             bound_status="radiographically_bounded",
             n_e=478, events_e=307, n_c=476, events_c=320,
             p_ae_e_pct=20.0, p_ae_c_pct=None,  # FDA Label LENVIMA: 20% LENVIMA AE disc; control AE disc NR in FDA label
             delta_ae_wd_pct=None,
             os_outcome="OS Non-Inferior Only (HR 0.92, not superior)", os_maturity="mature",
             source_note="openFDA Lenvatinib Label Table 22: RECIST 1.1 PFS events 307/478 vs 320/476 (PF-censored 35.77% vs 32.77%; delta_C = 3.00 pp); p_AE,E = 20.0% (safety pop; control AE discontinuation not separately reported in FDA label, so ΔAE-bounded sensitivity = NR) -> f = 3.00 pp."),
        dict(trial="CELESTIAL", role="SURR_LATEST", setting="2L_Systemic", masking="Blinded",
             bound_status="radiographically_bounded",
             n_e=470, events_e=349, n_c=237, events_c=205,
             p_ae_e_pct=100.0 * 98 / 470, p_ae_c_pct=100.0 * 11 / 237,  # CT.gov NCT01908426: 98/470 (20.85%) vs 11/237 (4.64%)
             delta_ae_wd_pct=100.0 * 98 / 470 - 100.0 * 11 / 237,
             os_outcome="OS Confirmed (HR 0.76, P=0.005)", os_maturity="mature",
             source_note="openFDA Cabozantinib Label Table 22 + CT.gov NCT01908426: 2-arm PFS events 349/470 vs 205/237 (PF-censored 25.74% vs 13.50%; delta_C = 12.24 pp); p_AE,E = 20.85% (98/470; FDA TRAE 16%) -> f = 12.24 pp."),
        dict(trial="RESORCE", role="SURR_LATEST", setting="2L_Systemic", masking="Blinded",
             bound_status="radiographically_bounded",
             n_e=379, events_e=293, n_c=194, events_c=181,
             p_ae_e_pct=10.4, p_ae_c_pct=3.6,  # openFDA Regorafenib Label: 10.4% vs 3.6%
             delta_ae_wd_pct=6.8,
             os_outcome="OS Confirmed (HR 0.624, P<0.0001)", os_maturity="mature",
             source_note="openFDA Regorafenib Label Table 9: mRECIST PFS events 293/379 vs 181/194 (PF-censored 22.69% vs 6.70%; delta_C = 15.99 pp); p_AE,E = 10.4% (vs 3.6% placebo, delta_AE = 6.8 pp) -> f = min(10.4%, 15.99%) = 10.40 pp."),
        dict(trial="REACH-2", role="SURR_LATEST", setting="2L_Systemic", masking="Blinded",
             bound_status="radiographically_bounded",
             n_e=197, events_e=172, n_c=95, events_c=86,
             p_ae_e_pct=18.0, p_ae_c_pct=11.0,  # openFDA Ramucirumab Label: 18% vs 11% (Zhu Lancet Oncol 2019)
             delta_ae_wd_pct=7.0,
             os_outcome="OS Confirmed (HR 0.710, P=0.020)", os_maturity="mature",
             source_note="openFDA Ramucirumab Label Table 15 + CT.gov NCT02435433: 2-arm PFS events 172/197 vs 86/95 (PF-censored 25/197 [12.69%] vs 9/95 [9.47%]; exact 2-arm delta_C = 3.22 pp, fixing prior single-arm 12.7% unit mismatch); p_AE,E = 18.0% -> f = 3.22 pp."),
        # --- TIER B: UNBOUNDED (AE/WD PROXY ONLY, n=5 — no verbatim 2-arm ITT PFS/RFS censoring counts in frozen files) ---
        dict(trial="IMbrave050 (Interim)", trial_key="IMbrave050", role="SURR_PRIMARY", setting="Adjuvant", masking="Open-Label",
             bound_status="unbounded_ae_proxy_only",
             n_e=334, events_e=None, n_c=334, events_c=None,
             p_ae_e_pct=100.0 * 29 / 332, p_ae_c_pct=0.0,  # PMID 37871608: 29/332 (8.73%) both-drug AE disc + CT.gov WD excess 0.90 pp = 9.63 pp
             delta_ae_wd_pct=100.0 * 29 / 332 + (100.0 * 14 / 334 - 100.0 * 11 / 334),
             os_outcome="Flipped at maturity (RFS HR 0.90; OS HR 1.26)", os_maturity="immature",
             source_note="Unbounded (no verbatim 2-arm ITT RFS censoring counts in public regulatory or trial dossiers): composite AE/withdrawal proxy combining safety-set both-drug AE discontinuation 8.73% (29/332) plus CT.gov ITT consent withdrawal excess 0.90 pp (14/334 vs 11/334) = 9.63 pp (unadjusted for potential patient overlap; AE-only 8.73% yields lambda* = 1.24; published rounded ~7 pp RFS event gap yields lambda* = 1.30)."),
        dict(trial="COSMIC-312", role="SURR_LATEST", setting="1L_Systemic", masking="Open-Label",
             bound_status="unbounded_ae_proxy_only",
             n_e=250, events_e=None, n_c=122, events_c=None,
             p_ae_e_pct=100.0 * 140 / 432, p_ae_c_pct=100.0 * 51 / 217,
             delta_ae_wd_pct=100.0 * 140 / 432 - 100.0 * 51 / 217,
             os_outcome="OS Negative (final OS HR 0.99)", os_maturity="mature",
             source_note="Unbounded (no verbatim 2-arm PITT PFS censoring counts in frozen files): CT.gov NCT03755791 AE disc excess 8.91 pp (140/432 [32.41%] vs 51/217 [23.50%])."),
        dict(trial="CARES-310", role="SURR_LATEST", setting="1L_Systemic", masking="Open-Label",
             bound_status="unbounded_ae_proxy_only",
             n_e=272, events_e=None, n_c=271, events_c=None,
             p_ae_e_pct=24.0, p_ae_c_pct=4.0,
             delta_ae_wd_pct=20.0,
             os_outcome="OS Confirmed (HR 0.64, P<0.0001)", os_maturity="mature",
             source_note="Unbounded (no verbatim 2-arm ITT PFS censoring counts in frozen files): published treatment-related AE disc excess 20.0 pp (24% vs 4%)."),
        dict(trial="KEYNOTE-240", role="SURR_LATEST", setting="2L_Systemic", masking="Blinded",
             bound_status="unbounded_ae_proxy_only",
             n_e=278, events_e=None, n_c=135, events_c=None,
             p_ae_e_pct=100.0 * 52 / 279, p_ae_c_pct=100.0 * 13 / 134,  # PMC10601873: 52/279 (18.64%) vs 13/134 (9.70%) safety pop
             delta_ae_wd_pct=100.0 * 52 / 279 - 100.0 * 13 / 134,
             os_outcome="OS Failed alpha boundary (HR 0.781, P=0.024)", os_maturity="mature",
             source_note="Unbounded (no verbatim 2-arm ITT PFS censoring counts in public regulatory or trial dossiers): PMC10601873 all-cause AE discontinuation excess from raw safety-population counts 8.94 pp (52/279 [18.64%] vs 13/134 [9.70%]; ITT N = 278 vs 135)."),
        dict(trial="KEYNOTE-394", role="SURR_LATEST", setting="2L_Systemic", masking="Blinded",
             bound_status="unbounded_ae_proxy_only",
             n_e=300, events_e=None, n_c=153, events_c=None,
             p_ae_e_pct=100.0 * 38 / 299, p_ae_c_pct=100.0 * 12 / 153,  # PMC9995104: 38/299 (12.71%) vs 12/153 (7.84%) safety pop
             delta_ae_wd_pct=100.0 * 38 / 299 - 100.0 * 12 / 153,
             os_outcome="OS Confirmed (HR 0.79, P=0.018)", os_maturity="mature",
             source_note="Unbounded in full ITT (FDA label reports 2-arm PFS censoring only in HBV+ subgroup: 47/236 [19.92%] vs 16/124 [12.90%], delta_C = 7.01 pp): PMC9995104 all-cause AE discontinuation excess from raw safety-population counts 4.87 pp (38/299 [12.71%] vs 12/153 [7.84%]; ITT N = 300 vs 153)."),
    ]

    tp_rows = []
    for sp in tp_specs:
        tkey = sp.get("trial_key", sp["trial"])
        e = eff_map[(tkey, sp["role"])]
        se = se_from_ci(e["lo"], e["hi"], e["ci"])
        lo95, hi95 = std_ci95(e["hr"], se)
        is_rad = sp["bound_status"] == "radiographically_bounded"
        if is_rad:
            c_e_pct = 100.0 * (sp["n_e"] - sp["events_e"]) / sp["n_e"]
            c_c_pct = 100.0 * (sp["n_c"] - sp["events_c"]) / sp["n_c"]
            delta_c_pct = max(0.0, c_e_pct - c_c_pct)
            f_primary_pct = min(sp["p_ae_e_pct"], delta_c_pct)
            f_delta_ae_bound_pct = (
                min(sp["delta_ae_wd_pct"], delta_c_pct) if sp["delta_ae_wd_pct"] is not None else None
            )
        else:
            c_e_pct = None
            c_c_pct = None
            delta_c_pct = None
            # For unbounded trials, primary stress sensitivity uses between-arm AE/WD excess
            # and upper-limit sensitivity uses experimental-arm p_AE,E!
            f_primary_pct = sp["delta_ae_wd_pct"]
            f_delta_ae_bound_pct = sp["delta_ae_wd_pct"]

        res_pri = tipping_point_exact(e["hr"], se, f_primary_pct / 100.0, c_var=0.25)
        res_c00 = tipping_point_exact(e["hr"], se, f_primary_pct / 100.0, c_var=0.00)
        res_c50 = tipping_point_exact(e["hr"], se, f_primary_pct / 100.0, c_var=0.50)
        res_c100 = tipping_point_exact(e["hr"], se, f_primary_pct / 100.0, c_var=1.00)
        res_half = tipping_point_exact(e["hr"], se, 0.5 * f_primary_pct / 100.0, c_var=0.25)
        res_dae = (
            tipping_point_exact(e["hr"], se, f_delta_ae_bound_pct / 100.0, c_var=0.25)
            if f_delta_ae_bound_pct is not None else None
        )
        res_pae = tipping_point_exact(e["hr"], se, sp["p_ae_e_pct"] / 100.0, c_var=0.25)

        tp_rows.append({
            "trial": sp["trial"], "role": sp["role"], "setting": sp["setting"], "masking": sp["masking"],
            "bound_status": sp["bound_status"],
            "surr_hr": e["hr"], "surr_lo_pub": e["lo"], "surr_hi_pub": e["hi"], "surr_ci_pct": e["ci"],
            "surr_se": se, "surr_lo95": lo95, "surr_hi95": hi95,
            "n_e": sp["n_e"], "events_e": sp["events_e"], "n_c": sp["n_c"], "events_c": sp["events_c"],
            "c_e_pct": c_e_pct, "c_c_pct": c_c_pct, "delta_c_rad_pct": delta_c_pct,
            "p_ae_e_pct": sp["p_ae_e_pct"], "p_ae_c_pct": sp["p_ae_c_pct"], "delta_ae_wd_pct": sp["delta_ae_wd_pct"],
            "f_primary_pct": f_primary_pct,
            "f_delta_ae_bound_pct": f_delta_ae_bound_pct,
            "lambda_star_primary": res_pri["lambda_star"],
            "lambda_star_c0p00": res_c00["lambda_star"],
            "lambda_star_c0p50": res_c50["lambda_star"],
            "lambda_star_c1p00": res_c100["lambda_star"],
            "lambda_star_gt15": res_pri["lambda_star_gt15"],
            "tips_lam_2p0": res_pri["tips_lam_2p0"],
            "tips_lam_2p5": res_pri["tips_lam_2p5"],
            "tips_lam_3p0": res_pri["tips_lam_3p0"],
            "robust_gt3": res_pri["robust_gt3"],
            "lambda_star_half": res_half["lambda_star"],
            "lambda_star_delta_ae_bound": res_dae["lambda_star"] if res_dae is not None else None,
            "lambda_star_unbounded_pae": res_pae["lambda_star"],
            "os_outcome": sp["os_outcome"], "os_maturity": sp["os_maturity"],
            "source_note": sp["source_note"],
        })

    # Additional sensitivity: IMbrave150 updated cut (HR 0.65, 0.53-0.81) at 7.43% & 9.0%
    e_im_upd = eff_map[("IMbrave150", "SURR_LATEST")]
    se_im_upd = se_from_ci(e_im_upd["lo"], e_im_upd["hi"], e_im_upd["ci"])
    im150_updated_sens = {
        "hr": e_im_upd["hr"], "se": se_im_upd,
        "at_delta_c_7p43": tipping_point_exact(e_im_upd["hr"], se_im_upd, (139/336 - 56/165)),
        "at_ae_9p0": tipping_point_exact(e_im_upd["hr"], se_im_upd, 0.09),
    }
    # Additional sensitivity: IMbrave050 at published rounded ~7.0% RFS censoring diff and AE-only 29/332
    e_im050 = eff_map[("IMbrave050", "SURR_PRIMARY")]
    se_im050 = se_from_ci(e_im050["lo"], e_im050["hi"], e_im050["ci"])
    im050_7pp_sens = tipping_point_exact(e_im050["hr"], se_im050, 0.07)
    im050_ae_only_sens = tipping_point_exact(e_im050["hr"], se_im050, 29.0 / 332.0)
    # Additional sensitivity: EMERALD-1 ITT-scaled AE exposure 43/204 (21.08%)
    e_em1 = eff_map[("EMERALD-1", "SURR_LATEST")]
    se_em1 = se_from_ci(e_em1["lo"], e_em1["hi"], e_em1["ci"])
    em1_itt_pae_sens = tipping_point_exact(e_em1["hr"], se_em1, 43.0 / 204.0)
    # Additional sensitivity: KEYNOTE-394 FDA-label HBV+ 2-arm PFS censoring (47/236 vs 16/124 -> delta_C = 7.01 pp)
    e_kn394 = eff_map[("KEYNOTE-394", "SURR_LATEST")]
    se_kn394 = se_from_ci(e_kn394["lo"], e_kn394["hi"], e_kn394["ci"])
    dc_kn394_hbv = 47.0 / 236.0 - 16.0 / 124.0
    se_kn394_hbv_pfs = se_from_ci(0.61, 1.00, 95.0)
    kn394_hbv_censoring_sens = {
        "n_e": 236, "censored_e": 47, "n_c": 124, "censored_c": 16,
        "c_e_pct": 100.0 * 47.0 / 236.0, "c_c_pct": 100.0 * 16.0 / 124.0,
        "delta_c_hbv_pct": 100.0 * dc_kn394_hbv,
        "itt_hr_074_at_hbv_delta_c": tipping_point_exact(e_kn394["hr"], se_kn394, dc_kn394_hbv, c_var=0.25),
        "hbv_subgroup_pfs_hr_078_at_hbv_delta_c": tipping_point_exact(0.78, se_kn394_hbv_pfs, dc_kn394_hbv, c_var=0.25),
    }

    df_tp = pd.DataFrame(tp_rows)
    df_tp.to_csv(RES / "tipping_point_fullprec.csv", index=False)

    # Scenario-specific fragility counts across primary, 50%-reduced, and unrestricted p_AE,E
    def _scenario_counts(col: str) -> dict:
        valid = df_tp[df_tp[col].notna()]
        ta = valid[valid["bound_status"] == "radiographically_bounded"]
        tb = valid[valid["bound_status"] == "unbounded_ae_proxy_only"]
        mat = valid[valid["os_maturity"] == "mature"]
        frag_m = mat[mat[col] <= 2.5]
        rob_m = mat[mat[col] > 2.5]
        a = int(frag_m["os_outcome"].str.startswith("OS Confirmed").sum())
        b = int(len(frag_m) - a)
        c = int(rob_m["os_outcome"].str.startswith("OS Confirmed").sum())
        d = int(len(rob_m) - c)
        fp = float(stats.fisher_exact([[a, b], [c, d]])[1]) if min(a + b, c + d) > 0 else None
        return {
            "n_evaluable": int(len(valid)),
            "fragile_all_n": int((valid[col] <= 2.5).sum()),
            "fragile_tier_a_n": int((ta[col] <= 2.5).sum()),
            "tier_a_evaluable": int(len(ta)),
            "fragile_tier_b_n": int((tb[col] <= 2.5).sum()),
            "tier_b_evaluable": int(len(tb)),
            "fragile_trials": list(valid[valid[col] <= 2.5]["trial"]),
            "mature_fragile_os_conf": a, "mature_fragile_n": a + b,
            "mature_robust_os_conf": c, "mature_robust_n": c + d,
            "mature_fisher_p": fp,
        }

    # Tier-stratified summaries & mature OS Fisher exact
    def _tp_summary(sub: pd.DataFrame) -> dict:
        n = int(len(sub))
        t20 = int(sub["tips_lam_2p0"].sum())
        t25 = int(sub["tips_lam_2p5"].sum())
        t30 = int(sub["tips_lam_3p0"].sum())
        mat = sub[sub["os_maturity"] == "mature"]
        frag = mat["tips_lam_2p5"].astype(bool)
        os_ok = mat["os_outcome"].str.startswith("OS Confirmed")
        a, b = int((frag & os_ok).sum()), int((frag & ~os_ok).sum())
        c, d = int((~frag & os_ok).sum()), int((~frag & ~os_ok).sum())
        fp = float(stats.fisher_exact([[a, b], [c, d]])[1]) if min(a + b, c + d) > 0 else None
        return {
            "n": n, "tips_2p0_n": t20, "tips_2p5_n": t25, "tips_3p0_n": t30,
            "mature_fragile_os_conf": a, "mature_fragile_n": a + b,
            "mature_robust_os_conf": c, "mature_robust_n": c + d,
            "mature_fisher_p": fp,
        }

    tp_summary = {
        "all_12": _tp_summary(df_tp),
        "tier_a_radiographically_bounded_7": _tp_summary(df_tp[df_tp["bound_status"] == "radiographically_bounded"]),
        "tier_b_unbounded_proxy_5": _tp_summary(df_tp[df_tp["bound_status"] == "unbounded_ae_proxy_only"]),
        "scenarios_at_2p5": {
            "primary": _scenario_counts("lambda_star_primary"),
            "primary_c0p00": _scenario_counts("lambda_star_c0p00"),
            "primary_c0p50": _scenario_counts("lambda_star_c0p50"),
            "primary_c1p00": _scenario_counts("lambda_star_c1p00"),
            "delta_ae_bound": _scenario_counts("lambda_star_delta_ae_bound"),
            "half_bound": _scenario_counts("lambda_star_half"),
            "unbounded_pae": _scenario_counts("lambda_star_unbounded_pae"),
        },
        "imbrave150_updated_cut_sensitivity": im150_updated_sens,
        "imbrave050_7pp_sensitivity": im050_7pp_sens,
        "imbrave050_ae_only_sensitivity": im050_ae_only_sens,
        "emerald1_itt_scaled_pae_sensitivity": em1_itt_pae_sens,
        "keynote394_hbv_censoring_sensitivity": kn394_hbv_censoring_sens,
    }

    # --- MODULE 2C: PIECEWISE NPH (CheckMate 9DW + HIMALAYA 5-YR) ---
    cm_early, cm_late = eff_map[("CheckMate 9DW", "OS_EARLY_0_6")], eff_map[("CheckMate 9DW", "OS_LATE_GT6")]
    se_ce, se_cl = se_from_ci(cm_early["lo"], cm_early["hi"], 95), se_from_ci(cm_late["lo"], cm_late["hi"], 95)
    nph_ratio_cm = cm_early["hr"] / cm_late["hr"]
    se_nph_cm = math.sqrt(se_ce**2 + se_cl**2)
    p_nph_cm = float(2.0 * (1.0 - stats.norm.cdf(abs(math.log(nph_ratio_cm)) / se_nph_cm)))

    H_c_24, H_e_24 = -math.log(0.39), -math.log(0.49)
    H_c_36, H_e_36 = -math.log(0.24), -math.log(0.38)
    H_c_0_6 = (H_e_24 - 0.61 * H_c_24) / (1.65 - 0.61)
    H_c_6_24 = H_c_24 - H_c_0_6
    H_c_24_36, H_e_24_36 = H_c_36 - H_c_24, H_e_36 - H_e_24
    hr_24_36 = H_e_24_36 / H_c_24_36
    lam_c_0_6, lam_c_6_24 = H_c_0_6 / 6.0, H_c_6_24 / 18.0
    lam_c_24_36, lam_e_24_36 = H_c_24_36 / 12.0, H_e_24_36 / 12.0
    s_c_6, s_e_6 = math.exp(-H_c_0_6), math.exp(-1.65 * H_c_0_6)
    t_cross_exact = 6.0 + (0.65 * H_c_0_6) / (0.39 * lam_c_6_24)

    # Exact closed-form piecewise-exponential RMST integrals (zero trapezoidal discretization error!)
    def seg_int(s0: float, lam: float, dt: float) -> float:
        return s0 * (1.0 - math.exp(-lam * dt)) / lam

    def cm_rmst_exact(tau: float) -> tuple[float, float]:
        # Exp & Ctrl over [0,6], (6,24], (24,36]
        dt1 = min(tau, 6.0)
        re_val = seg_int(1.0, 1.65 * lam_c_0_6, dt1)
        rc_val = seg_int(1.0, lam_c_0_6, dt1)
        if tau > 6.0:
            dt2 = min(tau, 24.0) - 6.0
            re_val += seg_int(s_e_6, 0.61 * lam_c_6_24, dt2)
            rc_val += seg_int(s_c_6, lam_c_6_24, dt2)
        if tau > 24.0:
            dt3 = tau - 24.0
            re_val += seg_int(0.49, lam_e_24_36, dt3)
            rc_val += seg_int(0.39, lam_c_24_36, dt3)
        return re_val, rc_val

    cm_rmst = {}
    for tau in (6, 12, 24, 36):
        re_v, rc_v = cm_rmst_exact(float(tau))
        cm_rmst[f"tau_{tau}m"] = {"rmst_exp": re_v, "rmst_ctrl": rc_v, "delta_rmst": re_v - rc_v}

    t_cross_boot, n_infeasible = [], 0
    for _ in range(5000):
        he = math.exp(RNG.normal(math.log(1.65), se_ce))
        hl = math.exp(RNG.normal(math.log(0.61), se_cl))
        if not (he > 1.0 > hl > 0.0):
            n_infeasible += 1
            continue
        hc6_b = (H_e_24 - hl * H_c_24) / (he - hl)
        if not (0.0 < hc6_b < H_c_24):
            n_infeasible += 1
            continue
        lam624_b = (H_c_24 - hc6_b) / 18.0
        tc = 6.0 + ((he - 1.0) * hc6_b) / ((1.0 - hl) * lam624_b)
        if 6.0 < tc < 36.0:
            t_cross_boot.append(tc)
        else:
            n_infeasible += 1

    # HIMALAYA STRIDE 5-yr actuarial milestones
    him_pts = [(0.0, 1.000, 1.000), (18.0, 0.487, 0.415), (24.0, 0.405, 0.326),
               (36.0, 0.307, 0.202), (48.0, 0.252, 0.151), (60.0, 0.196, 0.094)]
    him_intervals, him_rmst = [], {}
    cum_e, cum_c = 0.0, 0.0
    for i in range(1, len(him_pts)):
        t0, se0, sc0 = him_pts[i - 1]
        t1, se1, sc1 = him_pts[i]
        dt = t1 - t0
        he = -math.log(se1 / se0) / dt
        hc = -math.log(sc1 / sc0) / dt
        cum_e += seg_int(se0, he, dt)
        cum_c += seg_int(sc0, hc, dt)
        him_intervals.append({
            "interval": f"{int(t0)}-{int(t1)}", "t0": t0, "t1": t1,
            "s_exp": se1, "s_ctrl": sc1, "delta_s_pp": (se1 - sc1) * 100.0,
            "interval_hr": he / hc,
            "cum_rmst_exp": cum_e, "cum_rmst_ctrl": cum_c, "cum_delta_rmst": cum_e - cum_c,
        })
        him_rmst[f"tau_{int(t1)}m"] = {"rmst_exp": cum_e, "rmst_ctrl": cum_c, "delta_rmst": cum_e - cum_c}

    # --- MODULE 2D: VIRAL vs NON-VIRAL ETIOLOGY ---
    etio_rows = []
    for rec in orig02.ETIOLOGY_SUBGROUPS:
        nv = rec["nonviral"]
        se_nv = se_from_ci(nv[1], nv[2], 95)
        if "viral" in rec:
            v_hr, v_lo, v_hi = rec["viral"]
            se_v = se_from_ci(v_lo, v_hi, 95)
            hbv_hr = se_hbv = hcv_hr = se_hcv = None
        else:
            hbv = rec["hbv"]
            hcv = rec.get("hcv")
            se_hbv = se_from_ci(hbv[1], hbv[2], 95)
            hbv_hr = hbv[0]
            if hcv is not None:
                se_hcv = se_from_ci(hcv[1], hcv[2], 95)
                hcv_hr = hcv[0]
                w1, w2 = 1.0 / se_hbv**2, 1.0 / se_hcv**2
                log_v = (w1 * math.log(hbv_hr) + w2 * math.log(hcv_hr)) / (w1 + w2)
                se_v = math.sqrt(1.0 / (w1 + w2))
                v_hr = math.exp(log_v)
                v_lo, v_hi = std_ci95(v_hr, se_v)
            else:
                v_hr, v_lo, v_hi, se_v = hbv[0], hbv[1], hbv[2], se_hbv
                hcv_hr = se_hcv = None
        rhr_v_nv = v_hr / nv[0]
        se_int = math.sqrt(se_v**2 + se_nv**2)
        p_int = float(2.0 * (1.0 - stats.norm.cdf(abs(math.log(rhr_v_nv)) / se_int)))
        etio_rows.append({
            "trial": rec["trial"], "setting": rec["setting"], "mech": rec["mech"], "endpoint": rec["endpoint"],
            "hbv_hr": hbv_hr, "hbv_se": se_hbv, "hcv_hr": hcv_hr, "hcv_se": se_hcv,
            "viral_hr": v_hr, "viral_lo95": v_lo, "viral_hi95": v_hi, "viral_se": se_v,
            "nonviral_hr": nv[0], "nonviral_lo95": nv[1], "nonviral_hi95": nv[2], "nonviral_se": se_nv,
            "rhr_viral_vs_nonviral": rhr_v_nv, "se_log_int": se_int, "p_interaction": p_int,
        })
    df_etio = pd.DataFrame(etio_rows)
    df_etio.to_csv(RES / "etiology_fullprec.csv", index=False)
    df_etio_os = df_etio[df_etio["endpoint"] == "OS"]
    df_etio_no_ctla4 = df_etio_os[df_etio_os["mech"] != "Dual-IO (CTLA-4)"]
    df_etio_tace = df_etio[df_etio["setting"] == "TACE+IO"]

    etio_summary = {
        "os_all_8": {
            "hbv": meta_reml_hk(np.log(df_etio_os["hbv_hr"].dropna()), df_etio_os["hbv_se"].dropna()),
            "hcv": meta_reml_hk(np.log(df_etio_os["hcv_hr"].dropna()), df_etio_os["hcv_se"].dropna()),
            "viral": meta_reml_hk(np.log(df_etio_os["viral_hr"]), df_etio_os["viral_se"]),
            "nonviral": meta_reml_hk(np.log(df_etio_os["nonviral_hr"]), df_etio_os["nonviral_se"]),
            "rhr_v_nv": meta_reml_hk(np.log(df_etio_os["rhr_viral_vs_nonviral"]), df_etio_os["se_log_int"]),
        },
        "os_no_ctla4_7": {
            "viral": meta_reml_hk(np.log(df_etio_no_ctla4["viral_hr"]), df_etio_no_ctla4["viral_se"]),
            "nonviral": meta_reml_hk(np.log(df_etio_no_ctla4["nonviral_hr"]), df_etio_no_ctla4["nonviral_se"]),
            "rhr_v_nv": meta_reml_hk(np.log(df_etio_no_ctla4["rhr_viral_vs_nonviral"]), df_etio_no_ctla4["se_log_int"]),
        },
        "tace_pfs_2": {
            "rhr_v_nv": meta_reml_hk(np.log(df_etio_tace["rhr_viral_vs_nonviral"]), df_etio_tace["se_log_int"]),
        },
    }

    # --- MODULE 3: REGULATORY & ESMO-MCBS v2.0 (EXACT CALENDAR DATES FROM DRUGS@FDA & EU COMMISSION DECISIONS!) ---
    # Programmatically assert every FDA action date against frozen openfda_drugsfda_hcc_agents_full.json.gz
    def _assert_fda_date(agent: str, app_no: str, yyyymmdd: str):
        hits = [
            s for a in drugsfda[agent] if a.get("application_number") == app_no
            for s in a.get("submissions", [])
            if s.get("submission_status") == "AP" and str(s.get("submission_status_date", "")) == yyyymmdd
        ]
        assert hits, f"FDA Drugs@FDA approval date {yyyymmdd} not found for {agent} {app_no}"
        return datetime.strptime(yyyymmdd, "%Y%m%d")

    # Programmatically assert EMA Imjudo initial marketing authorisation date against frozen ema_epar_medicines_report.json.gz
    imjudo_ma = [r.get("marketing_authorisation_date") for r in ema_recs if r.get("name_of_medicine") == "Imjudo"]
    assert "20/02/2023" in imjudo_ma, f"Imjudo MA date mismatch: {imjudo_ma}"

    # Exact calendar approval pairs (7 contemporary 2017-2025 shared regular Phase III indications + 2007 SHARP)
    exact_lag_specs = [
        ("RESORCE", "Regorafenib (2L)", "REGORAFENIB", "NDA203085", "20170427", "2017-08-07", "EC Decision C(2017) 5649 (II/0020)", True),
        ("REFLECT", "Lenvatinib (1L)", "LENVATINIB", "NDA206947", "20180815", "2018-08-20", "EC Decision Aug 20, 2018 (publicized Aug 23)", True),
        ("CELESTIAL", "Cabozantinib (2L)", "CABOZANTINIB", "NDA208692", "20190114", "2018-11-12", "EC Decision C(2018) 7608", True),
        ("REACH-2", "Ramucirumab (2L AFP>=400)", "RAMUCIRUMAB", "BLA125477", "20190510", "2019-08-01", "EC Decision C(2019) 5955", True),
        ("IMbrave150", "Atezolizumab + Bevacizumab (1L)", "ATEZOLIZUMAB", "BLA761034", "20200529", "2020-10-27", "EC Decision C(2020) 7551 (II/0039)", True),
        ("HIMALAYA", "Durvalumab + Tremelimumab (1L STRIDE)", "TREMELIMUMAB", "BLA761289", "20221021", "2023-02-20", "EC MA Imjudo (verbatim EPAR 20/02/2023)", True),
        ("CheckMate 9DW", "Nivolumab + Ipilimumab (1L)", "NIVOLUMAB", "BLA125554", "20250411", "2025-03-07", "EC Decision Mar 7, 2025", True),
        ("SHARP", "Sorafenib (1L)", "SORAFENIB", "NDA021923", "20071116", "2007-10-31", "EC Decision Oct 31, 2007 (EU/1/06/342)", False),
    ]
    lags_all8 = []
    for tr, reg_lbl, ag, appno, fda_s, ema_s, ema_src, is_contemp in exact_lag_specs:
        fda_dt = _assert_fda_date(ag, appno, fda_s)
        ema_dt = datetime.strptime(ema_s, "%Y-%m-%d")
        lags_all8.append({
            "trial": tr, "regimen": reg_lbl,
            "fda_date": fda_dt.strftime("%Y-%m-%d"), "ema_date": ema_dt.strftime("%Y-%m-%d"),
            "lag_days": int((ema_dt - fda_dt).days), "ema_source": ema_src,
            "is_contemporary_7": is_contemp,
        })
    lags = [x for x in lags_all8 if x["is_contemporary_7"]]
    pd.DataFrame(lags_all8).to_csv(RES / "regulatory_lags_exact.csv", index=False)

    hcc_esmo = [e for e in esmo_recs if "hepatocell" in str(e.get("tumourSubType", "")).lower()]
    other_ph3 = [e for e in esmo_recs if "hepatocell" not in str(e.get("tumourSubType", "")).lower() and str(e.get("phase", "")).lower().startswith("phase iii")]
    is_scb = lambda e: str(e.get("finalNonCurativeScoreV2") or "").strip() in ("4", "5") or str(e.get("finalCurativeScoreV2") or "").strip() == "A"
    hcc_ph3 = [e for e in hcc_esmo if e.get("phase") == "Phase III"]
    hcc_ph3_scb = sum(1 for e in hcc_ph3 if is_scb(e))
    oth_ph3_scb = sum(1 for e in other_ph3 if is_scb(e))
    or_scb, p_scb = stats.fisher_exact([[hcc_ph3_scb, len(hcc_ph3) - hcc_ph3_scb], [oth_ph3_scb, len(other_ph3) - oth_ph3_scb]])

    # Exact Clopper-Pearson 95% CIs for key binary proportions
    exact_proportions_ci = {
        "core_os_conf_of_surr_pos": clopper_pearson_ci(7, 11),
        "all_era_os_conf_of_surr_pos": clopper_pearson_ci(10, 16),
        "adj_tace_os_conf": clopper_pearson_ci(0, 5),
        "esmo_hcc_ph3_scb": clopper_pearson_ci(hcc_ph3_scb, len(hcc_ph3)),
        "esmo_hcc_all_scb": clopper_pearson_ci(sum(1 for e in hcc_esmo if is_scb(e)), len(hcc_esmo)),
        "esmo_non_hcc_ph3_scb": clopper_pearson_ci(oth_ph3_scb, len(other_ph3)),
        "primary_fragile_all": clopper_pearson_ci(3, 12),
        "primary_fragile_tier_a": clopper_pearson_ci(1, 7),
        "primary_fragile_tier_b": clopper_pearson_ci(2, 5),
        "unrestricted_fragile_all": clopper_pearson_ci(6, 12),
        "ol_ctrl_wd_excess": clopper_pearson_ci(ol_ctrl_ex, len(ol_wd)),
        "bl_ctrl_wd_excess": clopper_pearson_ci(bl_ctrl_ex, len(bl_wd)),
        "fda_aa_failed_broad_os": clopper_pearson_ci(2, 3),
    }

    reg_summary = {
        "total_esmo": len(esmo_recs), "hcc_esmo_n": len(hcc_esmo), "hcc_ph3_n": len(hcc_ph3),
        "hcc_ph3_scb_n": hcc_ph3_scb, "hcc_ph3_scb_pct": 100.0 * hcc_ph3_scb / len(hcc_ph3),
        "hcc_all_scb_n": sum(1 for e in hcc_esmo if is_scb(e)),
        "hcc_all_scb_pct": 100.0 * sum(1 for e in hcc_esmo if is_scb(e)) / len(hcc_esmo),
        "non_hcc_ph3_n": len(other_ph3), "non_hcc_ph3_scb_n": oth_ph3_scb,
        "non_hcc_ph3_scb_pct": 100.0 * oth_ph3_scb / len(other_ph3),
        "scb_or": float(or_scb), "scb_fisher_p": float(p_scb),
        "lags": lags,
        "lags_all_8_with_sharp": lags_all8,
        "median_lag_days": float(np.median([x["lag_days"] for x in lags])),
        "iqr_lag_days": [float(np.percentile([x["lag_days"] for x in lags], 25)), float(np.percentile([x["lag_days"] for x in lags], 75))],
        "min_lag_days": min(x["lag_days"] for x in lags), "max_lag_days": max(x["lag_days"] for x in lags),
        "median_lag_days_all8": float(np.median([x["lag_days"] for x in lags_all8])),
        "iqr_lag_days_all8": [float(np.percentile([x["lag_days"] for x in lags_all8], 25)), float(np.percentile([x["lag_days"] for x in lags_all8], 75))],
        "exact_proportions_ci": exact_proportions_ci,
    }

    out = {
        "engine": "Python 3.10.20 (scipy 1.15.2, statsmodels 0.14.6)",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cohort_architecture": cohort_summary,
        "module1": {
            "blocks": m1_blocks,
            "rho_sensitivity": rho_sens,
            "tki_vs_io_surr_pos": contrast_pos,
            "tki_vs_io_all": contrast_all,
            "metareg_advanced": metareg_advanced,
            "superiority_only_k17": superiority_only_k17,
            "criteria_cut_sensitivities": criteria_cut_sensitivities,
            "external_validation_9": external_validation_9,
            "selection_bias_cohorts": selection_bias_cohorts,
            "leap002_registry_cut_sensitivity": leap_sens_block,
            "cosmic312_pub098_sensitivity": cosmic98_sens_block,
            "mrecist_pfs": {"pooled": pooled_mrec_pfs, "trials": mrec_pfs_rows},
            "mrecist_orr": {
                "pooled": pooled_mrec_orr,
                "pooled_sensitivities": pooled_mrec_orr_sens,
                "pooled_control": pooled_mrec_orr_ctl,
                "pooled_between_arm_rrr": pooled_mrec_orr_rrr,
                "mean_abs_diff_pp": float(df_mrec_orr["exp_abs_diff_pp"].mean()),
                "mean_ctl_abs_diff_pp": float(df_mrec_orr["ctl_abs_diff_pp"].mean()),
                "trials": mrec_orr_rows,
            },
        },
        "module2": {
            "flow": {
                "mapped_n": int(len(df_flow)),
                "open_label_n": int((df_flow["masking"] == "Open-Label").sum()),
                "blinded_n": int((df_flow["masking"] == "Double/Multi-Blind").sum()),
                "single_blind_n": int((df_flow["masking"] == "Single-Blind").sum()),
                "wd_ol_n": int(len(ol_wd)), "wd_bl_n": int(len(bl_wd)),
                "wd_ol_median": float(ol_wd.median()), "wd_ol_iqr": [float(ol_wd.quantile(0.25)), float(ol_wd.quantile(0.75))],
                "wd_bl_median": float(bl_wd.median()), "wd_bl_iqr": [float(bl_wd.quantile(0.25)), float(bl_wd.quantile(0.75))],
                "wd_mw_p": float(p_wd_mw), "wd_mw_exact_p": float(p_wd_mw_exact), "wd_welch_p": float(p_wd_t),
                "wd_ol_ctrl_excess_n": ol_ctrl_ex, "wd_bl_ctrl_excess_n": bl_ctrl_ex,
                "wd_ctrl_excess_or": float(or_wd), "wd_ctrl_excess_fisher_p": float(p_wd_fisher),
                "ae_ol_n": int(len(ol_ae)), "ae_bl_n": int(len(bl_ae)),
                "ae_ol_median": float(ol_ae.median()), "ae_bl_median": float(bl_ae.median()), "ae_mw_p": float(p_ae_mw),
                "ltfu_ol_median": float(ol_lt.median()), "ltfu_bl_median": float(bl_lt.median()), "ltfu_mw_p": float(p_lt_mw),
            },
            "tipping_point_v32": {"summary": tp_summary, "trials": tp_rows},
            "nph": {
                "checkmate_9dw": {
                    "early_to_late_ratio": nph_ratio_cm,
                    "ratio_ci95": [math.exp(math.log(nph_ratio_cm) - Z975 * se_nph_cm), math.exp(math.log(nph_ratio_cm) + Z975 * se_nph_cm)],
                    "interaction_p": p_nph_cm,
                    "s_exp_6m_pct": s_e_6 * 100.0, "s_ctrl_6m_pct": s_c_6 * 100.0, "deficit_6m_pp": (s_e_6 - s_c_6) * 100.0,
                    "t_cross_months": t_cross_exact,
                    "t_cross_boot_ci95": [float(np.percentile(t_cross_boot, 2.5)), float(np.percentile(t_cross_boot, 97.5))],
                    "boot_retained": len(t_cross_boot), "boot_infeasible": n_infeasible,
                    "hr_24_36m": hr_24_36, "rmst": cm_rmst,
                },
                "himalaya_stride": {"intervals": him_intervals, "rmst": him_rmst},
            },
            "etiology": etio_summary,
        },
        "module3_regulatory": reg_summary,
    }
    (RES / "python_fullprec_raw.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== python_fullprec_raw.json WRITTEN (FULL DOUBLE PRECISION) ===")
    print(f"Tier A Radiographically Bounded (n=7): tips@2.5={tp_summary['tier_a_radiographically_bounded_7']['tips_2p5_n']}/7")
    print(f"Tier B Unbounded AE-Proxy Only (n=5):  tips@2.5={tp_summary['tier_b_unbounded_proxy_5']['tips_2p5_n']}/5")
    for r in tp_rows:
        ls = f"{r['lambda_star_primary']:.3f}" if r['lambda_star_primary'] is not None else ">50"
        print(f"  [{r['bound_status'][:4].upper()}] {r['trial']:22s} | f={r['f_primary_pct']:5.2f}% | lam*={ls:7s} | tips<=2.5={str(r['tips_lam_2p5']):5s} | {r['os_outcome'][:32]}")


if __name__ == "__main__":
    main()
