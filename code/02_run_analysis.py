#!/usr/bin/env python3
"""
Stage 1 Deterministic Quantitative Analysis Pipeline — Phase III HCC Surrogate Audit
=======================================================================
Executes ALL 3 core modules purely from frozen public data in _WORK/01_raw_data/:
  - Module 1: Setting-specific surrogate-to-OS divergence (4 HCC settings: Adjuvant,
    Locoregional TACE+IO, 1L Advanced, 2L Advanced + full CT.gov registry-wide expansion),
    weighted R^2_trial, Surrogate Threshold Effect (STE), pooled attenuation ratio (RHR),
    leave-one-trial-out sensitivity, and within-trial same-cut mRECIST vs RECIST 1.1
    PFS & ORR inflation audit.
  - Module 2: Registry-wide ClinicalTrials.gov v2 participantFlowModule non-administrative
    dropout audit (49 randomized posted-results trials & 17 posted landmark RCTs),
    tight-bounded delta-adjusted informative-censoring tipping-point (lambda*) stress test
    constrained by min(AE/withdrawal excess, radiographic censoring cap), early-crossing
    non-proportional hazards & milestone piecewise survival modeling (CheckMate 9DW,
    HIMALAYA, IMbrave150, LEAP-012), and viral (HBV/HCV) vs non-viral (MASLD/ALD)
    etiology interaction meta-analysis (RHR_viral_vs_nonviral).
  - Module 3: US FDA (openFDA Drugs@FDA & labels) vs EU EMA (EPAR medicines report)
    regulatory discordance, accelerated-approval outcomes, approval lag, and ESMO-MCBS v2.0
    clinical benefit scorecard audit across all 11 official HCC scorecards vs pan-cancer.

EVERY curated external value is programmatically asserted against its frozen raw file
(CT.gov JSON, openFDA label JSON, PubMed XML, or PMC OA XML) before analysis.
Freezes outputs to _WORK/03_results/master_results.json and _WORK/05_tables/*.csv.
"""
from __future__ import annotations

import csv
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
for d in (RES, TAB):
    d.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(20261211)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def refresh_manifest():
    files = []
    for p in sorted(RAW.rglob("*")):
        if p.is_file() and p.name not in ("DATA_MANIFEST.json", "SHA256SUMS.txt") and not p.name.startswith("."):
            files.append({
                "relative_path": str(p.relative_to(RAW)),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })
    manifest = {
        "topic_id": "H02",
        "article_folder": ROOT.name,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(files),
        "total_bytes": sum(f["bytes"] for f in files),
        "total_mb": round(sum(f["bytes"] for f in files) / 1e6, 3),
        "files": files,
    }
    (RAW / "DATA_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (RAW / "SHA256SUMS.txt").write_text(
        "".join(f"{f['sha256']}  {f['relative_path']}\n" for f in files), encoding="utf-8"
    )
    return manifest


from decimal import Decimal, ROUND_HALF_UP

def rhu(val: float, nd: int = 1) -> float:
    q = Decimal("10") ** (-nd)
    return float(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def se_from_ci(lo: float, hi: float, ci_pct: float = 95.0) -> float:
    z = float(stats.norm.ppf(0.5 + ci_pct / 200.0))
    return (math.log(hi) - math.log(lo)) / (2.0 * z)


def std_ci95(hr: float, se: float) -> tuple[float, float]:
    return math.exp(math.log(hr) - 1.95996398454 * se), math.exp(math.log(hr) + 1.95996398454 * se)


def _reml_tau2(y, se):
    """REML estimator of between-trial variance for a normal-normal random-effects model."""
    y = np.asarray(y, dtype=float)
    v = np.asarray(se, dtype=float) ** 2
    if len(y) < 2:
        return 0.0

    def nll(tau2):
        vi = v + float(tau2)
        w = 1.0 / vi
        mu = np.sum(w * y) / np.sum(w)
        return 0.5 * (float(np.sum(np.log(vi))) + math.log(float(np.sum(w))) + float(np.sum(w * (y - mu) ** 2)))

    tau_max = max(1.0, float(np.var(y, ddof=1)) * 8.0)
    res = minimize_scalar(nll, bounds=(0.0, tau_max), method="bounded", options={"xatol": 1e-12})
    return float(res.x) if res.success else 0.0


def dersimonian_laird(y, se):
    """Random-effects pool.

    Primary interval and P-value use restricted maximum likelihood for tau-squared
    and the Hartung-Knapp variance estimator with a t reference distribution on k-1
    degrees of freedom. DerSimonian-Laird normal intervals are retained as dl_* fields.
    The historical function name is unchanged so downstream callers stay stable.
    """
    y = np.asarray(y, dtype=float)
    se = np.asarray(se, dtype=float)
    m = np.isfinite(y) & np.isfinite(se) & (se > 0)
    y, se = y[m], se[m]
    k = len(y)
    if k == 0:
        return None
    if k == 1:
        est, s = float(y[0]), float(se[0])
        z = 1.95996398454
        return {
            "k": 1, "method": "single-trial", "df": None,
            "est_log": round(est, 5), "se_log": round(s, 5),
            "est": round(math.exp(est), 5),
            "ci_lo": round(math.exp(est - z * s), 5),
            "ci_hi": round(math.exp(est + z * s), 5),
            "p": float(2.0 * (1.0 - stats.norm.cdf(abs(est) / s))) if s > 0 else 1.0,
            "I2": 0.0, "Q": 0.0, "tau2": 0.0,
            "dl_est": round(math.exp(est), 5),
            "dl_ci_lo": round(math.exp(est - z * s), 5),
            "dl_ci_hi": round(math.exp(est + z * s), 5),
            "dl_p": float(2.0 * (1.0 - stats.norm.cdf(abs(est) / s))) if s > 0 else 1.0,
            "dl_se_log": round(s, 5), "tau2_dl": 0.0,
        }
    w_fe = 1.0 / (se ** 2)
    y_fe = float(np.sum(w_fe * y) / np.sum(w_fe))
    Q = float(np.sum(w_fe * (y - y_fe) ** 2))
    df = k - 1
    C = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2_dl = max(0.0, (Q - df) / C) if C > 0 else 0.0
    w_dl = 1.0 / (se ** 2 + tau2_dl)
    y_dl = float(np.sum(w_dl * y) / np.sum(w_dl))
    se_dl = float(math.sqrt(1.0 / np.sum(w_dl)))
    I2 = max(0.0, (Q - df) / Q * 100.0) if Q > 0 else 0.0
    z = 1.95996398454
    p_dl = float(2.0 * (1.0 - stats.norm.cdf(abs(y_dl) / se_dl))) if se_dl > 0 else 1.0

    tau2 = _reml_tau2(y, se)
    w_re = 1.0 / (se ** 2 + tau2)
    y_re = float(np.sum(w_re * y) / np.sum(w_re))
    q_hk = float(np.sum(w_re * (y - y_re) ** 2))
    var_hk = (q_hk / df) / float(np.sum(w_re))
    se_hk = float(math.sqrt(max(var_hk, 0.0)))
    t_crit = float(stats.t.ppf(0.975, df))
    if se_hk > 0:
        p_hk = float(2.0 * (1.0 - stats.t.cdf(abs(y_re) / se_hk, df)))
    else:
        p_hk = 1.0
    return {
        "k": int(k), "method": "REML-Hartung-Knapp", "df": int(df),
        "est_log": round(y_re, 5), "se_log": round(se_hk, 5),
        "est": round(math.exp(y_re), 5),
        "ci_lo": round(math.exp(y_re - t_crit * se_hk), 5),
        "ci_hi": round(math.exp(y_re + t_crit * se_hk), 5),
        "p": p_hk, "I2": round(I2, 1), "Q": round(Q, 2), "tau2": round(tau2, 5),
        "dl_est": round(math.exp(y_dl), 5),
        "dl_ci_lo": round(math.exp(y_dl - z * se_dl), 5),
        "dl_ci_hi": round(math.exp(y_dl + z * se_dl), 5),
        "dl_p": p_dl, "dl_se_log": round(se_dl, 5), "tau2_dl": round(tau2_dl, 5),
    }


def welch_log_contrast(est_log_a, se_a, k_a, est_log_b, se_b, k_b):
    """Welch t contrast of two independent Hartung-Knapp log estimates."""
    diff = float(est_log_a - est_log_b)
    se = math.sqrt(se_a ** 2 + se_b ** 2)
    den = (se_a ** 4) / max(k_a - 1, 1) + (se_b ** 4) / max(k_b - 1, 1)
    df = ((se_a ** 2 + se_b ** 2) ** 2) / den if den > 0 else 1.0
    if se <= 0 or not math.isfinite(df) or df <= 0:
        return {"diff_log": diff, "se_log": se, "df": None, "p": 1.0, "ratio": round(math.exp(diff), 3)}
    p = float(2.0 * (1.0 - stats.t.cdf(abs(diff) / se, df)))
    return {
        "diff_log": round(diff, 5), "se_log": round(se, 5), "df": round(float(df), 2),
        "p": p, "ratio": round(math.exp(diff), 3),
    }


def _wls_intercept_slope(x, y, w):
    sw = float(np.sum(w))
    xbar = float(np.sum(w * x) / sw)
    ybar = float(np.sum(w * y) / sw)
    vxx = float(np.sum(w * (x - xbar) ** 2))
    if vxx <= 1e-12:
        return None
    cxy = float(np.sum(w * (x - xbar) * (y - ybar)))
    beta = cxy / vxx
    alpha = ybar - beta * xbar
    return alpha, beta


def weighted_surrogate_regression(log_surr, log_os, weights, n_boot=2000, se_log_x=None):
    x = np.asarray(log_surr, dtype=float)
    y = np.asarray(log_os, dtype=float)
    w = np.asarray(weights, dtype=float)
    if se_log_x is None:
        sx = None
        m = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    else:
        sx_all = np.asarray(se_log_x, dtype=float)
        m = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0) & np.isfinite(sx_all) & (sx_all > 0)
        sx = sx_all[m]
    x, y, w = x[m], y[m], w[m]
    n = len(x)
    if n < 3:
        return None
    X = sm.add_constant(x)
    fit = sm.WLS(y, X, weights=w).fit()
    alpha, beta = float(fit.params[0]), float(fit.params[1])
    se_a, se_b = float(fit.bse[0]), float(fit.bse[1])
    p_b = float(fit.pvalues[1])
    df_t = max(n - 2, 1)
    t_crit = float(stats.t.ppf(0.975, df=df_t))
    y_bar = float(np.sum(w * y) / np.sum(w))
    x_bar = float(np.sum(w * x) / np.sum(w))
    ss_tot = float(np.sum(w * (y - y_bar) ** 2))
    y_hat = alpha + beta * x
    ss_res = float(np.sum(w * (y - y_hat) ** 2))
    r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    cov_xy = float(np.sum(w * (x - x_bar) * (y - y_bar)))
    var_x = float(np.sum(w * (x - x_bar) ** 2))
    var_y = float(np.sum(w * (y - y_bar) ** 2))
    r_w = cov_xy / math.sqrt(max(var_x * var_y, 1e-12))

    # Errors-in-variables correction: regression calibration using the known
    # sampling variance of log surrogate HR. Reliability is the share of weighted
    # variance of observed log HR_surr that is not measurement error.
    reliability = None
    beta_eiv = None
    if sx is not None:
        var_x_obs = var_x / float(np.sum(w))
        var_u = float(np.sum(w * sx ** 2) / np.sum(w))
        if var_x_obs > var_u + 1e-8:
            reliability = (var_x_obs - var_u) / var_x_obs
            beta_eiv = beta / reliability

    # Burzykowski & Buyse (2006) Surrogate Threshold Effect (STE)
    w_norm = w / np.mean(w)
    sigma2_res = float(np.sum(w_norm * (y - y_hat) ** 2) / max(n - 2, 1))
    cov_params = np.asarray(fit.cov_params(), dtype=float)

    ste_hr = None
    if beta > 0 and n >= 4:
        for x0 in reversed(np.linspace(-2.5, 0.0, 2501)):
            v = np.array([1.0, x0])
            pred = alpha + beta * x0
            pred_var = float(v @ cov_params @ v) + sigma2_res
            if pred + t_crit * math.sqrt(max(pred_var, 0.0)) < 0.0:
                ste_hr = math.exp(float(x0))
                break

    # Leave-one-trial-out predictive Q^2 (weighted): the quantity that asks whether
    # a held-out trial's surrogate HR predicts its OS HR.
    loo_pred = np.empty(n)
    loto_r2 = []
    for i in range(n):
        mask_i = np.arange(n) != i
        fit_i = _wls_intercept_slope(x[mask_i], y[mask_i], w[mask_i])
        if fit_i is None:
            loo_pred[i] = y_bar
        else:
            ai, bi = fit_i
            loo_pred[i] = ai + bi * x[i]
        if n >= 5 and fit_i is not None:
            xi, yi, wi = x[mask_i], y[mask_i], w[mask_i]
            xbi = np.sum(wi * xi) / np.sum(wi)
            ybi = np.sum(wi * yi) / np.sum(wi)
            vxi = np.sum(wi * (xi - xbi) ** 2)
            vyi = np.sum(wi * (yi - ybi) ** 2)
            cxyi = np.sum(wi * (xi - xbi) * (yi - ybi))
            if vxi > 1e-10 and vyi > 1e-10:
                loto_r2.append(float((cxyi ** 2) / (vxi * vyi)))
    q2 = float(1.0 - np.sum(w * (y - loo_pred) ** 2) / ss_tot) if ss_tot > 0 else None

    # Bootstrap percentile intervals for weighted R^2, naive slope, and EIV slope
    boot_r2, boot_b, boot_eiv = [], [], []
    for _ in range(n_boot):
        idx = RNG.integers(0, n, size=n)
        xb, yb, wb = x[idx], y[idx], w[idx]
        fit_b = _wls_intercept_slope(xb, yb, wb)
        if fit_b is None:
            continue
        _, bb = fit_b
        xbb = np.sum(wb * xb) / np.sum(wb)
        ybb = np.sum(wb * yb) / np.sum(wb)
        vx = np.sum(wb * (xb - xbb) ** 2)
        vy = np.sum(wb * (yb - ybb) ** 2)
        if vx <= 1e-10 or vy <= 1e-10:
            continue
        cxy = np.sum(wb * (xb - xbb) * (yb - ybb))
        boot_b.append(float(bb))
        boot_r2.append(float((cxy ** 2) / (vx * vy)))
        if sx is not None:
            sxb = sx[idx]
            var_obs_b = float(vx / np.sum(wb))
            var_u_b = float(np.sum(wb * sxb ** 2) / np.sum(wb))
            if var_obs_b > var_u_b + 1e-8:
                boot_eiv.append(float(bb / ((var_obs_b - var_u_b) / var_obs_b)))

    return {
        "n": int(n),
        "df": int(df_t),
        "alpha": round(alpha, 4),
        "alpha_se": round(se_a, 4),
        "alpha_ci_lo": round(alpha - t_crit * se_a, 4),
        "alpha_ci_hi": round(alpha + t_crit * se_a, 4),
        "beta": round(beta, 4),
        "beta_ci_lo": round(beta - t_crit * se_b, 4),
        "beta_ci_hi": round(beta + t_crit * se_b, 4),
        "beta_ci_method": "Student-t",
        "beta_p": p_b,
        "beta_eiv": round(beta_eiv, 4) if beta_eiv is not None else None,
        "beta_eiv_ci_lo": round(float(np.percentile(boot_eiv, 2.5)), 4) if boot_eiv else None,
        "beta_eiv_ci_hi": round(float(np.percentile(boot_eiv, 97.5)), 4) if boot_eiv else None,
        "measurement_reliability": round(reliability, 4) if reliability is not None else None,
        "weighted_r": round(r_w, 4),
        "weighted_r2": round(r2, 4),
        "weighted_r2_ci_lo": round(float(np.percentile(boot_r2, 2.5)), 4) if boot_r2 else None,
        "weighted_r2_ci_hi": round(float(np.percentile(boot_r2, 97.5)), 4) if boot_r2 else None,
        "predictive_q2_loo": round(q2, 4) if q2 is not None else None,
        "ste_hr": round(ste_hr, 3) if ste_hr is not None else None,
        "loto_r2_min": round(min(loto_r2), 4) if loto_r2 else None,
        "loto_r2_max": round(max(loto_r2), 4) if loto_r2 else None,
    }


def tipping_point_trial(hr: float, se_loghr: float, f_bound: float):
    """Jackson/White delta-adjusted post-censoring hazard mixture tipping-point test.
    f_bound is already tightly bounded as min(AE/withdrawal excess, radiographic censoring cap).
    HR_adj(lam) = HR * [1 + f * (lam - 1)]
    SE_adj^2    = SE^2 * [1 + 0.25 * f * (lam - 1)^2 / (1 + f * (lam - 1))]
    Returns exact lambda* where upper 95% CI crosses 1.00.
    """
    if hr >= 1.0 or (math.log(hr) + 1.95996398454 * se_loghr) >= 0.0:
        return None
    f = max(0.0, min(float(f_bound), 0.45))

    def eval_lam(lam: float):
        mult = 1.0 + f * (lam - 1.0)
        log_hr_a = math.log(hr) + math.log(max(mult, 1e-6))
        se_a = se_loghr * math.sqrt(1.0 + 0.25 * f * ((lam - 1.0) ** 2) / max(mult, 1.0))
        u_log = log_hr_a + 1.95996398454 * se_a
        return u_log, math.exp(log_hr_a), math.exp(u_log)

    out = {"f_eff_pct": round(100.0 * f, 2)}
    for lam in (1.5, 2.0, 2.5, 3.0):
        u_log, hr_a, hi_a = eval_lam(lam)
        key = str(lam).replace(".", "p")
        out[f"hr_lam_{key}"] = round(hr_a, 3)
        out[f"hi95_lam_{key}"] = round(hi_a, 3)
        out[f"flipped_lam_{key}"] = bool(u_log >= 0.0)

    if f < 1e-6:
        out["lambda_star"] = None
        out["robust_gt3"] = True
        return out
    if eval_lam(15.0)[0] < 0.0:
        out["lambda_star"] = None
        out["robust_gt3"] = True
        return out
    lo, hi = 1.0, 15.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if eval_lam(mid)[0] >= 0.0:
            hi = mid
        else:
            lo = mid
    out["lambda_star"] = round(hi, 2)
    out["robust_gt3"] = bool(hi > 3.0)
    return out


# ==============================================================================
# VERIFICATION HELPERS AGAINST FROZEN RAW DATA
# ==============================================================================
def norm_raw(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").replace("·", ".").replace("–", "-").replace("−", "-").replace("—", "-")).strip()


def load_raw_sources():
    cat = json.load(gzip.open(PRI / "ctgov_hcc_phase3_catalog.json.gz", "rt", encoding="utf-8"))
    lm21 = json.load(gzip.open(PRI / "ctgov_21_landmark_hcc_rcts.json.gz", "rt", encoding="utf-8"))
    storm = json.load(open(PRI / "ctgov_storm_NCT00692770.json", "rt", encoding="utf-8"))
    ct_by_nct = {s["protocolSection"]["identificationModule"]["nctId"]: s for s in cat}
    for s in lm21 + [storm]:
        ct_by_nct[s["protocolSection"]["identificationModule"]["nctId"]] = s

    abstracts = load_abstracts()
    labels = json.load(gzip.open(VAL / "openfda_labels_hcc_agents.json.gz", "rt", encoding="utf-8"))
    drugsfda = json.load(gzip.open(VAL / "openfda_drugsfda_hcc_agents_full.json.gz", "rt", encoding="utf-8"))
    ema_raw = json.load(gzip.open(VAL / "ema_epar_medicines_report.json.gz", "rt", encoding="utf-8"))
    ema_recs = ema_raw["data"] if isinstance(ema_raw, dict) and "data" in ema_raw else ema_raw
    esmo_recs = json.load(open(VAL / "esmo_mcbs_scorecards_official.json", "rt", encoding="utf-8"))

    pmc_raw = gzip.open(LIT / "pmc_oa" / "pmc_oa_hcc_etiology_fulltexts.xml.gz", "rt", encoding="utf-8", errors="ignore").read()
    pmc_arts = {}
    for m in re.finditer(r"<article\b.*?</article>", pmc_raw, re.S):
        a = m.group(0)
        pm = re.search(r'<article-id pub-id-type="pmc[^"]*">([^<]+)</article-id>', a)
        if pm:
            pmc_arts[pm.group(1)] = norm_raw(re.sub(r"<[^>]+>", " ", a))

    return cat, ct_by_nct, abstracts, labels, drugsfda, ema_recs, esmo_recs, pmc_arts


def verify_effect_record(rec, ct_by_nct, abstracts, labels, pmc_arts):
    src = rec["source"]
    hr, lo, hi = float(rec["hr"]), float(rec["lo"]), float(rec["hi"])
    if src == "CTGOV":
        s = ct_by_nct[rec["nct"]]
        oms = s.get("resultsSection", {}).get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])
        pat = re.compile(rec["ct_title"], re.I)
        matched = False
        for om in oms:
            if pat.search(om.get("title", "")):
                hrs = [a for a in om.get("analyses", []) if "hazard" in str(a.get("paramType", "")).lower() and a.get("paramValue")]
                idx = rec.get("ct_index")
                cand = [hrs[idx]] if (idx is not None and idx < len(hrs)) else ([] if idx is not None else hrs)
                for a in cand:
                    if (abs(float(a["paramValue"]) - hr) < 1e-4 and
                        abs(float(a["ciLowerLimit"]) - lo) < 1e-4 and
                        abs(float(a["ciUpperLimit"]) - hi) < 1e-4):
                        matched = True
                        break
        assert matched, f"CTGOV verification failed for {rec}"
    elif src == "PUBMED":
        ab = norm_raw(abstracts[rec["pmid"]]["abstract"])
        snip = norm_raw(rec["snippet"])
        assert snip in ab, f"PUBMED snippet not found for {rec['trial']} ({rec['pmid']}): {snip}"
    elif src == "FDA_LABEL":
        blob = norm_raw(" ".join(
            re.sub(r"<[^>]+>", " ", t)
            for r in labels[rec["agent"]]
            for t in (r.get("clinical_studies_table", []) + r.get("clinical_studies", []))
        ))
        snip = norm_raw(rec["snippet"])
        assert snip in blob, f"FDA_LABEL snippet not found for {rec['trial']} ({rec['agent']}): {snip}"
    elif src == "PMC_OA":
        txt = pmc_arts[rec["pmcid"]]
        snip = norm_raw(rec["snippet"])
        assert snip in txt, f"PMC_OA snippet not found for {rec['trial']} ({rec['pmcid']}): {snip}"
    else:
        raise ValueError(f"Unknown source: {src}")


# ==============================================================================
# CURATED VERIFIED LANDMARK DATASET (EVERY SINGLE VALUE VERIFIED AT RUNTIME)
# ==============================================================================
# 20 core readout trials (19 modern 2017-2026 N=13,140 + STORM historical adjuvant N=1,114 = 14,254)
# plus 2 adjuvant protocol-audit trials (EMERALD-2 N=908 + CheckMate 9DX N=545 = 1,453)
LANDMARK_META = [
    # nct, trial, setting, drug_class, masking, itt_n, exp_arm, ctrl_arm, criterion, reg_status_fda, reg_status_ema
    ("NCT04102098", "IMbrave050", "Adjuvant", "IO+Anti-VEGF", "Open-Label", 668, "Atezolizumab + bevacizumab", "Active surveillance", "RECIST 1.1 (RFS)", "Not approved", "Not approved"),
    ("NCT03867084", "KEYNOTE-937", "Adjuvant", "IO-Mono", "Blinded", 959, "Pembrolizumab", "Placebo", "RECIST 1.1 (RFS)", "Not approved", "Not approved"),
    ("NCT00692770", "STORM", "Adjuvant", "TKI", "Blinded", 1114, "Sorafenib", "Placebo", "RECIST 1.0 (RFS)", "Not approved", "Not approved"),
    ("NCT03778957", "EMERALD-1", "TACE+IO", "TACE+IO+Anti-VEGF", "Blinded", 409, "TACE + durvalumab + bevacizumab", "TACE + placebo", "RECIST 1.1 (PFS)", "Not approved", "Not approved"),
    ("NCT04246177", "LEAP-012", "TACE+IO", "TACE+IO+TKI", "Blinded", 480, "TACE + lenvatinib + pembrolizumab", "TACE + placebo", "RECIST 1.1 (PFS)", "Not approved", "Not approved"),
    ("NCT03434379", "IMbrave150", "1L_Systemic", "IO+Anti-VEGF", "Open-Label", 501, "Atezolizumab + bevacizumab", "Sorafenib", "RECIST 1.1 (PFS)", "Regular (2020)", "Authorised (2021)"),
    ("NCT03298451", "HIMALAYA", "1L_Systemic", "Dual-IO", "Open-Label", 782, "Tremelimumab + durvalumab (STRIDE)", "Sorafenib", "RECIST 1.1 (PFS)", "Regular (2022)", "Authorised (2023)"),
    ("NCT04039607", "CheckMate 9DW", "1L_Systemic", "Dual-IO", "Open-Label", 668, "Nivolumab + ipilimumab", "Lenvatinib or sorafenib", "OS Primary (NPH)", "Regular (2025)", "Authorised (2025)"),
    ("NCT02576509", "CheckMate 459", "1L_Systemic", "IO-Mono", "Open-Label", 743, "Nivolumab", "Sorafenib", "RECIST 1.1 (PFS)", "AA Withdrawn (2021)", "Not approved"),
    ("NCT03794440", "ORIENT-32", "1L_Systemic", "IO+Anti-VEGF", "Open-Label", 571, "Sintilimab + IBI305", "Sorafenib", "RECIST 1.1 (PFS)", "Not approved (China)", "Not approved"),
    ("NCT03764293", "CARES-310", "1L_Systemic", "IO+TKI", "Open-Label", 543, "Camrelizumab + rivoceranib", "Sorafenib", "RECIST 1.1 (PFS)", "Not approved (CRL)", "Not approved"),
    ("NCT03412773", "RATIONALE-301", "1L_Systemic", "IO-Mono", "Open-Label", 674, "Tislelizumab", "Sorafenib", "RECIST 1.1 (PFS)", "Not approved", "Not approved"),
    ("NCT03755791", "COSMIC-312", "1L_Systemic", "IO+TKI", "Open-Label", 649, "Cabozantinib + atezolizumab", "Sorafenib", "RECIST 1.1 (PFS)", "Not approved", "Not approved"),
    ("NCT03713593", "LEAP-002", "1L_Systemic", "IO+TKI", "Blinded", 794, "Lenvatinib + pembrolizumab", "Lenvatinib + placebo", "RECIST 1.1 (PFS)", "Not approved", "Not approved"),
    ("NCT01761266", "REFLECT", "1L_Systemic", "TKI", "Open-Label", 954, "Lenvatinib", "Sorafenib", "mRECIST/RECIST 1.1", "Regular NI (2018)", "Authorised NI (2018)"),
    ("NCT02702401", "KEYNOTE-240", "2L_Systemic", "IO-Mono", "Blinded", 413, "Pembrolizumab + BSC", "Placebo + BSC", "RECIST 1.1 (PFS)", "AA Failed Confirmatory", "Not approved"),
    ("NCT03062358", "KEYNOTE-394", "2L_Systemic", "IO-Mono", "Blinded", 453, "Pembrolizumab + BSC", "Placebo + BSC", "RECIST 1.1 (PFS)", "Converted HBV+ Only", "Not approved"),
    ("NCT01908426", "CELESTIAL", "2L_Systemic", "TKI", "Blinded", 707, "Cabozantinib", "Placebo", "RECIST 1.1 (PFS)", "Regular (2019)", "Authorised (2018)"),
    ("NCT01774344", "RESORCE", "2L_Systemic", "TKI", "Blinded", 573, "Regorafenib", "Placebo", "mRECIST (PFS)", "Regular (2017)", "Authorised (2017)"),
    ("NCT02435433", "REACH-2", "2L_Systemic", "Anti-VEGFR2", "Blinded", 292, "Ramucirumab + BSC", "Placebo + BSC", "RECIST 1.1 (PFS)", "Regular AFP>=400 (2019)", "Authorised (2019)"),
]

LANDMARK_EFFECTS = [
    # --- Adjuvant ---
    dict(trial="IMbrave050", role="SURR_PRIMARY", hr=0.72, lo=0.53, hi=0.98, ci=95, source="PUBMED", pmid="37871608",
         snippet="hazard ratio, 0.72 [adjusted 95% CI 0.53-0.98]; p=0.012"),
    dict(trial="IMbrave050", role="SURR_LATEST", hr=0.90, lo=0.72, hi=1.12, ci=95, source="PUBMED", pmid="41580093",
         snippet="In the updated analysis, RFS HR was 0.90 (95% CI 0.72-1.12)"),
    dict(trial="IMbrave050", role="OS_LATEST", hr=1.26, lo=0.85, hi=1.87, ci=95, source="PUBMED", pmid="41580093",
         snippet="OS data remained immature (HR 1.26; 95% CI 0.85-1.87)"),
    dict(trial="KEYNOTE-937", role="SURR_LATEST", hr=1.06, lo=0.88, hi=1.26, ci=95, source="CTGOV", nct="NCT03867084",
         ct_title=r"^Recurrence-Free Survival \(RFS\)$"),
    dict(trial="KEYNOTE-937", role="OS_LATEST", hr=1.08, lo=0.81, hi=1.43, ci=95, source="CTGOV", nct="NCT03867084",
         ct_title=r"^Overall Survival \(OS\)$"),
    dict(trial="STORM", role="SURR_LATEST", hr=0.94, lo=0.78, hi=1.134, ci=95, source="CTGOV", nct="NCT00692770",
         ct_title=r"^Recurrence Free Survival \(RFS\) by Independent Assessment$"),
    dict(trial="STORM", role="OS_LATEST", hr=0.995, lo=0.761, hi=1.3, ci=95, source="CTGOV", nct="NCT00692770",
         ct_title=r"^Overall Survival \(OS\)$"),
    # --- TACE + IO ---
    dict(trial="EMERALD-1", role="SURR_LATEST", hr=0.77, lo=0.61, hi=0.98, ci=95, source="PUBMED", pmid="39798579",
         snippet="Progression-free survival hazard ratio was 0.77 (95% CI 0.61-0.98; two-sided p=0.032)"),
    dict(trial="EMERALD-1", role="PFS_RECIST", hr=0.77, lo=0.61, hi=0.98, ci=95, source="PUBMED", pmid="39798579",
         snippet="Progression-free survival hazard ratio was 0.77 (95% CI 0.61-0.98; two-sided p=0.032)"),
    dict(trial="EMERALD-1", role="PFS_MRECIST", hr=0.75, lo=0.60, hi=0.95, ci=95, source="PMC_OA", pmcid="PMC12282661",
         snippet="HR 0.75 [95% CI 0.60-0.95]"),
    dict(trial="LEAP-012", role="SURR_LATEST", hr=0.66, lo=0.51, hi=0.84, ci=95, source="CTGOV", nct="NCT04246177",
         ct_title=r"^Progression Free Survival \(PFS\) Per Response Evaluation Criteria"),
    dict(trial="LEAP-012", role="OS_PRIMARY", hr=0.80, lo=0.57, hi=1.11, ci=95, source="PUBMED", pmid="39798578",
         snippet="(HR 0.80 [95% CI 0.57-1.11]; one-sided p=0.087)"),
    dict(trial="LEAP-012", role="OS_LATEST", hr=0.98, lo=0.76, hi=1.26, ci=95, source="CTGOV", nct="NCT04246177",
         ct_title=r"^Overall Survival \(OS\)$"),
    dict(trial="LEAP-012", role="PFS_RECIST", hr=0.66, lo=0.51, hi=0.84, ci=95, source="CTGOV", nct="NCT04246177",
         ct_title=r"^Progression Free Survival \(PFS\) Per Response Evaluation Criteria"),
    dict(trial="LEAP-012", role="PFS_MRECIST", hr=0.63, lo=0.49, hi=0.81, ci=95, source="CTGOV", nct="NCT04246177",
         ct_title=r"^PFS Per Modified RECIST \(mRECIST\) as Assessed by BICR$"),
    # --- 1L Systemic ---
    dict(trial="IMbrave150", role="SURR_PRIMARY", hr=0.59, lo=0.47, hi=0.76, ci=95, source="PUBMED", pmid="32402160",
         snippet="hazard ratio for disease progression or death, 0.59; 95% CI, 0.47 to 0.76; P<0.001"),
    dict(trial="IMbrave150", role="OS_PRIMARY", hr=0.58, lo=0.42, hi=0.79, ci=95, source="PUBMED", pmid="32402160",
         snippet="was 0.58 (95% confidence interval [CI], 0.42 to 0.79; P<0.001)"),
    dict(trial="IMbrave150", role="SURR_LATEST", hr=0.65, lo=0.53, hi=0.81, ci=95, source="PUBMED", pmid="34902530",
         snippet="(HR 0.65; 95% CI 0.53-0.81; descriptive p < 0.001)"),
    dict(trial="IMbrave150", role="OS_LATEST", hr=0.66, lo=0.52, hi=0.85, ci=95, source="PUBMED", pmid="34902530",
         snippet="(hazard ratio [HR] 0.66; 95% CI 0.52-0.85; descriptive p <0.001)"),
    dict(trial="IMbrave150", role="PFS_RECIST", hr=0.59, lo=0.47, hi=0.76, ci=95, source="CTGOV", nct="NCT03434379",
         ct_title=r"^Progression Free Survival by Independent Review Facility-Assessment \(PFS-IRF\) Per Response"),
    dict(trial="IMbrave150", role="PFS_MRECIST", hr=0.59, lo=0.46, hi=0.74, ci=95, source="CTGOV", nct="NCT03434379",
         ct_title=r"^PFS-IRF Per HCC mRECIST in the Global Population$"),
    dict(trial="IMbrave150", role="PFS_INV", hr=0.45, lo=0.36, hi=0.57, ci=95, source="CTGOV", nct="NCT03434379",
         ct_title=r"^PFS by Investigator Assessment \(PFS-INV\) Per RECIST v1.1 in the Global Population$"),
    dict(trial="HIMALAYA", role="SURR_LATEST", hr=0.90, lo=0.77, hi=1.05, ci=95, source="FDA_LABEL", agent="DURVALUMAB",
         snippet="3.8 (3.7, 5.3) 4.1 (3.7, 5.5) HR (95% CI) 0.90 (0.77, 1.05)"),
    dict(trial="HIMALAYA", role="OS_PRIMARY", hr=0.78, lo=0.66, hi=0.92, ci=95, source="CTGOV", nct="NCT03298451",
         ct_title=r"^Overall Survival \(OS\) - Treme 300 mg"),
    dict(trial="HIMALAYA", role="OS_LATEST", hr=0.76, lo=0.65, hi=0.89, ci=95, source="PUBMED", pmid="40222621",
         snippet="The OS hazard ratio (95% CI) for STRIDE vs. sorafenib was 0.76 (0.65-0.89)"),
    dict(trial="CheckMate 9DW", role="SURR_LATEST", hr=0.87, lo=0.72, hi=1.06, ci=95, source="PMC_OA", pmcid="PMC13141500",
         snippet="HR 0.87 (95% CI 0.72-1.06)"),
    dict(trial="CheckMate 9DW", role="OS_LATEST", hr=0.79, lo=0.65, hi=0.96, ci=95, source="PUBMED", pmid="40349714",
         snippet="hazard ratio 0.79 [0.65-0.96]; two-sided stratified log-rank p=0.018"),
    dict(trial="CheckMate 9DW", role="OS_EARLY_0_6", hr=1.65, lo=1.12, hi=2.43, ci=95, source="PUBMED", pmid="40349714",
         snippet="(hazard ratio 1.65 [95% CI 1.12-2.43])"),
    dict(trial="CheckMate 9DW", role="OS_LATE_GT6", hr=0.61, lo=0.48, hi=0.77, ci=95, source="PUBMED", pmid="40349714",
         snippet="in favour of nivolumab plus ipilimumab (0.61 [0.48-0.77])"),
    dict(trial="CheckMate 459", role="SURR_LATEST", hr=0.93, lo=0.79, hi=1.10, ci=95, source="CTGOV", nct="NCT02576509",
         ct_title=r"^Progression-Free Survival \(PFS\)$"),
    dict(trial="CheckMate 459", role="OS_LATEST", hr=0.85, lo=0.72, hi=1.02, ci=95, source="PUBMED", pmid="34914889",
         snippet="(hazard ratio 0.85 [95% CI 0.72-1.02]; p=0.075"),
    dict(trial="ORIENT-32", role="SURR_LATEST", hr=0.56, lo=0.46, hi=0.70, ci=95, source="PUBMED", pmid="34143971",
         snippet="stratified hazard ratio [HR] 0.56, 95% CI 0.46-0.70; p<0.0001"),
    dict(trial="ORIENT-32", role="OS_LATEST", hr=0.57, lo=0.43, hi=0.75, ci=95, source="PUBMED", pmid="34143971",
         snippet="HR 0.57, 95% CI 0.43-0.75; p<0.0001"),
    dict(trial="CARES-310", role="SURR_PRIMARY", hr=0.52, lo=0.41, hi=0.65, ci=95, source="PUBMED", pmid="37499670",
         snippet="hazard ratio [HR] 0.52 [95% CI 0.41-0.65]; one-sided p<0.0001"),
    dict(trial="CARES-310", role="OS_PRIMARY", hr=0.62, lo=0.49, hi=0.80, ci=95, source="PUBMED", pmid="37499670",
         snippet="HR 0.62 [95% CI 0.49-0.80]; one-sided p<0.0001"),
    dict(trial="CARES-310", role="SURR_LATEST", hr=0.54, lo=0.44, hi=0.67, ci=95, source="PUBMED", pmid="41308676",
         snippet="(HR 0.54 [0.44-0.67]; one-sided p<0.0001)"),
    dict(trial="CARES-310", role="OS_LATEST", hr=0.64, lo=0.52, hi=0.79, ci=95, source="PUBMED", pmid="41308676",
         snippet="(hazard ratio [HR] 0.64 [95% CI 0.52-0.79]; one-sided p<0.0001)"),
    dict(trial="RATIONALE-301", role="SURR_LATEST", hr=1.11, lo=0.92, hi=1.33, ci=95, source="CTGOV", nct="NCT03412773",
         ct_title=r"^Progression Free Survival \(PFS\) as Assessed by BIRC$"),
    dict(trial="RATIONALE-301", role="PFS_INV", hr=1.06, lo=0.90, hi=1.26, ci=95, source="CTGOV", nct="NCT03412773",
         ct_title=r"^Progression Free Survival \(PFS\) Assessed by the Investigator$"),
    dict(trial="RATIONALE-301", role="OS_LATEST", hr=0.85, lo=0.712, hi=1.019, ci=95.003, source="CTGOV", nct="NCT03412773",
         ct_title=r"^Main Study: Overall Survival \(OS\)$"),
    dict(trial="COSMIC-312", role="SURR_LATEST", hr=0.63, lo=0.44, hi=0.91, ci=99, source="CTGOV", nct="NCT03755791",
         ct_title=r"^Progression Free Survival \(PFS\) for the Experimental Arm"),
    dict(trial="COSMIC-312", role="OS_PRIMARY", hr=0.90, lo=0.69, hi=1.18, ci=96, source="PUBMED", pmid="35798016",
         snippet="(HR 0.90, 96% CI 0.69-1.18; p=0.44)"),
    dict(trial="COSMIC-312", role="OS_LATEST", hr=0.99, lo=0.78, hi=1.24, ci=96, source="CTGOV", nct="NCT03755791",
         ct_title=r"^Overall Survival \(OS\) for the Experimental Arm"),
    # Prespecified dual primary analysis (Lancet Oncol 2023). The registry RECIST cut
    # (PFS 0.834, 0.712-0.978; OS 0.840, 0.708-0.997) is retained only as a sensitivity.
    dict(trial="LEAP-002", role="SURR_LATEST", hr=0.87, lo=0.73, hi=1.02, ci=95, source="PUBMED", pmid="38039993",
         snippet="(HR 0.87; 95% CI 0.73-1.02; stratified log-rank p=0.047)"),
    dict(trial="LEAP-002", role="OS_LATEST", hr=0.84, lo=0.71, hi=1.00, ci=95, source="PUBMED", pmid="38039993",
         snippet="(hazard ratio [HR] 0.84; 95% CI 0.71-1.00; stratified log-rank p=0.023)"),
    dict(trial="LEAP-002", role="OS_REGISTRY", hr=0.840, lo=0.708, hi=0.997, ci=95, source="CTGOV", nct="NCT03713593",
         ct_title=r"^Overall Survival \(OS\)$"),
    dict(trial="LEAP-002", role="PFS_RECIST", hr=0.834, lo=0.712, hi=0.978, ci=95, source="CTGOV", nct="NCT03713593",
         ct_title=r"^Progression-free Survival \(PFS\) Per Response Evaluation Criteria"),
    dict(trial="LEAP-002", role="PFS_MRECIST", hr=0.80, lo=0.68, hi=0.94, ci=95, source="CTGOV", nct="NCT03713593",
         ct_title=r"^Progression-free Survival \(PFS\) Per Modified Response Evaluation"),
    dict(trial="REFLECT", role="SURR_LATEST", hr=0.65, lo=0.56, hi=0.77, ci=95, source="FDA_LABEL", agent="LENVATINIB",
         snippet="Progression-Free Survival b (RECIST 1.1) Number of Events (%) 307 (64) 320 (67) Median PFS in months (95% CI) 7.3 (5.6, 7.5) 3.6 (3.6, 3.9) Hazard Ratio (95% CI) 0.65 (0.56, 0.77)"),
    dict(trial="REFLECT", role="PFS_RECIST", hr=0.65, lo=0.56, hi=0.77, ci=95, source="FDA_LABEL", agent="LENVATINIB",
         snippet="Progression-Free Survival b (RECIST 1.1) Number of Events (%) 307 (64) 320 (67) Median PFS in months (95% CI) 7.3 (5.6, 7.5) 3.6 (3.6, 3.9) Hazard Ratio (95% CI) 0.65 (0.56, 0.77)"),
    dict(trial="REFLECT", role="PFS_MRECIST", hr=0.64, lo=0.55, hi=0.75, ci=95, source="FDA_LABEL", agent="LENVATINIB",
         snippet="Progression-Free Survival b ( mRECIST) Number of Events (%) 311 (65) 323 (68) Median PFS in months (95% CI) 7.3 (5.6, 7.5) 3.6 (3.6, 3.7) Hazard Ratio (95% CI) 0.64 (0.55, 0.75)"),
    dict(trial="REFLECT", role="OS_LATEST", hr=0.92, lo=0.79, hi=1.06, ci=95, source="FDA_LABEL", agent="LENVATINIB",
         snippet="Median OS in months (95% CI) 13.6 (12.1, 14.9) 12.3 (10.4, 13.9) Hazard Ratio (95% CI) a 0.92 (0.79, 1.06)"),
    # --- 2L Systemic ---
    dict(trial="KEYNOTE-240", role="SURR_PRIMARY", hr=0.775, lo=0.609, hi=0.987, ci=95, source="CTGOV", nct="NCT02702401",
         ct_title=r"^Progression-Free Survival \(PFS\) Per Response Evaluation Criteria"),
    dict(trial="KEYNOTE-240", role="SURR_LATEST", hr=0.718, lo=0.570, hi=0.904, ci=95, source="PUBMED", pmid="31790344",
         snippet="(HR, 0.718; 95% CI, 0.570 to 0.904; P = .0022)"),
    dict(trial="KEYNOTE-240", role="OS_LATEST", hr=0.781, lo=0.611, hi=0.998, ci=95, source="CTGOV", nct="NCT02702401",
         ct_title=r"^Overall Survival \(OS\)$"),
    dict(trial="KEYNOTE-394", role="SURR_LATEST", hr=0.74, lo=0.60, hi=0.92, ci=95, source="CTGOV", nct="NCT03062358",
         ct_title=r"^Progression Free Survival \(PFS\) Per Response Evaluation Criteria"),
    dict(trial="KEYNOTE-394", role="OS_LATEST", hr=0.79, lo=0.63, hi=0.99, ci=95, source="CTGOV", nct="NCT03062358",
         ct_title=r"^Overall Survival \(OS\)$"),
    dict(trial="CELESTIAL", role="SURR_LATEST", hr=0.44, lo=0.36, hi=0.52, ci=95, source="CTGOV", nct="NCT01908426",
         ct_title=r"^Progression-Free Survival \(PFS\)$"),
    dict(trial="CELESTIAL", role="OS_LATEST", hr=0.76, lo=0.63, hi=0.92, ci=95, source="CTGOV", nct="NCT01908426",
         ct_title=r"^Overall Survival \(OS\)$"),
    dict(trial="RESORCE", role="SURR_LATEST", hr=0.453, lo=0.369, hi=0.555, ci=95, source="CTGOV", nct="NCT01774344",
         ct_title=r"^Progression Free Survival \(PFS\)$", ct_index=0),
    dict(trial="RESORCE", role="OS_LATEST", hr=0.624, lo=0.498, hi=0.782, ci=95, source="CTGOV", nct="NCT01774344",
         ct_title=r"^Overall Survival \(OS\)$", ct_index=0),
    dict(trial="RESORCE", role="PFS_MRECIST", hr=0.453, lo=0.369, hi=0.555, ci=95, source="CTGOV", nct="NCT01774344",
         ct_title=r"^Progression Free Survival \(PFS\)$", ct_index=0),
    dict(trial="RESORCE", role="PFS_RECIST", hr=0.425, lo=0.347, hi=0.522, ci=95, source="CTGOV", nct="NCT01774344",
         ct_title=r"^Progression Free Survival \(PFS\)$", ct_index=2),
    dict(trial="REACH-2", role="SURR_LATEST", hr=0.452, lo=0.339, hi=0.603, ci=95, source="CTGOV", nct="NCT02435433",
         ct_title=r"^Progression Free Survival \(PFS\)$"),
    dict(trial="REACH-2", role="OS_LATEST", hr=0.710, lo=0.531, hi=0.949, ci=95, source="CTGOV", nct="NCT02435433",
         ct_title=r"^Overall Survival \(OS\)$"),
]

# Same-cut mRECIST vs RECIST 1.1 ORR pairs (verified from CT.gov or FDA label)
ORR_CRITERION_PAIRS = [
    dict(trial="IMbrave150", setting="1L_Systemic", drug_class="IO+Anti-VEGF",
         rec_exp=27.3, rec_ctl=11.9, n_rec_exp=326, n_rec_ctl=159,
         mrec_exp=33.2, mrec_ctl=13.3, n_mrec_exp=325, n_mrec_ctl=158, source="CTGOV (NCT03434379)"),
    dict(trial="LEAP-002", setting="1L_Systemic", drug_class="IO+TKI",
         rec_exp=26.1, rec_ctl=17.5, n_rec_exp=395, n_rec_ctl=399,
         mrec_exp=40.8, mrec_ctl=34.1, n_mrec_exp=395, n_mrec_ctl=399, source="CTGOV (NCT03713593)"),
    dict(trial="REFLECT", setting="1L_Systemic", drug_class="TKI",
         rec_exp=18.8, rec_ctl=6.5, n_rec_exp=478, n_rec_ctl=476,
         mrec_exp=40.6, mrec_ctl=12.4, n_mrec_exp=478, n_mrec_ctl=476, source="FDA_LABEL (LENVIMA Table 22: 90/478 vs 31/476; 194/478 vs 59/476)"),
    dict(trial="LEAP-012", setting="TACE+IO", drug_class="TACE+IO+TKI",
         rec_exp=48.1, rec_ctl=33.7, n_rec_exp=237, n_rec_ctl=243,
         mrec_exp=71.3, mrec_ctl=49.4, n_mrec_exp=237, n_mrec_ctl=243, source="CTGOV (NCT04246177)"),
    dict(trial="RESORCE", setting="2L_Systemic", drug_class="TKI",
         rec_exp=6.6, rec_ctl=2.6, n_rec_exp=379, n_rec_ctl=194,
         mrec_exp=10.8, mrec_ctl=4.1, n_mrec_exp=379, n_mrec_ctl=194, source="CTGOV (NCT01774344)"),
]

# Verbatim-verified trial-level etiology subgroup HRs (from frozen PMC OA XMLs)
ETIOLOGY_SUBGROUPS = [
    # 1L Systemic OS (7 RCTs with HBV + HCV + Non-viral CIs) + 2L KEYNOTE-240 (HBV + Non-viral)
    dict(trial="IMbrave150", setting="1L_Systemic", mech="IO+Anti-VEGF/TKI", endpoint="OS",
         hbv=(0.58, 0.40, 0.83), hcv=(0.43, 0.25, 0.73), nonviral=(1.05, 0.68, 1.63),
         source="PMC_OA", pmcid="PMC11250578", snippet="0.58 (0.40-0.83) 0.43 (0.25-0.73) 1.05 (0.68-1.63)"),
    dict(trial="CheckMate 459", setting="1L_Systemic", mech="IO-Mono", endpoint="OS",
         hbv=(0.77, 0.56, 1.05), hcv=(0.71, 0.49, 1.01), nonviral=(0.95, 0.74, 1.22),
         source="PMC_OA", pmcid="PMC11250578", snippet="0.77 (0.56-1.05) 0.71 (0.49-1.01) 0.95 (0.74-1.22)"),
    dict(trial="COSMIC-312", setting="1L_Systemic", mech="IO+Anti-VEGF/TKI", endpoint="OS",
         hbv=(0.53, 0.33, 0.87), hcv=(1.10, 0.72, 1.68), nonviral=(1.18, 0.78, 1.79),
         source="PMC_OA", pmcid="PMC11250578", snippet="0.53 (0.33-0.87) 1.10 (0.72-1.68) 1.18 (0.78-1.79)"),
    dict(trial="CARES-310", setting="1L_Systemic", mech="IO+Anti-VEGF/TKI", endpoint="OS",
         hbv=(0.66, 0.50, 0.87), hcv=(0.45, 0.18, 1.16), nonviral=(0.71, 0.37, 1.36),
         source="PMC_OA", pmcid="PMC11250578", snippet="0.66 (0.50-0.87) 0.45 (0.18-1.16) 0.71 (0.37-1.36)"),
    dict(trial="LEAP-002", setting="1L_Systemic", mech="IO+Anti-VEGF/TKI", endpoint="OS",
         hbv=(0.84, 0.71, 1.00), hcv=(0.86, 0.60, 1.24), nonviral=(0.86, 0.66, 1.13),
         source="PMC_OA", pmcid="PMC11250578", snippet="0.84 (0.71-1.00) 0.86 (0.60-1.24) 0.86 (0.66-1.13)"),
    dict(trial="HIMALAYA (STRIDE)", setting="1L_Systemic", mech="Dual-IO (CTLA-4)", endpoint="OS",
         hbv=(0.64, 0.47, 0.86), hcv=(0.89, 0.63, 1.25), nonviral=(0.77, 0.59, 1.00),
         source="PMC_OA", pmcid="PMC11250578", snippet="0.64 (0.47-0.86) 0.89 (0.63-1.25) 0.77 (0.59-1.00)"),
    dict(trial="RATIONALE-301", setting="1L_Systemic", mech="IO-Mono", endpoint="OS",
         hbv=(0.91, 0.73, 1.14), hcv=(0.64, 0.38, 1.08), nonviral=(0.78, 0.55, 1.12),
         source="PMC_OA", pmcid="PMC11250578", snippet="0.91 (0.73-1.14) 0.64 (0.38-1.08) 0.78 (0.55-1.12)"),
    dict(trial="KEYNOTE-240", setting="2L_Systemic", mech="IO-Mono", endpoint="OS",
         hbv=(0.57, 0.35, 0.94), hcv=None, nonviral=(0.88, 0.64, 1.20),
         source="PMC_OA", pmcid="PMC13286557", snippet="HBV-HCC (HR 0.57 [0.35-0.94]) treated with pembrolizumab compared to placebo, while the HR of patients with non-viral HCCs was 0.88 (0.64-1.20)"),
    # TACE+IO PFS subgroups
    dict(trial="EMERALD-1", setting="TACE+IO", mech="TACE+IO", endpoint="PFS",
         hbv=(0.82, 0.55, 1.23), hcv=(0.68, 0.43, 1.09), nonviral=(0.74, 0.51, 1.08),
         source="PMC_OA", pmcid="PMC13286557", snippet="0.82 (0.55-1.23), 0.68 (0.43-1.09), and 0.74 (0.51-1.08)"),
    dict(trial="LEAP-012", setting="TACE+IO", mech="TACE+IO", endpoint="PFS",
         viral=(0.68, 0.52, 0.90), nonviral=(0.52, 0.33, 0.83),
         source="PMC_OA", pmcid="PMC13286557", snippet="LEAP-012 being 0.68 (0.52-0.90) and 0.52 (0.33-0.83)"),
]


# ==============================================================================
# CT.GOV REGISTRY PARSER (ALL 49 RANDOMIZED POSTED-RESULTS HCC TRIALS)
# ==============================================================================
def norm_txt(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(s or "").lower()).strip()


def tok_set(s: str) -> set:
    return {w for w in norm_txt(s).split() if len(w) > 1}


def map_exp_ctrl_arms(arm_groups, flow_groups, nct: str):
    """Map participantFlowModule groupIds to primary Experimental vs Control arm(s)."""
    # Explicit verified overrides for multi-arm/non-standard HCC trials
    explicit = {
        "NCT03434379": (["FG001"], ["FG000"]),  # IMbrave150 Global: Atezo+Bev (336) vs Sorafenib (165)
        "NCT03298451": (["FG001"], ["FG003"]),  # HIMALAYA Primary: STRIDE (393) vs Sorafenib (389)
        "NCT03755791": (["FG000"], ["FG002"]),  # COSMIC-312 Primary: Cabo+Atezo (432) vs Sorafenib (217)
        "NCT03412773": (["FG001"], ["FG002"]),  # RATIONALE-301 Main: Tisle (342) vs Sorafenib (332)
        "NCT02435433": (["FG000"], ["FG001"]),  # REACH-2 Global: Ramucirumab (197) vs Placebo (95)
        "NCT04340193": (["FG000", "FG001"], ["FG002"]),  # CheckMate 74W: NIVO+IPI+TACE / NIVO+TACE vs TACE
        "NCT01015833": (["FG000"], ["FG001"]),  # CALGB 80802: Doxorubicin+Sorafenib vs Sorafenib
        "NCT03186898": (["FG000"], ["FG001"]),  # NRG-GI003: Proton vs Photon
        # SHARP and Asia-Pacific split each randomized arm into patients who did or did not
        # enter the open-label extension. Those strata are not the treatment contrast.
        # Pooled randomized arms: SHARP sorafenib 299 vs placebo 303; Asia-Pacific 150 vs 76.
        "NCT00105443": (["FG000", "FG001"], ["FG002", "FG003"]),
        "NCT00492752": (["FG000", "FG001"], ["FG002", "FG003"]),
    }
    if nct in explicit:
        valid = {g["id"] for g in flow_groups}
        e, c = [x for x in explicit[nct][0] if x in valid], [x for x in explicit[nct][1] if x in valid]
        if e and c:
            return e, c

    if len(flow_groups) < 2:
        return [], []
    exp_a = [a for a in arm_groups if a.get("type") == "EXPERIMENTAL"]
    ctl_a = [a for a in arm_groups if a.get("type") in ("ACTIVE_COMPARATOR", "PLACEBO_COMPARATOR", "NO_INTERVENTION", "SHAM_COMPARATOR")]
    if exp_a and ctl_a:
        e_ids, c_ids = [], []
        for fg in flow_groups:
            ft = tok_set(f"{fg.get('title','')} {fg.get('description','')}")
            fn = norm_txt(fg.get("title", ""))
            def sim(arms):
                best = 0.0
                for a in arms:
                    al = norm_txt(a.get("label", ""))
                    if al and fn and (al == fn or al in fn or fn in al):
                        best = max(best, 1.0)
                    at = tok_set(f"{a.get('label','')} {' '.join(a.get('interventionNames',[]))} {a.get('description','')}")
                    if ft and at:
                        best = max(best, 0.5 * len(ft & at) / len(ft | at) + 0.5 * len(ft & at) / min(len(ft), len(at)))
                return best
            se, sc = sim(exp_a), sim(ctl_a)
            low = fg.get("title", "").lower()
            if abs(se - sc) < 0.08:
                if re.search(r"placebo|control|sorafenib|surveillance|standard|observation|best supportive|bsc", low):
                    sc += 0.25
            if se > sc:
                e_ids.append(fg["id"])
            elif sc > se:
                c_ids.append(fg["id"])
        if e_ids and c_ids:
            return e_ids, c_ids
        if len(flow_groups) == 2 and len(arm_groups) == 2:
            if arm_groups[0].get("type") == "EXPERIMENTAL":
                return [flow_groups[0]["id"]], [flow_groups[1]["id"]]
            if arm_groups[1].get("type") == "EXPERIMENTAL":
                return [flow_groups[1]["id"]], [flow_groups[0]["id"]]
    if len(flow_groups) == 2:
        t0, t1 = flow_groups[0].get("title", "").lower(), flow_groups[1].get("title", "").lower()
        kw = r"placebo|observation|surveillance|sorafenib|control|standard|tace alone"
        c0, c1 = bool(re.search(kw, t0)), bool(re.search(kw, t1))
        if c1 and not c0:
            return [flow_groups[0]["id"]], [flow_groups[1]["id"]]
        if c0 and not c1:
            return [flow_groups[1]["id"]], [flow_groups[0]["id"]]
    return [], []


def classify_hcc_registry_trial(s):
    ps = s["protocolSection"]
    title = ps["identificationModule"].get("briefTitle", "")
    intvs = " ".join(i.get("name", "") for i in ps.get("armsInterventionsModule", {}).get("interventions", []))
    blob = f"{title} {intvs}".lower()
    if re.search(r"adjuvant|resection|ablation|recurrence|curative", blob):
        setting = "Adjuvant"
    elif re.search(r"tace|chemoembol|emboli|sbrt|radiation|radiofrequency|thermodox|proton|therasphere", blob):
        setting = "Locoregional"
    elif re.search(r"second[- ]line|previously treated|after sorafenib|progressed on|failed sorafenib|intolerant to sorafenib", blob):
        setting = "2L_Systemic"
    else:
        setting = "1L_Systemic"

    if re.search(r"tace|chemoembol", blob) and re.search(r"pembrolizumab|durvalumab|nivolumab|atezolizumab|tislelizumab|camrelizumab|sintilimab|ipilimumab|tremelimumab", blob):
        modality = "TACE+IO"
    elif re.search(r"pembrolizumab|durvalumab|nivolumab|atezolizumab|tislelizumab|camrelizumab|sintilimab|ipilimumab|tremelimumab|nofazinlimab|pd-1|pd-l1|immuncell", blob):
        modality = "IO-based"
    elif re.search(r"sorafenib|lenvatinib|regorafenib|cabozantinib|sunitinib|orantinib|apatinib|tivantinib|erlotinib|everolimus|ramucirumab|peretinoin|pi-88", blob):
        modality = "TKI/Targeted"
    else:
        modality = "Locoregional/Other"
    return setting, modality


def extract_registry_paired_hr(s):
    """Extract registry-native primary/secondary OS & Surrogate HRs from a CT.gov study."""
    oms = s.get("resultsSection", {}).get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])
    os_cands, sr_cands = [], []
    for idx, om in enumerate(oms):
        if str(om.get("type", "")).upper() == "POST_HOC":
            continue
        t = om.get("title", "")
        tl = t.lower()
        if any(k in tl for k in ("afp", "pd-l1", "china", "deterioration", "duration", "pfs2", "biomarker", "subgroup")):
            continue
        for a_i, a in enumerate(om.get("analyses", [])):
            if "hazard" not in str(a.get("paramType", "")).lower():
                continue
            try:
                hr = float(a["paramValue"])
                lo = float(a["ciLowerLimit"])
                hi = float(a["ciUpperLimit"])
            except (TypeError, ValueError, KeyError):
                continue
            if not (0.05 <= hr <= 5.0 and 0.01 < lo < hr < hi < 20.0):
                continue
            ci_pct = float(a.get("ciPctValue") or 95.0)
            se = se_from_ci(lo, hi, ci_pct)
            lo95, hi95 = std_ci95(hr, se)
            prio = (100 if om.get("type") == "PRIMARY" else 50) - idx * 0.5 - a_i * 0.1
            rec = {
                "hr": hr, "lo_reported": lo, "hi_reported": hi,
                "lo95": lo95, "hi95": hi95, "se": se, "prio": prio, "title": t,
            }
            if ("overall survival" in tl or re.search(r"\bos\b", tl)) and not any(k in tl for k in ("progression", "recurrence", "event-free", "disease-free")):
                os_cands.append(rec)
            elif any(k in tl for k in ("progression-free", "progression free", "recurrence-free", "recurrence free", "disease-free", "event-free", "time to progression")):
                # Prefer PFS/RFS over TTP slightly when both exist
                if "time to progression" in tl:
                    rec["prio"] -= 5
                sr_cands.append(rec)
    if os_cands and sr_cands:
        os_cands.sort(key=lambda x: x["prio"], reverse=True)
        sr_cands.sort(key=lambda x: x["prio"], reverse=True)
        return sr_cands[0], os_cands[0]
    return None, None


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def main():
    print("=== Phase III HCC Surrogate Audit: Quantitative Meta-Epidemiology Pipeline ===")
    manifest = refresh_manifest()
    print(f"Manifest refreshed: {manifest['file_count']} raw files ({manifest['total_mb']:.3f} MB)")

    cat, ct_by_nct, abstracts, labels, drugsfda, ema_recs, esmo_recs, pmc_arts = load_raw_sources()

    # 0. STRICT RUNTIME VERIFICATION OF EVERY SINGLE CURATED NUMBER
    for rec in LANDMARK_EFFECTS:
        verify_effect_record(rec, ct_by_nct, abstracts, labels, pmc_arts)
    for rec in ETIOLOGY_SUBGROUPS:
        txt = pmc_arts[rec["pmcid"]]
        snip = norm_raw(rec["snippet"])
        assert snip in txt, f"Etiology snippet missing in {rec['pmcid']}: {snip}"
    print(f"VERIFIED 100% ({len(LANDMARK_EFFECTS)} effect records + {len(ETIOLOGY_SUBGROUPS)} etiology records against frozen raw files)")

    # Build effect lookup
    eff_map = {(e["trial"], e["role"]): e for e in LANDMARK_EFFECTS}

    # ==========================================================================
    # COHORT ARCHITECTURE SUMMARY
    # ==========================================================================
    n_cat_total = len(cat)
    cat_with_res = [s for s in cat if s.get("hasResults")]
    cat_rand_res = [s for s in cat_with_res if s["protocolSection"]["designModule"].get("designInfo", {}).get("allocation") == "RANDOMIZED"]
    cat_rand_enrollment = sum(int(s["protocolSection"]["designModule"].get("enrollmentInfo", {}).get("count", 0) or 0) for s in cat_rand_res)

    # Exact landmark cohort enrollments from CT.gov
    core19_ncts = [x[0] for x in LANDMARK_META if x[1] != "STORM"]
    audit2_ncts = ["NCT03847428", "NCT03383458"]
    core19_N = sum(int(ct_by_nct[n]["protocolSection"]["designModule"]["enrollmentInfo"]["count"]) for n in core19_ncts)
    storm_N = int(ct_by_nct["NCT00692770"]["protocolSection"]["designModule"]["enrollmentInfo"]["count"])
    audit2_N = sum(int(ct_by_nct[n]["protocolSection"]["designModule"]["enrollmentInfo"]["count"]) for n in audit2_ncts)
    assert core19_N == 13140 and storm_N == 1114 and audit2_N == 1453

    setting_enr_19 = {}
    setting_enr_20 = {}
    for row in LANDMARK_META:
        nct, tr, stg = row[0], row[1], row[2]
        enr = int(ct_by_nct[nct]["protocolSection"]["designModule"]["enrollmentInfo"]["count"])
        setting_enr_20[stg] = setting_enr_20.get(stg, 0) + enr
        if tr != "STORM":
            setting_enr_19[stg] = setting_enr_19.get(stg, 0) + enr

    cohort_summary = {
        "ctgov_phase3_hcc_total": n_cat_total,
        "ctgov_phase3_with_results": len(cat_with_res),
        "ctgov_phase3_randomized_with_results": len(cat_rand_res),
        "ctgov_phase3_randomized_results_enrollment": cat_rand_enrollment,
        "modern_core_19_rcts_enrollment": core19_N,
        "storm_adjuvant_anchor_enrollment": storm_N,
        "core_20_readout_rcts_enrollment": core19_N + storm_N,
        "audit_2_adjuvant_protocol_rcts_enrollment": audit2_N,
        "modern_21_rcts_enrollment": core19_N + audit2_N,
        "combined_22_landmark_rcts_enrollment": core19_N + storm_N + audit2_N,
        "core19_enrollment_by_setting": setting_enr_19,
        "core20_enrollment_by_setting": setting_enr_20,
    }
    print("Cohort:", cohort_summary)

    # ==========================================================================
    # MODULE 1: SETTING-SPECIFIC SURROGATE-TO-OS DIVERGENCE & mRECIST vs RECIST 1.1
    # ==========================================================================
    lm_rows = []
    for nct, tr, stg, dcls, mask, itt_n, exp_arm, ctl_arm, crit, fda_st, ema_st in LANDMARK_META:
        enr = int(ct_by_nct[nct]["protocolSection"]["designModule"]["enrollmentInfo"]["count"])
        sr = eff_map.get((tr, "SURR_LATEST"))
        os_e = eff_map.get((tr, "OS_LATEST"))
        sr_p = eff_map.get((tr, "SURR_PRIMARY"))
        os_p = eff_map.get((tr, "OS_PRIMARY"))

        row = {
            "nct": nct, "trial": tr, "setting": stg, "drug_class": dcls, "masking": mask,
            "ctgov_enrollment": enr, "itt_n": itt_n, "exp_arm": exp_arm, "ctrl_arm": ctl_arm,
            "surrogate_criterion": crit, "fda_status": fda_st, "ema_status": ema_st,
            "surr_hr": sr["hr"] if sr else None,
            "surr_lo95": None, "surr_hi95": None, "surr_se": None,
            "surr_source": sr["source"] if sr else None,
            "surr_sig_pos": False,
            "os_hr": os_e["hr"] if os_e else None,
            "os_lo95": None, "os_hi95": None, "os_se": None,
            "os_source": os_e["source"] if os_e else None,
            "os_sig_pos": False,
            "rhr": None, "rhr_se_rho05": None,
            "surr_primary_hr": sr_p["hr"] if sr_p else None,
            "os_primary_hr": os_p["hr"] if os_p else None,
        }
        if sr:
            se_s = se_from_ci(sr["lo"], sr["hi"], sr["ci"])
            # Display the published interval. Significance uses that published upper limit,
            # not a recomputed limit that can fall below 1 when the source rounds to 1.00.
            row["surr_lo95"], row["surr_hi95"], row["surr_se"] = sr["lo"], sr["hi"], round(se_s, 5)
            row["surr_sig_pos"] = bool(sr["hr"] < 1.0 and float(sr["hi"]) < 1.0)
        if os_e:
            se_o = se_from_ci(os_e["lo"], os_e["hi"], os_e["ci"])
            row["os_lo95"], row["os_hi95"], row["os_se"] = os_e["lo"], os_e["hi"], round(se_o, 5)
            # LEAP-002 published OS (0.84, 0.71-1.00) and KEYNOTE-240 OS (0.781, 0.611-0.998)
            # did not cross their prespecified alpha boundaries. Nominal positivity requires
            # the published upper limit to be strictly below 1.
            row["os_nominal_pos"] = bool(os_e["hr"] < 1.0 and float(os_e["hi"]) < 1.0)
            row["os_sig_pos"] = bool(row["os_nominal_pos"] and tr not in ("LEAP-002", "KEYNOTE-240"))
        if sr and os_e:
            row["rhr"] = round(os_e["hr"] / sr["hr"], 4)
            se_s, se_o = row["surr_se"], row["os_se"]
            row["rhr_se_rho05"] = round(math.sqrt(max(se_o ** 2 + se_s ** 2 - 2 * 0.5 * se_o * se_s, 1e-6)), 5)
        lm_rows.append(row)

    df_lm = pd.DataFrame(lm_rows)
    df_lm_paired = df_lm[df_lm["rhr"].notna()].copy()  # 19 landmark paired-HR trials

    # Expand with additional CT.gov registry-native Phase III HCC paired-HR trials (excluding duplicates)
    EXTRA_TRIAL_META = {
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
    lm_nct_set = set(df_lm["nct"])
    reg_extra_rows = []
    for s in cat_rand_res:
        nct = s["protocolSection"]["identificationModule"]["nctId"]
        if nct in lm_nct_set:
            continue
        sr_c, os_c = extract_registry_paired_hr(s)
        if not sr_c or not os_c:
            continue
        stg, mod = classify_hcc_registry_trial(s)
        ps = s["protocolSection"]
        ac = ps["identificationModule"].get("acronym") or nct
        if nct in EXTRA_TRIAL_META:
            ac, stg, mod = EXTRA_TRIAL_META[nct]
        enr = int(ps["designModule"].get("enrollmentInfo", {}).get("count", 0) or 0)
        mask_raw = ps["designModule"].get("designInfo", {}).get("maskingInfo", {}).get("masking")
        mask = "Open-Label" if mask_raw == "NONE" else "Blinded"
        se_s, se_o = sr_c["se"], os_c["se"]
        rhr = os_c["hr"] / sr_c["hr"]
        reg_extra_rows.append({
            "nct": nct, "trial": ac, "setting": stg, "drug_class": mod, "masking": mask,
            "ctgov_enrollment": enr, "itt_n": enr,
            "surr_hr": round(sr_c["hr"], 4), "surr_lo95": round(sr_c["lo95"], 3), "surr_hi95": round(sr_c["hi95"], 3), "surr_se": round(se_s, 5),
            "surr_sig_pos": bool(sr_c["hr"] < 1.0 and float(sr_c["hi_reported"]) < 1.0),
            "os_hr": round(os_c["hr"], 4), "os_lo95": round(os_c["lo95"], 3), "os_hi95": round(os_c["hi95"], 3), "os_se": round(se_o, 5),
            "os_nominal_pos": bool(os_c["hr"] < 1.0 and float(os_c["hi_reported"]) < 1.0),
            "os_sig_pos": bool(os_c["hr"] < 1.0 and float(os_c["hi_reported"]) < 1.0),
            "rhr": round(rhr, 4),
            "rhr_se_rho05": round(math.sqrt(max(se_o ** 2 + se_s ** 2 - 2 * 0.5 * se_o * se_s, 1e-6)), 5),
            "source_tier": "CT.gov Registry Extra",
        })
    df_reg_extra = pd.DataFrame(reg_extra_rows)
    df_lm_paired_tag = df_lm_paired.copy()
    df_lm_paired_tag["source_tier"] = "Landmark Core"
    df_all_paired = pd.concat([df_lm_paired_tag, df_reg_extra], ignore_index=True)

    # Surrogate regression & pooled RHR across cohorts, settings, and drug classes
    def run_surr_block(df_sub, label):
        if len(df_sub) == 0:
            return None
        log_s = np.log(df_sub["surr_hr"].astype(float))
        log_o = np.log(df_sub["os_hr"].astype(float))
        w_iv = 1.0 / (df_sub["os_se"].astype(float) ** 2)
        w_n = df_sub["itt_n"].astype(float)
        rhr_all = dersimonian_laird(np.log(df_sub["rhr"].astype(float)), df_sub["rhr_se_rho05"].astype(float))
        pos = df_sub[df_sub["surr_sig_pos"]]
        rhr_pos = dersimonian_laird(np.log(pos["rhr"].astype(float)), pos["rhr_se_rho05"].astype(float)) if len(pos) else None
        se_x = df_sub["surr_se"].astype(float) if "surr_se" in df_sub.columns else None
        reg_iv = weighted_surrogate_regression(log_s, log_o, w_iv, se_log_x=se_x) if len(df_sub) >= 3 else None
        reg_n = weighted_surrogate_regression(log_s, log_o, w_n, se_log_x=se_x) if len(df_sub) >= 3 else None
        n_pos = int(len(pos))
        n_os_conf = int(pos["os_sig_pos"].sum()) if n_pos else 0
        n_os_nom = int(pos["os_nominal_pos"].sum()) if n_pos else 0
        return {
            "label": label,
            "n_trials": int(len(df_sub)),
            "total_itt_n": int(df_sub["itt_n"].sum()),
            "n_surr_pos": n_pos,
            "n_os_confirmed_among_surr_pos": n_os_conf,
            "os_confirmed_pct": rhu(100.0 * n_os_conf / n_pos, 1) if n_pos else None,
            "n_os_nominal_among_surr_pos": n_os_nom,
            "os_nominal_pct": rhu(100.0 * n_os_nom / n_pos, 1) if n_pos else None,
            "pooled_rhr_all": rhr_all,
            "pooled_rhr_surr_pos": rhr_pos,
            "surrogacy_ivw": reg_iv,
            "surrogacy_n_weighted": reg_n,
        }

    # Within-trial correlation sensitivity. Keys carry the analysed counts, not historical labels.
    rho_sens = {}
    pos_lm = df_lm_paired[df_lm_paired["surr_sig_pos"]]
    for rho in (0.0, 0.3, 0.5, 0.7):
        se_all = np.sqrt(np.maximum(df_lm_paired["os_se"]**2 + df_lm_paired["surr_se"]**2 - 2*rho*df_lm_paired["os_se"]*df_lm_paired["surr_se"], 1e-6))
        se_pos = np.sqrt(np.maximum(pos_lm["os_se"]**2 + pos_lm["surr_se"]**2 - 2*rho*pos_lm["os_se"]*pos_lm["surr_se"], 1e-6))
        rho_sens[f"rho_{str(rho).replace('.','p')}"] = {
            "all_paired": dersimonian_laird(np.log(df_lm_paired["rhr"]), se_all),
            "surr_positive": dersimonian_laird(np.log(pos_lm["rhr"]), se_pos),
        }

    # Setting & class breakdowns
    m1_blocks = {
        "landmark_all_19": run_surr_block(df_lm_paired, "All Landmark Paired HCC RCTs (k=19)"),
        "landmark_advanced_15": run_surr_block(df_lm_paired[df_lm_paired["setting"].isin(["1L_Systemic", "2L_Systemic"])], "Advanced Systemic 1L+2L (k=15)"),
        "landmark_non_advanced_4": run_surr_block(df_lm_paired[df_lm_paired["setting"].isin(["Adjuvant", "TACE+IO"])], "Curative Adjuvant + Locoregional TACE+IO (k=4)"),
        "setting_Adjuvant": run_surr_block(df_lm_paired[df_lm_paired["setting"] == "Adjuvant"], "Curative Adjuvant (k=3)"),
        "setting_TACE_IO": run_surr_block(df_lm_paired[df_lm_paired["setting"] == "TACE+IO"], "Locoregional TACE+IO (k=1 paired; EMERALD-1 interim OS NS)"),
        "setting_1L_Systemic": run_surr_block(df_lm_paired[df_lm_paired["setting"] == "1L_Systemic"], "1L Advanced Systemic (k=10)"),
        "setting_2L_Systemic": run_surr_block(df_lm_paired[df_lm_paired["setting"] == "2L_Systemic"], "2L Advanced Systemic (k=5)"),
        "class_IO_based_advanced": run_surr_block(df_lm_paired[df_lm_paired["setting"].isin(["1L_Systemic", "2L_Systemic"]) & df_lm_paired["drug_class"].str.contains("IO")], "Advanced IO-Based Regimens (k=11)"),
        "class_TKI_VEGFR_advanced": run_surr_block(df_lm_paired[df_lm_paired["setting"].isin(["1L_Systemic", "2L_Systemic"]) & ~df_lm_paired["drug_class"].str.contains("IO")], "Advanced TKI/Anti-VEGFR2 Regimens (k=4)"),
        "registry_expanded_all": run_surr_block(df_all_paired, f"All Phase III HCC Paired-HR RCTs (Landmark + CT.gov Registry, k={len(df_all_paired)})"),
        "registry_expanded_no_cik_outlier": run_surr_block(df_all_paired[df_all_paired["nct"] != "NCT00699816"], f"All Phase III HCC Excluding CIK Outlier (k={len(df_all_paired)-1})"),
        "registry_expanded_advanced": run_surr_block(df_all_paired[df_all_paired["setting"].isin(["1L_Systemic", "2L_Systemic"])], "All-Era Advanced 1L+2L HCC RCTs"),
        "registry_expanded_tki_targeted": run_surr_block(df_all_paired[df_all_paired["drug_class"].isin(["TKI", "Anti-VEGFR2", "TKI/Targeted"])], "All-Era TKI/Anti-Angiogenic Targeted RCTs"),
    }

    # IO versus targeted-therapy attenuation, using Hartung-Knapp standard errors.
    io_adv = m1_blocks["class_IO_based_advanced"]["pooled_rhr_surr_pos"]
    tki_adv = m1_blocks["class_TKI_VEGFR_advanced"]["pooled_rhr_surr_pos"]
    contrast_pos = welch_log_contrast(
        tki_adv["est_log"], tki_adv["se_log"], tki_adv["k"],
        io_adv["est_log"], io_adv["se_log"], io_adv["k"],
    )
    io_all = m1_blocks["class_IO_based_advanced"]["pooled_rhr_all"]
    tki_all = m1_blocks["class_TKI_VEGFR_advanced"]["pooled_rhr_all"]
    contrast_all = welch_log_contrast(
        tki_all["est_log"], tki_all["se_log"], tki_all["k"],
        io_all["est_log"], io_all["se_log"], io_all["k"],
    )

    # Sensitivity: replace the prespecified LEAP-002 pair with the ClinicalTrials.gov cut.
    leap_s = eff_map[("LEAP-002", "PFS_RECIST")]
    leap_o = eff_map[("LEAP-002", "OS_REGISTRY")]
    df_leap_sens = df_lm_paired.copy()
    i_leap = df_leap_sens.index[df_leap_sens["trial"] == "LEAP-002"]
    se_ls = se_from_ci(leap_s["lo"], leap_s["hi"], leap_s["ci"])
    se_lo = se_from_ci(leap_o["lo"], leap_o["hi"], leap_o["ci"])
    df_leap_sens.loc[i_leap, "surr_hr"] = leap_s["hr"]
    df_leap_sens.loc[i_leap, "surr_se"] = se_ls
    df_leap_sens.loc[i_leap, "surr_sig_pos"] = bool(leap_s["hr"] < 1.0 and float(leap_s["hi"]) < 1.0)
    df_leap_sens.loc[i_leap, "os_hr"] = leap_o["hr"]
    df_leap_sens.loc[i_leap, "os_se"] = se_lo
    df_leap_sens.loc[i_leap, "os_nominal_pos"] = bool(leap_o["hr"] < 1.0 and float(leap_o["hi"]) < 1.0)
    df_leap_sens.loc[i_leap, "os_sig_pos"] = False  # failed the prespecified alpha boundary
    df_leap_sens.loc[i_leap, "rhr"] = leap_o["hr"] / leap_s["hr"]
    df_leap_sens.loc[i_leap, "rhr_se_rho05"] = math.sqrt(max(se_lo ** 2 + se_ls ** 2 - 2 * 0.5 * se_lo * se_ls, 1e-6))
    leap_registry_sensitivity = run_surr_block(
        df_leap_sens, "Landmark paired trials using the LEAP-002 registry cut"
    )

    # mRECIST vs RECIST 1.1 within-trial same-cut comparison (6 PFS pairs + 5 ORR pairs)
    mrec_pfs_rows = []
    for tr in ("IMbrave150", "LEAP-002", "REFLECT", "LEAP-012", "EMERALD-1", "RESORCE"):
        r_rec = eff_map[(tr, "PFS_RECIST")]
        r_mrec = eff_map[(tr, "PFS_MRECIST")]
        se_r = se_from_ci(r_rec["lo"], r_rec["hi"], r_rec["ci"])
        se_m = se_from_ci(r_mrec["lo"], r_mrec["hi"], r_mrec["ci"])
        ratio = r_mrec["hr"] / r_rec["hr"]
        # Paired within-trial correlation rho = 0.85 for same scans read under 2 criteria
        se_rat = math.sqrt(max(se_m**2 + se_r**2 - 2 * 0.85 * se_m * se_r, 1e-6))
        mrec_pfs_rows.append({
            "trial": tr,
            "setting": next(x[2] for x in LANDMARK_META if x[1] == tr),
            "hr_recist11": r_rec["hr"], "lo_recist11": r_rec["lo"], "hi_recist11": r_rec["hi"],
            "hr_mrecist": r_mrec["hr"], "lo_mrecist": r_mrec["lo"], "hi_mrecist": r_mrec["hi"],
            "ratio_mrecist_to_recist11": round(ratio, 4),
            "se_log_ratio_rho085": round(se_rat, 5),
            "pct_shift": round((ratio - 1.0) * 100.0, 2),
        })
    df_mrec_pfs = pd.DataFrame(mrec_pfs_rows)
    pooled_mrec_pfs = dersimonian_laird(np.log(df_mrec_pfs["ratio_mrecist_to_recist11"]), df_mrec_pfs["se_log_ratio_rho085"])

    mrec_orr_rows = []
    for r in ORR_CRITERION_PAIRS:
        rr_exp = r["mrec_exp"] / r["rec_exp"]
        rr_ctl = r["mrec_ctl"] / r["rec_ctl"]
        d_rec = r["rec_exp"] - r["rec_ctl"]
        d_mrec = r["mrec_exp"] - r["mrec_ctl"]
        # Compute log RR variance for experimental arm (paired same-subject overlap, conservative unpaired SE for pooling)
        e_m = max(1, round(r["mrec_exp"] * r["n_mrec_exp"] / 100.0))
        e_r = max(1, round(r["rec_exp"] * r["n_rec_exp"] / 100.0))
        se_rr = math.sqrt(max(1.0 / e_m - 1.0 / r["n_mrec_exp"] + 1.0 / e_r - 1.0 / r["n_rec_exp"], 1e-5))
        # Exact odds ratios for Exp vs Ctrl under each criterion
        c_m = max(1, round(r["mrec_ctl"] * r["n_mrec_ctl"] / 100.0))
        c_r = max(1, round(r["rec_ctl"] * r["n_rec_ctl"] / 100.0))
        or_rec = (e_r / (r["n_rec_exp"] - e_r)) / (c_r / (r["n_rec_ctl"] - c_r))
        or_mrec = (e_m / (r["n_mrec_exp"] - e_m)) / (c_m / (r["n_mrec_ctl"] - c_m))
        mrec_orr_rows.append({
            "trial": r["trial"], "setting": r["setting"], "drug_class": r["drug_class"],
            "orr_recist_exp_pct": r["rec_exp"], "orr_recist_ctl_pct": r["rec_ctl"],
            "delta_orr_recist_pp": round(d_rec, 1), "or_recist": round(or_rec, 2),
            "orr_mrecist_exp_pct": r["mrec_exp"], "orr_mrecist_ctl_pct": r["mrec_ctl"],
            "delta_orr_mrecist_pp": round(d_mrec, 1), "or_mrecist": round(or_mrec, 2),
            "exp_orr_inflation_fold": round(rr_exp, 3),
            "exp_orr_abs_inflation_pp": round(r["mrec_exp"] - r["rec_exp"], 1),
            "delta_orr_inflation_pp": round(d_mrec - d_rec, 1),
            "se_log_rr_exp": round(se_rr, 5),
            "source": r["source"],
        })
    df_mrec_orr = pd.DataFrame(mrec_orr_rows)
    pooled_orr_infl = dersimonian_laird(np.log(df_mrec_orr["exp_orr_inflation_fold"]), df_mrec_orr["se_log_rr_exp"])

    # Investigator vs Central Review (BICR/IRF) PFS comparison
    inv_vs_bicr = [
        {"trial": "IMbrave150", "masking": "Open-Label", "pfs_bicr_hr": 0.59, "pfs_inv_hr": 0.45,
         "ratio_inv_to_bicr": round(0.45 / 0.59, 3), "pct_inflation": round((1 - 0.45 / 0.59) * 100, 1)},
        {"trial": "RATIONALE-301", "masking": "Open-Label", "pfs_bicr_hr": 1.11, "pfs_inv_hr": 1.06,
         "ratio_inv_to_bicr": round(1.06 / 1.11, 3), "pct_inflation": round((1 - 1.06 / 1.11) * 100, 1)},
    ]

    module1 = {
        "cohort_blocks": m1_blocks,
        "rho_sensitivity": rho_sens,
        "tki_vs_io_advanced_surr_pos": {
            "k_tki": tki_adv["k"], "k_io": io_adv["k"],
            "tki_rhr": tki_adv["est"], "io_rhr": io_adv["est"],
            "tki_ci": [tki_adv["ci_lo"], tki_adv["ci_hi"]],
            "io_ci": [io_adv["ci_lo"], io_adv["ci_hi"]],
            "ratio_tki_to_io": contrast_pos["ratio"],
            "p": contrast_pos["p"], "df": contrast_pos["df"],
            "method": "Welch t on REML-Hartung-Knapp log-RHR",
        },
        "tki_vs_io_advanced_all": {
            "k_tki": tki_all["k"], "k_io": io_all["k"],
            "tki_rhr": tki_all["est"], "io_rhr": io_all["est"],
            "tki_ci": [tki_all["ci_lo"], tki_all["ci_hi"]],
            "io_ci": [io_all["ci_lo"], io_all["ci_hi"]],
            "ratio_tki_to_io": contrast_all["ratio"],
            "p": contrast_all["p"], "df": contrast_all["df"],
            "method": "Welch t on REML-Hartung-Knapp log-RHR",
        },
        "leap002_registry_cut_sensitivity": leap_registry_sensitivity,
        "mrecist_vs_recist11_pfs": {
            "n_trials": len(df_mrec_pfs),
            "pooled_ratio_mrecist_to_recist11": pooled_mrec_pfs,
            "trials": mrec_pfs_rows,
        },
        "mrecist_vs_recist11_orr": {
            "n_trials": len(df_mrec_orr),
            "pooled_exp_orr_inflation_fold": pooled_orr_infl,
            "mean_exp_abs_inflation_pp": round(float(df_mrec_orr["exp_orr_abs_inflation_pp"].mean()), 1),
            "median_exp_abs_inflation_pp": round(float(df_mrec_orr["exp_orr_abs_inflation_pp"].median()), 1),
            "mean_delta_orr_inflation_pp": round(float(df_mrec_orr["delta_orr_inflation_pp"].mean()), 1),
            "trials": mrec_orr_rows,
        },
        "inv_vs_bicr_audit": inv_vs_bicr,
    }
    print(f"Module 1 done: Landmark k=19 R2={m1_blocks['landmark_all_19']['surrogacy_ivw']['weighted_r2']}, "
          f"RHR(pos)={m1_blocks['landmark_all_19']['pooled_rhr_surr_pos']['est']} | "
          f"Expanded k={len(df_all_paired)} R2={m1_blocks['registry_expanded_all']['surrogacy_ivw']['weighted_r2']} | "
          f"mRECIST ORR inflation={pooled_orr_infl['est']}x vs PFS ratio={pooled_mrec_pfs['est']}")

    # ==========================================================================
    # MODULE 2A: REGISTRY-WIDE PARTICIPANT FLOW DROPOUT AUDIT (ALL 49 RANDOMIZED)
    # ==========================================================================
    flow_records = []
    for s in cat_rand_res:
        ps = s["protocolSection"]
        nct = ps["identificationModule"]["nctId"]
        ac = ps["identificationModule"].get("acronym") or nct
        mask_raw = ps["designModule"].get("designInfo", {}).get("maskingInfo", {}).get("masking")
        mask_grp = "Open-Label" if mask_raw == "NONE" else ("Double/Multi-Blind" if mask_raw in ("DOUBLE", "TRIPLE", "QUADRUPLE") else "Single-Blind")
        stg, mod = classify_hcc_registry_trial(s)
        # Override setting/trial name for landmark trials for consistency
        lm_hit = next((x for x in LANDMARK_META if x[0] == nct), None)
        if lm_hit:
            ac, stg = lm_hit[1], lm_hit[2]
            mod = "TACE+IO" if stg == "TACE+IO" else ("IO-based" if "IO" in lm_hit[3] else "TKI/Targeted")

        arms = ps.get("armsInterventionsModule", {}).get("armGroups", [])
        pf = s["resultsSection"]["participantFlowModule"]
        fgs = pf.get("groups", [])
        e_ids, c_ids = map_exp_ctrl_arms(arms, fgs, nct)
        if not e_ids or not c_ids:
            continue
        pers = pf.get("periods", [])
        per = pers[0]
        if len(pers) > 1 and re.search(r"pre[- ]?treat|screen", pers[0].get("title", ""), re.I):
            per = pers[1]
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

        has_ae = (cnts["ae"][0] + cnts["ae"][1]) > 0
        has_wd = (cnts["wd"][0] + cnts["wd"][1]) > 0
        has_ltfu = (cnts["ltfu"][0] + cnts["ltfu"][1]) > 0
        has_any = sum(v[0] + v[1] for v in cnts.values()) > 0
        ae_e, ae_c = 100.0 * cnts["ae"][0] / ne, 100.0 * cnts["ae"][1] / nc
        wd_e, wd_c = 100.0 * cnts["wd"][0] / ne, 100.0 * cnts["wd"][1] / nc
        lt_e, lt_c = 100.0 * cnts["ltfu"][0] / ne, 100.0 * cnts["ltfu"][1] / nc
        pp_e, pp_c = 100.0 * cnts["pp"][0] / ne, 100.0 * cnts["pp"][1] / nc
        na_e = ae_e + wd_e + lt_e + pp_e
        na_c = ae_c + wd_c + lt_c + pp_c
        flow_records.append({
            "nct": nct, "trial": ac, "is_landmark": bool(lm_hit), "setting": stg, "modality": mod,
            "masking": mask_grp, "n_exp": ne, "n_ctrl": nc, "period": per.get("title", ""),
            "has_ae": has_ae, "has_wd": has_wd, "has_ltfu": has_ltfu, "has_any_nonadmin": has_any,
            "ae_exp_pct": round(ae_e, 2), "ae_ctrl_pct": round(ae_c, 2), "delta_ae_pp": round(ae_e - ae_c, 2),
            "wd_exp_pct": round(wd_e, 2), "wd_ctrl_pct": round(wd_c, 2), "delta_wd_pp": round(wd_e - wd_c, 2),
            "ltfu_exp_pct": round(lt_e, 2), "ltfu_ctrl_pct": round(lt_c, 2), "delta_ltfu_pp": round(lt_e - lt_c, 2),
            "pp_exp_pct": round(pp_e, 2), "pp_ctrl_pct": round(pp_c, 2), "delta_pp_pp": round(pp_e - pp_c, 2),
            "nonadmin_exp_pct": round(na_e, 2), "nonadmin_ctrl_pct": round(na_c, 2),
            "delta_nonadmin_pp": round(na_e - na_c, 2), "abs_delta_nonadmin_pp": round(abs(na_e - na_c), 2),
        })
    df_flow = pd.DataFrame(flow_records)
    sharp_row = df_flow.loc[df_flow["nct"] == "NCT00105443"].iloc[0]
    asia_row = df_flow.loc[df_flow["nct"] == "NCT00492752"].iloc[0]
    if int(sharp_row["n_exp"]) != 299 or int(sharp_row["n_ctrl"]) != 303:
        raise RuntimeError(f"SHARP arm map is not 299 vs 303: {int(sharp_row['n_exp'])} vs {int(sharp_row['n_ctrl'])}")
    if int(asia_row["n_exp"]) != 150 or int(asia_row["n_ctrl"]) != 76:
        raise RuntimeError(f"Asia-Pacific arm map is not 150 vs 76: {int(asia_row['n_exp'])} vs {int(asia_row['n_ctrl'])}")

    # Masking comparison (Open-Label vs Double/Multi-Blind) on consent withdrawal & AE & composite
    ol_wd = df_flow[(df_flow["masking"] == "Open-Label") & df_flow["has_wd"]]["delta_wd_pp"]
    bl_wd = df_flow[(df_flow["masking"] == "Double/Multi-Blind") & df_flow["has_wd"]]["delta_wd_pp"]
    u_wd, p_wd_mw = stats.mannwhitneyu(ol_wd, bl_wd, alternative="two-sided")
    t_wd, p_wd_t = stats.ttest_ind(ol_wd, bl_wd, equal_var=False)
    ol_ctrl_excess = int((ol_wd < 0).sum())
    bl_ctrl_excess = int((bl_wd < 0).sum())
    or_ctrl_wd, p_ctrl_wd_fisher = stats.fisher_exact([[ol_ctrl_excess, len(ol_wd) - ol_ctrl_excess],
                                                       [bl_ctrl_excess, len(bl_wd) - bl_ctrl_excess]])

    ol_ae = df_flow[(df_flow["masking"] == "Open-Label") & df_flow["has_ae"]]["delta_ae_pp"]
    bl_ae = df_flow[(df_flow["masking"] == "Double/Multi-Blind") & df_flow["has_ae"]]["delta_ae_pp"]
    _, p_ae_mw = stats.mannwhitneyu(ol_ae, bl_ae, alternative="two-sided")

    ol_lt = df_flow[(df_flow["masking"] == "Open-Label") & df_flow["has_ltfu"]]["delta_ltfu_pp"]
    bl_lt = df_flow[(df_flow["masking"] == "Double/Multi-Blind") & df_flow["has_ltfu"]]["delta_ltfu_pp"]
    _, p_lt_mw = stats.mannwhitneyu(ol_lt, bl_lt, alternative="two-sided")

    # Modality breakdown for flow
    flow_by_mod = {}
    for mod_nm, g in df_flow[df_flow["has_any_nonadmin"]].groupby("modality"):
        gw = g[g["has_wd"]]["delta_wd_pp"]
        ga = g[g["has_ae"]]["delta_ae_pp"]
        flow_by_mod[mod_nm] = {
            "n_trials": int(len(g)),
            "n_with_wd": int(len(gw)),
            "median_delta_wd_pp": round(float(gw.median()), 2) if len(gw) else None,
            "n_with_ae": int(len(ga)),
            "median_delta_ae_pp": round(float(ga.median()), 2) if len(ga) else None,
            "median_abs_nonadmin_pp": round(float(g["abs_delta_nonadmin_pp"].median()), 2),
        }

    # ==========================================================================
    # MODULE 2B: TIGHT-BOUNDED TIPPING-POINT (lambda*) STRESS TEST
    # ==========================================================================
    # Strictly limited to the 13 surrogate-positive landmark readouts with verbatim
    # frozen-file AE discontinuation / withdrawal / progression-free censoring counts
    # (ORIENT-32 excluded from tipping-point because CT.gov lacks participantFlowModule).
    # Bound strictly by min(AE/withdrawal excess, radiographic censoring cap)!
    tp_inputs = [
        # (trial, role, setting, masking, f_ae_wd_excess_pct, f_rad_cap_pct, cap_source, os_outcome)
        ("IMbrave050", "SURR_PRIMARY", "Adjuvant", "Open-Label", 9.6, 9.6,
         "PMID 37871608 + CT.gov NCT04102098: exact both-drug AE disc 8.7% (29/332 vs 0%) + WD excess 0.9% (4.2% vs 3.3%)",
         "Flipped at maturity (RFS HR 0.90; OS HR 1.26)"),
        ("EMERALD-1", "SURR_LATEST", "TACE+IO", "Blinded", 20.4, 6.0,
         "PMC12282661 Lancet 2025: AE disc excess 20.4 pp (27.9% vs 7.5%) bounded by exact PF-censored excess 6.0 pp (22.1% vs 16.1%)",
         "Interim OS non-significant (final pending)"),
        ("LEAP-012", "SURR_LATEST", "TACE+IO", "Blinded", 7.7, 7.7,
         "PMID 39798578 Lancet 2025: exact PF-censored excess 7.7 pp (105/237 [44.3%] vs 89/243 [36.6%])",
         "OS Negative / Terminated (final OS HR 0.98)"),
        ("COSMIC-312", "SURR_LATEST", "1L_Systemic", "Open-Label", 8.9, 8.9,
         "CT.gov NCT03755791: exact AE disc excess 8.9 pp (140/432 [32.4%] vs 51/217 [23.5%])",
         "OS Negative (final OS HR 0.99)"),
        # LEAP-002 is omitted: the prespecified published PFS interval (0.87, 0.73-1.02) includes 1.
        ("IMbrave150", "SURR_LATEST", "1L_Systemic", "Open-Label", 9.0, None,
         "Experimental-arm adverse-event discontinuation excess 9.0 percentage points (21% vs 12%). Control-arm consent withdrawal was higher by 5.9 percentage points (12.1% vs 6.2%) and was not applied as an experimental-arm penalty. The FDA-label progression-free censoring fraction (41.4%) is an absolute rate, not an excess bound.",
         "OS Confirmed (HR 0.66)"),
        ("CARES-310", "SURR_LATEST", "1L_Systemic", "Open-Label", 20.0, 20.0,
         "PMC13141500 safety table: exact treatment AE disc excess 20.0 pp (24% vs 4%)",
         "OS Confirmed (HR 0.64, P<0.0001)"),
        ("REFLECT", "SURR_LATEST", "1L_Systemic", "Open-Label", 20.0, 3.0,
         "FDA Label Table 22: lenvatinib AE disc 20.0% bounded by exact PF-censored excess 3.0 pp (171/478 [35.8%] vs 156/476 [32.8%])",
         "OS Non-Inferior Only (HR 0.92, not superior)"),
        ("KEYNOTE-240", "SURR_LATEST", "2L_Systemic", "Blinded", 8.9, 8.9,
         "PMC10601873: exact all-cause AE disc excess 8.9 pp (18.6% vs 9.7%)",
         "OS Failed alpha boundary (HR 0.781, P=0.024)"),
        ("KEYNOTE-394", "SURR_LATEST", "2L_Systemic", "Blinded", 4.9, 4.9,
         "PMC9995104: exact all-cause AE disc excess 4.9 pp (12.7% vs 7.8%), within FDA 19.9% PF-censored cap",
         "OS Confirmed (HR 0.79, P=0.018)"),
        ("CELESTIAL", "SURR_LATEST", "2L_Systemic", "Blinded", 16.2, 16.2,
         "CT.gov NCT01908426: exact AE disc excess 16.2 pp (98/470 [20.9%] vs 11/237 [4.6%])",
         "OS Confirmed (HR 0.76, P=0.005)"),
        ("RESORCE", "SURR_LATEST", "2L_Systemic", "Blinded", 6.8, 6.8,
         "FDA Label Table 9: exact AE disc excess 6.8 pp (10.4% vs 3.6%), within 24.0% PF-censored cap",
         "OS Confirmed (HR 0.624, P<0.0001)"),
        ("REACH-2", "SURR_LATEST", "2L_Systemic", "Blinded", 18.0, 12.7,
         "FDA Label Table 15: ramucirumab AE disc 18.0% strictly bounded by exact PF-censored cap 12.7% (25/197)",
         "OS Confirmed (HR 0.710, P=0.020)"),
    ]
    MATURITY = {
        "IMbrave050": "immature",   # updated OS explicitly immature
        "EMERALD-1": "pending",     # final OS not yet reported
    }
    tp_rows = []
    for tr, role, stg, mask, f_raw, f_rad, cap_note, os_out in tp_inputs:
        e = eff_map[(tr, role)]
        se = se_from_ci(e["lo"], e["hi"], e["ci"])
        lo95, hi95 = std_ci95(e["hr"], se)
        independent_cap = f_rad is not None and abs(float(f_rad) - float(f_raw)) > 0.05
        f_tight_pct = float(f_raw if f_rad is None else min(f_raw, f_rad))
        f_tight = f_tight_pct / 100.0
        f_half = 0.5 * f_tight
        res_tight = tipping_point_trial(e["hr"], se, f_tight)
        res_half = tipping_point_trial(e["hr"], se, f_half)
        res_uncapped = tipping_point_trial(e["hr"], se, f_raw / 100.0)
        tp_rows.append({
            "trial": tr, "role": role, "setting": stg, "masking": mask,
            "surr_hr": e["hr"], "surr_lo95": round(lo95, 3), "surr_hi95": round(hi95, 3),
            "ae_wd_excess_pct": f_raw,
            "rad_cap_pct": f_rad if independent_cap else None,
            "independent_radiographic_bound": independent_cap,
            "tight_bound_pct": round(f_tight_pct, 2),
            "lambda_star_tight": res_tight["lambda_star"] if res_tight else None,
            "robust_gt3_tight": res_tight["robust_gt3"] if res_tight else None,
            "flipped_lam2_tight": res_tight["flipped_lam_2p0"] if res_tight else None,
            "flipped_lam2p5_tight": res_tight["flipped_lam_2p5"] if res_tight else None,
            "flipped_lam3_tight": res_tight["flipped_lam_3p0"] if res_tight else None,
            "lambda_star_halfcap": res_half["lambda_star"] if res_half else None,
            "lambda_star_uncapped_ae": res_uncapped["lambda_star"] if res_uncapped else None,
            "os_outcome": os_out,
            "os_maturity": MATURITY.get(tr, "mature"),
            "cap_source": cap_note,
        })
    df_tp = pd.DataFrame(tp_rows)
    n_tp = len(df_tp)
    n_flip2 = int(df_tp["flipped_lam2_tight"].fillna(False).sum())
    n_flip25 = int(df_tp["flipped_lam2p5_tight"].fillna(False).sum())
    n_flip3 = int(df_tp["flipped_lam3_tight"].fillna(False).sum())

    def _fisher_fragility(sub):
        frag = sub["flipped_lam2p5_tight"].fillna(False).astype(bool)
        os_ok = sub["os_outcome"].str.startswith("OS Confirmed")
        a = int((frag & os_ok).sum())
        b = int(frag.sum()) - a
        c = int((~frag & os_ok).sum())
        d = int((~frag).sum()) - c
        if min(a + b, c + d) == 0:
            return {"fragile_os_confirmed": a, "fragile_n": a + b, "robust_os_confirmed": c, "robust_n": c + d, "fisher_p": None}
        _, p = stats.fisher_exact([[a, b], [c, d]])
        return {
            "fragile_os_confirmed": a, "fragile_n": a + b,
            "robust_os_confirmed": c, "robust_n": c + d,
            "fisher_p": float(p),
        }

    fisher_all = _fisher_fragility(df_tp)
    fisher_mature = _fisher_fragility(df_tp[df_tp["os_maturity"] == "mature"])
    frag_mask = df_tp["flipped_lam2p5_tight"].fillna(False).astype(bool)
    os_conf_vec = df_tp["os_outcome"].str.startswith("OS Confirmed")
    frag_os_conf = fisher_mature["fragile_os_confirmed"]
    rob_os_conf = fisher_mature["robust_os_confirmed"]
    p_frag_os = fisher_mature["fisher_p"]

    # ==========================================================================
    # MODULE 2C: EARLY-CROSSING NPH & LANDMARK PIECEWISE SURVIVAL MODELING
    # ==========================================================================
    # 1. CheckMate 9DW exact published piecewise NPH (Lancet 2025, PMID 40349714)
    cm_early = eff_map[("CheckMate 9DW", "OS_EARLY_0_6")]
    cm_late = eff_map[("CheckMate 9DW", "OS_LATE_GT6")]
    se_ce = se_from_ci(cm_early["lo"], cm_early["hi"], 95)
    se_cl = se_from_ci(cm_late["lo"], cm_late["hi"], 95)
    nph_ratio_cm = cm_early["hr"] / cm_late["hr"]
    se_nph_cm = math.sqrt(se_ce**2 + se_cl**2)
    z_nph_cm = math.log(nph_ratio_cm) / se_nph_cm
    p_nph_cm = float(2.0 * (1.0 - stats.norm.cdf(abs(z_nph_cm))))
    # Piecewise exponential anchored to the published 24- and 36-month overall survival rates.
    # Hazards on [0, 6] and (6, 24] stay in the published ratio 1.65 and 0.61 and are solved
    # so that both arms hit 49% and 39% at 24 months. The 24-to-36-month hazards are solved
    # from the published 36-month rates (38% vs 24%) and are not forced to remain at 0.61.
    H_c_24 = -math.log(0.39)
    H_e_24 = -math.log(0.49)
    H_c_36 = -math.log(0.24)
    H_e_36 = -math.log(0.38)
    H_c_0_6 = (H_e_24 - 0.61 * H_c_24) / (1.65 - 0.61)
    H_c_6_24 = H_c_24 - H_c_0_6
    H_c_24_36 = H_c_36 - H_c_24
    H_e_24_36 = H_e_36 - H_e_24
    hr_24_36 = H_e_24_36 / H_c_24_36
    lam_c_0_6 = H_c_0_6 / 6.0
    lam_c_6_24 = H_c_6_24 / 18.0
    lam_c_24_36 = H_c_24_36 / 12.0
    lam_e_24_36 = H_e_24_36 / 12.0
    s_c_6 = math.exp(-H_c_0_6)
    s_e_6 = math.exp(-1.65 * H_c_0_6)
    t_cross_exact = 6.0 + (0.65 * H_c_0_6) / (0.39 * lam_c_6_24)
    t_cross_boot = []
    n_boot_draw = 5000
    n_infeasible = 0
    for _ in range(n_boot_draw):
        he = math.exp(RNG.normal(math.log(1.65), se_ce))
        hl = math.exp(RNG.normal(math.log(0.61), se_cl))
        if not (he > hl > 0):
            n_infeasible += 1
            continue
        hc6_b = (H_e_24 - hl * H_c_24) / (he - hl)
        if not (0.0 < hc6_b < H_c_24):
            n_infeasible += 1
            continue
        lam624_b = (H_c_24 - hc6_b) / 18.0
        if lam624_b <= 0 or not (he > 1.0 > hl):
            n_infeasible += 1
            continue
        tc = 6.0 + ((he - 1.0) * hc6_b) / ((1.0 - hl) * lam624_b)
        if 6.0 < tc < 36.0:
            t_cross_boot.append(tc)
        else:
            n_infeasible += 1

    def cm9dw_surv(t, exp=True):
        if t <= 6.0:
            return math.exp(-lam_c_0_6 * (1.65 if exp else 1.0) * t)
        if t <= 24.0:
            h = (1.65 * H_c_0_6 + 0.61 * lam_c_6_24 * (t - 6.0)) if exp else (H_c_0_6 + lam_c_6_24 * (t - 6.0))
            return math.exp(-h)
        h24 = H_e_24 if exp else H_c_24
        lam_tail = lam_e_24_36 if exp else lam_c_24_36
        return math.exp(-(h24 + lam_tail * (t - 24.0)))

    if abs(cm9dw_surv(24.0, True) - 0.49) > 1e-8 or abs(cm9dw_surv(36.0, True) - 0.38) > 1e-8:
        raise RuntimeError("CheckMate 9DW piecewise model missed the published landmarks")
    if abs(cm9dw_surv(24.0, False) - 0.39) > 1e-8 or abs(cm9dw_surv(36.0, False) - 0.24) > 1e-8:
        raise RuntimeError("CheckMate 9DW control curve missed the published landmarks")

    grid_t = np.linspace(0, 36, 3601)
    se_grid = np.array([cm9dw_surv(t, True) for t in grid_t])
    sc_grid = np.array([cm9dw_surv(t, False) for t in grid_t])
    cm_rmst = {}
    for tau in (6, 12, 24, 36):
        idx_t = tau * 100
        re_v = float(np.trapezoid(se_grid[:idx_t + 1], grid_t[:idx_t + 1]))
        rc_v = float(np.trapezoid(sc_grid[:idx_t + 1], grid_t[:idx_t + 1]))
        cm_rmst[f"tau_{tau}m"] = {"rmst_exp": round(re_v, 2), "rmst_ctrl": round(rc_v, 2), "delta_rmst": round(re_v - rc_v, 2)}

    # 2. HIMALAYA STRIDE vs Sorafenib exact actuarial milestone piecewise intervals (6 verbatim anchors!)
    # Anchors: (0, 1.0, 1.0), (18, 0.487, 0.415), (24, 0.405, 0.326), (36, 0.307, 0.202), (48, 0.252, 0.151), (60, 0.196, 0.094)
    him_pts = [(0.0, 1.000, 1.000), (18.0, 0.487, 0.415), (24.0, 0.405, 0.326),
               (36.0, 0.307, 0.202), (48.0, 0.252, 0.151), (60.0, 0.196, 0.094)]
    him_intervals = []
    cum_rmst_e, cum_rmst_c = 0.0, 0.0
    him_rmst = {}
    for i in range(1, len(him_pts)):
        t0, se0, sc0 = him_pts[i - 1]
        t1, se1, sc1 = him_pts[i]
        dt = t1 - t0
        he = -math.log(se1 / se0) / dt
        hc = -math.log(sc1 / sc0) / dt
        # Piecewise exponential integral over [t0, t1]: S(t0) * (1 - exp(-h*dt)) / h
        int_e = se0 * (1.0 - math.exp(-he * dt)) / he
        int_c = sc0 * (1.0 - math.exp(-hc * dt)) / hc
        cum_rmst_e += int_e
        cum_rmst_c += int_c
        him_intervals.append({
            "interval_months": f"{int(t0)}-{int(t1)}",
            "s_exp_end": se1, "s_ctrl_end": sc1, "delta_s_pp": round((se1 - sc1) * 100.0, 1),
            "hazard_exp_per_mo": round(he, 4), "hazard_ctrl_per_mo": round(hc, 4),
            "interval_hr": round(he / hc, 3),
        })
        him_rmst[f"tau_{int(t1)}m"] = {
            "rmst_exp": round(cum_rmst_e, 2), "rmst_ctrl": round(cum_rmst_c, 2),
            "delta_rmst": round(cum_rmst_e - cum_rmst_c, 2),
        }

    # 3. Temporal Drift Audit (Early/Interim vs Mature/Final HR across 6 trials with dual readouts!)
    temporal_drift = [
        {"trial": "IMbrave050", "setting": "Adjuvant", "endpoint": "RFS", "early_hr": 0.72, "mature_hr": 0.90,
         "drift_ratio": round(0.90 / 0.72, 3), "direction": "Attenuated to Null"},
        {"trial": "LEAP-012", "setting": "TACE+IO", "endpoint": "OS", "early_hr": 0.80, "mature_hr": 0.98,
         "drift_ratio": round(0.98 / 0.80, 3), "direction": "Attenuated to Null (Terminated)"},
        {"trial": "COSMIC-312", "setting": "1L_Systemic", "endpoint": "OS", "early_hr": 0.90, "mature_hr": 0.99,
         "drift_ratio": round(0.99 / 0.90, 3), "direction": "Attenuated to Null"},
        {"trial": "IMbrave150", "setting": "1L_Systemic", "endpoint": "OS", "early_hr": 0.58, "mature_hr": 0.66,
         "drift_ratio": round(0.66 / 0.58, 3), "direction": "Mild Attenuation (Remained Positive)"},
        {"trial": "CARES-310", "setting": "1L_Systemic", "endpoint": "OS", "early_hr": 0.62, "mature_hr": 0.64,
         "drift_ratio": round(0.64 / 0.62, 3), "direction": "Stable Positive"},
        {"trial": "HIMALAYA (STRIDE)", "setting": "1L_Systemic", "endpoint": "OS", "early_hr": 0.78, "mature_hr": 0.76,
         "drift_ratio": round(0.76 / 0.78, 3), "direction": "Strengthened Tail (5-yr OS)"},
    ]

    # ==========================================================================
    # MODULE 2D: VIRAL (HBV/HCV) vs NON-VIRAL (MASLD/ALD) ETIOLOGY INTERACTION
    # ==========================================================================
    etio_rows = []
    for rec in ETIOLOGY_SUBGROUPS:
        nv = rec["nonviral"]
        se_nv = se_from_ci(nv[1], nv[2], 95)
        if "viral" in rec:
            v_hr, v_lo, v_hi = rec["viral"]
            se_v = se_from_ci(v_lo, v_hi, 95)
            hbv_hr = hcv_hr = None
            se_hbv = se_hcv = None
        else:
            hbv = rec["hbv"]
            hcv = rec.get("hcv")
            se_hbv = se_from_ci(hbv[1], hbv[2], 95)
            hbv_hr = hbv[0]
            if hcv is not None:
                se_hcv = se_from_ci(hcv[1], hcv[2], 95)
                hcv_hr = hcv[0]
                # Inverse-variance pooled viral (HBV + HCV) within trial
                w1, w2 = 1.0 / (se_hbv ** 2), 1.0 / (se_hcv ** 2)
                log_v = (w1 * math.log(hbv_hr) + w2 * math.log(hcv_hr)) / (w1 + w2)
                se_v = math.sqrt(1.0 / (w1 + w2))
                v_hr = math.exp(log_v)
                v_lo, v_hi = std_ci95(v_hr, se_v)
            else:
                v_hr, v_lo, v_hi, se_v = hbv[0], hbv[1], hbv[2], se_hbv
                hcv_hr = se_hcv = None

        # Interaction ratio: RHR_viral_vs_nonviral = HR_viral / HR_nonviral (<1 favors viral!)
        # and RHR_nonviral_vs_viral = HR_nonviral / HR_viral (>1 indicates attenuation in non-viral!)
        rhr_v_nv = v_hr / nv[0]
        rhr_nv_v = nv[0] / v_hr
        se_int = math.sqrt(se_v ** 2 + se_nv ** 2)
        p_int = float(2.0 * (1.0 - stats.norm.cdf(abs(math.log(rhr_v_nv)) / se_int)))
        etio_rows.append({
            "trial": rec["trial"], "setting": rec["setting"], "mech": rec["mech"], "endpoint": rec["endpoint"],
            "hbv_hr": hbv_hr, "hbv_se": round(se_hbv, 5) if se_hbv else None,
            "hcv_hr": hcv_hr, "hcv_se": round(se_hcv, 5) if se_hcv else None,
            "viral_hr": round(v_hr, 3), "viral_lo95": round(v_lo, 3), "viral_hi95": round(v_hi, 3), "viral_se": round(se_v, 5),
            "nonviral_hr": nv[0], "nonviral_lo95": nv[1], "nonviral_hi95": nv[2], "nonviral_se": round(se_nv, 5),
            "rhr_viral_vs_nonviral": round(rhr_v_nv, 3),
            "rhr_nonviral_vs_viral": round(rhr_nv_v, 3),
            "se_log_int": round(se_int, 5), "p_interaction_trial": round(p_int, 4),
            "source_pmcid": rec["pmcid"],
        })
    df_etio = pd.DataFrame(etio_rows)
    df_etio_os = df_etio[df_etio["endpoint"] == "OS"]  # 8 IO OS RCTs (7 1L + 1 2L)
    df_etio_1l = df_etio[df_etio["setting"] == "1L_Systemic"]
    df_etio_non_ctla4 = df_etio_os[df_etio_os["mech"] != "Dual-IO (CTLA-4)"]  # 7 PD-(L)1 mono or +VEGF/TKI trials
    df_etio_tace = df_etio[df_etio["setting"] == "TACE+IO"]

    etio_summary = {
        "os_all_8_trials": {
            "k": int(len(df_etio_os)),
            "pooled_hbv_os": dersimonian_laird(np.log(df_etio_os["hbv_hr"].dropna()), df_etio_os["hbv_se"].dropna()),
            "pooled_hcv_os": dersimonian_laird(np.log(df_etio_os["hcv_hr"].dropna()), df_etio_os["hcv_se"].dropna()),
            "pooled_viral_os": dersimonian_laird(np.log(df_etio_os["viral_hr"]), df_etio_os["viral_se"]),
            "pooled_nonviral_os": dersimonian_laird(np.log(df_etio_os["nonviral_hr"]), df_etio_os["nonviral_se"]),
            "pooled_rhr_viral_vs_nonviral": dersimonian_laird(np.log(df_etio_os["rhr_viral_vs_nonviral"]), df_etio_os["se_log_int"]),
            "pooled_rhr_nonviral_vs_viral": dersimonian_laird(np.log(df_etio_os["rhr_nonviral_vs_viral"]), df_etio_os["se_log_int"]),
        },
        "os_1l_7_trials": {
            "k": int(len(df_etio_1l)),
            "pooled_viral_os": dersimonian_laird(np.log(df_etio_1l["viral_hr"]), df_etio_1l["viral_se"]),
            "pooled_nonviral_os": dersimonian_laird(np.log(df_etio_1l["nonviral_hr"]), df_etio_1l["nonviral_se"]),
            "pooled_rhr_viral_vs_nonviral": dersimonian_laird(np.log(df_etio_1l["rhr_viral_vs_nonviral"]), df_etio_1l["se_log_int"]),
        },
        "os_pd1_pdl1_without_ctla4_7_trials": {
            "k": int(len(df_etio_non_ctla4)),
            "pooled_viral_os": dersimonian_laird(np.log(df_etio_non_ctla4["viral_hr"]), df_etio_non_ctla4["viral_se"]),
            "pooled_nonviral_os": dersimonian_laird(np.log(df_etio_non_ctla4["nonviral_hr"]), df_etio_non_ctla4["nonviral_se"]),
            "pooled_rhr_viral_vs_nonviral": dersimonian_laird(np.log(df_etio_non_ctla4["rhr_viral_vs_nonviral"]), df_etio_non_ctla4["se_log_int"]),
            "pooled_rhr_nonviral_vs_viral": dersimonian_laird(np.log(df_etio_non_ctla4["rhr_nonviral_vs_viral"]), df_etio_non_ctla4["se_log_int"]),
        },
        "tace_io_pfs_2_trials": {
            "k": int(len(df_etio_tace)),
            "pooled_viral_pfs": dersimonian_laird(np.log(df_etio_tace["viral_hr"]), df_etio_tace["viral_se"]),
            "pooled_nonviral_pfs": dersimonian_laird(np.log(df_etio_tace["nonviral_hr"]), df_etio_tace["nonviral_se"]),
            "pooled_rhr_viral_vs_nonviral": dersimonian_laird(np.log(df_etio_tace["rhr_viral_vs_nonviral"]), df_etio_tace["se_log_int"]),
        },
        "trials": etio_rows,
    }

    module2 = {
        "participant_flow_audit": {
            "total_randomized_results_trials": len(cat_rand_res),
            "mapped_exp_ctrl_trials": int(len(df_flow)),
            "mapped_landmark_trials": int(df_flow["is_landmark"].sum()),
            "with_any_nonadmin_n": int(df_flow["has_any_nonadmin"].sum()),
            "with_wd_n": int(df_flow["has_wd"].sum()),
            "with_ae_n": int(df_flow["has_ae"].sum()),
            "open_label_vs_blinded_withdrawal": {
                "ol_n": int(len(ol_wd)), "ol_median_pp": round(float(ol_wd.median()), 2), "ol_mean_pp": round(float(ol_wd.mean()), 2),
                "ol_iqr_pp": [round(float(ol_wd.quantile(0.25)), 2), round(float(ol_wd.quantile(0.75)), 2)],
                "bl_n": int(len(bl_wd)), "bl_median_pp": round(float(bl_wd.median()), 2), "bl_mean_pp": round(float(bl_wd.mean()), 2),
                "bl_iqr_pp": [round(float(bl_wd.quantile(0.25)), 2), round(float(bl_wd.quantile(0.75)), 2)],
                "mann_whitney_p": float(p_wd_mw), "welch_t_p": float(p_wd_t),
                "ol_ctrl_excess_n": ol_ctrl_excess, "ol_ctrl_excess_pct": round(100.0 * ol_ctrl_excess / len(ol_wd), 1),
                "bl_ctrl_excess_n": bl_ctrl_excess, "bl_ctrl_excess_pct": round(100.0 * bl_ctrl_excess / len(bl_wd), 1),
                "ctrl_excess_or": round(float(or_ctrl_wd), 2), "ctrl_excess_fisher_p": float(p_ctrl_wd_fisher),
            },
            "open_label_vs_blinded_ae": {
                "ol_n": int(len(ol_ae)), "ol_median_pp": round(float(ol_ae.median()), 2), "ol_mean_pp": round(float(ol_ae.mean()), 2),
                "bl_n": int(len(bl_ae)), "bl_median_pp": round(float(bl_ae.median()), 2), "bl_mean_pp": round(float(bl_ae.mean()), 2),
                "mann_whitney_p": float(p_ae_mw),
            },
            "open_label_vs_blinded_ltfu": {
                "ol_n": int(len(ol_lt)), "ol_median_pp": round(float(ol_lt.median()), 2),
                "bl_n": int(len(bl_lt)), "bl_median_pp": round(float(bl_lt.median()), 2),
                "mann_whitney_p": float(p_lt_mw),
            },
            "by_modality": flow_by_mod,
            "imbrave050_documented_as_crossover": {"n_crossed_over": 81, "n_as_arm": 334, "pct": round(100.0 * 81 / 334, 1)},
        },
        "tipping_point_tight_bounded": {
            "n_surrogate_positive_readouts": n_tp,
            "flipped_lam_2p0_n": n_flip2, "flipped_lam_2p0_pct": round(100.0 * n_flip2 / n_tp, 1),
            "flipped_lam_2p5_n": n_flip25, "flipped_lam_2p5_pct": round(100.0 * n_flip25 / n_tp, 1),
            "flipped_lam_3p0_n": n_flip3, "flipped_lam_3p0_pct": round(100.0 * n_flip3 / n_tp, 1),
            "os_confirmation_contrast": "mature_os_only",
            "excluded_immature_or_pending": ["IMbrave050", "EMERALD-1"],
            "excluded_not_surrogate_positive": ["LEAP-002"],
            "fragile_lam2p5_os_confirmed_n": fisher_mature["fragile_os_confirmed"],
            "fragile_lam2p5_total_n": fisher_mature["fragile_n"],
            "fragile_lam2p5_os_confirmed_pct": round(100.0 * fisher_mature["fragile_os_confirmed"] / max(fisher_mature["fragile_n"], 1), 1),
            "robust_lam2p5_os_confirmed_n": fisher_mature["robust_os_confirmed"],
            "robust_lam2p5_total_n": fisher_mature["robust_n"],
            "robust_lam2p5_os_confirmed_pct": round(100.0 * fisher_mature["robust_os_confirmed"] / max(fisher_mature["robust_n"], 1), 1),
            "fragile_vs_robust_os_fisher_p": fisher_mature["fisher_p"],
            "fragile_vs_robust_os_fisher_p_including_immature": fisher_all["fisher_p"],
            "model": "exponential mixture bound; not a risk-set re-estimation",
            "trials": tp_rows,
        },
        "early_crossing_nph": {
            "checkmate_9dw": {
                "os_overall_hr": 0.79, "os_early_0_6m_hr": 1.65, "os_early_ci": [1.12, 2.43],
                "os_late_gt6m_hr": 0.61, "os_late_ci": [0.48, 0.77],
                "nph_early_to_late_ratio": round(nph_ratio_cm, 2),
                "nph_ratio_ci": [round(math.exp(math.log(nph_ratio_cm) - 1.96 * se_nph_cm), 2),
                                 round(math.exp(math.log(nph_ratio_cm) + 1.96 * se_nph_cm), 2)],
                "nph_interaction_p": p_nph_cm,
                "treatment_related_deaths_exp": 12, "treatment_related_deaths_ctrl": 3,
                "predicted_6m_surv_exp_pct": round(s_e_6 * 100.0, 1),
                "predicted_6m_surv_ctrl_pct": round(s_c_6 * 100.0, 1),
                "predicted_6m_surv_deficit_pp": round((s_e_6 - s_c_6) * 100.0, 1),
                "predicted_crossing_time_months": round(t_cross_exact, 1),
                "predicted_crossing_time_boot_ci": [round(float(np.percentile(t_cross_boot, 2.5)), 1),
                                                    round(float(np.percentile(t_cross_boot, 97.5)), 1)],
                "bootstrap_draws": n_boot_draw,
                "bootstrap_retained": len(t_cross_boot),
                "bootstrap_infeasible": n_infeasible,
                "interval_hr_24_to_36m": round(hr_24_36, 3),
                "calibrated_24m_exp_vs_ctrl_pct": [round(cm9dw_surv(24.0, True) * 100.0, 1), round(cm9dw_surv(24.0, False) * 100.0, 1)],
                "calibrated_36m_exp_vs_ctrl_pct": [round(cm9dw_surv(36.0, True) * 100.0, 1), round(cm9dw_surv(36.0, False) * 100.0, 1)],
                "piecewise_rmst": cm_rmst,
            },
            "himalaya_stride": {
                "pfs_hr": 0.90, "os_primary_hr": 0.78, "os_5yr_hr": 0.76,
                "intervals": him_intervals,
                "piecewise_rmst": him_rmst,
            },
            "temporal_drift": temporal_drift,
        },
        "etiology_viral_vs_nonviral": etio_summary,
    }
    print(f"Module 2 done: OL vs Blinded WD median={ol_wd.median():+.2f} vs {bl_wd.median():+.2f} pp (p={p_wd_mw:.4g}) | "
          f"TP fragile(<=2.5)={n_flip25}/{n_tp} (mature OS conf {fisher_mature['fragile_os_confirmed']}/{fisher_mature['fragile_n']} vs {fisher_mature['robust_os_confirmed']}/{fisher_mature['robust_n']}, p={p_frag_os:.4g}) | "
          f"Etiology OS RHR(viral/nonviral)={etio_summary['os_all_8_trials']['pooled_rhr_viral_vs_nonviral']['est']} (p={etio_summary['os_all_8_trials']['pooled_rhr_viral_vs_nonviral']['p']:.4g})")

    # ==========================================================================
    # MODULE 3: US FDA vs EU EMA REGULATORY DIVERGENCE & ESMO-MCBS v2.0 AUDIT
    # ==========================================================================
    def parse_my(s: str):
        if not s:
            return None
        months = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
                  "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12}
        # Match last month+year (e.g. EC decision date for EMA; FDA approval date for FDA)
        ms = re.findall(r"(january|february|march|april|may|june|july|august|september|october|november|december)\s+(20\d{2}|19\d{2})", s.lower())
        if not ms:
            return None
        mo, yr = months[ms[-1][0]], int(ms[-1][1])
        return datetime(yr, mo, 15)

    hcc_esmo = [e for e in esmo_recs if "hepatocell" in str(e.get("tumourSubType", "")).lower()]
    other_ph3_esmo = [e for e in esmo_recs if "hepatocell" not in str(e.get("tumourSubType", "")).lower() and str(e.get("phase", "")).lower().startswith("phase iii")]

    def is_substantial(e):
        nc = str(e.get("finalNonCurativeScoreV2") or "").strip()
        cu = str(e.get("finalCurativeScoreV2") or "").strip()
        return nc in ("4", "5") or cu == "A"

    esmo_rows = []
    lags_days = []
    for e in hcc_esmo:
        fda_str = str(e.get("fdaApproval") or "").strip()
        ema_str = str(e.get("emaApproval") or "").strip()
        fda_dt = parse_my(fda_str)
        # For EMA, extract EC decision/approval date when present, else CHMP date
        ema_ec_m = re.search(r"EC\s+(?:decision|approval)\s+[A-Za-z]+\s+\d{4}", ema_str, re.I)
        ema_dt = parse_my(ema_ec_m.group(0)) if ema_ec_m else parse_my(ema_str)
        # Exclude SHARP updated EPAR 2017 from lag calculation (initial EMA approval Oct 2007 vs FDA Nov 2007)
        lag_d = None
        if fda_dt and ema_dt and e.get("trialName") != "SHARP":
            lag_d = (ema_dt - fda_dt).days
            lags_days.append((e.get("trialName"), lag_d))
        esmo_rows.append({
            "scorecard_id": e.get("scorecardId"),
            "trial": e.get("trialName"),
            "nct": e.get("nct"),
            "agent": f"{e.get('testedAgent') or ''}{(' + ' + e['combinedAgents']) if e.get('combinedAgents') else ''}",
            "control": e.get("controlArm"),
            "phase": e.get("phase"),
            "evaluated_outcome": e.get("evaluatedOutcome"),
            "forms_v2": ", ".join(e.get("formsV2") or []),
            "score_v2": str(e.get("finalNonCurativeScoreV2") or ""),
            "curative_score_v2": str(e.get("finalCurativeScoreV2") or ""),
            "substantial_benefit": is_substantial(e),
            "fda_approval": fda_str or "None",
            "ema_approval": ema_str or "None",
            "ema_minus_fda_days": lag_d,
        })
    df_esmo_hcc = pd.DataFrame(esmo_rows)
    hcc_scb_n = int(df_esmo_hcc["substantial_benefit"].sum())
    hcc_ph3_esmo = df_esmo_hcc[df_esmo_hcc["phase"] == "Phase III"]
    hcc_ph3_scb_n = int(hcc_ph3_esmo["substantial_benefit"].sum())
    oth_ph3_scb_n = sum(1 for e in other_ph3_esmo if is_substantial(e))
    or_hcc_vs_oth, p_hcc_vs_oth = stats.fisher_exact([
        [hcc_ph3_scb_n, len(hcc_ph3_esmo) - hcc_ph3_scb_n],
        [oth_ph3_scb_n, len(other_ph3_esmo) - oth_ph3_scb_n],
    ])

    # EMA EPAR HCC medicine summary (12 raw hits: 11 therapeutic HCC records + 1 diagnostic MRI withdrawn Teslascan)
    ema_hcc_raw = [r for r in ema_recs if "hepatocellular" in json.dumps(r).lower()]
    ema_hcc_ther = [r for r in ema_hcc_raw if str(r.get("medicine_status")) == "Authorised"]
    ema_hcc_substances = sorted({str(r.get("active_substance", "")).lower() for r in ema_hcc_ther})

    # Structured US FDA vs EU EMA regulatory matrix across ALL 14 HCC regulatory milestones (2007-2025)
    reg_milestones = [
        ("Sorafenib (1L)", "SHARP", "OS", "Regular (Nov 2007)", "Authorised (Oct 2007)", "Concordant", "ESMO-MCBS 3"),
        ("Regorafenib (2L)", "RESORCE", "OS", "Regular (Apr 2017)", "Authorised (Aug 2017)", "Concordant (+122d EMA lag)", "ESMO-MCBS 3"),
        ("Nivolumab mono (2L)", "CheckMate 040 -> 459", "ORR (AA) -> OS failed", "AA (Sep 2017) -> Withdrawn (Jul 2021)", "Never approved", "Discordant (FDA AA withdrawn)", "Not scored"),
        ("Lenvatinib (1L)", "REFLECT", "OS NI (PFS mRECIST)", "Regular NI (Aug 2018)", "Authorised NI (Aug 2018)", "Concordant (0d lag)", "ESMO-MCBS NEB"),
        ("Pembrolizumab (2L)", "KEYNOTE-224 -> 240 -> 394", "ORR (AA) -> OS HBV+", "AA (Nov 2018) -> Converted HBV+ Only", "Never approved", "Discordant (FDA-only)", "ESMO-MCBS 2"),
        ("Cabozantinib (2L)", "CELESTIAL", "OS", "Regular (Jan 2019)", "Authorised (Nov 2018)", "Concordant (-61d EMA lead)", "ESMO-MCBS 3"),
        ("Ramucirumab (2L AFP>=400)", "REACH-2", "OS", "Regular (May 2019)", "Authorised (Aug 2019)", "Concordant (+92d EMA lag)", "ESMO-MCBS 1"),
        ("Nivolumab + Ipilimumab (2L)", "CheckMate 040 C4", "ORR (AA)", "AA (Mar 2020) -> Replaced by 1L (2025)", "Never approved in 2L", "Discordant (FDA AA only)", "ESMO-MCBS 3"),
        ("Atezolizumab + Bevacizumab (1L)", "IMbrave150", "OS + PFS", "Regular (May 2020)", "Authorised (Feb 2021)", "Concordant (+276d EMA lag)", "ESMO-MCBS 5"),
        ("Durvalumab + Tremelimumab (1L)", "HIMALAYA (STRIDE)", "OS", "Regular (Oct 2022)", "Authorised (Apr 2023)", "Concordant (+182d EMA lag)", "ESMO-MCBS 5 / A"),
        ("Durvalumab mono (1L)", "HIMALAYA (Durva)", "OS NI", "Not approved", "Authorised (Dec 2023)", "Discordant (EMA-only)", "ESMO-MCBS 4"),
        ("Nivolumab + Ipilimumab (1L)", "CheckMate 9DW", "OS (early-crossing)", "Regular (Apr 2025)", "Authorised (Mar 2025)", "Concordant (-31d EMA lead)", "ESMO-MCBS 3"),
        ("Adjuvant IO (Atezo+Bev / Pembro)", "IMbrave050 / KEYNOTE-937", "RFS (attenuated/null)", "Not approved (0/2)", "Not approved (0/2)", "Concordant Non-Approval", "Not scored"),
        ("Locoregional TACE+IO", "EMERALD-1 / LEAP-012", "PFS+ / OS NS or Null", "Not approved (0/2)", "Not approved (0/2)", "Concordant Non-Approval", "Not scored"),
    ]
    n_fda_approved = sum(1 for x in reg_milestones if any(k in x[3] for k in ("Regular", "AA")))
    n_ema_approved = sum(1 for x in reg_milestones if "Authorised" in x[4])
    n_fda_aa = 3  # Nivo mono 2L, Pembro 2L, Nivo+Ipi 2L
    n_ema_aa_surr_only = 0  # EMA granted zero single-arm ORR accelerated approvals in HCC

    module3 = {
        "esmo_mcbs_v2": {
            "total_solid_tumour_scorecards": len(esmo_recs),
            "hcc_scorecards_total": len(df_esmo_hcc),
            "hcc_phase3_scorecards": len(hcc_ph3_esmo),
            "hcc_substantial_benefit_all_n": hcc_scb_n,
            "hcc_substantial_benefit_all_pct": round(100.0 * hcc_scb_n / len(df_esmo_hcc), 1),
            "hcc_phase3_substantial_benefit_n": hcc_ph3_scb_n,
            "hcc_phase3_substantial_benefit_pct": round(100.0 * hcc_ph3_scb_n / len(hcc_ph3_esmo), 1),
            "non_hcc_phase3_scorecards": len(other_ph3_esmo),
            "non_hcc_phase3_substantial_benefit_n": oth_ph3_scb_n,
            "non_hcc_phase3_substantial_benefit_pct": round(100.0 * oth_ph3_scb_n / len(other_ph3_esmo), 1),
            "hcc_vs_non_hcc_scb_or": round(float(or_hcc_vs_oth), 2),
            "hcc_vs_non_hcc_scb_fisher_p": float(p_hcc_vs_oth),
            "hcc_os_evaluated_n": int((df_esmo_hcc["evaluated_outcome"] == "OS").sum()),
            "hcc_orr_evaluated_n": int((df_esmo_hcc["evaluated_outcome"] == "ORR").sum()),
            "hcc_pfs_evaluated_n": int((df_esmo_hcc["evaluated_outcome"] == "PFS").sum()),
            "shared_fda_ema_lag_n": len(lags_days),
            "median_ema_minus_fda_days": round(float(np.median([x[1] for x in lags_days])), 1),
            "iqr_ema_minus_fda_days": [round(float(np.percentile([x[1] for x in lags_days], 25)), 1),
                                       round(float(np.percentile([x[1] for x in lags_days], 75)), 1)],
            "scorecards": esmo_rows,
        },
        "ema_epar_hcc": {
            "total_ema_records": len(ema_recs),
            "hcc_raw_records": len(ema_hcc_raw),
            "hcc_authorised_therapeutic_records": len(ema_hcc_ther),
            "hcc_unique_active_substances_n": len(ema_hcc_substances),
            "hcc_active_substances": ema_hcc_substances,
            "pembrolizumab_ema_hcc_authorised": False,
            "durvalumab_mono_ema_hcc_authorised": True,
        },
        "openfda_hcc": {
            "queried_agents": len(drugsfda),
            "agents_with_fda_apps": sum(1 for v in drugsfda.values() if v),
            "agents_with_hcc_label_indication": sum(1 for ag, v in labels.items() if any("hepatocellular" in json.dumps(x).lower() for x in v)),
            "fda_accelerated_approvals_hcc": n_fda_aa,
            "fda_aa_withdrawn_n": 1,
            "fda_aa_restricted_conversion_n": 1,
            "fda_aa_replaced_by_1l_os_n": 1,
            "ema_single_arm_surrogate_approvals_hcc": n_ema_aa_surr_only,
        },
        "regulatory_milestones": [
            {"regimen": r[0], "trial": r[1], "basis": r[2], "fda": r[3], "ema": r[4], "alignment": r[5], "esmo": r[6]}
            for r in reg_milestones
        ],
    }
    print(f"Module 3 done: ESMO HCC Ph3 SCB={hcc_ph3_scb_n}/{len(hcc_ph3_esmo)} ({module3['esmo_mcbs_v2']['hcc_phase3_substantial_benefit_pct']}%) "
          f"vs non-HCC Ph3 {oth_ph3_scb_n}/{len(other_ph3_esmo)} ({module3['esmo_mcbs_v2']['non_hcc_phase3_substantial_benefit_pct']}%) | "
          f"Median EMA-FDA lag={module3['esmo_mcbs_v2']['median_ema_minus_fda_days']} days")

    # ==========================================================================
    # FREEZE MASTER JSON + ALL MAIN & SUPPLEMENTARY CSV TABLES
    # ==========================================================================
    master = {
        "topic_id": "H02",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": 20261211,
        "cohort_architecture": cohort_summary,
        "module1_surrogacy_and_mrecist": module1,
        "module2_censoring_nph_etiology": module2,
        "module3_regulatory_fda_ema_esmo": module3,
    }
    (RES / "master_results.json").write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    # Save analytic CSVs in 03_results
    df_lm.to_csv(RES / "landmark_20_hcc_rcts.csv", index=False)
    df_all_paired.to_csv(RES / "all_paired_hr_hcc_rcts.csv", index=False)
    df_flow.to_csv(RES / "ctgov_phase3_hcc_flow_mapped.csv", index=False)
    df_tp.to_csv(RES / "tipping_point_hcc_trials.csv", index=False)
    df_etio.to_csv(RES / "etiology_viral_vs_nonviral.csv", index=False)
    df_esmo_hcc.to_csv(RES / "esmo_mcbs_hcc_scorecards.csv", index=False)

    # Save publication-ready main & supplementary tables in 05_tables
    # Table 1: Setting-stratified overview of 20 core readout + 2 protocol-audit HCC RCTs
    df_lm[["trial", "nct", "setting", "drug_class", "masking", "ctgov_enrollment", "itt_n",
           "surr_hr", "surr_lo95", "surr_hi95", "os_hr", "os_lo95", "os_hi95", "rhr", "fda_status", "ema_status"]].to_csv(
        TAB / "Table1_Landmark_20_HCC_RCTs.csv", index=False
    )
    # Table 2: Setting-stratified surrogacy (R^2, STE, RHR, OS confirmation) + mRECIST vs RECIST 1.1
    t2_rows = []
    for k in ("landmark_all_19", "setting_Adjuvant", "setting_TACE_IO", "setting_1L_Systemic",
              "setting_2L_Systemic", "class_IO_based_advanced", "class_TKI_VEGFR_advanced",
              "registry_expanded_all", "registry_expanded_no_cik_outlier"):
        b = m1_blocks[k]
        reg = b["surrogacy_ivw"] or {}
        r_all = b["pooled_rhr_all"] or {}
        r_pos = b["pooled_rhr_surr_pos"] or {}
        t2_rows.append({
            "Stratum": b["label"], "Trials_k": b["n_trials"], "ITT_N": b["total_itt_n"],
            "Surr_Pos_n": b["n_surr_pos"], "OS_Confirmed_n": b["n_os_confirmed_among_surr_pos"],
            "OS_Confirmed_pct": b["os_confirmed_pct"],
            "RHR_All": r_all.get("est"), "RHR_All_CI": f"{r_all.get('ci_lo')}-{r_all.get('ci_hi')}" if r_all else "NA",
            "RHR_SurrPos": r_pos.get("est"), "RHR_SurrPos_CI": f"{r_pos.get('ci_lo')}-{r_pos.get('ci_hi')}" if r_pos else "NA",
            "Weighted_R2": reg.get("weighted_r2"), "R2_CI": f"{reg.get('weighted_r2_ci_lo')}-{reg.get('weighted_r2_ci_hi')}" if reg.get("weighted_r2_ci_lo") is not None else "NA",
            "Predictive_Q2": reg.get("predictive_q2_loo"),
            "Beta": reg.get("beta"), "Beta_t_CI": f"{reg.get('beta_ci_lo')}-{reg.get('beta_ci_hi')}" if reg.get("beta") is not None else "NA",
            "Beta_EIV": reg.get("beta_eiv"),
            "STE_HR": reg.get("ste_hr") if reg.get("ste_hr") is not None else "Not achievable",
        })
    pd.DataFrame(t2_rows).to_csv(TAB / "Table2_Surrogacy_and_Attenuation_By_Setting.csv", index=False)

    # Table 3: Censoring, Tipping-Point Fragility, Early-Crossing NPH & Transatlantic Regulatory Audit
    df_tp[["trial", "setting", "masking", "surr_hr", "surr_hi95", "ae_wd_excess_pct", "tight_bound_pct",
           "lambda_star_tight", "lambda_star_halfcap", "os_outcome"]].to_csv(
        TAB / "Table3_TippingPoint_Fragility_and_OS_Translation.csv", index=False
    )

    # Supplementary Tables S1-S8
    df_mrec_pfs.to_csv(TAB / "TableS1_mRECIST_vs_RECIST11_PFS.csv", index=False)
    df_mrec_orr.to_csv(TAB / "TableS2_mRECIST_vs_RECIST11_ORR.csv", index=False)
    df_flow.to_csv(TAB / "TableS3_CTGov_Phase3_HCC_ParticipantFlow_Dropouts.csv", index=False)
    pd.DataFrame(rho_sens).T.to_csv(TAB / "TableS4_Correlation_Rho_Sensitivity.csv")
    df_all_paired[["nct", "trial", "setting", "drug_class", "masking", "itt_n", "surr_hr", "os_hr", "rhr", "source_tier"]].to_csv(
        TAB / "TableS5_Expanded_All_Era_Paired_HR_Trials.csv", index=False
    )
    pd.DataFrame(him_intervals).to_csv(TAB / "TableS6_HIMALAYA_Piecewise_NPH_Intervals.csv", index=False)
    df_etio.to_csv(TAB / "TableS7_Etiology_Viral_vs_NonViral_Subgroups.csv", index=False)
    pd.DataFrame(module3["regulatory_milestones"]).to_csv(TAB / "TableS8_FDA_vs_EMA_ESMO_Regulatory_Matrix.csv", index=False)

    print("=== ALL STAGE 1 QUANTITATIVE ANALYSES FROZEN SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
