#!/usr/bin/env Rscript
# ==============================================================================
# Phase III HCC Surrogate & Censoring Audit — Independent R 4.5.3 Verification Script
# ==============================================================================
# Independently recomputes ALL pooled REML-Hartung-Knapp (knha) / Modified-HKSJ /
# DerSimonian-Laird meta-analyses, WLS/IVW/EIV/Q2/STE surrogacy regressions,
# Welch contrasts, participant-flow tests, unit-consistent tipping-point stress
# bounds (uniroot), CheckMate 9DW / HIMALAYA piecewise-exponential NPH & RMST,
# viral vs non-viral etiology synthesis, and ESMO-MCBS Fisher tests.
#
# CRITICAL: Exports full double precision via jsonlite::write_json(..., digits = NA)!
# ==============================================================================

suppressPackageStartupMessages({
  library(jsonlite)
  library(stats)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) >= 1 && nzchar(args[1])) {
  res_dir <- args[1]
} else {
  all_args <- commandArgs(trailingOnly = FALSE)
  script_path <- gsub("~\\+~", " ", sub("^--file=", "", all_args[grep("^--file=", all_args)]))
  code_dir <- dirname(normalizePath(script_path))
  repo_res <- file.path(dirname(code_dir), "results")
  if (dir.exists(repo_res)) {
    res_dir <- normalizePath(repo_res)
  } else {
    root_dir <- normalizePath(file.path(code_dir, "..", ".."))
    res_dir  <- file.path(root_dir, "_WORK", "03_results")
  }
}

Z975 <- qnorm(0.975)

# --- Exact REML tau^2 + Hartung-Knapp (knha) + Modified-HKSJ + DL ---
reml_tau2 <- function(y, v) {
  if (length(y) < 2) return(0.0)
  nll <- function(t2) {
    vi <- v + t2
    w <- 1.0 / vi
    sw <- sum(w)
    mu <- sum(w * y) / sw
    0.5 * (sum(log(vi)) + log(sw) + sum(w * (y - mu)^2))
  }
  tmax <- max(2.0, var(y) * 10.0)
  opt <- optimize(nll, interval = c(0.0, tmax), tol = 1e-13)
  if (nll(0.0) <= opt$objective) 0.0 else opt$minimum
}

meta_reml_hk <- function(y, se) {
  keep <- is.finite(y) & is.finite(se) & se > 0
  y <- y[keep]; se <- se[keep]
  k <- length(y)
  if (k == 0) return(NULL)
  if (k == 1) {
    est <- y[1]; s <- se[1]
    p <- 2.0 * (1.0 - pnorm(abs(est) / s))
    return(list(
      k = 1L, df = NA, est_log = est, se_log_hk = s, est = exp(est),
      ci_lo_hk = exp(est - Z975 * s), ci_hi_hk = exp(est + Z975 * s), p_hk = p,
      se_log_mkh = s, ci_lo_mkh = exp(est - Z975 * s), ci_hi_mkh = exp(est + Z975 * s), p_mkh = p,
      dl_est = exp(est), dl_ci_lo = exp(est - Z975 * s), dl_ci_hi = exp(est + Z975 * s), dl_p = p,
      I2 = 0.0, Q = 0.0, tau2_reml = 0.0, tau2_dl = 0.0, q_hk_scale = 1.0
    ))
  }
  v <- se^2
  w_fe <- 1.0 / v
  y_fe <- sum(w_fe * y) / sum(w_fe)
  Q <- sum(w_fe * (y - y_fe)^2)
  df <- k - 1
  C_val <- sum(w_fe) - sum(w_fe^2) / sum(w_fe)
  tau2_dl <- max(0.0, (Q - df) / C_val)
  w_dl <- 1.0 / (v + tau2_dl)
  y_dl <- sum(w_dl * y) / sum(w_dl)
  se_dl <- sqrt(1.0 / sum(w_dl))
  p_dl <- 2.0 * (1.0 - pnorm(abs(y_dl) / se_dl))
  I2 <- if (Q > 0) max(0.0, (Q - df) / Q * 100.0) else 0.0

  t2 <- reml_tau2(y, v)
  w_re <- 1.0 / (v + t2)
  sw_re <- sum(w_re)
  y_re <- sum(w_re * y) / sw_re
  q_hk_scale <- sum(w_re * (y - y_re)^2) / df
  se_hk <- sqrt(max(q_hk_scale / sw_re, 0.0))
  se_mkh <- sqrt(max(1.0, q_hk_scale) / sw_re)
  t_crit <- qt(0.975, df = df)
  p_hk <- if (se_hk > 0) 2.0 * (1.0 - pt(abs(y_re) / se_hk, df = df)) else 1.0
  p_mkh <- if (se_mkh > 0) 2.0 * (1.0 - pt(abs(y_re) / se_mkh, df = df)) else 1.0

  list(
    k = as.integer(k), df = as.integer(df),
    est_log = y_re, se_log_hk = se_hk, est = exp(y_re),
    ci_lo_hk = exp(y_re - t_crit * se_hk), ci_hi_hk = exp(y_re + t_crit * se_hk), p_hk = p_hk,
    se_log_mkh = se_mkh,
    ci_lo_mkh = exp(y_re - t_crit * se_mkh), ci_hi_mkh = exp(y_re + t_crit * se_mkh), p_mkh = p_mkh,
    dl_est = exp(y_dl), dl_ci_lo = exp(y_dl - Z975 * se_dl), dl_ci_hi = exp(y_dl + Z975 * se_dl), dl_p = p_dl,
    I2 = I2, Q = Q, tau2_reml = t2, tau2_dl = tau2_dl, q_hk_scale = q_hk_scale
  )
}

reml_metareg <- function(y, se, X, col_names) {
  v <- se^2
  n <- nrow(X); p <- ncol(X); df <- n - p
  nll <- function(t2) {
    vi <- v + t2
    w <- 1.0 / vi
    XtW <- t(X) * rep(w, each = p)
    XtWX <- XtW %*% X
    beta <- solve(XtWX, XtW %*% y)
    r <- as.numeric(y - X %*% beta)
    ld <- as.numeric(determinant(XtWX, logarithm = TRUE)$modulus)
    0.5 * (sum(log(vi)) + ld + sum(w * r^2))
  }
  tmax <- max(2.0, var(y) * 10.0)
  opt <- optimize(nll, interval = c(0.0, tmax), tol = 1e-13)
  t2 <- if (nll(0.0) <= opt$objective) 0.0 else opt$minimum
  w <- 1.0 / (v + t2)
  XtW <- t(X) * rep(w, each = p)
  XtWX_inv <- solve(XtW %*% X)
  beta <- as.numeric(XtWX_inv %*% (XtW %*% y))
  r <- as.numeric(y - X %*% beta)
  q_hk <- sum(w * r^2) / df
  se_hk <- sqrt(pmax(diag(XtWX_inv) * q_hk, 0.0))
  se_mkh <- sqrt(pmax(diag(XtWX_inv) * max(1.0, q_hk), 0.0))
  t_crit <- qt(0.975, df = df)
  coefs <- list()
  for (idx in seq_len(p)) {
    b <- beta[idx]; sh <- se_hk[idx]; smk <- se_mkh[idx]
    ph <- if (sh > 0) 2.0 * (1.0 - pt(abs(b) / sh, df = df)) else 1.0
    pm <- if (smk > 0) 2.0 * (1.0 - pt(abs(b) / smk, df = df)) else 1.0
    coefs[[col_names[idx]]] <- list(
      beta = b, ratio = exp(b),
      se_hk = sh, ci_lo_hk = exp(b - t_crit * sh), ci_hi_hk = exp(b + t_crit * sh), p_hk = ph,
      se_mkh = smk, ci_lo_mkh = exp(b - t_crit * smk), ci_hi_mkh = exp(b + t_crit * smk), p_mkh = pm
    )
  }
  list(k = as.integer(n), p = as.integer(p), df = as.integer(df), tau2_reml = t2, q_hk_scale = q_hk, coefs = coefs)
}

welch_contrast <- function(ea, sa, ka, eb, sb, kb) {
  diff <- ea - eb
  se <- sqrt(sa^2 + sb^2)
  den <- (sa^4) / max(ka - 1, 1) + (sb^4) / max(kb - 1, 1)
  df <- ((sa^2 + sb^2)^2) / den
  p <- 2.0 * (1.0 - pt(abs(diff) / se, df = df))
  list(diff_log = diff, se_log = se, df = df, p = p, ratio = exp(diff))
}

wls_surrogacy <- function(log_s, log_o, w, se_x) {
  n <- length(log_s)
  if (n < 3) return(NULL)
  fit <- lm(log_o ~ log_s, weights = w)
  cf <- coef(summary(fit))
  alpha <- unname(coef(fit)[1]); beta <- unname(coef(fit)[2])
  se_a <- cf[1, 2]; se_b <- cf[2, 2]; p_b <- cf[2, 4]
  df_t <- max(n - 2, 1)
  t_crit <- qt(0.975, df = df_t)
  sw <- sum(w)
  xb <- sum(w * log_s) / sw; yb <- sum(w * log_o) / sw
  ss_tot <- sum(w * (log_o - yb)^2)
  y_hat <- alpha + beta * log_s
  ss_res <- sum(w * (log_o - y_hat)^2)
  r2 <- max(0.0, 1.0 - ss_res / ss_tot)
  var_x_obs <- sum(w * (log_s - xb)^2) / sw
  var_u <- sum(w * se_x^2) / sw
  rel <- if (var_x_obs > var_u + 1e-8) (var_x_obs - var_u) / var_x_obs else NA_real_
  beta_eiv <- if (!is.na(rel)) beta / rel else NA_real_
  beta_eiv_corr <- NULL
  if (!is.na(rel)) {
    cov_xy_obs <- sum(w * (log_s - xb) * (log_o - yb)) / sw
    se_y_est <- 1.0 / sqrt(w)
    cov_uv_unit <- sum(w * se_x * se_y_est) / sw
    beta_eiv_corr <- list(
      rho_0p0 = (cov_xy_obs - 0.0 * cov_uv_unit) / (var_x_obs - var_u),
      rho_0p3 = (cov_xy_obs - 0.3 * cov_uv_unit) / (var_x_obs - var_u),
      rho_0p5 = (cov_xy_obs - 0.5 * cov_uv_unit) / (var_x_obs - var_u),
      rho_0p7 = (cov_xy_obs - 0.7 * cov_uv_unit) / (var_x_obs - var_u)
    )
  }

  # Burzykowski-Buyse STE
  w_norm <- w / mean(w)
  sigma2_res <- sum(w_norm * (log_o - y_hat)^2) / df_t
  V <- vcov(fit)
  ste_hr <- NA_real_
  if (beta > 0 && n >= 4) {
    grid <- seq(0.0, -2.5, length.out = 25001)
    for (x0 in grid) {
      vvec <- c(1.0, x0)
      pred <- alpha + beta * x0
      pvar <- as.numeric(t(vvec) %*% V %*% vvec) + sigma2_res
      if (pred + t_crit * sqrt(max(pvar, 0.0)) < 0.0) {
        ste_hr <- exp(x0)
        break
      }
    }
  }

  # LOO predictive Q^2
  loo_pred <- numeric(n)
  for (i in seq_len(n)) {
    fi <- lm(log_o[-i] ~ log_s[-i], weights = w[-i])
    loo_pred[i] <- unname(coef(fi)[1] + coef(fi)[2] * log_s[i])
  }
  q2 <- 1.0 - sum(w * (log_o - loo_pred)^2) / ss_tot

  list(
    n = as.integer(n), df = as.integer(df_t),
    alpha = alpha, beta = beta,
    beta_ci_lo = beta - t_crit * se_b, beta_ci_hi = beta + t_crit * se_b,
    beta_p = p_b, measurement_reliability = rel, beta_eiv = beta_eiv,
    beta_eiv_corr = beta_eiv_corr,
    weighted_r2 = r2, predictive_q2_loo = q2, ste_hr = ste_hr
  )
}

tipping_point_r <- function(hr, se, f_pct, c_var = 0.25) {
  if (is.na(f_pct) || !is.finite(f_pct)) return(NA_real_)
  f <- max(0.0, min(f_pct / 100.0, 0.45))
  fn <- function(lam) {
    mult <- 1.0 + f * (lam - 1.0)
    log_hr_a <- log(hr) + log(max(mult, 1e-12))
    se_a <- se * sqrt(1.0 + c_var * f * (lam - 1.0)^2 / max(mult, 1.0))
    log_hr_a + Z975 * se_a
  }
  if (f < 1e-12 || fn(50.0) < 0.0) return(NA_real_)
  uniroot(fn, interval = c(1.0, 50.0), tol = 1e-12)$root
}

# --- LOAD FULL-PRECISION DATASETS ---
df_all <- read.csv(file.path(res_dir, "all_28_paired_fullprec.csv"), stringsAsFactors = FALSE)
df_lm  <- df_all[df_all$source_tier == "Landmark Core", ]
df_mrec_pfs <- read.csv(file.path(res_dir, "mrecist_pfs_fullprec.csv"), stringsAsFactors = FALSE)
df_mrec_orr <- read.csv(file.path(res_dir, "mrecist_orr_fullprec.csv"), stringsAsFactors = FALSE)
df_flow <- read.csv(file.path(res_dir, "participant_flow_fullprec.csv"), stringsAsFactors = FALSE)
df_tp   <- read.csv(file.path(res_dir, "tipping_point_fullprec.csv"), stringsAsFactors = FALSE)
df_etio <- read.csv(file.path(res_dir, "etiology_fullprec.csv"), stringsAsFactors = FALSE)
df_lags <- read.csv(file.path(res_dir, "regulatory_lags_exact.csv"), stringsAsFactors = FALSE)

# Normalize booleans read from CSV
to_bool <- function(v) tolower(as.character(v)) == "true"
df_all$surr_sig_pos <- to_bool(df_all$surr_sig_pos)
df_lm$surr_sig_pos  <- to_bool(df_lm$surr_sig_pos)
df_flow$has_wd      <- to_bool(df_flow$has_wd)
df_flow$has_ae      <- to_bool(df_flow$has_ae)
df_flow$has_ltfu    <- to_bool(df_flow$has_ltfu)

run_block_r <- function(sub) {
  pos <- sub[sub$surr_sig_pos, ]
  list(
    n_trials = nrow(sub),
    pooled_rhr_all = meta_reml_hk(log(sub$rhr), sub$rhr_se_rho05),
    pooled_rhr_surr_pos = if (nrow(pos) > 0) meta_reml_hk(log(pos$rhr), pos$rhr_se_rho05) else NULL,
    surrogacy_ivw = if (nrow(sub) >= 3) wls_surrogacy(log(sub$surr_hr), log(sub$os_hr), 1.0 / (sub$os_se^2), sub$surr_se) else NULL,
    surrogacy_n_weighted = if (nrow(sub) >= 3) wls_surrogacy(log(sub$surr_hr), log(sub$os_hr), sub$itt_n, sub$surr_se) else NULL
  )
}

blocks_r <- list(
  landmark_all_19 = run_block_r(df_lm),
  setting_Adjuvant = run_block_r(df_lm[df_lm$setting == "Adjuvant", ]),
  setting_TACE_IO = run_block_r(df_lm[df_lm$setting == "TACE+IO", ]),
  setting_1L_Systemic = run_block_r(df_lm[df_lm$setting == "1L_Systemic", ]),
  setting_2L_Systemic = run_block_r(df_lm[df_lm$setting == "2L_Systemic", ]),
  class_IO_based_advanced = run_block_r(df_lm[df_lm$setting %in% c("1L_Systemic", "2L_Systemic") & grepl("IO", df_lm$drug_class), ]),
  class_TKI_VEGFR_advanced = run_block_r(df_lm[df_lm$setting %in% c("1L_Systemic", "2L_Systemic") & !grepl("IO", df_lm$drug_class), ]),
  registry_expanded_all = run_block_r(df_all),
  registry_expanded_no_cik_outlier = run_block_r(df_all[df_all$nct != "NCT00699816", ])
)

# Rho sensitivity grid (0.0, 0.3, 0.5, 0.7, 0.8)
pos_lm <- df_lm[df_lm$surr_sig_pos, ]
rho_sens_r <- list()
for (rho in c(0.0, 0.3, 0.5, 0.7, 0.8)) {
  se_a <- sqrt(pmax(df_lm$os_se^2 + df_lm$surr_se^2 - 2.0 * rho * df_lm$os_se * df_lm$surr_se, 1e-12))
  se_p <- sqrt(pmax(pos_lm$os_se^2 + pos_lm$surr_se^2 - 2.0 * rho * pos_lm$os_se * pos_lm$surr_se, 1e-12))
  key <- paste0("rho_", gsub("\\.", "p", sprintf("%.1f", rho)))
  rho_sens_r[[key]] <- list(
    rho = rho,
    all_paired = meta_reml_hk(log(df_lm$rhr), se_a),
    surr_positive = meta_reml_hk(log(pos_lm$rhr), se_p)
  )
}

# Welch contrasts
io_p <- blocks_r$class_IO_based_advanced$pooled_rhr_surr_pos
tk_p <- blocks_r$class_TKI_VEGFR_advanced$pooled_rhr_surr_pos
contrast_pos_r <- welch_contrast(tk_p$est_log, tk_p$se_log_hk, tk_p$k, io_p$est_log, io_p$se_log_hk, io_p$k)
io_a <- blocks_r$class_IO_based_advanced$pooled_rhr_all
tk_a <- blocks_r$class_TKI_VEGFR_advanced$pooled_rhr_all
contrast_all_r <- welch_contrast(tk_a$est_log, tk_a$se_log_hk, tk_a$k, io_a$est_log, io_a$se_log_hk, io_a$k)

# COSMIC-312 Yau 2024 OS HR 0.98 sensitivity
df_c98 <- df_lm
idx_c <- which(df_c98$trial == "COSMIC-312")
df_c98$os_hr[idx_c] <- 0.98
df_c98$rhr[idx_c] <- 0.98 / df_c98$surr_hr[idx_c]
cosmic98_r <- run_block_r(df_c98)

# Formal line-adjusted REML-HK meta-regression (15 advanced & 10 Surr+ advanced)
df_adv <- df_lm[df_lm$setting %in% c("1L_Systemic", "2L_Systemic"), ]
df_adv$is_antiangio <- as.numeric(!grepl("IO", df_adv$drug_class))
df_adv$is_io_combo <- as.numeric(grepl("IO", df_adv$drug_class) & (grepl("VEGF", df_adv$drug_class) | grepl("TKI", df_adv$drug_class)))
df_adv$is_2l <- as.numeric(df_adv$setting == "2L_Systemic")
run_mr_suite_r <- function(sub) {
  y_m <- log(sub$rhr); s_m <- sub$rhr_se_rho05; one <- rep(1.0, nrow(sub))
  list(
    unadjusted_antiangio = reml_metareg(y_m, s_m, cbind(one, sub$is_antiangio), c("intercept", "antiangio_vs_io")),
    line_adjusted_antiangio = reml_metareg(y_m, s_m, cbind(one, sub$is_antiangio, sub$is_2l), c("intercept", "antiangio_vs_io", "line_2l_vs_1l")),
    mech3_line_adjusted = reml_metareg(y_m, s_m, cbind(one, sub$is_io_combo, sub$is_antiangio, sub$is_2l), c("intercept", "io_combo_vs_io_only", "antiangio_vs_io_only", "line_2l_vs_1l"))
  )
}
metareg_adv_r <- list(
  all_15_advanced = run_mr_suite_r(df_adv),
  surr_pos_10_advanced = run_mr_suite_r(df_adv[df_adv$surr_sig_pos, ])
)

# Superiority-only sensitivity (k=17, excl. REFLECT & RATIONALE-301) & External test calibration (k=9 / k=8)
sup17_r <- run_block_r(df_lm[!(df_lm$trial %in% c("REFLECT", "RATIONALE-301")), ])
df_ext9 <- df_all[df_all$source_tier != "Landmark Core", ]
iv19_r <- blocks_r$landmark_all_19$surrogacy_ivw
eval_ext_r <- function(sub) {
  xe <- log(sub$surr_hr); ye <- log(sub$os_hr); we <- 1.0 / (sub$os_se^2)
  yhat <- iv19_r$alpha + iv19_r$beta * xe
  ybar <- sum(we * ye) / sum(we)
  ss_err <- sum(we * (ye - yhat)^2); ss_tot <- sum(we * (ye - ybar)^2)
  list(k = nrow(sub), q2_external = 1.0 - ss_err / ss_tot,
       weighted_rmse_loghr = sqrt(ss_err / sum(we)),
       weighted_mae_loghr = sum(we * abs(ye - yhat)) / sum(we))
}
ext_val9_r <- list(
  all_9_registry_native = eval_ext_r(df_ext9),
  excl_cik_8_registry_native = eval_ext_r(df_ext9[df_ext9$nct != "NCT00699816", ])
)

# mRECIST PFS & ORR (independently recomputing Frechet-Hoeffding rho_max, truncated, kappa, nested, control & RRR!)
mrec_pfs_r <- list(
  rho_0p70 = meta_reml_hk(log(df_mrec_pfs$ratio), df_mrec_pfs$se_rho070),
  rho_0p85 = meta_reml_hk(log(df_mrec_pfs$ratio), df_mrec_pfs$se_rho085),
  rho_0p90 = meta_reml_hk(log(df_mrec_pfs$ratio), df_mrec_pfs$se_rho090)
)
p_r_e <- df_mrec_orr$e_rec_exp / df_mrec_orr$n_rec_exp
p_m_e <- df_mrec_orr$e_mrec_exp / df_mrec_orr$n_mrec_exp
rho_max_e <- sqrt((p_r_e * (1.0 - p_m_e)) / ((1.0 - p_r_e) * p_m_e))
v_r_e <- 1.0 / df_mrec_orr$e_rec_exp - 1.0 / df_mrec_orr$n_rec_exp
v_m_e <- 1.0 / df_mrec_orr$e_mrec_exp - 1.0 / df_mrec_orr$n_mrec_exp
se_ind_e <- sqrt(v_m_e + v_r_e)
se_t30_e <- sqrt(pmax(v_m_e + v_r_e - 2.0 * pmin(0.30, rho_max_e) * sqrt(v_m_e * v_r_e), 1e-12))
se_t50_e <- sqrt(pmax(v_m_e + v_r_e - 2.0 * pmin(0.50, rho_max_e) * sqrt(v_m_e * v_r_e), 1e-12))
se_k50_e <- sqrt(pmax(v_m_e + v_r_e - 2.0 * (0.50 * rho_max_e) * sqrt(v_m_e * v_r_e), 1e-12))
se_k70_e <- sqrt(pmax(v_m_e + v_r_e - 2.0 * (0.70 * rho_max_e) * sqrt(v_m_e * v_r_e), 1e-12))
se_k100_e <- sqrt(pmax(v_m_e + v_r_e - 2.0 * rho_max_e * sqrt(v_m_e * v_r_e), 1e-12))

p_r_c <- df_mrec_orr$e_rec_ctl / df_mrec_orr$n_rec_ctl
p_m_c <- df_mrec_orr$e_mrec_ctl / df_mrec_orr$n_mrec_ctl
rho_max_c <- sqrt((p_r_c * (1.0 - p_m_c)) / ((1.0 - p_r_c) * p_m_c))
v_r_c <- 1.0 / df_mrec_orr$e_rec_ctl - 1.0 / df_mrec_orr$n_rec_ctl
v_m_c <- 1.0 / df_mrec_orr$e_mrec_ctl - 1.0 / df_mrec_orr$n_mrec_ctl
se_ind_c <- sqrt(v_m_c + v_r_c)
se_nest_c <- sqrt(pmax(v_m_c + v_r_c - 2.0 * rho_max_c * sqrt(v_m_c * v_r_c), 1e-12))
se_rrr_ind <- sqrt(v_m_e + v_r_e + v_m_c + v_r_c)
se_rrr_nest <- sqrt(se_k100_e^2 + se_nest_c^2)

mrec_orr_r <- meta_reml_hk(log(df_mrec_orr$exp_orr_ratio), se_ind_e)
mrec_orr_sens_r <- list(
  independent = mrec_orr_r,
  truncated_rho_0p30 = meta_reml_hk(log(df_mrec_orr$exp_orr_ratio), se_t30_e),
  truncated_rho_0p50 = meta_reml_hk(log(df_mrec_orr$exp_orr_ratio), se_t50_e),
  kappa_0p50 = meta_reml_hk(log(df_mrec_orr$exp_orr_ratio), se_k50_e),
  kappa_0p70 = meta_reml_hk(log(df_mrec_orr$exp_orr_ratio), se_k70_e),
  kappa_1p00_nested = meta_reml_hk(log(df_mrec_orr$exp_orr_ratio), se_k100_e)
)
mrec_orr_ctl_r <- list(
  independent = meta_reml_hk(log(df_mrec_orr$ctl_orr_ratio), se_ind_c),
  nested_maximal = meta_reml_hk(log(df_mrec_orr$ctl_orr_ratio), se_nest_c)
)
mrec_orr_rrr_r <- list(
  independent = meta_reml_hk(log(df_mrec_orr$between_arm_rrr), se_rrr_ind),
  nested_maximal = meta_reml_hk(log(df_mrec_orr$between_arm_rrr), se_rrr_nest)
)

# Participant flow non-parametric tests
ol_wd <- df_flow$delta_wd_pp[df_flow$masking == "Open-Label" & df_flow$has_wd]
bl_wd <- df_flow$delta_wd_pp[df_flow$masking == "Double/Multi-Blind" & df_flow$has_wd]
wd_mw <- wilcox.test(ol_wd, bl_wd, exact = FALSE, correct = TRUE)
wd_mw_uncorr <- wilcox.test(ol_wd, bl_wd, exact = TRUE)
wd_wt <- t.test(ol_wd, bl_wd, var.equal = FALSE)
wd_ft <- fisher.test(matrix(c(sum(ol_wd < 0), sum(ol_wd >= 0), sum(bl_wd < 0), sum(bl_wd >= 0)), nrow = 2, byrow = TRUE))
ol_ae <- df_flow$delta_ae_pp[df_flow$masking == "Open-Label" & df_flow$has_ae]
bl_ae <- df_flow$delta_ae_pp[df_flow$masking == "Double/Multi-Blind" & df_flow$has_ae]
ae_mw <- wilcox.test(ol_ae, bl_ae, exact = TRUE)
ol_lt <- df_flow$delta_ltfu_pp[df_flow$masking == "Open-Label" & df_flow$has_ltfu]
bl_lt <- df_flow$delta_ltfu_pp[df_flow$masking == "Double/Multi-Blind" & df_flow$has_ltfu]
lt_mw <- wilcox.test(ol_lt, bl_lt, exact = FALSE, correct = TRUE)

# Tipping point R uniroot verification across all 12 trials + variance factor grid c in {0, 0.25, 0.5, 1.0} + KN394 HBV+
tp_r <- lapply(seq_len(nrow(df_tp)), function(i) {
  r <- df_tp[i, ]
  list(
    trial = r$trial,
    bound_status = r$bound_status,
    f_primary_pct = r$f_primary_pct,
    lambda_star_primary = tipping_point_r(r$surr_hr, r$surr_se, r$f_primary_pct, 0.25),
    lambda_star_c0p00 = tipping_point_r(r$surr_hr, r$surr_se, r$f_primary_pct, 0.00),
    lambda_star_c0p50 = tipping_point_r(r$surr_hr, r$surr_se, r$f_primary_pct, 0.50),
    lambda_star_c1p00 = tipping_point_r(r$surr_hr, r$surr_se, r$f_primary_pct, 1.00),
    lambda_star_half = tipping_point_r(r$surr_hr, r$surr_se, 0.5 * r$f_primary_pct, 0.25),
    lambda_star_delta_ae_bound = tipping_point_r(r$surr_hr, r$surr_se, r$f_delta_ae_bound_pct, 0.25),
    lambda_star_unbounded_pae = tipping_point_r(r$surr_hr, r$surr_se, r$p_ae_e_pct, 0.25)
  )
})
kn394_row <- df_tp[df_tp$trial == "KEYNOTE-394", ]
dc_kn394_hbv_pct <- 100.0 * (47.0 / 236.0 - 16.0 / 124.0)
kn394_hbv_lam_itt <- tipping_point_r(kn394_row$surr_hr, kn394_row$surr_se, dc_kn394_hbv_pct, 0.25)

# Piecewise NPH exact verification (CheckMate 9DW + HIMALAYA)
seg_int <- function(s0, lam, dt) s0 * (1.0 - exp(-lam * dt)) / lam
H_c_24 <- -log(0.39); H_e_24 <- -log(0.49)
H_c_36 <- -log(0.24); H_e_36 <- -log(0.38)
H_c_0_6 <- (H_e_24 - 0.61 * H_c_24) / (1.65 - 0.61)
H_c_6_24 <- H_c_24 - H_c_0_6
lam_c_0_6 <- H_c_0_6 / 6.0; lam_c_6_24 <- H_c_6_24 / 18.0
lam_c_24_36 <- (H_c_36 - H_c_24) / 12.0; lam_e_24_36 <- (H_e_36 - H_e_24) / 12.0
s_c_6 <- exp(-H_c_0_6); s_e_6 <- exp(-1.65 * H_c_0_6)
t_cross <- 6.0 + (0.65 * H_c_0_6) / (0.39 * lam_c_6_24)
cm_rmst_r <- lapply(c(6, 12, 24, 36), function(tau) {
  re_v <- seg_int(1.0, 1.65 * lam_c_0_6, min(tau, 6.0))
  rc_v <- seg_int(1.0, lam_c_0_6, min(tau, 6.0))
  if (tau > 6.0) {
    re_v <- re_v + seg_int(s_e_6, 0.61 * lam_c_6_24, min(tau, 24.0) - 6.0)
    rc_v <- rc_v + seg_int(s_c_6, lam_c_6_24, min(tau, 24.0) - 6.0)
  }
  if (tau > 24.0) {
    re_v <- re_v + seg_int(0.49, lam_e_24_36, tau - 24.0)
    rc_v <- rc_v + seg_int(0.39, lam_c_24_36, tau - 24.0)
  }
  list(tau = tau, rmst_exp = re_v, rmst_ctrl = rc_v, delta_rmst = re_v - rc_v)
})
names(cm_rmst_r) <- paste0("tau_", c(6, 12, 24, 36), "m")

him_t <- c(0, 18, 24, 36, 48, 60)
him_e <- c(1.0, 0.487, 0.405, 0.307, 0.252, 0.196)
him_c <- c(1.0, 0.415, 0.326, 0.202, 0.151, 0.094)
cum_e <- 0.0; cum_c <- 0.0
him_r <- list()
for (i in 2:length(him_t)) {
  dt <- him_t[i] - him_t[i - 1]
  he <- -log(him_e[i] / him_e[i - 1]) / dt
  hc <- -log(him_c[i] / him_c[i - 1]) / dt
  cum_e <- cum_e + seg_int(him_e[i - 1], he, dt)
  cum_c <- cum_c + seg_int(him_c[i - 1], hc, dt)
  him_r[[paste0("tau_", him_t[i], "m")]] <- list(
    interval_hr = he / hc, rmst_exp = cum_e, rmst_ctrl = cum_c, delta_rmst = cum_e - cum_c
  )
}

# Etiology REML-HK
et_os <- df_etio[df_etio$endpoint == "OS", ]
et_no <- et_os[et_os$mech != "Dual-IO (CTLA-4)", ]
et_tc <- df_etio[df_etio$setting == "TACE+IO", ]
etio_r <- list(
  os_all_8 = list(
    hbv = meta_reml_hk(log(na.omit(et_os$hbv_hr)), na.omit(et_os$hbv_se)),
    hcv = meta_reml_hk(log(na.omit(et_os$hcv_hr)), na.omit(et_os$hcv_se)),
    viral = meta_reml_hk(log(et_os$viral_hr), et_os$viral_se),
    nonviral = meta_reml_hk(log(et_os$nonviral_hr), et_os$nonviral_se),
    rhr_v_nv = meta_reml_hk(log(et_os$rhr_viral_vs_nonviral), et_os$se_log_int)
  ),
  os_no_ctla4_7 = list(
    viral = meta_reml_hk(log(et_no$viral_hr), et_no$viral_se),
    nonviral = meta_reml_hk(log(et_no$nonviral_hr), et_no$nonviral_se),
    rhr_v_nv = meta_reml_hk(log(et_no$rhr_viral_vs_nonviral), et_no$se_log_int)
  ),
  tace_pfs_2 = list(
    rhr_v_nv = meta_reml_hk(log(et_tc$rhr_viral_vs_nonviral), et_tc$se_log_int)
  )
)

# ESMO-MCBS Fisher exact (3/10 vs 186/387) & exact calendar regulatory lags
scb_ft <- fisher.test(matrix(c(3, 7, 186, 201), nrow = 2, byrow = TRUE))
df_lags$is_contemporary_7 <- to_bool(df_lags$is_contemporary_7)
lag_days_7 <- as.numeric(as.Date(df_lags$ema_date[df_lags$is_contemporary_7]) - as.Date(df_lags$fda_date[df_lags$is_contemporary_7]))
lag_days_8 <- as.numeric(as.Date(df_lags$ema_date) - as.Date(df_lags$fda_date))

out_r <- list(
  engine = R.version.string,
  blocks = blocks_r,
  rho_sensitivity = rho_sens_r,
  tki_vs_io_surr_pos = contrast_pos_r,
  tki_vs_io_all = contrast_all_r,
  metareg_advanced = metareg_adv_r,
  superiority_only_k17 = sup17_r,
  external_validation_9 = ext_val9_r,
  cosmic312_pub098_sensitivity = cosmic98_r,
  mrecist_pfs = mrec_pfs_r,
  mrecist_orr = mrec_orr_r,
  mrecist_orr_sens = mrec_orr_sens_r,
  mrecist_orr_ctl = mrec_orr_ctl_r,
  mrecist_orr_rrr = mrec_orr_rrr_r,
  mrecist_orr_rho_max = list(exp = as.numeric(rho_max_e), ctl = as.numeric(rho_max_c)),
  flow = list(
    wd_ol_median = median(ol_wd), wd_bl_median = median(bl_wd),
    wd_mw_asymp_p = wd_mw$p.value, wd_mw_exact_p = wd_mw_uncorr$p.value, wd_welch_p = wd_wt$p.value,
    wd_fisher_p = wd_ft$p.value, ae_mw_exact_p = ae_mw$p.value, ltfu_mw_p = lt_mw$p.value
  ),
  tipping_point = tp_r,
  kn394_hbv_lam_itt = kn394_hbv_lam_itt,
  nph = list(
    checkmate_9dw = list(s_exp_6m_pct = s_e_6 * 100.0, s_ctrl_6m_pct = s_c_6 * 100.0,
                         deficit_6m_pp = (s_e_6 - s_c_6) * 100.0, t_cross_months = t_cross,
                         hr_24_36m = (H_e_36 - H_e_24) / (H_c_36 - H_c_24), rmst = cm_rmst_r),
    himalaya_stride = him_r
  ),
  etiology = etio_r,
  esmo_scb_fisher_p = scb_ft$p.value,
  reg_lag_median_7 = median(lag_days_7),
  reg_lag_median_8 = median(lag_days_8)
)

# CRITICAL: digits = NA preserves full IEEE-754 double precision!
write_json(out_r, file.path(res_dir, "r453_independent_verify.json"), digits = NA, na = "null", auto_unbox = TRUE, pretty = TRUE)
cat("=== R 4.5.3 INDEPENDENT VERIFICATION WRITTEN TO r453_independent_verify.json (digits = NA) ===\n")
