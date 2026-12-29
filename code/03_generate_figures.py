#!/usr/bin/env python3
"""
Phase III HCC Surrogate & Censoring Audit — Publication-Grade Vector Figures (3 Main + 3 Supplementary)
===================================================================================
Publication typography and collision-free layout specifications:
  - Zero clipped labels/titles, zero minor log-tick scientific clutter (NullFormatter)
  - Zero legend/text collisions, crisp math subscripts (zero raw underscores)
  - 100% CID TrueType Times New Roman (pdf.fonttype = 42, Type 3 = 0)
  - Zero background gridlines; restrained Okabe-Ito / Lancet clinical palette
"""
from __future__ import annotations

import json
import math
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

import sys
_REPO_ROOT = Path(__file__).resolve().parents[1]
if len(sys.argv) >= 3:
    RES = Path(sys.argv[1]).resolve()
    OUT = Path(sys.argv[2]).resolve()
elif (_REPO_ROOT / "results").is_dir():
    RES = _REPO_ROOT / "results"
    OUT = _REPO_ROOT / "figures_repro"
else:
    ROOT = Path(__file__).resolve().parents[2]
    RES = ROOT / "_WORK" / "03_results"
    OUT = ROOT / "_WORK" / "04_figures_v32"
PREV = OUT / "previews_300dpi"
OUT.mkdir(parents=True, exist_ok=True)
PREV.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": True,
    "axes.grid": False,
    "axes.edgecolor": "#111111",
    "axes.linewidth": 0.75,
    "xtick.color": "#111111",
    "ytick.color": "#111111",
    "text.color": "#111111",
    "axes.labelcolor": "#111111",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "xtick.minor.size": 0.0,
    "ytick.minor.size": 0.0,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

C_NAVY   = "#1B365D"
C_RED    = "#B83227"
C_TEAL   = "#0E7C7B"
C_AMBER  = "#C97A10"
C_SLATE  = "#5C6B73"
C_PURPLE = "#6A4C93"
C_REF    = "#7F8C8D"

MM_TO_IN = 1.0 / 25.4


def rhu(v: float, nd: int) -> str:
    q = Decimal(repr(float(v))).quantize(Decimal("10") ** (-nd), rounding=ROUND_HALF_UP)
    if q == 0:
        q = Decimal("0").quantize(Decimal("10") ** (-nd))
    return str(q).replace("-", "−")


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def clean_log_x(ax, ticks, labels, fontsize=7.1):
    ax.set_xscale("log")
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, fontsize=fontsize)


def clean_log_y(ax, ticks, labels, fontsize=7.1):
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=fontsize)


def load_data():
    py = json.loads((RES / "python_fullprec_raw.json").read_text(encoding="utf-8"))
    df_all = pd.read_csv(RES / "all_28_paired_fullprec.csv")
    df_lm20 = pd.read_csv(RES / "landmark_20_hcc_rcts.csv")
    df_mrec_pfs = pd.read_csv(RES / "mrecist_pfs_fullprec.csv")
    df_mrec_orr = pd.read_csv(RES / "mrecist_orr_fullprec.csv")
    df_flow = pd.read_csv(RES / "participant_flow_fullprec.csv")
    df_tp = pd.read_csv(RES / "tipping_point_fullprec.csv")
    df_etio = pd.read_csv(RES / "etiology_fullprec.csv")
    return py, df_all, df_lm20, df_mrec_pfs, df_mrec_orr, df_flow, df_tp, df_etio


# ==============================================================================
# MAIN FIGURE 1 (3 Panels, 175 x 190 mm)
# ==============================================================================
def make_figure_1(py, df_all, df_lm20, df_mrec_pfs, df_mrec_orr):
    fig = plt.figure(figsize=(175 * MM_TO_IN, 192 * MM_TO_IN))
    # Separate gridspecs for top (Panel A needs wide left margin) and bottom (Panels B & C)
    gs_top = GridSpec(1, 1, figure=fig, left=0.165, right=0.975, top=0.935, bottom=0.475)
    gs_bot = GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.0], wspace=0.46,
                      left=0.095, right=0.975, top=0.385, bottom=0.065)

    # --- Panel A ---
    axA = fig.add_subplot(gs_top[0, 0])
    despine(axA)

    setting_order = [
        ("Adjuvant", "Curative Adjuvant (k = 3)", C_PURPLE),
        ("TACE+IO", "Locoregional TACE + IO (k = 2)", C_AMBER),
        ("1L_Systemic", "First-Line Advanced Systemic (k = 10)", C_NAVY),
        ("2L_Systemic", "Second-Line Advanced Systemic (k = 5)", C_TEAL),
    ]
    y_rows, sec_headers = [], []
    y_pos = 0.0
    for stg, stg_lbl, stg_col in setting_order:
        sub = df_lm20[df_lm20["setting"] == stg].copy()
        sub["rhr_sort"] = sub["rhr"].fillna(-1.0)
        sub = sub.sort_values("rhr_sort", ascending=False)
        sec_headers.append((y_pos, stg_lbl, stg_col))
        y_pos += 1.05
        for _, r in sub.iterrows():
            y_rows.append((y_pos, r))
            y_pos += 0.90
        y_pos += 0.40

    axA.axvline(1.0, color=C_REF, ls="--", lw=0.85, zorder=1)
    for hy, htxt, hcol in sec_headers:
        axA.text(0.385, hy, htxt, fontsize=7.6, fontweight="bold", color=hcol, va="center", ha="left")

    yticks_a, ylbls_a = [], []
    for yp, r in y_rows:
        sh = float(r["surr_hr"])
        oh = None if pd.isna(r["os_hr"]) else float(r["os_hr"])
        rhr = None if pd.isna(r["rhr"]) else float(r["rhr"])
        yticks_a.append(yp)
        ylbls_a.append(r["trial"])
        if oh is not None:
            col_arr = C_RED if rhr > 1.0 else C_TEAL
            if abs(oh - sh) > 0.015:
                axA.annotate("", xy=(oh, yp), xytext=(sh, yp),
                             arrowprops=dict(arrowstyle="-|>,head_length=0.30,head_width=0.17",
                                             color=col_arr, lw=1.1, shrinkA=2.8, shrinkB=3.2), zorder=3)
            else:
                axA.plot([sh, oh], [yp, yp], color=col_arr, lw=1.1, zorder=3)
            axA.scatter([sh], [yp], s=24, facecolors="white", edgecolors=C_NAVY, linewidths=1.05, zorder=4)
            axA.scatter([oh], [yp], s=28, marker="D", color=col_arr, edgecolors="#111111", linewidths=0.45, zorder=5)
            axA.text(1.33, yp, f"RHR {rhu(rhr, 2)}", fontsize=6.8, va="center", ha="left",
                     color=col_arr, fontweight="bold" if rhr >= 1.35 or rhr <= 0.88 else "normal")
        else:
            axA.scatter([sh], [yp], s=24, facecolors="white", edgecolors=C_NAVY, linewidths=1.05, zorder=4)
            axA.text(1.33, yp, "OS pending", fontsize=6.7, va="center", ha="left", style="italic", color=C_SLATE)

    clean_log_x(axA, [0.4, 0.5, 0.6, 0.75, 1.0, 1.25], ["0.40", "0.50", "0.60", "0.75", "1.00", "1.25"], fontsize=7.3)
    axA.set_xlim(0.38, 1.62)
    axA.set_ylim(y_pos - 0.1, -0.9)
    axA.set_yticks(yticks_a)
    axA.set_yticklabels(ylbls_a, fontsize=7.0)
    axA.tick_params(axis="y", length=0, pad=4)
    axA.spines["left"].set_visible(False)
    axA.set_xlabel("Hazard Ratio (Log Scale; Values < 1.00 Favor Experimental Arm)", fontsize=7.8, labelpad=3)
    axA.set_title("Paired Radiographic Surrogate vs Overall Survival Hazard Ratios (20 Core Landmark HCC Trials)",
                  fontsize=8.3, fontweight="bold", pad=22, loc="left")

    leg_A = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=C_NAVY,
               markeredgewidth=1.05, markersize=4.8, label="Surrogate HR (PFS/RFS)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=C_RED, markeredgecolor="#111111",
               markeredgewidth=0.45, markersize=4.8, label="OS HR (Attenuation, RHR > 1)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=C_TEAL, markeredgecolor="#111111",
               markeredgewidth=0.45, markersize=4.8, label="OS HR (Favorable, RHR < 1)"),
    ]
    axA.legend(handles=leg_A, loc="upper left", bbox_to_anchor=(0.0, 1.062), ncol=3, frameon=False,
               fontsize=6.7, handletextpad=0.35, columnspacing=1.0)
    fig.text(0.025, 0.962, "A", fontsize=11, fontweight="bold", va="top", ha="left")

    # --- Panel B ---
    axB = fig.add_subplot(gs_bot[0, 0])
    despine(axB)

    lm19 = df_all[df_all["source_tier"] == "Landmark Core"].copy()
    ext9 = df_all[df_all["source_tier"] != "Landmark Core"].copy()
    reg19 = py["module1"]["blocks"]["landmark_all_19"]["surrogacy_ivw"]
    reg28 = py["module1"]["blocks"]["registry_expanded_all"]["surrogacy_ivw"]

    axB.axhline(1.0, color=C_REF, ls=":", lw=0.75, zorder=1)
    axB.axvline(1.0, color=C_REF, ls=":", lw=0.75, zorder=1)
    xg = np.linspace(0.38, 1.22, 200)
    axB.plot(xg, xg, color="#BDC3C7", ls="--", lw=0.8, zorder=1, label="Identity (RHR=1)")
    x_ln = np.log(xg)
    axB.plot(xg, np.exp(reg19["alpha"] + reg19["beta"] * x_ln), color=C_NAVY, lw=1.55, zorder=3,
             label=f"Core (k=19): R²={rhu(reg19['weighted_r2'],3)}, Q²={rhu(reg19['predictive_q2_loo'],3)}")
    axB.plot(xg, np.exp(reg28["alpha"] + reg28["beta"] * x_ln), color=C_SLATE, ls="-.", lw=1.15, zorder=2,
             label=f"All-era (k=28): R²={rhu(reg28['weighted_r2'],3)}, Q²={rhu(reg28['predictive_q2_loo'],3)}")

    ste19 = reg19["ste_hr"]
    axB.axvline(ste19, color=C_RED, ls=":", lw=1.05, zorder=2)
    axB.text(ste19 * 1.03, 1.44, f"STE = {rhu(ste19,3)}", fontsize=6.5, color=C_RED, fontweight="bold",
             va="top", ha="left", bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.95), zorder=6)

    axB.scatter(ext9["surr_hr"], ext9["os_hr"], s=np.clip(ext9["itt_n"] / 15.0, 12, 65),
                color="#B0BEC5", alpha=0.60, edgecolors="#607D8B", linewidths=0.45, zorder=3)
    stg_col_map = {"Adjuvant": C_PURPLE, "TACE+IO": C_AMBER, "1L_Systemic": C_NAVY, "2L_Systemic": C_TEAL}
    for stg, col in stg_col_map.items():
        s = lm19[lm19["setting"] == stg]
        axB.scatter(s["surr_hr"], s["os_hr"], s=np.clip(s["itt_n"] / 13.0, 20, 78),
                    color=col, alpha=0.88, edgecolors="#111111", linewidths=0.5, zorder=4)

    # Zero-overlap curated label placement (every label clear of STE = 0.454, y = 1.00, identity line, and legend)
    label_pos = {
        "IMbrave050": (0.84, 1.38, "center", "bottom"),
        "KEYNOTE-937": (1.09, 1.24, "center", "bottom"),
        "LEAP-012": (0.76, 1.12, "left", "bottom"),
        "COSMIC-312": (0.52, 1.11, "left", "bottom"),
        "REFLECT": (0.73, 0.90, "left", "center"),
        "CELESTIAL": (0.485, 0.85, "left", "bottom"),
        "RESORCE": (0.43, 0.51, "center", "top"),
        "CARES-310": (0.56, 0.45, "center", "top"),
        "IMbrave150": (0.69, 0.53, "left", "top"),
        "CheckMate 9DW": (0.76, 0.67, "center", "top"),
        "HIMALAYA": (0.94, 0.61, "center", "top"),
        "RATIONALE-301": (1.10, 0.69, "center", "top"),
    }
    for tr, (tx, ty, ha, va) in label_pos.items():
        row = lm19[lm19["trial"] == tr]
        if len(row):
            rx, ry = float(row.iloc[0]["surr_hr"]), float(row.iloc[0]["os_hr"])
            axB.annotate(tr, xy=(rx, ry), xytext=(tx, ty), fontsize=5.8, color="#111111",
                         ha=ha, va=va,
                         bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=1.0),
                         arrowprops=dict(arrowstyle="-", color="#888888", lw=0.45, shrinkA=1.2, shrinkB=2.8),
                         zorder=6)

    # Explicitly label influential all-era outlier Immuncell-LC (0.630, 0.210) clearly in open white space!
    imm = ext9[ext9["trial"] == "Immuncell-LC"]
    if len(imm):
        ix, iy = float(imm.iloc[0]["surr_hr"]), float(imm.iloc[0]["os_hr"])
        axB.scatter([ix], [iy], s=26, color="#90A4AE", alpha=0.95, edgecolors="#37474F", linewidths=0.75, zorder=5)
        axB.annotate("Immuncell-LC\n(CIK outlier)", xy=(ix, iy), xytext=(0.485, 0.275), fontsize=5.6,
                     color="#37474F", fontweight="bold", ha="center", va="bottom",
                     bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.95),
                     arrowprops=dict(arrowstyle="->", color="#455A64", lw=0.6, shrinkA=1.2, shrinkB=3.2),
                     zorder=6)

    clean_log_x(axB, [0.4, 0.5, 0.65, 0.8, 1.0, 1.2], ["0.40", "0.50", "0.65", "0.80", "1.00", "1.20"], fontsize=7.0)
    clean_log_y(axB, [0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4], ["0.20", "0.30", "0.40", "0.60", "0.80", "1.00", "1.20", "1.40"], fontsize=6.9)
    axB.set_xlim(0.38, 1.28); axB.set_ylim(0.18, 1.54)
    axB.set_xlabel("Radiographic Surrogate HR (Log Scale)", fontsize=7.6)
    axB.set_ylabel("Overall Survival HR (Log Scale)", fontsize=7.6)
    axB.set_title("Trial-Level Surrogacy Regression", fontsize=8.3, fontweight="bold", pad=6, loc="left")
    axB.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC",
               fontsize=5.1, borderpad=0.25, handlelength=1.25, handletextpad=0.4, labelspacing=0.25)
    fig.text(0.025, 0.415, "B", fontsize=11, fontweight="bold", va="top", ha="left")

    # --- Panel C ---
    axC = fig.add_subplot(gs_bot[0, 1])
    despine(axC)
    orr_df = df_mrec_orr.sort_values("exp_orr_ratio", ascending=False).reset_index(drop=True)
    pfs_df = df_mrec_pfs.sort_values("ratio", ascending=True).reset_index(drop=True)
    p_orr = py["module1"]["mrecist_orr"]["pooled"]
    p_ctl = py["module1"]["mrecist_orr"]["pooled_control"]["independent"]
    p_rrr = py["module1"]["mrecist_orr"]["pooled_between_arm_rrr"]["independent"]
    p_pfs = py["module1"]["mrecist_pfs"]["pooled"]["rho_0p85"]

    rows_c, yticks_c, ylbls_c, ycols_c, ywts_c = [], [], [], [], []
    y = 0.0
    rows_c.append(("hdr", y, "Experimental ORR Ratio (k = 5)", C_RED))
    y += 0.88
    for _, r in orr_df.iterrows():
        lo = math.exp(math.log(r["exp_orr_ratio"]) - 1.96 * r["se_log_rr"])
        hi = math.exp(math.log(r["exp_orr_ratio"]) + 1.96 * r["se_log_rr"])
        rows_c.append(("pt", y, r["exp_orr_ratio"], lo, hi, C_RED, f"{rhu(r['exp_orr_ratio'],2)}×"))
        yticks_c.append(y); ylbls_c.append(r["trial"]); ycols_c.append("#111111"); ywts_c.append("normal")
        y += 0.72
    rows_c.append(("pool", y, p_orr["est"], p_orr["ci_lo_hk"], p_orr["ci_hi_hk"], C_RED,
                   f"{rhu(p_orr['est'],2)}× (P = 0.009)"))
    yticks_c.append(y); ylbls_c.append("Pooled Exp. ORR"); ycols_c.append(C_RED); ywts_c.append("bold")
    y += 0.78
    rows_c.append(("pool", y, p_ctl["est"], p_ctl["ci_lo_hk"], p_ctl["ci_hi_hk"], C_AMBER,
                   f"{rhu(p_ctl['est'],2)}× (P = 0.005)"))
    yticks_c.append(y); ylbls_c.append("Pooled Ctrl ORR"); ycols_c.append(C_AMBER); ywts_c.append("bold")
    y += 0.78
    rows_c.append(("pool", y, p_rrr["est"], p_rrr["ci_lo_hk"], p_rrr["ci_hi_hk"], C_TEAL,
                   f"{rhu(p_rrr['est'],3)} (P = 0.60)"))
    yticks_c.append(y); ylbls_c.append("Between-Arm RRR"); ycols_c.append(C_TEAL); ywts_c.append("bold")
    y += 1.05
    rows_c.append(("sep", y - 0.52))
    rows_c.append(("hdr", y, "PFS HR Ratio (k = 6)", C_NAVY))
    y += 0.85
    for _, r in pfs_df.iterrows():
        lo = math.exp(math.log(r["ratio"]) - 1.96 * r["se_rho085"])
        hi = math.exp(math.log(r["ratio"]) + 1.96 * r["se_rho085"])
        rows_c.append(("pt", y, r["ratio"], lo, hi, C_NAVY, rhu(r["ratio"], 3)))
        yticks_c.append(y); ylbls_c.append(r["trial"]); ycols_c.append("#111111"); ywts_c.append("normal")
        y += 0.72
    rows_c.append(("pool", y, p_pfs["est"], p_pfs["ci_lo_hk"], p_pfs["ci_hi_hk"], C_NAVY,
                   f"{rhu(p_pfs['est'],3)} (P = 0.47)"))
    yticks_c.append(y); ylbls_c.append("Pooled PFS HR"); ycols_c.append(C_NAVY); ywts_c.append("bold")

    axC.axvline(1.0, color=C_REF, ls="--", lw=0.85, zorder=1)
    for item in rows_c:
        kind = item[0]
        if kind == "hdr":
            axC.text(0.76, item[1], item[2], fontsize=6.7, fontweight="bold", color=item[3], va="center", ha="left")
        elif kind == "sep":
            axC.axhline(item[1], color="#CCCCCC", lw=0.6)
        elif kind == "pt":
            _, yy, est, lo, hi, col, lbl = item
            axC.plot([lo, hi], [yy, yy], color=col, lw=0.95, zorder=3)
            axC.scatter([est], [yy], s=18, color=col, edgecolors="#111111", lw=0.4, zorder=4)
            axC.text(2.85, yy, lbl, fontsize=6.2, va="center", ha="left", color="#111111")
        elif kind == "pool":
            _, yy, est, lo, hi, col, lbl = item
            axC.plot([lo, hi], [yy, yy], color=col, lw=1.45, zorder=3)
            axC.scatter([est], [yy], s=30, marker="D", color=col, edgecolors="#111111", lw=0.5, zorder=5)
            axC.text(2.85, yy, lbl, fontsize=6.1, fontweight="bold", va="center", ha="left", color=col)

    clean_log_x(axC, [0.8, 1.0, 1.25, 1.6, 2.0, 2.5], ["0.80", "1.00", "1.25", "1.60", "2.00", "2.50"], fontsize=6.9)
    axC.set_xlim(0.75, 5.65)
    axC.set_ylim(y + 0.72, -0.65)
    axC.set_yticks(yticks_c)
    axC.set_yticklabels(ylbls_c, fontsize=6.3)
    for tick, col, wt in zip(axC.get_yticklabels(), ycols_c, ywts_c):
        tick.set_color(col); tick.set_fontweight(wt)
    axC.tick_params(axis="y", length=0, pad=3)
    axC.spines["left"].set_visible(False)
    axC.set_xlabel("Criterion Ratio (mRECIST / RECIST 1.1)", fontsize=7.5)
    axC.set_title("Same-Cut mRECIST vs RECIST 1.1", fontsize=8.3, fontweight="bold", pad=6, loc="left")
    fig.text(0.515, 0.415, "C", fontsize=11, fontweight="bold", va="top", ha="left")

    fig.savefig(OUT / "Figure_1.pdf", format="pdf")
    fig.savefig(PREV / "Figure_1.png", dpi=300)
    plt.close(fig)


# ==============================================================================
# MAIN FIGURE 2 (2 Panels, 175 x 130 mm)
# ==============================================================================
def make_figure_2(py, df_flow, df_tp):
    fig = plt.figure(figsize=(175 * MM_TO_IN, 132 * MM_TO_IN))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[0.88, 1.25], wspace=0.40,
                  left=0.085, right=0.98, top=0.90, bottom=0.17)

    # --- Panel A ---
    axA = fig.add_subplot(gs[0, 0])
    despine(axA)
    ol_wd = df_flow[(df_flow["masking"] == "Open-Label") & (df_flow["has_wd"])]["delta_wd_pp"].values
    bl_wd = df_flow[(df_flow["masking"] == "Double/Multi-Blind") & (df_flow["has_wd"])]["delta_wd_pp"].values
    ol_ae = df_flow[(df_flow["masking"] == "Open-Label") & (df_flow["has_ae"])]["delta_ae_pp"].values
    bl_ae = df_flow[(df_flow["masking"] == "Double/Multi-Blind") & (df_flow["has_ae"])]["delta_ae_pp"].values

    axA.axhline(0.0, color=C_REF, ls="--", lw=0.85, zorder=1)
    groups = [ol_wd, bl_wd, ol_ae, bl_ae]
    positions = [1.0, 2.05, 3.45, 4.5]
    colors = [C_RED, C_NAVY, C_AMBER, C_TEAL]
    rng = np.random.default_rng(42)

    bp = axA.boxplot(groups, positions=positions, widths=0.48, patch_artist=True,
                     showfliers=False, medianprops=dict(color="#000000", lw=1.35),
                     whiskerprops=dict(color="#333333", lw=0.8),
                     capprops=dict(color="#333333", lw=0.8), boxprops=dict(linewidth=0.8))
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col); patch.set_alpha(0.24); patch.set_edgecolor(col)
    for pos, vals, col in zip(positions, groups, colors):
        jit = rng.uniform(-0.13, 0.13, size=len(vals))
        axA.scatter(pos + jit, vals, s=20, color=col, alpha=0.85, edgecolors="#111111", lw=0.38, zorder=4)

    # Brackets cleanly above ALL points and whiskers (max Blind WD = +10.99, max Blind AE = +34.93, min Open WD = -30.96)
    axA.plot([1.0, 1.0, 2.05, 2.05], [14.5, 16.5, 16.5, 14.5], color="#111111", lw=0.8)
    axA.text(1.525, 17.5, "Mann–Whitney\nP = 0.00053", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    axA.plot([3.45, 3.45, 4.5, 4.5], [37.0, 39.0, 39.0, 37.0], color="#111111", lw=0.8)
    axA.text(3.975, 40.0, "P = 0.25", ha="center", va="bottom", fontsize=6.4, color=C_SLATE)

    # Clean non-overlapping subheaders well above both brackets
    axA.axvline(2.75, color="#DDDDDD", lw=0.8)
    axA.text(1.525, 51.0, "Consent Withdrawal\n(ΔWD)", ha="center", va="top", fontsize=7.0, fontweight="bold")
    axA.text(3.975, 51.0, "AE Discontinuation\n(ΔAE)", ha="center", va="top", fontsize=7.0, fontweight="bold")

    # Clean non-overlapping median values integrated cleanly onto x-tick labels (zero overlap with -30.96 point!)
    axA.set_xticks(positions)
    axA.set_xticklabels([
        "Open (n=12)\n−2.52 pp",
        "Blind (n=22)\n+1.36 pp",
        "Open (n=5)\n+1.72 pp",
        "Blind (n=10)\n+9.91 pp",
    ], fontsize=6.3)
    axA.set_ylim(-35.5, 53.5)
    axA.set_yticks([-30, -20, -10, 0, 10, 20, 30, 40])
    axA.tick_params(axis="y", labelsize=7.0)
    axA.set_ylabel("Arm Differential: Experimental − Control (pp)", fontsize=7.6)
    axA.set_title("Masking and Non-Administrative Dropout", fontsize=8.3, fontweight="bold", pad=8, loc="left")
    fig.text(0.02, 0.945, "A", fontsize=11, fontweight="bold", va="top", ha="left")

    # --- Panel B ---
    axB = fig.add_subplot(gs[0, 1])
    despine(axB)
    tier_a = df_tp[df_tp["bound_status"] == "radiographically_bounded"].sort_values("lambda_star_primary", ascending=True).reset_index(drop=True)
    tier_b = df_tp[df_tp["bound_status"] == "unbounded_ae_proxy_only"].sort_values("lambda_star_primary", ascending=True).reset_index(drop=True)

    axB.axvspan(1.0, 2.5, color="#FDEDEC", alpha=0.85, zorder=0)
    axB.axvline(2.5, color=C_RED, ls="--", lw=0.95, zorder=1)
    axB.axvline(3.0, color=C_AMBER, ls=":", lw=0.85, zorder=1)
    axB.text(1.56, -0.60, "Stress-fragile\n(λ* ≤ 2.5)", fontsize=6.2, color=C_RED, fontweight="bold", ha="center", va="bottom",
             bbox=dict(facecolor="#FDEDEC", edgecolor="none", pad=0.6, alpha=0.9), zorder=4)

    y = 0.0
    yticks_b, ylbls_b = [], []
    axB.text(1.03, y, r"Tier A: Imaging-Censoring-Derived (n = 7; $f = \min[p_{\mathrm{AE,E}},\, \max(0,\, C_{\mathrm{E}} - C_{\mathrm{C}})]$)",
             fontsize=6.3, fontweight="bold", color=C_NAVY, va="center", ha="left",
             bbox=dict(facecolor="white", edgecolor="none", pad=1.4, alpha=1.0), zorder=4)
    y += 0.95
    for _, r in tier_a.iterrows():
        lam = float(r["lambda_star_primary"])
        lam_cap = min(lam, 15.5)
        os_out = str(r["os_outcome"])
        col = C_TEAL if os_out.startswith("OS Confirmed") else (C_AMBER if "pending" in os_out.lower() else C_RED)
        axB.plot([1.0, lam_cap], [y, y], color=col, lw=1.4, zorder=3)
        if lam > 15.0:
            axB.scatter([15.5], [y], s=40, marker=">", color=col, edgecolors="#111111", lw=0.45, zorder=5)
        else:
            axB.scatter([lam], [y], s=36, marker="o", color=col, edgecolors="#111111", lw=0.45, zorder=5)
        yticks_b.append(y); ylbls_b.append("EMERALD-1†" if r["trial"] == "EMERALD-1" else r["trial"])
        axB.text(17.5, y, f"λ* = {rhu(lam,2)}  (f = {rhu(r['f_primary_pct'],1)}%)", fontsize=6.4,
                 va="center", ha="left", color=C_RED if lam <= 2.5 else "#111111",
                 fontweight="bold" if lam <= 2.5 or r["trial"] in ("LEAP-012", "REFLECT", "REACH-2") else "normal")
        y += 0.90

    y += 0.25
    axB.axhline(y - 0.52, color="#CCCCCC", lw=0.7)
    axB.text(1.03, y, "Tier B: AE/WD Proxy Only (n = 5; No 2-Arm Censoring)",
             fontsize=6.4, fontweight="bold", color=C_SLATE, va="center", ha="left",
             bbox=dict(facecolor="white", edgecolor="none", pad=1.4, alpha=1.0), zorder=4)
    y += 0.95
    for _, r in tier_b.iterrows():
        lam = float(r["lambda_star_primary"])
        os_out = str(r["os_outcome"])
        col = C_TEAL if os_out.startswith("OS Confirmed") else (C_AMBER if "Flipped" in os_out else C_RED)
        axB.plot([1.0, lam], [y, y], color=col, lw=1.2, ls="--", zorder=3)
        axB.scatter([lam], [y], s=36, marker="s", facecolors="white", edgecolors=col, lw=1.25, zorder=5)
        yticks_b.append(y); ylbls_b.append(r["trial"])
        axB.text(17.5, y, f"λ* = {rhu(lam,2)}  (f = {rhu(r['f_primary_pct'],1)}%)", fontsize=6.4,
                 va="center", ha="left", color=C_RED if lam <= 2.5 else "#111111",
                 fontweight="bold" if lam <= 2.5 else "normal")
        y += 0.90

    clean_log_x(axB, [1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 10.0, 15.0], ["1.0", "1.5", "2.0", "2.5", "3.0", "5.0", "10", "15+"], fontsize=7.0)
    axB.set_xlim(0.98, 56.0)
    axB.set_ylim(y + 0.15, -1.25)
    axB.set_yticks(yticks_b)
    axB.set_yticklabels(ylbls_b, fontsize=6.7)
    axB.tick_params(axis="y", length=0, pad=4)
    axB.spines["left"].set_visible(False)
    axB.set_xlabel("Tipping-Point Post-Censoring Hazard Multiplier λ* (Log Scale)", fontsize=7.6)
    axB.set_title("Informative-Censoring Stress Scenarios (12 Readouts)", fontsize=8.3, fontweight="bold", pad=8, loc="left")
    fig.text(0.415, 0.945, "B", fontsize=11, fontweight="bold", va="top", ha="left")

    # Shared bottom legend cleanly below x-axis — ZERO overlap with ANY trial label!
    leg_B = [
        Line2D([0], [0], marker="o", color=C_TEAL, lw=1.3, markersize=4.8, markeredgecolor="#111111", markeredgewidth=0.4, label="Tier A Imaging-Derived · OS Confirmed"),
        Line2D([0], [0], marker="o", color=C_RED, lw=1.3, markersize=4.8, markeredgecolor="#111111", markeredgewidth=0.4, label="Tier A Imaging-Derived · OS Negative / NI"),
        Line2D([0], [0], marker="o", color=C_AMBER, lw=1.3, markersize=4.8, markeredgecolor="#111111", markeredgewidth=0.4, label="Tier A Imaging-Derived · OS Pending (†99% ongoing)"),
        Line2D([0], [0], marker="s", color=C_SLATE, ls="--", lw=1.1, markerfacecolor="white", markeredgecolor=C_SLATE, markeredgewidth=1.2, markersize=4.8, label="Tier B AE/WD Proxy (color = OS status)"),
    ]
    fig.legend(handles=leg_B, loc="lower center", bbox_to_anchor=(0.66, 0.012), ncol=2,
               frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.0, handletextpad=0.4, columnspacing=1.0)

    fig.savefig(OUT / "Figure_2.pdf", format="pdf")
    fig.savefig(PREV / "Figure_2.png", dpi=300)
    plt.close(fig)


# ==============================================================================
# MAIN FIGURE 3 (4 Panels A-D, 175 x 158 mm)
# ==============================================================================
def make_figure_3(py, df_etio):
    fig = plt.figure(figsize=(175 * MM_TO_IN, 160 * MM_TO_IN))
    gs_top = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.04], wspace=0.32,
                      left=0.085, right=0.915, top=0.935, bottom=0.56)
    gs_bot = GridSpec(1, 2, figure=fig, width_ratios=[0.95, 1.05], wspace=0.48,
                      left=0.175, right=0.975, top=0.445, bottom=0.075)

    # --- Panel A: CheckMate 9DW ---
    axA = fig.add_subplot(gs_top[0, 0])
    despine(axA)
    cm = py["module2"]["nph"]["checkmate_9dw"]
    H_c_24, H_e_24 = -math.log(0.39), -math.log(0.49)
    H_c_36, H_e_36 = -math.log(0.24), -math.log(0.38)
    H_c_0_6 = (H_e_24 - 0.61 * H_c_24) / (1.65 - 0.61)
    lam_c_0_6 = H_c_0_6 / 6.0
    lam_c_6_24 = (H_c_24 - H_c_0_6) / 18.0
    lam_c_24_36, lam_e_24_36 = (H_c_36 - H_c_24) / 12.0, (H_e_36 - H_e_24) / 12.0

    def cm_s(t, exp=True):
        if t <= 6.0: return math.exp(-lam_c_0_6 * (1.65 if exp else 1.0) * t)
        if t <= 24.0:
            return math.exp(-(1.65 * H_c_0_6 + 0.61 * lam_c_6_24 * (t - 6.0))) if exp else math.exp(-(H_c_0_6 + lam_c_6_24 * (t - 6.0)))
        return math.exp(-(H_e_24 + lam_e_24_36 * (t - 24.0))) if exp else math.exp(-(H_c_24 + lam_c_24_36 * (t - 24.0)))

    ts = np.linspace(0, 36, 361)
    se = np.array([cm_s(t, True) * 100 for t in ts])
    sc = np.array([cm_s(t, False) * 100 for t in ts])
    tc = cm["t_cross_months"]
    stc = cm_s(tc, True) * 100

    axA.axvspan(0, 6, color="#FDEDEC", alpha=0.65, zorder=0)
    axA.axvline(6.0, color=C_RED, ls=":", lw=0.85, zorder=1)
    axA.fill_between(ts, sc, se, where=(se < sc), color=C_RED, alpha=0.14, zorder=1)
    axA.fill_between(ts, sc, se, where=(se >= sc), color=C_TEAL, alpha=0.14, zorder=1)
    axA.plot(ts, se, color=C_NAVY, lw=1.65, label="Nivolumab + Ipilimumab", zorder=4)
    axA.plot(ts, sc, color=C_SLATE, lw=1.35, ls="--", label="Lenvatinib or Sorafenib", zorder=3)
    axA.scatter([24, 36], [49, 38], s=24, color=C_NAVY, edgecolors="#111111", lw=0.45, zorder=5)
    axA.scatter([24, 36], [39, 24], s=24, color=C_SLATE, edgecolors="#111111", lw=0.45, zorder=5)
    axA.scatter([tc], [stc], s=40, marker="X", color=C_RED, edgecolors="#111111", lw=0.45, zorder=6)

    axA.annotate(f"Cross t* = {rhu(tc,1)} mo\n(95% CI {rhu(cm['t_cross_boot_ci95'][0],1)}–{rhu(cm['t_cross_boot_ci95'][1],1)})",
                 xy=(tc, stc), xytext=(14.5, 76), fontsize=6.3, fontweight="bold", color=C_RED,
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8))
    axA.text(3.0, 29, "0–6 mo\nHR 1.65", fontsize=6.1, color=C_RED, fontweight="bold", ha="center", va="center")
    axA.text(24.8, 55.5, "49% vs 39%\n(>6 mo HR 0.61)", fontsize=6.0, color=C_NAVY, ha="center")
    axA.text(35.5, 11.0, f"36m ΔRMST\n+{rhu(cm['rmst']['tau_36m']['delta_rmst'],2)} mo", fontsize=6.2, color=C_TEAL, fontweight="bold", ha="right")

    axA.set_xlim(0, 37); axA.set_ylim(0, 103)
    axA.set_xticks([0, 6, 12, 18, 24, 30, 36]); axA.set_yticks([0, 25, 50, 75, 100])
    axA.tick_params(labelsize=7.0)
    axA.set_xlabel("Time Since Randomization (Months)", fontsize=7.5)
    axA.set_ylabel("Modeled Overall Survival (%)", fontsize=7.5)
    axA.set_title("CheckMate 9DW: Early-Crossing NPH", fontsize=8.2, fontweight="bold", pad=5, loc="left")
    axA.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.1, borderpad=0.28)
    fig.text(0.02, 0.96, "A", fontsize=11, fontweight="bold", va="top", ha="left")

    # --- Panel B: HIMALAYA STRIDE (Clean contrast + no right clip!) ---
    axB = fig.add_subplot(gs_top[0, 1])
    axB.spines["top"].set_visible(False)
    him = py["module2"]["nph"]["himalaya_stride"]["intervals"]
    x_iv = np.arange(len(him))
    iv_hrs = [h["interval_hr"] for h in him]
    cum_drmst = [h["cum_delta_rmst"] for h in him]
    iv_lbls = [h["interval"].replace("-", "–") + "m" for h in him]

    axB.bar(x_iv, iv_hrs, width=0.50, color="#6D87A8", alpha=0.85, edgecolor=C_NAVY, lw=0.7, label="Interval OS HR", zorder=2)
    axB.axhline(1.0, color=C_REF, ls="--", lw=0.85, zorder=1)
    y_hr_pos = [0.68, 0.64, 0.24, 0.36, 0.28]
    for xi, hr_v, yh in zip(x_iv, iv_hrs, y_hr_pos):
        axB.text(xi, yh, rhu(hr_v, 2), ha="center", va="center", fontsize=6.5, color="white", fontweight="bold", zorder=4)

    axB2 = axB.twinx()
    axB2.spines["top"].set_visible(False)
    axB2.plot(x_iv, cum_drmst, color=C_RED, lw=1.6, marker="D", markersize=4.8,
              markeredgecolor="#111111", markeredgewidth=0.45, label="Cumulative ΔRMST (mo)", zorder=5)
    for xi, dm in zip(x_iv, cum_drmst):
        axB2.text(xi, dm + 0.34, f"+{rhu(dm,2)}", ha="center", va="bottom", fontsize=6.4, color=C_RED,
                  fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.88), zorder=6)

    axB.set_ylim(0, 1.22); axB2.set_ylim(0, 6.4)
    axB.set_xticks(x_iv); axB.set_xticklabels(iv_lbls, fontsize=7.0)
    axB.set_ylabel("Actuarial Interval OS HR", fontsize=7.5, color=C_NAVY)
    axB2.set_ylabel("Cumulative ΔRMST (Months)", fontsize=7.5, color=C_RED, labelpad=6)
    axB.tick_params(axis="y", labelsize=7.0, colors=C_NAVY)
    axB2.tick_params(axis="y", labelsize=7.0, colors=C_RED)
    axB.set_xlabel("Follow-Up Interval (PFS HR = 0.90; 5-Yr OS 19.6% vs 9.4%)", fontsize=7.1)
    axB.set_title("HIMALAYA STRIDE: Delayed-Tail Strengthening", fontsize=8.2, fontweight="bold", pad=5, loc="left")
    h1, l1 = axB.get_legend_handles_labels(); h2, l2 = axB2.get_legend_handles_labels()
    axB.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.1, borderpad=0.28)
    fig.text(0.495, 0.96, "B", fontsize=11, fontweight="bold", va="top", ha="left")

    # --- Panel C: Viral vs Non-Viral Etiology ---
    axC = fig.add_subplot(gs_bot[0, 0])
    despine(axC)
    et_os = df_etio[df_etio["endpoint"] == "OS"].sort_values("rhr_viral_vs_nonviral", ascending=True).reset_index(drop=True)
    et_tc = df_etio[df_etio["endpoint"] == "PFS"].reset_index(drop=True)
    p_all8 = py["module2"]["etiology"]["os_all_8"]["rhr_v_nv"]
    p_no7  = py["module2"]["etiology"]["os_no_ctla4_7"]["rhr_v_nv"]
    p_tc2  = py["module2"]["etiology"]["tace_pfs_2"]["rhr_v_nv"]

    y = 0.0
    yticks_e, ylbls_e, ycols_e, ywts_e = [], [], [], []
    axC.axvline(1.0, color=C_REF, ls="--", lw=0.85, zorder=1)
    for _, r in et_os.iterrows():
        lo = math.exp(math.log(r["rhr_viral_vs_nonviral"]) - 1.96 * r["se_log_int"])
        hi = math.exp(math.log(r["rhr_viral_vs_nonviral"]) + 1.96 * r["se_log_int"])
        col = C_TEAL if "CTLA-4" in r["mech"] else C_NAVY
        axC.plot([max(lo, 0.22), min(hi, 2.38)], [y, y], color=col, lw=0.95, zorder=3)
        axC.scatter([r["rhr_viral_vs_nonviral"]], [y], s=20, color=col, edgecolors="#111111", lw=0.4, zorder=4)
        yticks_e.append(y); ylbls_e.append(r["trial"]); ycols_e.append("#111111"); ywts_e.append("normal")
        y += 0.80
    for nm, m, col, pfmt in [
        ("Pooled OS (k = 8)", p_all8, C_RED, f"{rhu(p_all8['est'],3)} (P = {rhu(p_all8['p_hk'],3)})"),
        ("PD-(L)1-based,\nno CTLA-4 (k = 7)", p_no7, C_AMBER, f"{rhu(p_no7['est'],3)} (P = {rhu(p_no7['p_hk'],3)})"),
    ]:
        y += 0.16
        axC.plot([max(m["ci_lo_hk"], 0.22), min(m["ci_hi_hk"], 2.38)], [y, y], color=col, lw=1.5, zorder=3)
        axC.scatter([m["est"]], [y], s=32, marker="D", color=col, edgecolors="#111111", lw=0.45, zorder=5)
        axC.text(2.88, y, pfmt, fontsize=6.1, fontweight="bold", va="center", ha="left", color=col)
        yticks_e.append(y); ylbls_e.append(nm); ycols_e.append(col); ywts_e.append("bold")
        y += 0.92
    axC.axhline(y - 0.35, color="#CCCCCC", lw=0.6)
    y += 0.22
    for _, r in et_tc.iterrows():
        lo = math.exp(math.log(r["rhr_viral_vs_nonviral"]) - 1.96 * r["se_log_int"])
        hi = math.exp(math.log(r["rhr_viral_vs_nonviral"]) + 1.96 * r["se_log_int"])
        axC.plot([max(lo, 0.22), min(hi, 2.38)], [y, y], color=C_PURPLE, lw=0.95, zorder=3)
        axC.scatter([r["rhr_viral_vs_nonviral"]], [y], s=20, color=C_PURPLE, edgecolors="#111111", lw=0.4, zorder=4)
        yticks_e.append(y); ylbls_e.append(r["trial"] + " (PFS)"); ycols_e.append("#111111"); ywts_e.append("normal")
        y += 0.80
    # Lower 95% CI = 0.242 is fully inside visible range [0.21, 2.38]; only upper limit 5.39 is arrow-truncated!
    axC.plot([p_tc2["ci_lo_hk"], 2.38], [y, y], color=C_PURPLE, lw=1.5, zorder=3)
    axC.scatter([2.38], [y], s=18, marker=">", color=C_PURPLE, zorder=5)
    axC.scatter([p_tc2["est"]], [y], s=32, marker="D", color=C_PURPLE, edgecolors="#111111", lw=0.45, zorder=5)
    axC.text(2.88, y, f"{rhu(p_tc2['est'],3)} (P = {rhu(p_tc2['p_hk'],2)})", fontsize=6.1, fontweight="bold", va="center", ha="left", color=C_PURPLE)
    yticks_e.append(y); ylbls_e.append("TACE+IO PFS (k = 2)*"); ycols_e.append(C_PURPLE); ywts_e.append("bold")

    clean_log_x(axC, [0.25, 0.5, 0.75, 1.0, 1.5, 2.4], ["0.25", "0.50", "0.75", "1.0", "1.5", "2.4"], fontsize=6.7)
    axC.set_xlim(0.21, 8.8)
    axC.set_ylim(y + 0.75, -0.65)
    axC.set_yticks(yticks_e); axC.set_yticklabels(ylbls_e, fontsize=6.3)
    for tk, c, w in zip(axC.get_yticklabels(), ycols_e, ywts_e):
        tk.set_color(c); tk.set_fontweight(w)
    axC.tick_params(axis="y", length=0, pad=3)
    axC.spines["left"].set_visible(False)
    axC.set_xlabel(r"Interaction RHR ($\mathrm{HR}_{\mathrm{viral}} / \mathrm{HR}_{\mathrm{non\text{-}viral}}$; < 1 Favors Viral)", fontsize=7.0)
    axC.set_title("Viral vs Non-Viral Etiology Interaction", fontsize=8.2, fontweight="bold", pad=6, loc="left")
    fig.text(0.02, 0.47, "C", fontsize=11, fontweight="bold", va="top", ha="left")

    # --- Panel D: ESMO-MCBS v2.0 + Transatlantic Status ---
    axD = fig.add_subplot(gs_bot[0, 1])
    despine(axD)
    sc_order = [
        ("IMbrave150 (1L)", 5.0, "Gr 5 · OS [FDA+/EMA+]", C_TEAL),
        ("HIMALAYA STRIDE (1L)", 5.0, "Gr 5/A · OS [FDA+/EMA+]", C_TEAL),
        ("HIMALAYA Durva (1L)", 4.0, "Gr 4 · OS [EMA-only]", C_TEAL),
        ("CheckMate 9DW (1L)", 3.0, "Gr 3 · OS [FDA+/EMA+]", C_NAVY),
        ("SHARP (1L)", 3.0, "Gr 3 · OS [FDA+/EMA+]", C_NAVY),
        ("CELESTIAL (2L)", 3.0, "Gr 3 · OS [FDA+/EMA+]", C_NAVY),
        ("RESORCE (2L)", 3.0, "Gr 3 · OS [FDA+/EMA+]", C_NAVY),
        ("CheckMate 040 C4*", 3.0, "Gr 3 · ORR [FDA AA]", C_AMBER),
        ("KEYNOTE-394 (2L)", 2.0, "Gr 2 · OS [FDA HBV+]", C_AMBER),
        ("REACH-2 (2L)", 1.0, "Gr 1 · OS [FDA+/EMA+]", C_SLATE),
        ("REFLECT (1L)", 0.18, "NEB · OS NI [FDA+/EMA+]", C_RED),
    ]
    ys = np.arange(len(sc_order))
    axD.axvline(4.0, color=C_TEAL, ls="--", lw=0.9, alpha=0.55, zorder=1)
    axD.barh(ys, [x[1] for x in sc_order], height=0.60, color=[x[3] for x in sc_order],
             alpha=0.82, edgecolor="#111111", lw=0.45, zorder=3)
    for yy, (nm, val, glbl, col) in enumerate(sc_order):
        axD.text(max(val, 0.28) + 0.14, yy, glbl, fontsize=6.0, va="center", ha="left",
                 color="#111111", fontweight="bold" if val >= 4.0 or "NEB" in glbl else "normal",
                 bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=1.0), zorder=5)
    # Clean SCB callout box in empty lower-right corner (x=6.8..10.2, y=8.5..10.5) — ZERO overlap!
    axD.text(9.85, 9.6, "Substantial Benefit (≥4)\n3/10 Ph3 HCC (30.0%)\nvs 48.1% Non-HCC Ph3",
             fontsize=5.9, color=C_TEAL, fontweight="bold", ha="right", va="center",
             bbox=dict(facecolor="#F4FAF9", edgecolor=C_TEAL, lw=0.6, pad=2.5), zorder=5)

    axD.set_xlim(0, 10.1)
    axD.set_ylim(len(sc_order) - 0.3, -0.7)
    axD.set_xticks([0, 1, 2, 3, 4, 5])
    axD.set_xticklabels(["NEB", "1", "2", "3", "4", "5"], fontsize=7.0)
    axD.set_yticks(ys)
    axD.set_yticklabels([x[0] for x in sc_order], fontsize=6.3)
    axD.tick_params(axis="y", length=0, pad=3)
    axD.spines["left"].set_visible(False)
    axD.set_xlabel("ESMO-MCBS v2.0 Grade (*Single-Arm Phase 1/2)", fontsize=7.1)
    axD.set_title("ESMO-MCBS v2.0 & Regulatory Alignment", fontsize=8.2, fontweight="bold", pad=6, loc="left")
    fig.text(0.515, 0.47, "D", fontsize=11, fontweight="bold", va="top", ha="left")

    fig.savefig(OUT / "Figure_3.pdf", format="pdf")
    fig.savefig(PREV / "Figure_3.png", dpi=300)
    plt.close(fig)


# ==============================================================================
# SUPPLEMENTARY FIGURE S1 (300 DPI PNG)
# ==============================================================================
def make_supp_fig_s1(py):
    fig = plt.figure(figsize=(175 * MM_TO_IN, 98 * MM_TO_IN))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.0], wspace=0.40,
                  left=0.22, right=0.96, top=0.88, bottom=0.15)

    axA = fig.add_subplot(gs[0, 0])
    despine(axA)
    blks = py["module1"]["blocks"]
    items = [
        ("All Landmark Paired (k=19)", blks["landmark_all_19"]["pooled_rhr_all"], C_NAVY),
        ("Surrogate-Positive (k=11)", blks["landmark_all_19"]["pooled_rhr_surr_pos"], C_RED),
        ("Curative Adjuvant (k=3)", blks["setting_Adjuvant"]["pooled_rhr_all"], C_PURPLE),
        ("TACE+IO: LEAP-012 (k=1)", blks["setting_TACE_IO"]["pooled_rhr_all"], C_AMBER),
        ("1L Systemic All (k=10)", blks["setting_1L_Systemic"]["pooled_rhr_all"], C_NAVY),
        ("2L Systemic All (k=5)", blks["setting_2L_Systemic"]["pooled_rhr_all"], C_TEAL),
        ("Adv. IO-Based Surr+ (k=6)", blks["class_IO_based_advanced"]["pooled_rhr_surr_pos"], C_TEAL),
        ("Adv. Anti-Angio. Mono (k=4)", blks["class_TKI_VEGFR_advanced"]["pooled_rhr_surr_pos"], C_RED),
        ("All-Era Expanded (k=28)", blks["registry_expanded_all"]["pooled_rhr_all"], C_SLATE),
    ]
    axA.axvline(1.0, color=C_REF, ls="--", lw=0.85)
    for i, (lbl, m, col) in enumerate(items):
        axA.plot([m["ci_lo_hk"], m["ci_hi_hk"]], [i, i], color=col, lw=1.35, zorder=3)
        axA.scatter([m["est"]], [i], s=28, marker="D", color=col, edgecolors="#111111", lw=0.45, zorder=4)
        axA.text(2.05, i, f"{rhu(m['est'],3)} ({rhu(m['ci_lo_hk'],3)}–{rhu(m['ci_hi_hk'],3)})",
                 fontsize=6.1, va="center", ha="left")
    axA.set_yticks(range(len(items))); axA.set_yticklabels([x[0] for x in items], fontsize=6.8)
    clean_log_x(axA, [0.75, 1.0, 1.25, 1.5, 2.0], ["0.75", "1.00", "1.25", "1.50", "2.00"], fontsize=6.9)
    axA.set_xlim(0.70, 4.35); axA.set_ylim(len(items) - 0.3, -0.7)
    axA.set_xlabel("Pooled Attenuation RHR (REML–HK 95% CI)", fontsize=7.3)
    p_mr_line = rhu(py["module1"]["metareg_advanced"]["all_15_advanced"]["line_adjusted_antiangio"]["coefs"]["antiangio_vs_io"]["p_hk"], 4)
    axA.set_title(f"Pooled Attenuation (Line-Adj. P = {p_mr_line})", fontsize=7.5, fontweight="bold", loc="left", pad=6)
    fig.text(0.02, 0.94, "A", fontsize=11, fontweight="bold", va="top", ha="left")

    axB = fig.add_subplot(gs[0, 1])
    despine(axB)
    drift = [
        ("IMbrave050 (RFS)", 0.72, 0.90, C_RED),
        ("LEAP-012 (OS)", 0.80, 0.98, C_RED),
        ("COSMIC-312 (OS)", 0.90, 0.99, C_RED),
        ("IMbrave150 (OS)", 0.58, 0.66, C_AMBER),
        ("CARES-310 (OS)", 0.62, 0.64, C_NAVY),
        ("HIMALAYA (OS)", 0.78, 0.76, C_TEAL),
    ]
    axB.axvline(1.0, color=C_REF, ls="--", lw=0.85)
    for i, (nm, e_hr, m_hr, col) in enumerate(drift):
        axB.annotate("", xy=(m_hr, i), xytext=(e_hr, i),
                     arrowprops=dict(arrowstyle="-|>,head_length=0.33,head_width=0.19", color=col, lw=1.3, shrinkA=2.8, shrinkB=3.2))
        axB.scatter([e_hr], [i], s=26, facecolors="white", edgecolors=C_NAVY, lw=1.05, zorder=4)
        axB.scatter([m_hr], [i], s=30, marker="D", color=col, edgecolors="#111111", lw=0.45, zorder=5)
        axB.text(1.02, i, f"{rhu(e_hr,2)} → {rhu(m_hr,2)}", fontsize=6.4, va="center", ha="left", color=col, fontweight="bold")
    axB.set_yticks(range(len(drift))); axB.set_yticklabels([x[0] for x in drift], fontsize=6.8)
    axB.set_xlim(0.50, 1.25); axB.set_ylim(len(drift) - 0.3, -0.7)
    axB.set_xticks([0.55, 0.70, 0.85, 1.00]); axB.set_xticklabels(["0.55", "0.70", "0.85", "1.00"], fontsize=6.9)
    axB.set_xlabel("HR (Circle = Interim; Diamond = Mature)", fontsize=7.2)
    axB.set_title("Temporal Drift (6 Dual-Readout RCTs)", fontsize=7.9, fontweight="bold", loc="left", pad=6)
    fig.text(0.555, 0.94, "B", fontsize=11, fontweight="bold", va="top", ha="left")

    fig.savefig(OUT / "Figure_S1.png", dpi=300)
    plt.close(fig)


# ==============================================================================
# SUPPLEMENTARY FIGURE S2 (300 DPI PNG)
# ==============================================================================
def make_supp_fig_s2(py, df_tp):
    fig = plt.figure(figsize=(175 * MM_TO_IN, 108 * MM_TO_IN))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[0.90, 1.20], wspace=0.48,
                  left=0.085, right=0.975, top=0.89, bottom=0.14)

    axA = fig.add_subplot(gs[0, 0])
    despine(axA)
    rhos = [0.0, 0.3, 0.5, 0.7, 0.8]
    rs = py["module1"]["rho_sensitivity"]
    y_all = [rs[f"rho_{str(r).replace('.','p')}"]["all_paired"]["est"] for r in rhos]
    lo_all = [rs[f"rho_{str(r).replace('.','p')}"]["all_paired"]["ci_lo_hk"] for r in rhos]
    hi_all = [rs[f"rho_{str(r).replace('.','p')}"]["all_paired"]["ci_hi_hk"] for r in rhos]
    y_pos = [rs[f"rho_{str(r).replace('.','p')}"]["surr_positive"]["est"] for r in rhos]
    lo_pos = [rs[f"rho_{str(r).replace('.','p')}"]["surr_positive"]["ci_lo_hk"] for r in rhos]
    hi_pos = [rs[f"rho_{str(r).replace('.','p')}"]["surr_positive"]["ci_hi_hk"] for r in rhos]

    axA.axhline(1.0, color=C_REF, ls="--", lw=0.85)
    axA.errorbar([r - 0.016 for r in rhos], y_pos,
                 yerr=[np.array(y_pos) - np.array(lo_pos), np.array(hi_pos) - np.array(y_pos)],
                 fmt="D-", color=C_RED, capsize=2.8, lw=1.3, markersize=4.5, label="Surrogate-Positive (k = 11)")
    axA.errorbar([r + 0.016 for r in rhos], y_all,
                 yerr=[np.array(y_all) - np.array(lo_all), np.array(hi_all) - np.array(y_all)],
                 fmt="o-", color=C_NAVY, capsize=2.8, lw=1.3, markersize=4.5, label="All Paired Landmark (k = 19)")
    axA.set_xticks(rhos); axA.set_xticklabels([f"{r:.1f}" for r in rhos], fontsize=7.0)
    axA.set_ylim(0.92, 1.56); axA.tick_params(axis="y", labelsize=7.0)
    axA.set_xlabel("Assumed Within-Trial Correlation (ρ)", fontsize=7.4)
    axA.set_ylabel("Pooled Attenuation RHR (REML–HK 95% CI)", fontsize=7.4)
    axA.set_title("RHR Invariance Across ρ = 0.0–0.8", fontsize=8.0, fontweight="bold", loc="left", pad=6)
    axA.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.2)
    fig.text(0.02, 0.945, "A", fontsize=11, fontweight="bold", va="top", ha="left")

    axB = fig.add_subplot(gs[0, 1])
    despine(axB)
    df_s = df_tp.sort_values(["bound_status", "lambda_star_primary"], ascending=[True, True]).reset_index(drop=True)
    axB.axvline(2.5, color=C_RED, ls="--", lw=0.9)
    for i, r in df_s.iterrows():
        l_pri = min(float(r["lambda_star_primary"]), 18.0)
        l_hlf = min(float(r["lambda_star_half"]) if pd.notna(r["lambda_star_half"]) else 18.0, 18.0)
        l_pae = min(float(r["lambda_star_unbounded_pae"]) if pd.notna(r["lambda_star_unbounded_pae"]) else 18.0, 18.0)
        axB.plot([l_pae, l_hlf], [i, i], color="#BBBBBB", lw=1.0, zorder=2)
        axB.scatter([l_pae], [i], s=22, marker="^", color=C_AMBER, zorder=3, label=r"Unrestricted $p_{\mathrm{AE,E}}$" if i == 0 else None)
        axB.scatter([l_pri], [i], s=28, marker="o" if r["bound_status"] == "radiographically_bounded" else "s",
                    color=C_NAVY if r["bound_status"] == "radiographically_bounded" else C_SLATE,
                    edgecolors="#111111", lw=0.45, zorder=4, label="Primary Scenario" if i == 0 else None)
        axB.scatter([l_hlf], [i], s=24, marker="D", facecolors="white", edgecolors=C_TEAL, lw=1.0, zorder=4, label="50% Exposure" if i == 0 else None)
    short_nm = lambda s: "IMbrave050*" if "IMbrave050" in s else s
    axB.set_yticks(range(len(df_s)))
    axB.set_yticklabels([f"{short_nm(r['trial'])} ({'A' if r['bound_status']=='radiographically_bounded' else 'B'})" for _, r in df_s.iterrows()], fontsize=6.6)
    clean_log_x(axB, [1.0, 1.5, 2.5, 5.0, 10.0, 18.0], ["1.0", "1.5", "2.5", "5.0", "10", "18+"], fontsize=6.9)
    axB.set_xlim(0.95, 22.0); axB.set_ylim(len(df_s) - 0.3, -0.7)
    axB.set_xlabel("Tipping-Point Multiplier λ* (A = Imaging-Derived; B = Proxy; *Interim)", fontsize=6.9)
    axB.set_title("Censoring Sensitivity Across Exposure Scenarios", fontsize=7.9, fontweight="bold", loc="left", pad=6)
    axB.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.1)
    fig.text(0.455, 0.945, "B", fontsize=11, fontweight="bold", va="top", ha="left")

    fig.savefig(OUT / "Figure_S2.png", dpi=300)
    plt.close(fig)


# ==============================================================================
# SUPPLEMENTARY FIGURE S3 (300 DPI PNG)
# ==============================================================================
def make_supp_fig_s3(py):
    fig = plt.figure(figsize=(175 * MM_TO_IN, 95 * MM_TO_IN))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.08, 1.0], wspace=0.40,
                  left=0.20, right=0.96, top=0.88, bottom=0.15)

    axA = fig.add_subplot(gs[0, 0])
    despine(axA)
    et = py["module2"]["etiology"]
    nv8 = et["os_all_8"]["nonviral"]
    nv7 = et["os_no_ctla4_7"]["nonviral"]
    rows = [
        ("HBV OS (k = 8)", et["os_all_8"]["hbv"]["est"], et["os_all_8"]["hbv"]["ci_lo_mkh"], et["os_all_8"]["hbv"]["ci_hi_mkh"], None, None, C_NAVY),
        ("HCV OS (k = 7)", et["os_all_8"]["hcv"]["est"], et["os_all_8"]["hcv"]["ci_lo_mkh"], et["os_all_8"]["hcv"]["ci_hi_mkh"], None, None, C_NAVY),
        ("Combined Viral OS (k = 8)*", et["os_all_8"]["viral"]["est"], et["os_all_8"]["viral"]["ci_lo_mkh"], et["os_all_8"]["viral"]["ci_hi_mkh"], None, None, C_TEAL),
        ("Non-Viral OS (k = 8, mKH)", nv8["est"], nv8["ci_lo_mkh"], nv8["ci_hi_mkh"], nv8["ci_lo_hk"], nv8["ci_hi_hk"], C_AMBER),
        ("Non-Viral, no CTLA-4 (k = 7)", nv7["est"], nv7["ci_lo_mkh"], nv7["ci_hi_mkh"], nv7["ci_lo_hk"], nv7["ci_hi_hk"], C_RED),
        ("HIMALAYA Non-Viral (k = 1)", 0.77, 0.59, 1.00, None, None, C_PURPLE),
    ]
    axA.axvline(1.0, color=C_REF, ls="--", lw=0.85)
    for i, (lbl, est, lo, hi, lo_hk, hi_hk, col) in enumerate(rows):
        if lo_hk is not None:
            axA.plot([lo, hi], [i, i], color=col, lw=1.1, ls="--", zorder=2)
            axA.plot([lo_hk, hi_hk], [i, i], color=col, lw=1.9, zorder=3)
        else:
            axA.plot([lo, hi], [i, i], color=col, lw=1.45, zorder=3)
        axA.scatter([est], [i], s=30, marker="D", color=col, edgecolors="#111111", lw=0.45, zorder=4)
        txt = f"{rhu(est,3)} ({rhu(lo,3)}–{rhu(hi,3)})"
        axA.text(1.09, i, txt, fontsize=6.1, va="center", ha="left")
    axA.set_yticks(range(len(rows))); axA.set_yticklabels([r[0] for r in rows], fontsize=6.5)
    axA.set_xlim(0.45, 1.66); axA.set_ylim(len(rows) - 0.3, -0.7)
    axA.set_xticks([0.5, 0.7, 0.9, 1.0]); axA.set_xticklabels(["0.50", "0.70", "0.90", "1.00"], fontsize=6.9)
    axA.set_xlabel("Pooled OS HR (mKH 95% CI; thick = untruncated HK)", fontsize=6.8)
    axA.set_title("Immunotherapy OS Benefit by Etiology", fontsize=7.9, fontweight="bold", loc="left", pad=6)
    fig.text(0.02, 0.94, "A", fontsize=11, fontweight="bold", va="top", ha="left")

    axB = fig.add_subplot(gs[0, 1])
    despine(axB)
    lags = sorted(py["module3_regulatory"]["lags"], key=lambda x: x["lag_days"])
    ys = np.arange(len(lags))
    vals = [x["lag_days"] for x in lags]
    cols = [C_TEAL if v < 0 else (C_SLATE if v == 0 else C_NAVY) for v in vals]
    med_lag = py["module3_regulatory"]["median_lag_days"]
    iqr_lo, iqr_hi = py["module3_regulatory"]["iqr_lag_days"]
    axB.axvline(0.0, color="#111111", lw=0.8)
    axB.axvline(med_lag, color=C_RED, ls="--", lw=0.95)
    axB.barh(ys, vals, height=0.56, color=cols, alpha=0.82, edgecolor="#111111", lw=0.45, zorder=3)
    for i, x in enumerate(lags):
        v = x["lag_days"]
        off = 5 if v >= 0 else -5
        ha = "left" if v >= 0 else "right"
        sign = "+" if v > 0 else ("−" if v < 0 else "")
        axB.text(v + off, i, f"{sign}{abs(v)} d", fontsize=6.4, va="center", ha=ha, fontweight="bold")
    axB.text(med_lag + 6, 0.55, f"Median +{rhu(med_lag,0)} d\n(IQR {rhu(iqr_lo,1)} to +{rhu(iqr_hi,1)} d)",
             fontsize=6.0, color=C_RED, fontweight="bold", va="center", ha="left",
             bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.9))
    axB.set_yticks(ys); axB.set_yticklabels([x["trial"] for x in lags], fontsize=6.8)
    axB.set_xlim(-108, 225); axB.tick_params(axis="x", labelsize=6.9)
    axB.set_xlabel("Exact EMA-Minus-FDA Lag (Calendar Days)", fontsize=7.1)
    axB.set_title("Exact Transatlantic Lag (7 Shared Indications)", fontsize=7.8, fontweight="bold", loc="left", pad=6)
    fig.text(0.555, 0.94, "B", fontsize=11, fontweight="bold", va="top", ha="left")

    fig.savefig(OUT / "Figure_S3.png", dpi=300)
    plt.close(fig)


def main():
    py, df_all, df_lm20, df_mrec_pfs, df_mrec_orr, df_flow, df_tp, df_etio = load_data()
    make_figure_1(py, df_all, df_lm20, df_mrec_pfs, df_mrec_orr)
    make_figure_2(py, df_flow, df_tp)
    make_figure_3(py, df_etio)
    make_supp_fig_s1(py)
    make_supp_fig_s2(py, df_tp)
    make_supp_fig_s3(py)
    print("=== FIGURES GENERATED ===")


if __name__ == "__main__":
    main()
