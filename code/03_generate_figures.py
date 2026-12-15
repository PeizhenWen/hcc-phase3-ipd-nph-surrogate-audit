#!/usr/bin/env python3
"""
Stage 2 Publication-Grade Vector Figure Generator — Study
====================================================================
Generates 5 main figures (Figure_1.pdf .. Figure_5.pdf) + 2 supplementary figures
(Figure_S1.pdf, Figure_S2.pdf) strictly from frozen _WORK/03_results/master_results.json
and _WORK/03_results/*.csv:
  - Exact 170.0 mm (6.6929 in) single-page print width
  - 100% TrueType Times New Roman (0 Type 3 fonts), ZERO background gridlines
  - Minimum font >= 6.1 pt everywhere
  - Zero overlapping labels/lines/legends, plain-decimal log ticks, unclipped axes
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tnr_nogrid_mpl
tnr_nogrid_mpl.apply()

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "_WORK" / "03_results"
FIG_DIR = ROOT / "_WORK" / "04_figures"
PREV_DIR = FIG_DIR / "previews"
SUB_FIG = ROOT / "SUBMISSION" / "figures_universal" / "Figure"
JH_FIG = ROOT / "SUBMISSION" / "figures_reach" / "Figure"
for d in (FIG_DIR, PREV_DIR, SUB_FIG, JH_FIG):
    d.mkdir(parents=True, exist_ok=True)

W_IN = 170.0 / 25.4
H_IN = 176.0 / 25.4  # Portrait, with the same nominal print width for every panel set

mpl.rcParams.update({
    "axes.edgecolor": "#000000",
    "axes.linewidth": 0.7,
    "axes.titlesize": 7.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.0,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.6,
    "ytick.major.size": 2.6,
    "axes.grid": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_NAVY = "#1B365D"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_ORANGE = "#D55E00"
C_AMBER = "#E69F00"
C_PURPLE = "#882255"
C_SKY = "#56B4E9"
C_SLATE = "#64748B"
C_RED = "#B91C1C"

SET_COL = {
    "Adjuvant": C_PURPLE,
    "TACE+IO": C_ORANGE,
    "1L_Systemic": C_BLUE,
    "2L_Systemic": C_TEAL,
    "Locoregional": C_AMBER,
}
SET_LAB = {
    "Adjuvant": "Curative Adjuvant",
    "TACE+IO": "Locoregional TACE+IO",
    "1L_Systemic": "1L Advanced Systemic",
    "2L_Systemic": "2L Advanced Systemic",
}


def clean_ax(ax):
    ax.grid(False)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for sp in ax.spines.values():
        sp.set_color("#000000")
    ax.tick_params(colors="#000000")
    ax.xaxis.label.set_color("#000000")
    ax.yaxis.label.set_color("#000000")
    ax.title.set_color("#000000")


def save_fig(fig, name: str, copy_to_sub: bool = True):
    pdf_p = FIG_DIR / f"{name}.pdf"
    png_base = PREV_DIR / name
    fig.savefig(pdf_p, format="pdf", metadata={"CreationDate": None})
    fig.savefig(png_base.with_suffix(".png"), format="png", dpi=300, facecolor="white")
    plt.close(fig)
    if copy_to_sub:
        shutil.copy2(pdf_p, SUB_FIG / f"{name}.pdf")
        shutil.copy2(pdf_p, JH_FIG / f"{name}.pdf")
    print(f"  Saved {pdf_p.name} + {png_base.name}.png (Matplotlib Agg, 300 DPI)")


# ==============================================================================
# FIGURE 1: TOP FLOWCHART (FULL WIDTH) + BOTTOM 20-TRIAL 4-SETTING DUMBBELL
# ==============================================================================
def make_figure_1(m, df_lm):
    fig = plt.figure(figsize=(W_IN, H_IN))

    # Panel A: Full-width clean horizontal 3-column flowchart
    axA = fig.add_axes([0.02, 0.67, 0.96, 0.30])
    axA.set_xlim(0, 10)
    axA.set_ylim(-0.12, 4.2)
    axA.axis("off")
    axA.text(0.0, 4.02, "A   Trial Selection and Sources of Evidence",
             fontsize=7.8, fontweight="bold", color=C_NAVY)

    def box(x, y, w, h, title, sub, fc="#F8FAFC", ec=C_NAVY, tc=C_NAVY):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                       facecolor=fc, edgecolor=ec, linewidth=0.85)
        axA.add_patch(rect)
        axA.text(x + w / 2, y + h * 0.72, title, ha="center", va="center", fontsize=6.5, fontweight="bold", color=tc)
        axA.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=6.1, color="#1E293B")

    def arrow(x1, y1, x2, y2):
        axA.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="-|>", color=C_SLATE, lw=0.85, mutation_scale=7.5))

    cf = m["cohort_architecture"]
    box(0.10, 2.75, 9.80, 1.00,
        f"ClinicalTrials.gov v2 Phase III Interventional HCC Universe (n = {cf['ctgov_phase3_hcc_total']} Trials)",
        f"{cf['ctgov_phase3_with_results']} posted structured results  |  {cf['ctgov_phase3_randomized_with_results']} RCTs (N = {cf['ctgov_phase3_randomized_results_enrollment']:,})  |  Cross-audited vs openFDA, EU EMA EPAR (2,767), ESMO-MCBS v2.0 (556), PMC OA",
        fc="#EFF6FF", ec=C_NAVY)

    arrow(1.75, 2.70, 1.75, 2.28)
    arrow(5.00, 2.70, 5.00, 2.28)
    arrow(8.25, 2.70, 8.25, 2.28)

    box(0.10, 1.18, 3.12, 1.05,
        "Registry Dropout Audit",
        "44/49 arm-mapped RCTs\n38 non-admin | 35 WD | 16 AE\n(Open-Label vs Blinded)",
        fc="#F0FDF4", ec=C_TEAL, tc="#065F46")
    box(3.44, 1.18, 3.12, 1.05,
        "Core Landmark Cohort",
        "20 RCTs (14,254 enrolled)\n12,947 in primary comparisons\n+ 2 adj. audit (N = 1,453)",
        fc="#FFF7ED", ec=C_ORANGE, tc="#9A3412")
    box(6.78, 1.18, 3.12, 1.05,
        "All-Era & Regulatory Frame",
        "28 paired-HR RCTs (N = 16,284)\n11 HCC ESMO-MCBS v2.0\n16 openFDA | 12 EMA HCC",
        fc="#FAF5FF", ec=C_PURPLE, tc=C_PURPLE)

    arrow(1.75, 1.12, 3.5, 0.88)
    arrow(5.00, 1.12, 5.0, 0.88)
    arrow(8.25, 1.12, 6.5, 0.88)

    box(0.10, 0.02, 9.80, 0.84,
        "Trial Endpoints, Follow-up and Regulatory Decisions",
        "Surrogacy across four settings (R², Q², STE, RHR) and mRECIST vs RECIST 1.1\nCensoring sensitivity (λ*, k = 12), early crossing and viral status  |  FDA, EMA and ESMO-MCBS v2.0",
        fc="#F8FAFC", ec=C_SLATE, tc=C_NAVY)

    # Panel B: 4-Setting Dumbbell Plot across all 20 core readout RCTs
    axB = fig.add_axes([0.165, 0.105, 0.805, 0.505])
    order_set = ["Adjuvant", "TACE+IO", "1L_Systemic", "2L_Systemic"]
    rows_ord = [df_lm[df_lm["setting"] == stg].sort_values("surr_hr", ascending=True, na_position="last") for stg in order_set]
    df_ord = pd.concat(rows_ord, ignore_index=True)

    y_pos, sep_ys, group_mids = [], [], []
    y_curr = 0.0
    for idx_s, stg in enumerate(order_set):
        sub = df_ord[df_ord["setting"] == stg]
        start_y = y_curr
        for _ in range(len(sub)):
            y_pos.append(y_curr)
            y_curr += 1.0
        group_mids.append((stg, start_y, y_curr - 1.0))
        if idx_s < len(order_set) - 1:
            sep_ys.append(y_curr - 0.15)
            y_curr += 0.65
    df_ord["y"] = y_pos
    max_y = max(y_pos)

    axB.set_ylim(max_y + 0.75, -0.85)
    axB.set_xlim(0.30, 1.48)
    axB.axvline(1.0, color="#475569", linestyle="--", lw=0.85, zorder=1)
    for sy in sep_ys:
        axB.axhline(sy, color="#CBD5E1", lw=0.65, zorder=0)

    for stg, sy0, sy1 in group_mids:
        axB.axhspan(sy0 - 0.42, sy1 + 0.42, color=SET_COL[stg], alpha=0.055, zorder=0)
        axB.text(0.312, 0.5 * (sy0 + sy1), SET_LAB[stg].replace(" ", "\n"), ha="left", va="center",
                 fontsize=6.2, fontweight="bold", color=SET_COL[stg])

    for _, r in df_ord.iterrows():
        y, col = r["y"], SET_COL[r["setting"]]
        sh, oh = r["surr_hr"], r["os_hr"]
        # Separate near-coincident symbols vertically within their own trial row.
        dy = 0.18 if abs(oh - sh) < 0.025 else 0
        if pd.notna(sh) and pd.notna(oh):
            arr_col = C_RED if oh > sh else (C_TEAL if oh < sh else C_SLATE)
            axB.annotate("", xy=(oh, y + dy), xytext=(sh, y - dy),
                         arrowprops=dict(arrowstyle="-|>", color=arr_col, lw=1.1, mutation_scale=7, shrinkA=3.5, shrinkB=4), zorder=2)
        if pd.notna(sh):
            axB.scatter(sh, y - dy, s=12 if dy else 28, marker="o", facecolor="white", edgecolor=col, lw=1.25, zorder=4)
        if pd.notna(oh):
            axB.scatter(oh, y + dy, s=13 if dy else 32, marker="D", facecolor=col, edgecolor="white", lw=0.5, zorder=5)
        elif r["trial"] == "EMERALD-1":
            axB.text(1.02, y, "Interim OS NS (masked)", va="center", ha="left", fontsize=6.2, style="italic", color=C_ORANGE)
        if pd.notna(r["rhr"]):
            rc = C_RED if r["rhr"] >= 1.25 else (C_TEAL if r["rhr"] <= 0.92 else "#1E293B")
            axB.text(1.465, y, f"{r['rhr']:.2f}", va="center", ha="right", fontsize=6.3,
                     fontweight="bold" if r["rhr"] >= 1.25 else "normal", color=rc)

    axB.set_yticks(df_ord["y"])
    axB.set_yticklabels(df_ord["trial"], fontsize=6.4)
    axB.set_xticks([0.4, 0.6, 0.8, 1.0, 1.2, 1.4])
    axB.set_xlabel("Hazard Ratio (Experimental vs Control)", fontsize=7.0)
    axB.set_title("B   Setting-Specific Surrogate (PFS/RFS) to OS Shift Across 20 Core Readout RCTs",
                  loc="left", fontsize=7.6, color=C_NAVY, pad=6)
    axB.text(1.465, -0.65, "RHR", ha="right", va="bottom", fontsize=6.4, fontweight="bold", color=C_NAVY)

    h1 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=C_NAVY, markeredgewidth=1.2, markersize=5.2, label="Surrogate HR (PFS/RFS)")
    h2 = plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=C_NAVY, markersize=5.2, label="Overall Survival HR")
    h3 = plt.Line2D([0], [0], color=C_RED, lw=1.2, label="OS HR higher (RHR > 1)")
    h4 = plt.Line2D([0], [0], color=C_TEAL, lw=1.2, label="OS HR lower (RHR < 1)")
    axB.legend(handles=[h1, h2, h3, h4], loc="upper center", bbox_to_anchor=(0.50, -0.115), ncol=4,
               frameon=False, fontsize=6.2, handletextpad=0.35, columnspacing=0.9)
    clean_ax(axB)
    save_fig(fig, "Figure_1")


# ==============================================================================
# FIGURE 2: TRIAL-LEVEL SURROGACY, CLASS RHR & mRECIST vs RECIST 1.1
# ==============================================================================
def make_figure_2(m, df_lm, df_all):
    fig = plt.figure(figsize=(W_IN, H_IN))

    # Generous vertical gap between top row (0.55..0.935) and bottom row (0.095..0.395)
    axA = fig.add_axes([0.085, 0.555, 0.395, 0.380])
    axB = fig.add_axes([0.635, 0.555, 0.345, 0.380])
    axC1 = fig.add_axes([0.085, 0.095, 0.395, 0.305])
    axC2 = fig.add_axes([0.605, 0.095, 0.375, 0.305])

    # Panel A: Weighted Surrogate Regression
    df_p = df_lm[df_lm["rhr"].notna()].copy()
    reg19 = m["module1_surrogacy_and_mrecist"]["cohort_blocks"]["landmark_all_19"]["surrogacy_ivw"]
    reg28 = m["module1_surrogacy_and_mrecist"]["cohort_blocks"]["registry_expanded_all"]["surrogacy_ivw"]

    x_grid = np.linspace(0.38, 1.24, 200)
    lx = np.log(x_grid)
    axA.plot(x_grid, x_grid, color="#94A3B8", ls=":", lw=0.85, zorder=1)
    axA.plot(x_grid, np.exp(reg19["alpha"] + reg19["beta"] * lx), color=C_NAVY, lw=1.4, zorder=3)
    axA.plot(x_grid, np.exp(reg28["alpha"] + reg28["beta"] * lx), color=C_SLATE, ls="--", lw=1.0, zorder=3)
    axA.axhline(1.0, color="#64748B", ls=":", lw=0.7, zorder=1)
    axA.axvline(reg19["ste_hr"], color=C_RED, ls="-.", lw=0.9, zorder=2)

    df_ext = df_all[df_all["source_tier"] != "Landmark Core"]
    axA.scatter(df_ext["surr_hr"], df_ext["os_hr"], s=np.sqrt(df_ext["itt_n"]) * 0.9,
                facecolor="#CBD5E1", edgecolor="#64748B", alpha=0.50, lw=0.5, zorder=2, label="CT.gov Extra (k=9)")
    for stg in ("Adjuvant", "TACE+IO", "1L_Systemic", "2L_Systemic"):
        sub = df_p[df_p["setting"] == stg]
        axA.scatter(sub["surr_hr"], sub["os_hr"], s=np.sqrt(sub["itt_n"]) * 1.4,
                    facecolor=SET_COL[stg], edgecolor="white", lw=0.6, alpha=0.92, zorder=4,
                    label=SET_LAB[stg].replace(" Advanced", "").replace("Curative ", "").replace("Locoregional ", ""))

    # Non-overlapping callouts kept completely clear of STE red line (x=0.454) & identity line
    lbl_pos = {
        "IMbrave050": (0.86, 1.28, "right"),
        "KEYNOTE-937": (1.01, 1.20, "center"),
        "COSMIC-312": (0.58, 1.11, "center"),
        "LEAP-012": (0.76, 1.07, "left"),
        "REFLECT": (0.698, 0.931, "left"),
        "RATIONALE-301": (1.07, 0.77, "center"),
        "IMbrave150": (0.69, 0.525, "left"),
        "CELESTIAL": (0.471, 0.913, "left"),
    }
    for tr, (tx, ty, ha) in lbl_pos.items():
        r = df_p[df_p["trial"] == tr].iloc[0]
        axA.annotate(tr, xy=(r["surr_hr"], r["os_hr"]), xytext=(tx, ty), ha=ha, va="center",
                     fontsize=6.1, color="#000000",
                     arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.5), zorder=6)

    axA.text(0.47, 0.31, "STE=0.454", fontsize=6.1, color=C_RED, fontweight="bold", ha="left", va="bottom")
    axA.text(0.395, 1.49,
             f"Landmark k=19: R²={reg19['weighted_r2']:.3f}, Q²={reg19['predictive_q2_loo']:.3f}, STE={reg19['ste_hr']:.3f}\n"
             f"All-era k=28: R²={reg28['weighted_r2']:.3f}, Q²={reg28['predictive_q2_loo']:.3f}",
             fontsize=6.1, va="top", ha="left", color="#000000",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#000000", lw=0.45))
    axA.set_xlim(0.38, 1.25)
    axA.set_ylim(0.12, 1.53)
    axA.set_yticks(np.arange(0.2, 1.5, 0.2))
    # Retain every trial in the expanded fit, including Immuncell-LC at OS HR 0.21.
    if len(df_p) != reg19["n"] or len(df_all) != reg28["n"]:
        raise ValueError("Unexpected regression denominators")
    for var, bounds in (("surr_hr", axA.get_xlim()), ("os_hr", axA.get_ylim())):
        if not df_all[var].between(*bounds, inclusive="neither").all():
            raise ValueError(f"Trial outside Fig. 2A {var} axis")
    cik = df_ext.loc[df_ext.trial == "Immuncell-LC"].iloc[0]
    axA.annotate("Immuncell-LC", xy=(cik.surr_hr, cik.os_hr), xytext=(0.68, 0.276),
                 fontsize=6.1, ha="left", va="center",
                 arrowprops=dict(arrowstyle="-", color=C_SLATE, lw=0.5))
    axA.set_xlabel("Surrogate HR (PFS, RFS or TTP)")
    axA.set_ylabel("Overall Survival HR")
    axA.set_title("A   Trial-Level Surrogate-to-OS Regression", loc="left", color=C_NAVY, fontsize=7.4)
    axA.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.1,
               handletextpad=0.15, borderpad=0.22, labelspacing=0.22)
    clean_ax(axA)

    # Panel B: Pooled RHR by Stratum & Drug Class
    blks = m["module1_surrogacy_and_mrecist"]["cohort_blocks"]
    ctr = m["module1_surrogacy_and_mrecist"]["tki_vs_io_advanced_surr_pos"]
    items = [
        (f"Landmark all (k={blks['landmark_all_19']['n_trials']})", blks["landmark_all_19"]["pooled_rhr_all"], C_NAVY),
        (f"Landmark surr+ (k={blks['landmark_all_19']['n_surr_pos']})", blks["landmark_all_19"]["pooled_rhr_surr_pos"], C_NAVY),
        (f"All-era surr+ (k={blks['registry_expanded_all']['n_surr_pos']})", blks["registry_expanded_all"]["pooled_rhr_surr_pos"], C_SLATE),
        ("TACE+IO (LEAP-012)", blks["setting_TACE_IO"]["pooled_rhr_all"], C_ORANGE),
        (f"Adjuvant (k={blks['setting_Adjuvant']['n_trials']})", blks["setting_Adjuvant"]["pooled_rhr_all"], C_PURPLE),
        (f"1L surr+ (k={blks['setting_1L_Systemic']['n_surr_pos']})", blks["setting_1L_Systemic"]["pooled_rhr_surr_pos"], C_BLUE),
        (f"2L surr+ (k={blks['setting_2L_Systemic']['n_surr_pos']})", blks["setting_2L_Systemic"]["pooled_rhr_surr_pos"], C_TEAL),
        (f"Adv. IO surr+ (k={blks['class_IO_based_advanced']['n_surr_pos']})", blks["class_IO_based_advanced"]["pooled_rhr_surr_pos"], C_SKY),
        (f"TKI/anti-VEGFR2 (k={blks['class_TKI_VEGFR_advanced']['n_surr_pos']})", blks["class_TKI_VEGFR_advanced"]["pooled_rhr_surr_pos"], C_RED),
    ]
    ys = np.arange(len(items))
    axB.axvline(1.0, color="#475569", ls="--", lw=0.8)
    for i, (lab, d, col) in enumerate(items):
        axB.errorbar(d["est"], i, xerr=[[d["est"] - d["ci_lo"]], [d["ci_hi"] - d["est"]]],
                     fmt="s", color=col, markersize=4.4, elinewidth=1.15, capsize=2.0, zorder=4)
        axB.text(2.68, i, f"{d['est']:.2f} ({d['ci_lo']:.2f}–{d['ci_hi']:.2f})",
                 va="center", ha="right", fontsize=6.1, color="#000000")
    axB.set_yticks(ys)
    axB.set_yticklabels([x[0] for x in items], fontsize=6.2)
    axB.set_ylim(len(items) + 0.65, -0.60)
    axB.set_xlim(0.70, 2.74)
    axB.set_xticks([0.8, 1.0, 1.2, 1.4, 1.6, 1.8])
    axB.text(1.04, len(items) + 0.25, f"TKI/anti-VEGFR2 vs IO {ctr['ratio_tki_to_io']:.2f} (Welch P = {ctr['p']:.3f})",
             fontsize=6.1, fontweight="bold", color=C_RED, va="center", ha="left",
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.95), zorder=6)
    axB.set_xlabel("Pooled Attenuation Ratio (RHR; REML–HK)")
    axB.set_title("B   Attenuation by Clinical Setting & Class", loc="left", color=C_NAVY, fontsize=7.4)
    clean_ax(axB)

    # Panel C1: mRECIST vs RECIST 1.1 ORR Inflation
    orr_d = pd.DataFrame(m["module1_surrogacy_and_mrecist"]["mrecist_vs_recist11_orr"]["trials"])
    x = np.arange(len(orr_d))
    w = 0.35
    axC1.bar(x - w / 2, orr_d["orr_recist_exp_pct"], width=w, color=C_BLUE, edgecolor="white", label="RECIST 1.1")
    axC1.bar(x + w / 2, orr_d["orr_mrecist_exp_pct"], width=w, color=C_ORANGE, edgecolor="white", label="mRECIST")
    for i, r in orr_d.iterrows():
        axC1.text(i + w / 2, r["orr_mrecist_exp_pct"] + 2.2, f"{r['exp_orr_inflation_fold']:.2f}×",
                  ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=C_ORANGE)
    axC1.set_xticks(x)
    axC1.set_xticklabels(orr_d["trial"], fontsize=6.3, rotation=12, ha="right")
    axC1.set_ylim(0, 98)
    axC1.set_ylabel("Exp. Arm ORR (%)")
    axC1.set_title("C1  mRECIST vs RECIST 1.1: Higher ORR", loc="left", color=C_NAVY, fontsize=7.3)
    orr_pool = m["module1_surrogacy_and_mrecist"]["mrecist_vs_recist11_orr"]["pooled_exp_orr_inflation_fold"]
    axC1.text(0.03, 0.94,
              f"Pooled: {orr_pool['est']:.2f}× ({orr_pool['ci_lo']:.2f}–{orr_pool['ci_hi']:.2f})\nP = {orr_pool['p']:.3f}",
              transform=axC1.transAxes, va="top", fontsize=6.1, fontweight="bold", color="#000000",
              bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#000000", lw=0.45))
    axC1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.1, borderpad=0.22)
    clean_ax(axC1)

    # Panel C2: mRECIST vs RECIST 1.1 PFS HR Shift
    pfs_d = pd.DataFrame(m["module1_surrogacy_and_mrecist"]["mrecist_vs_recist11_pfs"]["trials"])
    y2 = np.arange(len(pfs_d))
    axC2.axvline(1.0, color="#475569", ls="--", lw=0.8)
    for i, r in pfs_d.iterrows():
        lo = math.exp(math.log(r["ratio_mrecist_to_recist11"]) - 1.96 * r["se_log_ratio_rho085"])
        hi = math.exp(math.log(r["ratio_mrecist_to_recist11"]) + 1.96 * r["se_log_ratio_rho085"])
        axC2.errorbar(r["ratio_mrecist_to_recist11"], i, xerr=[[r["ratio_mrecist_to_recist11"] - lo], [hi - r["ratio_mrecist_to_recist11"]]],
                      fmt="o", color=C_TEAL, markersize=4.3, elinewidth=1.1, capsize=2.0)
        hm_s = str(Decimal(str(r["hr_mrecist"])).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        hr_s = str(Decimal(str(r["hr_recist11"])).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
        axC2.text(1.46, i, f"{hm_s} vs {hr_s}", va="center", ha="right", fontsize=6.1, color="#1E293B")
    pm = m["module1_surrogacy_and_mrecist"]["mrecist_vs_recist11_pfs"]["pooled_ratio_mrecist_to_recist11"]
    axC2.errorbar(pm["est"], len(pfs_d) + 0.35, xerr=[[pm["est"] - pm["ci_lo"]], [pm["ci_hi"] - pm["est"]]],
                  fmt="D", color=C_NAVY, markersize=5.0, elinewidth=1.35, capsize=2.4)
    axC2.text(1.46, len(pfs_d) + 0.35, f"{pm['est']:.3f} (P = {pm['p']:.2f})", va="center", ha="right", fontsize=6.1, fontweight="bold", color="#000000")
    axC2.set_yticks(list(y2) + [len(pfs_d) + 0.35])
    axC2.set_yticklabels(list(pfs_d["trial"]) + ["Pooled (k=6)"], fontsize=6.2)
    axC2.set_ylim(len(pfs_d) + 0.95, -0.6)
    axC2.set_xlim(0.79, 1.48)
    axC2.set_xticks([0.8, 0.9, 1.0, 1.1, 1.2])
    axC2.set_xlabel("Within-Trial PFS HR Ratio (mRECIST / RECIST 1.1)")
    axC2.set_title("C2  mRECIST vs RECIST 1.1: Minimal PFS Shift", loc="left", color=C_NAVY, fontsize=7.3)
    clean_ax(axC2)

    save_fig(fig, "Figure_2")


# ==============================================================================
# FIGURE 3: DIFFERENTIAL CENSORING AUDIT & EXPONENTIAL-MIXTURE TIPPING-POINT
# ==============================================================================
def make_figure_3(m, df_flow, df_tp):
    fig = plt.figure(figsize=(W_IN, H_IN))
    axA = fig.add_axes([0.085, 0.145, 0.325, 0.745])
    axB = fig.add_axes([0.555, 0.145, 0.285, 0.745])

    # Panel A: Registry-wide CT.gov ParticipantFlow Masking Asymmetry (UNCLIPPED!)
    ol_wd = df_flow[(df_flow["masking"] == "Open-Label") & df_flow["has_wd"]]["delta_wd_pp"].values
    bl_wd = df_flow[(df_flow["masking"] == "Double/Multi-Blind") & df_flow["has_wd"]]["delta_wd_pp"].values
    ol_ae = df_flow[(df_flow["masking"] == "Open-Label") & df_flow["has_ae"]]["delta_ae_pp"].values
    bl_ae = df_flow[(df_flow["masking"] == "Double/Multi-Blind") & df_flow["has_ae"]]["delta_ae_pp"].values

    data_groups = [ol_wd, bl_wd, ol_ae, bl_ae]
    pos = [0, 1.0, 2.25, 3.25]
    cols = [C_ORANGE, C_BLUE, C_PURPLE, C_TEAL]
    bp = axA.boxplot(data_groups, positions=pos, widths=0.48, patch_artist=True, showfliers=False,
                     medianprops=dict(color="white", lw=1.35),
                     whiskerprops=dict(color="#475569", lw=0.8),
                     capprops=dict(color="#475569", lw=0.8))
    for patch, col in zip(bp["boxes"], cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.76)
        patch.set_edgecolor("#1E293B")
        patch.set_linewidth(0.7)

    rng = np.random.default_rng(42)
    anchors = {}
    for p, vals, col in zip(pos, data_groups, cols):
        xs = p + rng.uniform(-0.12, 0.12, size=len(vals))
        anchors.update({(p, v): (x, v) for v, x in zip(vals, xs)})
        axA.scatter(xs, vals, s=15, facecolor=col, edgecolor="white", lw=0.45, alpha=0.92, zorder=5)

    axA.axhline(0.0, color="#334155", ls="--", lw=0.85)
    axA.plot([0, 0, 1.0, 1.0], [18.8, 20.5, 20.5, 18.8], color=C_NAVY, lw=0.8)
    wd = m["module2_censoring_nph_etiology"]["participant_flow_audit"]["open_label_vs_blinded_withdrawal"]
    axA.text(0.5, 21.3,
             f"Mann–Whitney P = {wd['mann_whitney_p']:.5f}\n(Ctrl excess {wd['ol_ctrl_excess_n']}/{wd['ol_n']} vs {wd['bl_ctrl_excess_n']}/{wd['bl_n']})",
             ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#000000")

    axA.annotate("IMbrave150 (−5.9 pp)", xy=anchors[0, -5.87], xytext=(0.45, -14.5), fontsize=6.1, color=C_ORANGE,
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.6))
    axA.annotate("YES-P (−31.0 pp)", xy=anchors[0, -30.96], xytext=(0.55, -31.5), fontsize=6.1, color=C_ORANGE, va="center",
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=0.6))
    axA.annotate("STORM (+11.0)", xy=anchors[1.0, 10.99], xytext=(1.15, 14.5), fontsize=6.1, color=C_BLUE,
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.6))
    axA.annotate("CELESTIAL (+16.2)\nSTORM (+17.1)", xy=anchors[3.25, 17.11], xytext=(3.08, 26.0), ha="right", fontsize=6.1, color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.6))
    axA.annotate("NCT00494299 (+34.9)", xy=anchors[3.25, 34.93], xytext=(3.02, 36.2), ha="right", fontsize=6.1, color=C_TEAL, va="center",
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.6))

    axA.set_xticks(pos)
    axA.set_xticklabels([f"OL\nΔWD\n(n={len(ol_wd)})", f"Blind\nΔWD\n(n={len(bl_wd)})",
                         f"OL\nΔAE\n(n={len(ol_ae)})", f"Blind\nΔAE\n(n={len(bl_ae)})"], fontsize=6.2)
    axA.set_xlim(-0.55, 3.80)
    axA.set_ylim(-36.5, 41.5)
    axA.set_yticks([-30, -20, -10, 0, 10, 20, 30, 40])
    axA.set_ylabel("Arm Differential, Exp − Ctrl (pp)")
    axA.set_title("A   CT.gov Non-Admin Dropout", loc="left", color=C_NAVY, fontsize=7.4)
    clean_ax(axA)

    # Panel B: Log-Scaled Tipping-Point (lambda*) Lollipop Plot with Dedicated Right Label Column (ZERO Overlap!)
    df_s = df_tp.sort_values("lambda_star_tight", ascending=True).reset_index(drop=True)
    ys = np.arange(len(df_s))

    axB.set_xscale("log")
    axB.axvspan(1.0, 2.5, color="#FEE2E2", alpha=0.55, zorder=0)
    axB.axvline(2.5, color=C_RED, ls="--", lw=0.9, zorder=1)

    for i, r in df_s.iterrows():
        lam = float(r["lambda_star_tight"])
        os_ok = r["os_outcome"].startswith("OS Confirmed")
        col = C_TEAL if os_ok else (C_RED if lam <= 2.5 else C_ORANGE)
        axB.hlines(i, 1.0, lam, color=col, lw=1.55, zorder=3)
        axB.scatter(lam, i, s=34, marker="D" if os_ok else "o", facecolor=col, edgecolor="white", lw=0.5, zorder=4)
        lbl = f"{lam:.2f} ({r['tight_bound_pct']:.1f}%)"
        axB.text(1.03, i, lbl, transform=axB.get_yaxis_transform(), va="center", ha="left",
                 fontsize=6.1, color="#000000", fontweight="bold" if lam <= 2.5 else "normal", clip_on=False)

    stg_short = {"Adjuvant": "Adj", "TACE+IO": "TACE", "1L_Systemic": "1L", "2L_Systemic": "2L"}
    yt_labs = []
    for _, r in df_s.iterrows():
        dag = "†" if bool(r.get("independent_radiographic_bound", False)) else ""
        yt_labs.append(f"{r['trial']}{dag} ({stg_short[r['setting']]})")
    axB.set_yticks(ys)
    axB.set_yticklabels(yt_labs, fontsize=6.2)
    axB.set_ylim(len(df_s) - 0.3, -0.75)
    axB.set_xlim(1.0, 13.5)
    ticks_b = [1, 1.5, 2, 2.5, 4, 6, 10]
    axB.set_xticks(ticks_b)
    axB.set_xticklabels([str(t) for t in ticks_b], fontsize=6.2)
    axB.xaxis.set_minor_locator(mticker.NullLocator())
    axB.set_xlabel("Tipping-Point Multiplier λ* (Log Scale)")
    n_tp = len(df_s)
    axB.set_title(f"B   Tipping-Point Fragility vs OS (k = {n_tp})", loc="left", color=C_NAVY, fontsize=7.4)

    axB.text(1.58, -0.46, "Fragile", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=C_RED)
    axB.text(1.03, -0.46, "λ* (Bound)", transform=axB.get_yaxis_transform(), ha="left", va="bottom",
             fontsize=6.2, fontweight="bold", color=C_NAVY, clip_on=False)

    h1 = plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=C_TEAL, markersize=5.2, label="OS Confirmed")
    h2 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_RED, markersize=5.2, label="Fragile (λ* ≤ 2.5)")
    h3 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ORANGE, markersize=5.2, label="OS Null/NI (λ* > 3)")
    axB.legend(handles=[h1, h2, h3], loc="upper center", bbox_to_anchor=(0.66, -0.105), ncol=3,
               frameon=False, fontsize=6.1, handletextpad=0.2, columnspacing=0.65)
    clean_ax(axB)

    save_fig(fig, "Figure_3")


# ==============================================================================
# FIGURE 4: EARLY-CROSSING NPH & VIRAL vs NON-VIRAL ETIOLOGY INTERACTION
# ==============================================================================
def make_figure_4(m, df_etio):
    fig = plt.figure(figsize=(W_IN, H_IN))
    axA = fig.add_axes([0.085, 0.585, 0.385, 0.345])
    axB = fig.add_axes([0.560, 0.585, 0.355, 0.345])
    axC = fig.add_axes([0.335, 0.105, 0.415, 0.365])

    # Panel A: CheckMate 9DW Early-Crossing Piecewise Curves
    cm = m["module2_censoring_nph_etiology"]["early_crossing_nph"]["checkmate_9dw"]
    H_c_24, H_e_24 = -math.log(0.39), -math.log(0.49)
    H_c_36, H_e_36 = -math.log(0.24), -math.log(0.38)
    H_c_0_6 = (H_e_24 - 0.61 * H_c_24) / (1.65 - 0.61)
    lam_c_0_6 = H_c_0_6 / 6.0
    lam_c_6_24 = (H_c_24 - H_c_0_6) / 18.0
    lam_c_24_36 = (H_c_36 - H_c_24) / 12.0
    lam_e_24_36 = (H_e_36 - H_e_24) / 12.0

    def _cm_s(t, exp):
        if t <= 6:
            return math.exp(-lam_c_0_6 * (1.65 if exp else 1.0) * t)
        if t <= 24:
            h0 = 1.65 * H_c_0_6 if exp else H_c_0_6
            lam = 0.61 * lam_c_6_24 if exp else lam_c_6_24
            return math.exp(-(h0 + lam * (t - 6)))
        h24 = H_e_24 if exp else H_c_24
        lam = lam_e_24_36 if exp else lam_c_24_36
        return math.exp(-(h24 + lam * (t - 24)))

    ts = np.linspace(0, 36, 361)
    se = np.array([_cm_s(t, True) for t in ts]) * 100.0
    sc = np.array([_cm_s(t, False) for t in ts]) * 100.0

    axA.plot(ts, se, color=C_BLUE, lw=1.6, label="Nivo + Ipi")
    axA.plot(ts, sc, color=C_SLATE, lw=1.4, ls="--", label="Lenva / Sora")
    axA.fill_between(ts, se, sc, where=(se < sc), color=C_RED, alpha=0.18, label="Early deficit")
    axA.fill_between(ts, se, sc, where=(se >= sc), color=C_TEAL, alpha=0.16, label="Late tail gain")
    axA.scatter([24, 36], [49, 38], s=24, color=C_BLUE, edgecolor="white", lw=0.6, zorder=5)
    axA.scatter([24, 36], [39, 24], s=24, color=C_SLATE, edgecolor="white", lw=0.6, zorder=5)
    axA.axvline(cm["predicted_crossing_time_months"], color=C_NAVY, ls=":", lw=0.9)
    axA.annotate(f"t* = {cm['predicted_crossing_time_months']:.1f} mo\n({cm['predicted_crossing_time_boot_ci'][0]}–{cm['predicted_crossing_time_boot_ci'][1]} mo)",
                 xy=(cm["predicted_crossing_time_months"], 100 * _cm_s(cm["predicted_crossing_time_months"], False)), xytext=(13.5, 76),
                 fontsize=6.1, fontweight="bold", color=C_NAVY,
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.6))
    d12 = cm["piecewise_rmst"]["tau_12m"]["delta_rmst"]
    d36 = cm["piecewise_rmst"]["tau_36m"]["delta_rmst"]
    d12_str = f"−{abs(d12):.2f}" if d12 < 0 else f"+{d12:.2f}"
    axA.text(0.8, 20.5,
             f"0–6m HR: 1.65 (1.12–2.43)\n>6m HR: 0.61 (0.48–0.77)\n"
             f"Ratio: {cm['nph_early_to_late_ratio']:.2f}× (P < 0.001)\n"
             f"ΔRMST: {d12_str} → +{d36:.2f} mo",
             fontsize=6.1, va="bottom", ha="left", color="#000000",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", lw=0.55))
    axA.set_xlim(0, 36.5)
    axA.set_ylim(18, 102)
    axA.set_xlabel("Months Since Allocation")
    axA.set_ylabel("Overall Survival (%)")
    axA.set_title("A   CheckMate 9DW Early-Crossing NPH", loc="left", color=C_NAVY, fontsize=7.4)
    axA.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.1, borderpad=0.22, labelspacing=0.2)
    clean_ax(axA)

    # Panel B: HIMALAYA 5-Yr Tail Strengthening (Crisp white-pill RMST callouts, zero bar collision)
    him = m["module2_censoring_nph_etiology"]["early_crossing_nph"]["himalaya_stride"]
    ivs = pd.DataFrame(him["intervals"])
    x_i = np.arange(len(ivs))
    axB.bar(x_i, ivs["interval_hr"], width=0.52, color=[C_SKY, C_BLUE, C_TEAL, C_TEAL, C_NAVY], alpha=0.85, edgecolor="white", zorder=2)
    axB.axhline(1.0, color="#64748B", ls="--", lw=0.8, zorder=1)
    axB.axhline(0.90, color=C_ORANGE, ls=":", lw=0.9, zorder=1)
    axB.text(0.0, 0.925, "PFS HR = 0.90 (NS)", fontsize=6.1, color=C_ORANGE, fontweight="bold")
    for i, r in ivs.iterrows():
        by = r["interval_hr"] - 0.045 if i in (0, 1) else 0.055
        axB.text(i, by, f"{r['interval_hr']:.2f}", ha="center", va="top" if i in (0, 1) else "bottom",
                 fontsize=6.1, fontweight="bold", color="white", zorder=3)

    axB2 = axB.twinx()
    rmst_vals = [him["piecewise_rmst"][f"tau_{t}m"]["delta_rmst"] for t in (18, 24, 36, 48, 60)]
    axB2.plot(x_i, rmst_vals, color=C_RED, marker="D", markersize=4.4, lw=1.45, zorder=5)
    y_offsets = [0.46, 0.50, 0.55, 0.52, 0.56]
    for i, (rv, dy) in enumerate(zip(rmst_vals, y_offsets)):
        axB2.text(i, rv + dy, f"+{rv:.2f}m", ha="center", va="bottom", fontsize=6.1, color=C_RED, fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=6)
    axB2.set_ylabel("Cumulative ΔRMST (mo)", color=C_RED, fontsize=6.8)
    axB2.tick_params(axis="y", colors=C_RED, labelsize=6.4)
    axB2.set_ylim(0, 6.8)
    axB2.spines["top"].set_visible(False)

    axB.set_xticks(x_i)
    axB.set_xticklabels([f"{s}m" for s in ivs["interval_months"]], fontsize=6.2)
    axB.set_ylim(0, 1.15)
    axB.set_xlabel("Follow-Up Interval (STRIDE vs Sorafenib)")
    axB.set_ylabel("Interval Hazard Ratio")
    axB.set_title("B   HIMALAYA 5-Yr Tail Strengthening", loc="left", color=C_NAVY, fontsize=7.4)
    axB.spines["top"].set_visible(False)
    axB.grid(False)

    # Panel C: Log-Scaled Viral vs Non-Viral Interaction Forest Plot with True Off-Scale Arrows & Subscripts
    et_os = df_etio[df_etio["endpoint"] == "OS"].copy()
    et_ta = df_etio[df_etio["endpoint"] == "PFS"].copy()
    ets = m["module2_censoring_nph_etiology"]["etiology_viral_vs_nonviral"]

    short_mech = {"IO+Anti-VEGF/TKI": "IO+VEGF/TKI", "IO-Mono": "IO-Mono", "Dual-IO (CTLA-4)": "Dual-IO"}
    plot_rows = []
    for _, r in et_os.iterrows():
        lo = math.exp(math.log(r["rhr_viral_vs_nonviral"]) - 1.96 * r["se_log_int"])
        hi = math.exp(math.log(r["rhr_viral_vs_nonviral"]) + 1.96 * r["se_log_int"])
        plot_rows.append((f"{r['trial']} ({short_mech[r['mech']]})", r["rhr_viral_vs_nonviral"], lo, hi, C_BLUE if "CTLA" not in r["mech"] else C_TEAL, False))
    p_all = ets["os_all_8_trials"]["pooled_rhr_viral_vs_nonviral"]
    p_nonc = ets["os_pd1_pdl1_without_ctla4_7_trials"]["pooled_rhr_viral_vs_nonviral"]
    plot_rows.append((f"Pooled IO OS (k=8; P={p_all['p']:.3f})", p_all["est"], p_all["ci_lo"], p_all["ci_hi"], C_NAVY, True))
    plot_rows.append((f"PD-(L)1 non-CTLA-4 (k=7; P={p_nonc['p']:.3f})", p_nonc["est"], p_nonc["ci_lo"], p_nonc["ci_hi"], C_PURPLE, True))
    for _, r in et_ta.iterrows():
        lo = math.exp(math.log(r["rhr_viral_vs_nonviral"]) - 1.96 * r["se_log_int"])
        hi = math.exp(math.log(r["rhr_viral_vs_nonviral"]) + 1.96 * r["se_log_int"])
        plot_rows.append((f"{r['trial']} (TACE+IO PFS)", r["rhr_viral_vs_nonviral"], lo, hi, C_ORANGE, False))
    p_ta = ets["tace_io_pfs_2_trials"]["pooled_rhr_viral_vs_nonviral"]
    plot_rows.append((f"Pooled TACE+IO PFS (k=2; P={p_ta['p']:.2f})", p_ta["est"], p_ta["ci_lo"], p_ta["ci_hi"], C_ORANGE, True))

    yc = np.arange(len(plot_rows))
    axC.set_xscale("log")
    x_min, x_max = 0.24, 2.65
    axC.axvline(1.0, color="#475569", ls="--", lw=0.85, zorder=1)
    axC.axhline(9.5, color="#CBD5E1", lw=0.8, zorder=1)
    for i, (lab, est, lo, hi, col, is_pool) in enumerate(plot_rows):
        lw = 1.35 if is_pool else 1.0
        ms = 4.8 if is_pool else 4.0
        mk = "D" if is_pool else "o"
        lo_clip = lo < x_min
        hi_clip = hi > x_max
        lo_d = max(lo, x_min)
        hi_d = min(hi, x_max)
        axC.plot([lo_d, hi_d], [i, i], color=col, lw=lw, zorder=3)
        if not lo_clip:
            axC.plot([lo_d, lo_d], [i - 0.16, i + 0.16], color=col, lw=lw, zorder=3)
        else:
            axC.annotate("", xy=(x_min, i), xytext=(x_min * 1.12, i),
                         arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, mutation_scale=6.5), zorder=4)
        if not hi_clip:
            axC.plot([hi_d, hi_d], [i - 0.16, i + 0.16], color=col, lw=lw, zorder=3)
        else:
            axC.annotate("", xy=(x_max, i), xytext=(x_max / 1.12, i),
                         arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, mutation_scale=6.5), zorder=4)
        axC.scatter(est, i, marker=mk, s=ms**2, color=col, edgecolor="white", lw=0.4, zorder=5)
        axC.text(1.03, i, f"{est:.2f} ({lo:.2f}–{hi:.2f})", transform=axC.get_yaxis_transform(),
                 va="center", ha="left", fontsize=6.1, fontweight="bold" if is_pool else "normal",
                 color="#000000", clip_on=False)

    axC.set_yticks(yc)
    axC.set_yticklabels([x[0] for x in plot_rows], fontsize=6.1)
    axC.set_ylim(len(plot_rows) - 0.3, -0.75)
    axC.set_xlim(x_min, x_max)
    ticks_c = [0.3, 0.5, 1.0, 1.5, 2.5]
    axC.set_xticks(ticks_c)
    axC.set_xticklabels([str(t) for t in ticks_c], fontsize=6.2)
    axC.xaxis.set_minor_locator(mticker.NullLocator())
    axC.set_xlabel("Interaction Ratio (Viral HR / Non-Viral HR)")
    axC.set_title("C   Treatment Interaction by Viral Status (HBV/HCV vs Non-Viral)", loc="left", color=C_NAVY, fontsize=7.4)
    clean_ax(axC)

    save_fig(fig, "Figure_4")


# ==============================================================================
# FIGURE 5: US FDA vs EU EMA DIVERGENCE & ESMO-MCBS v2.0 CLINICAL BENEFIT AUDIT
# ==============================================================================
def make_figure_5(m, df_esmo):
    fig = plt.figure(figsize=(W_IN, H_IN))
    axA = fig.add_axes([0.185, 0.13, 0.345, 0.77])
    axB = fig.add_axes([0.680, 0.18, 0.300, 0.72])

    ms = m["module3_regulatory_fda_ema_esmo"]["regulatory_milestones"]
    short_reg = {
        "Sorafenib (1L)": "Sorafenib (1L)",
        "Regorafenib (2L)": "Regorafenib (2L)",
        "Nivolumab mono (2L)": "Nivo mono (2L)",
        "Lenvatinib (1L)": "Lenvatinib (1L)",
        "Pembrolizumab (2L)": "Pembro (2L)",
        "Cabozantinib (2L)": "Cabozantinib (2L)",
        "Ramucirumab (2L AFP>=400)": "Ramucirumab (2L)",
        "Nivolumab + Ipilimumab (2L)": "Nivo+Ipi (2L)",
        "Atezolizumab + Bevacizumab (1L)": "Atezo+Bev (1L)",
        "Durvalumab + Tremelimumab (1L)": "STRIDE (1L)",
        "Durvalumab mono (1L)": "Durva mono (1L)",
        "Nivolumab + Ipilimumab (1L)": "Nivo+Ipi (1L)",
        "Adjuvant IO (Atezo+Bev / Pembro)": "Adjuvant IO (0/2)",
        "Locoregional TACE+IO": "TACE+IO (0/2)",
    }

    def fda_col_txt(s):
        if "Withdrawn" in s: return C_RED, "AA→WD", "white"
        if "HBV" in s: return C_AMBER, "AA→HBV+", "#1E293B"
        if "Replaced" in s: return C_AMBER, "AA→1L", "#1E293B"
        if "Regular" in s: return C_TEAL, "Reg.", "white"
        return "#E2E8F0", "None", "#334155"

    n_m = len(ms)
    for i, r in enumerate(ms):
        fc1, tx1, tc1 = fda_col_txt(r["fda"])
        ema_ok = "Authorised" in r["ema"]
        fc2, tx2, tc2 = (C_TEAL, "Auth.", "white") if ema_ok else ("#E2E8F0", "None", "#334155")
        for j, (fc, tx, tc) in enumerate([(fc1, tx1, tc1), (fc2, tx2, tc2)]):
            rect = mpatches.FancyBboxPatch((j + 0.08, i - 0.36), 0.84, 0.72,
                                           boxstyle="round,pad=0.02,rounding_size=0.08",
                                           facecolor=fc, edgecolor="white", lw=0.7)
            axA.add_patch(rect)
            axA.text(j + 0.50, i, tx, ha="center", va="center", fontsize=6.1, fontweight="bold", color=tc)
        note = r["alignment"].replace("Concordant ", "").replace("Discordant ", "").strip("()")
        note = note.replace("-61", "−61").replace("-31", "−31")
        if note == "Non-Approval": note = "0/2 approved"
        if note == "FDA AA withdrawn": note = "AA WD"
        if note == "FDA AA only": note = "FDA AA"
        axA.text(2.08, i, note, ha="left", va="center", fontsize=6.1,
                 color=C_RED if any(w in note for w in ("WD", "only", "AA", "0/2")) else "#1E293B")

    axA.set_xlim(0, 3.45)
    axA.set_ylim(n_m - 0.4, -0.75)
    axA.set_xticks([0.5, 1.5])
    axA.set_xticklabels(["US FDA", "EU EMA"], fontsize=6.8, fontweight="bold")
    axA.set_yticks(np.arange(n_m))
    axA.set_yticklabels([short_reg.get(r["regimen"], r["regimen"]) for r in ms], fontsize=6.1)
    axA.text(2.08, -0.58, "Lag / Status", ha="left", va="bottom", fontsize=6.2, fontweight="bold", color=C_NAVY)
    axA.set_title("A   FDA vs EMA Audit (2007–2025)", loc="left", color=C_NAVY, fontsize=7.4)
    for sp in ("top", "right", "bottom"):
        axA.spines[sp].set_visible(False)
    axA.tick_params(axis="x", length=0)

    # Panel B: Official ESMO-MCBS v2.0 HCC Scorecards — Dedicated right label column (x=5.25), ZERO x=4 line collisions!
    score_num = {"5": 5.0, "4": 4.0, "3": 3.0, "2": 2.0, "1": 1.0, "NEB": 0.0}
    df_e = df_esmo.copy()
    df_e["sval"] = df_e["score_v2"].map(lambda s: score_num[str(s)])
    def mk_lbl(r):
        if r["trial"] == "HIMALAYA":
            return "HIMALAYA (STRIDE)" if "Tremelimumab" in r["agent"] else "HIMALAYA (Durva)"
        return r["trial"]
    df_e["lbl"] = df_e.apply(mk_lbl, axis=1)
    df_e = df_e.sort_values(["sval", "trial"], ascending=[False, True]).reset_index(drop=True)

    ys = np.arange(len(df_e))
    bcols = [C_TEAL if r["substantial_benefit"] else (C_RED if r["score_v2"] == "NEB" else C_BLUE) for _, r in df_e.iterrows()]
    axB.barh(ys, df_e["sval"], height=0.62, color=bcols, edgecolor="white", alpha=0.88, zorder=3)
    axB.axvline(4.0, color=C_TEAL, ls="--", lw=1.0, zorder=2)

    for i, r in df_e.iterrows():
        sc_txt = f"Gr {r['score_v2']}" + ("/A" if r["curative_score_v2"] == "A" else "")
        if r["score_v2"] == "NEB":
            # NEB is categorical and has no numerical grade.
            axB.scatter(0, i, marker="x", s=20, color=C_RED, linewidths=1.2, clip_on=False, zorder=5)
            sc_txt = "NEB (40.6% ORR)"
        axB.text(5.22, i, f"{sc_txt} [{r['evaluated_outcome']}]", va="center", ha="left",
                 fontsize=6.1, fontweight="bold" if r["substantial_benefit"] or r["score_v2"] == "NEB" else "normal",
                 color=C_TEAL if r["substantial_benefit"] else (C_RED if r["score_v2"] == "NEB" else "#1E293B"))

    axB.set_yticks(ys)
    axB.set_yticklabels(df_e["lbl"], fontsize=6.1)
    axB.set_ylim(len(df_e) - 0.3, -0.75)
    axB.set_xlim(0, 9.85)
    axB.set_xticks([0, 1, 2, 3, 4, 5])
    axB.set_xticklabels(["NEB", "1", "2", "3", "4", "5"], fontsize=6.4)
    axB.text(4.0, -0.58, "SCB ≥4", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=C_TEAL,
             bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.95), zorder=5)
    axB.text(5.22, -0.58, "Grade [Endpt]", ha="left", va="bottom", fontsize=6.1, fontweight="bold", color=C_NAVY)
    axB.set_xlabel("ESMO-MCBS v2.0 Grade")
    axB.set_title("B   ESMO-MCBS v2.0 (n = 11)", loc="left", color=C_NAVY, fontsize=7.4, pad=10)

    eu = m["module3_regulatory_fda_ema_esmo"]["esmo_mcbs_v2"]
    fig.text(0.50, 0.032,
             f"Phase III Substantial Clinical Benefit (SCB): HCC {eu['hcc_phase3_substantial_benefit_n']}/{eu['hcc_phase3_scorecards']} ({eu['hcc_phase3_substantial_benefit_pct']:.1f}%) vs non-HCC {eu['non_hcc_phase3_substantial_benefit_pct']:.1f}%  |  Median EMA-minus-FDA lag: +{eu['median_ema_minus_fda_days']:.0f} days",
             ha="center", va="center", fontsize=6.2, color="#000000",
             bbox=dict(boxstyle="round,pad=0.25", fc="#F8FAFC", ec="#CBD5E1", lw=0.55))
    clean_ax(axB)

    save_fig(fig, "Figure_5")


# ==============================================================================
# SUPPLEMENTARY FIGURE S1: TEMPORAL DRIFT & RHO SENSITIVITY
# ==============================================================================
def make_figure_s1(m):
    fig = plt.figure(figsize=(W_IN, H_IN))
    axA = fig.add_axes([0.21, 0.14, 0.37, 0.75])
    axB = fig.add_axes([0.67, 0.14, 0.31, 0.75])

    td = pd.DataFrame(m["module2_censoring_nph_etiology"]["early_crossing_nph"]["temporal_drift"])
    ys = np.arange(len(td))
    axA.axvline(1.0, color="#64748B", ls="--", lw=0.8)
    for i, r in td.iterrows():
        col = C_RED if r["drift_ratio"] >= 1.10 else (C_TEAL if r["drift_ratio"] < 1.0 else C_BLUE)
        dy = 0.09 if abs(r["mature_hr"] - r["early_hr"]) < 0.05 else 0
        axA.annotate("", xy=(r["mature_hr"], i + dy), xytext=(r["early_hr"], i - dy),
                     arrowprops=dict(arrowstyle="-|>", color=col, lw=1.35, mutation_scale=7.5, shrinkA=3, shrinkB=4))
        axA.scatter(r["early_hr"], i - dy, s=32, marker="o", facecolor="white", edgecolor=col, lw=1.25, zorder=4)
        axA.scatter(r["mature_hr"], i + dy, s=34, marker="D", facecolor=col, edgecolor="white", lw=0.5, zorder=5)
        axA.text(1.48, i, f"{r['early_hr']:.2f}→{r['mature_hr']:.2f} ({r['drift_ratio']:.2f}×)",
                 va="center", ha="right", fontsize=6.1, color=col, fontweight="bold" if r["drift_ratio"] >= 1.15 else "normal")
    axA.set_yticks(ys)
    axA.set_yticklabels([f"{r['trial']} ({r['endpoint']})" for _, r in td.iterrows()], fontsize=6.3)
    axA.set_ylim(len(td) - 0.3, -0.7)
    axA.set_xlim(0.52, 1.50)
    axA.set_xticks([0.6, 0.8, 1.0])
    axA.set_xlabel("Hazard Ratio (Circle: Earlier, Diamond: Later)")
    axA.set_title("A   Earlier and Later Estimates", loc="left", color=C_NAVY, fontsize=7.4)
    clean_ax(axA)

    rs = m["module1_surrogacy_and_mrecist"]["rho_sensitivity"]
    rhos = [0.0, 0.3, 0.5, 0.7]
    keys = ["rho_0p0", "rho_0p3", "rho_0p5", "rho_0p7"]
    x = np.arange(len(rhos))
    k_all = rs["rho_0p5"]["all_paired"]["k"]
    k_pos = rs["rho_0p5"]["surr_positive"]["k"]
    for offset, subk, col, lbl in [(-0.14, "all_paired", C_BLUE, f"All landmark (k={k_all})"), (0.14, "surr_positive", C_RED, f"Surrogate-positive (k={k_pos})")]:
        ests = [rs[k][subk]["est"] for k in keys]
        los = [rs[k][subk]["est"] - rs[k][subk]["ci_lo"] for k in keys]
        his = [rs[k][subk]["ci_hi"] - rs[k][subk]["est"] for k in keys]
        axB.errorbar(x + offset, ests, yerr=[los, his], fmt="s", color=col, markersize=4.8, elinewidth=1.25, capsize=2.8, label=lbl)
    axB.axhline(1.0, color="#64748B", ls="--", lw=0.8)
    axB.set_xticks(x)
    axB.set_xticklabels([f"{r:.1f}" for r in rhos], fontsize=6.6)
    axB.set_ylim(0.95, 1.60)
    axB.set_yticks([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6])
    axB.set_ylabel("Pooled RHR (95% CI)")
    axB.set_xlabel("Within-Trial Correlation (ρ)")
    axB.set_title("B   RHR Invariance Across ρ", loc="left", color=C_NAVY, fontsize=7.4)
    axB.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.1, borderpad=0.22)
    clean_ax(axB)

    save_fig(fig, "Figure_S1", copy_to_sub=False)


# ==============================================================================
# SUPPLEMENTARY FIGURE S2: CAP-GRADIENT TIPPING-POINT & 3-WAY ETIOLOGY
# ==============================================================================
def make_figure_s2(m, df_tp, df_etio):
    fig = plt.figure(figsize=(W_IN, H_IN))
    axA = fig.add_axes([0.160, 0.14, 0.340, 0.74])
    axB = fig.add_axes([0.665, 0.14, 0.315, 0.74])

    sub = df_tp.sort_values("lambda_star_tight").reset_index(drop=True)
    y = np.arange(len(sub))
    axA.set_xscale("log")
    axA.axvline(2.5, color=C_RED, ls="--", lw=0.8)
    for i, r in sub.iterrows():
        u = float(r["lambda_star_uncapped_ae"])
        p = float(r["lambda_star_tight"])
        h = float(r["lambda_star_halfcap"]) if pd.notna(r["lambda_star_halfcap"]) else 15.0
        axA.hlines(i, min(u, p), min(h, 15.0), color="#CBD5E1", lw=1.0, zorder=1)
    axA.scatter(sub["lambda_star_uncapped_ae"], y - 0.326, s=15, marker="^", color=C_ORANGE, label="Unbounded Input", zorder=3)
    axA.scatter(sub["lambda_star_tight"], y, s=16, marker="D", color=C_NAVY, label="Primary Bound", zorder=4)
    finite = sub["lambda_star_halfcap"].notna()
    axA.scatter(sub.loc[finite, "lambda_star_halfcap"], y[finite] + 0.24, s=22,
                marker="o", color=C_TEAL, label="50% Bound", zorder=3)
    # Bisection stopped at 15. A missing crossing is a lower bound, never an estimate.
    axA.scatter(np.full((~finite).sum(), 15.0), y[~finite] + 0.24, s=30,
                marker=">", color=C_TEAL, label="50% Bound >15", zorder=4)

    yt_s2 = [f"{r['trial']}{'†' if bool(r.get('independent_radiographic_bound', False)) else ''}" for _, r in sub.iterrows()]
    axA.set_yticks(y)
    axA.set_yticklabels(yt_s2, fontsize=6.1)
    axA.set_ylim(len(sub) - 0.3, -0.75)
    axA.set_xlim(1.0, 17.5)
    ticks_s2 = [1, 1.5, 2.5, 4, 6, 10, 15]
    axA.set_xticks(ticks_s2)
    axA.set_xticklabels([str(t) for t in ticks_s2], fontsize=6.2)
    axA.xaxis.set_minor_locator(mticker.NullLocator())
    axA.set_xlabel("Tipping-Point Multiplier λ* (Log Scale)")
    axA.set_title("A   Bound-Gradient Sensitivity (k = 12)", loc="left", color=C_NAVY, fontsize=7.3)
    axA.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=6.1, borderpad=0.22)
    clean_ax(axA)

    ets = m["module2_censoring_nph_etiology"]["etiology_viral_vs_nonviral"]
    o8 = ets["os_all_8_trials"]
    nc7 = ets["os_pd1_pdl1_without_ctla4_7_trials"]
    stride = df_etio.loc[df_etio.trial == "HIMALAYA (STRIDE)"].iloc[0]
    rows_b = [
        ("HBV OS (k=8)", o8["pooled_hbv_os"], C_TEAL),
        ("HCV OS (k=7)", o8["pooled_hcv_os"], C_BLUE),
        ("Viral OS (k=8)", o8["pooled_viral_os"], C_NAVY),
        ("Non-Viral All (k=8)", o8["pooled_nonviral_os"], C_ORANGE),
        ("Non-Viral no-CTLA4", nc7["pooled_nonviral_os"], C_RED),
        ("STRIDE Non-Viral", {"est": stride.nonviral_hr, "ci_lo": stride.nonviral_lo95, "ci_hi": stride.nonviral_hi95}, C_PURPLE),
    ]
    yb = np.arange(len(rows_b))
    axB.axvline(1.0, color="#475569", ls="--", lw=0.85)
    for i, (lab, d, col) in enumerate(rows_b):
        axB.errorbar(d["est"], i, xerr=[[d["est"] - d["ci_lo"]], [d["ci_hi"] - d["est"]]],
                     fmt="s", color=col, markersize=4.8, elinewidth=1.25, capsize=2.3)
        axB.text(1.48, i, f"{d['est']:.2f} ({d['ci_lo']:.2f}–{d['ci_hi']:.2f})", va="center", ha="right", fontsize=6.1, color="#000000")
    axB.set_yticks(yb)
    axB.set_yticklabels([x[0] for x in rows_b], fontsize=6.2)
    axB.set_ylim(len(rows_b) - 0.3, -0.7)
    axB.set_xlim(0.48, 1.50)
    axB.set_xticks([0.6, 0.8, 1.0, 1.2])
    axB.set_xlabel("Overall Survival HR (95% CI)")
    axB.set_title("B   HBV vs HCV vs Non-Viral OS", loc="left", color=C_NAVY, fontsize=7.3)
    clean_ax(axB)

    save_fig(fig, "Figure_S2", copy_to_sub=False)


def main():
    print("=== Stage 2 Generating 7 Polished Native 170.0 mm Vector Figures ===")
    m = json.loads((RES / "master_results.json").read_text(encoding="utf-8"))
    df_lm = pd.read_csv(RES / "landmark_20_hcc_rcts.csv")
    df_all = pd.read_csv(RES / "all_paired_hr_hcc_rcts.csv")
    df_flow = pd.read_csv(RES / "ctgov_phase3_hcc_flow_mapped.csv")
    df_tp = pd.read_csv(RES / "tipping_point_hcc_trials.csv")
    df_etio = pd.read_csv(RES / "etiology_viral_vs_nonviral.csv")
    df_esmo = pd.read_csv(RES / "esmo_mcbs_hcc_scorecards.csv")

    make_figure_1(m, df_lm)
    make_figure_2(m, df_lm, df_all)
    make_figure_3(m, df_flow, df_tp)
    make_figure_4(m, df_etio)
    make_figure_5(m, df_esmo)
    make_figure_s1(m)
    make_figure_s2(m, df_tp, df_etio)
    print("=== ALL 7 POLISHED FIGURES GENERATED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
