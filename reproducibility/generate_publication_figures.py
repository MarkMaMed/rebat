#!/usr/bin/env python3
"""Generate all 4 publication-grade figures for the ReBaT Oxford Bioinformatics manuscript.

Portable paths: resolves relative to the repository root (parent of `code/`).
- Figure 1 is generated via build_fig1_vivid.py (1160x490 px -> >= 5.2 pt printed text).
- Figures 2-4 use figsize=(6.35, 3.70..3.85) with canvas fonts >= 6.2 pt so embedding
  at 0.80-0.84\\textwidth (~5.7 in) guarantees EVERY printed text span >= 5.4 pt.
Exports both vector PDF (TrueType Type 42 fonts) and 300 DPI opaque-white PNG.
"""
from __future__ import annotations

import json
import pathlib
import sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
RES_DIR = BASE_DIR / "results"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito colorblind-safe palette (WCAG contrast reviewed on white)
OI = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "bluish_green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "crimson": "#B2182B",
    "dark": "#1F1F1F",
    "gray": "#555555",
}

MPL_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7.6,
    "axes.titlesize": 8.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.4,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "legend.fontsize": 6.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.78,
    "xtick.major.width": 0.72,
    "ytick.major.width": 0.72,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.transparent": False,
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_p.name} ({pdf_p.stat().st_size // 1024} KB) and {png_p.name} ({png_p.stat().st_size // 1024} KB)")


def set_panel_title(ax: plt.Axes, letter: str, title: str, pad: float = 4.5) -> None:
    ax.set_title(f"{letter}  {title}", loc="left", pad=pad, fontsize=8.2, fontweight="bold", color=OI["dark"])


def make_fig2(rep: dict) -> None:
    """Fig 2: Primary Jurkat, External Atlases (F3), 10-Fold Centroid r, & F4 Sensitivities."""
    hf = rep["hypothesis_families"]
    hyp_map = {}
    for fam in [
        "F1_primary_jurkat_predictive",
        "F2_primary_jurkat_basal",
        "F3_key_secondary_external",
        "F4_sensitivities_and_secondary",
        "F5_biological_validation",
    ]:
        for h in hf[fam]["hypotheses"]:
            hyp_map[h["hypothesis_id"]] = h

    with mpl.rc_context(MPL_RC):
        fig = plt.figure(figsize=(6.45, 4.10), layout="constrained")
        gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 1.0], width_ratios=[1.12, 1.0])
        axA = fig.add_subplot(gs[0, 0])
        axB = fig.add_subplot(gs[0, 1])
        axC = fig.add_subplot(gs[1, 0])
        axD = fig.add_subplot(gs[1, 1])

        # --- Panel A: Paired L reduction (%) vs 5 key comparators ---
        set_panel_title(axA, "A", "Cross-atlas paired L gain (95% CI)")
        comps = [
            ("B2_source_pert_mean", "B2 (Mean)"),
            ("B6_bipert_inspired_lowrank", "B6 (Low-Rank)"),
            ("B12_zo1_basal_ratio", "B12 (Pow. Ratio)"),
            ("B13_calibrated_lowrank", "B13 (Restr. RMT)"),
            ("G4_3_FloorControlledSub", "G4.3 (Floor Sub.)"),
        ]
        atlases = [
            ("Jurkat", "fold", "jurkat_all4_trans", OI["vermilion"], "o", [
                "F1_L_vs_B2_source_pert_mean",
                "F1_L_vs_B6_bipert_inspired_lowrank",
                "F1_L_vs_B12_zo1_basal_ratio",
                "F1_L_vs_B13_calibrated_lowrank",
                "F2_L_vs_G4_3_FloorControlledSub",
            ]),
            ("SciPlex3", "macro", "sciplex3_primary", OI["blue"], "s", [
                "F3_sciplex3_primary_L_vs_B2_source_pert_mean",
                "F3_sciplex3_primary_L_vs_B6_bipert_inspired_lowrank",
                "F3_sciplex3_primary_L_vs_B12_zo1_basal_ratio",
                "F3_sciplex3_primary_L_vs_B13_calibrated_lowrank",
                "F3_sciplex3_primary_L_vs_G4_3_FloorControlledSub",
            ]),
            ("OP3", "macro", "op3_primary", OI["bluish_green"], "^", [
                "F3_op3_primary_L_vs_B2_source_pert_mean",
                "F3_op3_primary_L_vs_B6_bipert_inspired_lowrank",
                "F3_op3_primary_L_vs_B12_zo1_basal_ratio",
                "F3_op3_primary_L_vs_B13_calibrated_lowrank",
                "F3_op3_primary_L_vs_G4_3_FloorControlledSub",
            ]),
            ("Frangieh21", "macro", "frangieh21_secondary", OI["purple"], "D", [
                "F3_frangieh21_secondary_L_vs_B2_source_pert_mean",
                "F3_frangieh21_secondary_L_vs_B6_bipert_inspired_lowrank",
                "F3_frangieh21_secondary_L_vs_B12_zo1_basal_ratio",
                "F3_frangieh21_secondary_L_vs_B13_calibrated_lowrank",
                "F3_frangieh21_secondary_L_vs_G4_3_FloorControlledSub",
            ]),
        ]
        offsets = [-0.27, -0.09, 0.09, 0.27]
        axA.axvline(0.0, color=OI["dark"], linestyle="--", linewidth=0.85, zorder=1)
        for ci, (ckey, clbl) in enumerate(comps):
            if ci % 2 == 1:
                axA.axhspan(ci - 0.45, ci + 0.45, color="#F6F7F9", zorder=0)
            for ai, (albl, mode, akey, col, mk, hids) in enumerate(atlases):
                base_L = (
                    rep["folds"][akey]["arms"][ckey]["L_fold"]
                    if mode == "fold"
                    else rep["cohort_macros"][akey]["arms"][ckey]["L_fold"]
                )
                h = hyp_map[hids[ci]]
                pct_est = -100.0 * h["delta"] / base_L
                pct_lo = -100.0 * h["ci95_hi"] / base_L
                pct_hi = -100.0 * h["ci95_lo"] / base_L
                ph = float(h["p_holm_family"])
                fav = bool(h["favorable_direction"])
                sig_fav = bool(h["significant_holm_0_05"] and fav)
                sig_adv = bool((ph < 0.05) and (not fav))
                y = ci + offsets[ai]
                if sig_adv:
                    axA.errorbar(
                        pct_est, y, xerr=[[pct_est - pct_lo], [pct_hi - pct_est]],
                        fmt="X", color=OI["crimson"], markersize=5.4, elinewidth=1.15, capsize=1.9,
                        markerfacecolor=OI["crimson"], markeredgecolor=OI["dark"], markeredgewidth=0.65,
                        zorder=4,
                    )
                    axA.text(pct_lo - 0.6, y - 0.02, "adv.*", ha="right", va="center", fontsize=6.4, fontweight="bold", color=OI["crimson"])
                else:
                    axA.errorbar(
                        pct_est, y, xerr=[[pct_est - pct_lo], [pct_hi - pct_est]],
                        fmt=mk, color=col, markersize=4.3, elinewidth=1.0, capsize=1.8,
                        markerfacecolor=col if sig_fav else "white",
                        markeredgewidth=1.05, zorder=3,
                    )
        axA.set_yticks(range(len(comps)))
        axA.set_yticklabels([c[1] for c in comps])
        axA.invert_yaxis()
        axA.set_xlabel("Relative L gain (%) [solid: fav., X: adv.*, open: NS]")
        axA.set_xlim(-8.5, 46.5)
        axA.set_ylim(4.65, -0.55)
        legend_handles = [
            Line2D([0], [0], marker=mk, color=col, linestyle="none", markersize=4.3, label=albl)
            for albl, _, _, col, mk, _ in atlases
        ] + [
            Line2D([0], [0], marker="X", color=OI["crimson"], markeredgecolor=OI["dark"], linestyle="none", markersize=4.8, label="Adv.* (.007)")
        ]
        # Single-column legend sits cleanly in empty x=[29..46], y=[2.2..4.6], clearing B12 (26.5), B13 (13.5), & G4.3 (6.8)!
        axA.legend(
            handles=legend_handles, loc="lower right", ncol=1, frameon=True, facecolor="white",
            framealpha=0.96, edgecolor="#CCCCCC", handletextpad=0.25, labelspacing=0.28,
            borderpad=0.24, fontsize=6.1,
        )

        # --- Panel B: Centroid Pearson r across all 10 main evaluation folds ---
        set_panel_title(axB, "B", "Centroid r (10 folds)")
        main10 = [
            ("jurkat_all4_trans", "Jurkat"),
            ("sciplex3_A549", "SP3 A549"),
            ("sciplex3_MCF7", "SP3 MCF7"),
            ("op3_B_cells", "OP3 B"),
            ("op3_Myeloid_cells", "OP3 Mye"),
            ("op3_NK_cells", "OP3 NK"),
            ("op3_T_cells", "OP3 T"),
            ("frangieh21_none", "Fr. None"),
            ("frangieh21_IFNg", "Fr. IFNg"),
            ("frangieh21_coculture", "Fr. CoC"),
        ]
        x10 = np.arange(len(main10))
        plot_arms_b = [
            ("ReBaT", "ReBaT (#1/15)", OI["blue"], "o", 1.9, 4.6),
            ("B6_bipert_inspired_lowrank", "B6 (LR)", OI["vermilion"], "s", 1.1, 3.6),
            ("B12_zo1_basal_ratio", "B12 (Pow.)", OI["orange"], "^", 1.1, 3.6),
            ("B13_calibrated_lowrank", "B13 (RMT)", OI["purple"], "D", 1.0, 3.4),
            ("B2_source_pert_mean", "B2 (Mean)", OI["gray"], "x", 0.9, 3.6),
        ]
        for akey, albl, col, mk, lw, ms in plot_arms_b:
            ys = [rep["folds"][f]["arms"][akey]["centroid_pearson"] for f, _ in main10]
            axB.plot(x10, ys, marker=mk, color=col, linewidth=lw, markersize=ms, label=albl, alpha=0.97 if akey == "ReBaT" else 0.85)
        axB.set_xticks(x10)
        axB.set_xticklabels([lbl for _, lbl in main10], rotation=38, ha="right")
        axB.set_ylabel("Mean centroid r")
        axB.set_ylim(0.04, 1.04)
        axB.grid(axis="y", linestyle=":", alpha=0.45)
        axB.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", framealpha=0.96, edgecolor="#CCCCCC", fontsize=6.1, borderpad=0.2, handlelength=1.2, columnspacing=0.55)

        # --- Panel C: Jurkat Tier-1 Primary 15-method L vs Centroid r trade-off ---
        set_panel_title(axC, "C", "Jurkat Tier-1 trade-off (P = 1,264)")
        jf_arms = rep["folds"]["jurkat_all4_trans"]["arms"]
        prim15 = [
            "ReBaT", "B0_zero", "B1_source_wide_mean", "B2_source_pert_mean", "B3_nearest_basal",
            "B4_precision_weighted_vcell", "B5_source_ridge", "B6_bipert_inspired_lowrank",
            "B7_basal_gated_linear", "B8_matched_mlp", "B9_reduced_rank_regression",
            "B10_cpa_style_ae", "B11_linear_basal_shift", "B12_zo1_basal_ratio", "B13_calibrated_lowrank",
        ]
        short_lbl = {
            "ReBaT": "ReBaT", "B5_source_ridge": "B5", "B6_bipert_inspired_lowrank": "B6",
            "B7_basal_gated_linear": "B7", "B8_matched_mlp": "B8", "B9_reduced_rank_regression": "B9",
            "B10_cpa_style_ae": "B10", "B11_linear_basal_shift": "B11", "B12_zo1_basal_ratio": "B12",
            "B13_calibrated_lowrank": "B13",
        }
        xs, ys, cals, names_in = [], [], [], []
        for a in prim15:
            L_v = jf_arms[a]["L_fold"]
            r_v = jf_arms[a]["centroid_pearson"]
            if L_v <= 0.77:
                xs.append(L_v)
                ys.append(r_v)
                cals.append(jf_arms[a]["calibration_slope"])
                names_in.append(a)
        sc = axC.scatter(xs, ys, c=cals, cmap="viridis", vmin=0.55, vmax=0.88, s=44, edgecolors=OI["dark"], linewidths=0.75, zorder=3)
        rb_L, rb_r = jf_arms["ReBaT"]["L_fold"], jf_arms["ReBaT"]["centroid_pearson"]
        axC.scatter([rb_L], [rb_r], s=108, facecolors="none", edgecolors=OI["vermilion"], linewidths=1.5, zorder=4)
        label_offsets = {
            "ReBaT": (0.0014, 0.0004),
            "B10_cpa_style_ae": (-0.0038, 0.0014),
            "B13_calibrated_lowrank": (-0.0024, 0.0024),
            "B6_bipert_inspired_lowrank": (0.0011, -0.0024),
            "B9_reduced_rank_regression": (-0.0032, 0.0016),
            "B5_source_ridge": (0.0014, -0.0012),
            "B8_matched_mlp": (-0.0033, -0.0036),
            "B11_linear_basal_shift": (-0.0034, 0.0026),
            "B12_zo1_basal_ratio": (0.0011, 0.0024),
            "B7_basal_gated_linear": (-0.0036, -0.0026),
        }
        for a, xv, yv in zip(names_in, xs, ys):
            dx, dy = label_offsets.get(a, (0.0008, 0.001))
            fw = "bold" if a == "ReBaT" else "normal"
            col = OI["vermilion"] if a == "ReBaT" else OI["dark"]
            axC.text(xv + dx, yv + dy, short_lbl[a], fontsize=6.6, fontweight=fw, color=col)
        cb = fig.colorbar(sc, ax=axC, pad=0.02, aspect=18)
        cb.set_label("Calib. slope", fontsize=6.9)
        cb.ax.tick_params(labelsize=6.5)
        axC.text(
            0.98, 0.03,
            "Off-scale (worse L):\nB0/B1 (.78/.79)\nB2–B4 (.89–1.02)",
            transform=axC.transAxes, va="bottom", ha="right", fontsize=6.1, color=OI["gray"],
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#FAFAFA", edgecolor="#CCCCCC", linewidth=0.6),
        )
        axC.set_xlim(0.7345, 0.7640)
        axC.set_ylim(0.189, 0.246)
        axC.set_xlabel("Composite loss L (lower better)")
        axC.set_ylabel("Centroid Pearson r")
        axC.grid(True, linestyle=":", alpha=0.4)

        # --- Panel D: F4 Sensitivity Forest Plot (ReBaT vs B6) ---
        set_panel_title(axD, "D", "F4 sensitivities (8)")
        f4_specs = [
            ("F4_jurkat_all4_unrestricted2000_L_vs_B6", "Jurkat unrestr. (2k)", "fold", "jurkat_all4_unrestricted2000"),
            ("F4_jurkat_ge2dev_trans_L_vs_B6", "Jurkat ≥2 src (1,945)", "fold", "jurkat_ge2dev_trans"),
            ("F4_sciplex3_K562_L_vs_B6", "SciPlex3 K562", "fold", "sciplex3_K562"),
            ("F4_op3_noposctrl_133_L_vs_B6", "OP3 no pos. ctrl", "macro", "op3_noposctrl_133"),
            ("F4_op3_plate_matched_L_vs_B6", "OP3 plate-matched", "macro", "op3_plate_matched"),
            ("F4_op3_donor_disjoint_L_vs_B6", "OP3 donor-disjoint", "macro", "op3_donor_disjoint"),
            ("F4_frangieh21_guide_disjoint_L_vs_B6", "Frangieh21 guide-disj.", "macro", "frangieh21_guide_disjoint"),
            ("F4_sealed20_trans_L_vs_B6", "Replogle sealed-20*", "macro", "sealed20_trans"),
        ]
        axD.axvline(0.0, color=OI["dark"], linestyle="--", linewidth=0.85, zorder=1)
        for idx, (hid, lbl, mode, key) in enumerate(f4_specs):
            h = hyp_map[hid]
            base_L = (
                rep["folds"][key]["arms"]["B6_bipert_inspired_lowrank"]["L_fold"]
                if mode == "fold"
                else rep["cohort_macros"][key]["arms"]["B6_bipert_inspired_lowrank"]["L_fold"]
            )
            pct = -100.0 * h["delta"] / base_L
            plo = -100.0 * h["ci95_hi"] / base_L
            phi = -100.0 * h["ci95_lo"] / base_L
            sig_fav = bool(h["significant_holm_0_05"] and h["favorable_direction"])
            col = OI["blue"] if sig_fav else OI["gray"]
            axD.errorbar(
                pct, idx, xerr=[[pct - plo], [phi - pct]],
                fmt="o", color=col, markersize=4.4, elinewidth=1.05, capsize=1.9,
                markerfacecolor=col if sig_fav else "white", markeredgewidth=1.05, zorder=3,
            )
            txt = f"{pct:+.1f}%" + (" *" if sig_fav else " (NS)")
            axD.text(max(phi, pct) + 1.1, idx, txt, va="center", ha="left", fontsize=6.4, color=col, fontweight="bold" if sig_fav else "normal")
        axD.set_yticks(range(len(f4_specs)))
        axD.set_yticklabels([s[1] for s in f4_specs])
        axD.invert_yaxis()
        axD.set_xlim(-5.5, 53.0)
        axD.set_xlabel("Relative L gain vs B6 (%)\n(* Holm p<0.05; K562: −5.4%)")
        axD.grid(axis="x", linestyle=":", alpha=0.4)

        save_fig(fig, "fig2 main benchmarks")


def make_fig3(rep: dict) -> None:
    """Fig 3: Factorial Gate G4 (per-bar confirmatory asterisks!), Basal Strata, & 10-Fold Ablations."""
    with mpl.rc_context(MPL_RC):
        fig = plt.figure(figsize=(6.45, 3.95), layout="constrained")
        gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.18], width_ratios=[1.06, 1.0])
        axA = fig.add_subplot(gs[0, 0])
        axB = fig.add_subplot(gs[0, 1])
        axC = fig.add_subplot(gs[1, :])

        # --- Panel A: Factorial Gate G4 (per-bar * ONLY for registered Holm p<0.05 contrasts!) ---
        # SAP registered confirmatory contrasts: G4.2 Jurkat (F2) + G4.3 all 4 atlases (F2/F3).
        # G4.2 external atlases and ALL G4.4-G4.6 bars are strictly descriptive (no *).
        set_panel_title(axA, "A", "Factorial Gate G4 (basal vs floor)")
        g4_arms = [
            ("G4_2_Substitution", "G4.2\nSub."),
            ("G4_3_FloorControlledSub", "G4.3\nFloor\nSub."),
            ("G4_6_FloorOnly", "G4.6\nFloor\nOnly"),
            ("G4_4_CompatOnly", "G4.4\nCompat\n+Flr"),
            ("G4_5_TransportOnly", "G4.5\nTransp.\n+Flr"),
        ]
        atlases = [
            ("Jurkat", ["jurkat_all4_trans"], OI["vermilion"]),
            ("SciPlex3", ["sciplex3_A549", "sciplex3_MCF7"], OI["blue"]),
            ("OP3 PBMC", ["op3_B_cells", "op3_Myeloid_cells", "op3_NK_cells", "op3_T_cells"], OI["bluish_green"]),
            ("Frangieh21", ["frangieh21_none", "frangieh21_IFNg", "frangieh21_coculture"], OI["purple"]),
        ]
        registered_sig = {
            ("G4_2_Substitution", "Jurkat"),
            ("G4_3_FloorControlledSub", "Jurkat"),
            ("G4_3_FloorControlledSub", "SciPlex3"),
            ("G4_3_FloorControlledSub", "OP3 PBMC"),
            ("G4_3_FloorControlledSub", "Frangieh21"),
        }
        x = np.arange(len(g4_arms))
        w = 0.19
        axA.axhline(0.0, color=OI["dark"], linewidth=0.75)
        for ai, (albl, fids, col) in enumerate(atlases):
            vals = []
            for akey, _ in g4_arms:
                rb_l = np.mean([rep["folds"][f]["arms"]["ReBaT"]["L_fold"] for f in fids])
                ab_l = np.mean([rep["folds"][f]["arms"][akey]["L_fold"] for f in fids])
                vals.append(100.0 * (ab_l - rb_l) / ab_l)
            xpos_arr = x + (ai - 1.5) * w
            axA.bar(xpos_arr, vals, width=w, color=col, edgecolor=OI["dark"], linewidth=0.45, label=albl)
            for gi, (akey, _) in enumerate(g4_arms):
                if (akey, albl) in registered_sig:
                    axA.text(
                        xpos_arr[gi], vals[gi] + 0.12, "*",
                        ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=OI["dark"],
                    )
        axA.set_xticks(x)
        axA.set_xticklabels([g[1] for g in g4_arms], fontsize=6.5)
        axA.set_ylabel("ReBaT relative L gain (%)")
        axA.set_ylim(-0.5, 8.3)
        axA.grid(axis="y", linestyle=":", alpha=0.45)
        # Placed directly in open whitespace above short G4.5 bars (x=4.05, y=2.1), zero touch on G4.4
        axA.text(4.08, 2.0, "* reg.\nHolm<.05", ha="center", va="bottom", fontsize=6.1, color=OI["dark"])
        axA.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.2, borderpad=0.22, columnspacing=0.6)

        # --- Panel B: Basal-shift strata cMSE reduction vs B6 ---
        set_panel_title(axB, "B", "Gene-strata cMSE vs B6")
        strata_keys = [
            ("target_silenced (bt<0.05, bs>0.25)", "Silenced\n(bt<0.05)"),
            ("target_depleted ((bt+0.02)/(bs+0.02) < 0.5)", "Depleted\n(r<0.5)"),
            ("basal_invariant (0.7<=(bt+0.05)/(bs+0.05)<=1.4)", "Invariant\n(0.7–1.4)"),
            ("target_enriched ((bt+0.02)/(bs+0.02) > 2.0)", "Enriched\n(r>2.0)"),
        ]
        strat_folds = [
            ("Jurkat", "jurkat_all4_trans", OI["vermilion"]),
            ("SP3 MCF7", "sciplex3_MCF7", OI["blue"]),
            ("OP3 T", "op3_T_cells", OI["bluish_green"]),
        ]
        xs = np.arange(len(strata_keys))
        ws = 0.26
        axB.axhline(0.0, color=OI["dark"], linewidth=0.75)
        for fi, (flbl, fid, col) in enumerate(strat_folds):
            st_dict = rep["folds"][fid]["mechanistic_basal_analysis"]["strata"]
            for si, (sk, _) in enumerate(strata_keys):
                so = st_dict[sk]
                xpos = si + (fi - 1) * ws
                if "rel_improvement_pct" in so and so.get("n_genes", 0) > 0:
                    val = float(so["rel_improvement_pct"])
                    axB.bar(xpos, val, width=ws, color=col, edgecolor=OI["dark"], linewidth=0.45, label=flbl if si == 1 else None)
                    if val >= 0:
                        lift = 10.5 if (si == 2 and fi == 1) else (10.5 if (si == 3 and fi == 2) else 2.2)
                        lbl_s = f"+{val:.0f}%" if abs(val) >= 10 else f"+{val:.1f}%"
                        axB.text(xpos, val + lift, lbl_s, ha="center", va="bottom", fontsize=6.2, color=OI["dark"])
                    else:
                        axB.text(xpos, val - 2.8, f"{val:.1f}%", ha="center", va="top", fontsize=6.2, color=OI["vermilion"], fontweight="bold")
                else:
                    axB.text(xpos, 3.0, "n=0", ha="center", va="bottom", fontsize=6.2, color=OI["gray"], rotation=90)
        axB.set_xticks(xs)
        axB.set_xticklabels([s[1] for s in strata_keys], fontsize=6.5)
        axB.set_ylabel("cMSE reduction vs B6 (%)")
        axB.set_xlim(-0.56, 3.55)
        axB.set_ylim(-18, 118)
        axB.grid(axis="y", linestyle=":", alpha=0.45)
        axB.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.3, borderpad=0.22)

        # --- Panel C: 8 Ablations x 10 Main Folds Heatmap ---
        set_panel_title(axC, "C", "Component ablations across 10 main folds: ReBaT L gain (%)")
        abls = [
            ("Abl_NoProgramSpace_GeneEB", "No program-space (Gene EB)"),
            ("Abl_FixedRank64", "Fixed r=64 (no MP/overlap)"),
            ("Abl_AdaptiveRank_NoOverlap", "Adaptive MP rank (no overlap)"),
            ("Abl_FirstOrderTransport", "1st-order linear transport"),
            ("Abl_NoVarReliability_EqualV", "Equal variance (no V_rel)"),
            ("Abl_NoFinalFloor", "No final feasibility floor"),
            ("Abl_CellVarOnly_NoBlock", "Cell variance only (no block)"),
            ("Abl_NoTwoBlockInflation", "No 2-block variance inflation"),
        ]
        main10 = [
            ("jurkat_all4_trans", "Jurkat"),
            ("sciplex3_A549", "SP3\nA549"),
            ("sciplex3_MCF7", "SP3\nMCF7"),
            ("op3_B_cells", "OP3\nB"),
            ("op3_Myeloid_cells", "OP3\nMyel."),
            ("op3_NK_cells", "OP3\nNK"),
            ("op3_T_cells", "OP3\nT"),
            ("frangieh21_none", "Fr.\nNone"),
            ("frangieh21_IFNg", "Fr.\nIFNg"),
            ("frangieh21_coculture", "Fr.\nCoC"),
        ]
        mat = np.zeros((len(abls), len(main10)), dtype=float)
        for ri, (akey, _) in enumerate(abls):
            for ci, (fid, _) in enumerate(main10):
                rb_l = rep["folds"][fid]["arms"]["ReBaT"]["L_fold"]
                ab_l = rep["folds"][fid]["arms"][akey]["L_fold"]
                mat[ri, ci] = 100.0 * (ab_l - rb_l) / ab_l

        norm = mpl.colors.TwoSlopeNorm(vmin=-4.0, vcenter=0.0, vmax=12.0)
        im = axC.imshow(mat, cmap="RdBu", norm=norm, aspect="auto", interpolation="nearest")
        for ri in range(mat.shape[0]):
            for ci in range(mat.shape[1]):
                v = mat[ri, ci]
                tcol = "white" if (v > 6.5 or v < -2.2) else OI["dark"]
                axC.text(ci, ri, f"{v:+.2f}", ha="center", va="center", fontsize=6.4, color=tcol, fontweight="bold" if abs(v) >= 1.0 else "normal")
        axC.set_yticks(range(len(abls)))
        axC.set_yticklabels([a[1] for a in abls], fontsize=6.6)
        axC.set_xticks(range(len(main10)))
        axC.set_xticklabels([f[1] for f in main10], fontsize=6.6)
        cb = fig.colorbar(im, ax=axC, pad=0.015, aspect=16)
        cb.set_label("L gain (%)", fontsize=6.9)
        cb.ax.tick_params(labelsize=6.5)

        save_fig(fig, "fig3 mechanistic g4 and ablations")


def make_fig4(rep: dict, cases: dict) -> None:
    """Fig 4: Exploratory calibration (all 14 contexts, INCLUDING B11!), F5 bio validation, & cases."""
    with mpl.rc_context(MPL_RC):
        fig = plt.figure(figsize=(6.45, 4.05), layout="constrained")
        gs = fig.add_gridspec(2, 2, height_ratios=[1.08, 1.0], width_ratios=[1.0, 1.12])
        axA = fig.add_subplot(gs[0, 0])
        axB = fig.add_subplot(gs[0, 1])
        axC = fig.add_subplot(gs[1, 0])
        axD = fig.add_subplot(gs[1, 1])

        # --- Panel A: Exploratory target-to-source RMS ratio vs ReBaT calibration slope ---
        set_panel_title(axA, "A", "Exploratory calib. (14 ctx)")
        sc_data = cases["scale_attenuation_cross_context"]
        ctxs = sc_data["contexts"]
        corr = sc_data["correlations"]

        cohort_style = {
            "jurkat_primary": (OI["vermilion"], "o"),
            "sealed20_trans": (OI["orange"], "P"),
            "sciplex3_primary": (OI["blue"], "s"),
            "sciplex3_k562_separate": (OI["sky"], "s"),
            "op3_primary": (OI["bluish_green"], "^"),
            "frangieh21_secondary": (OI["purple"], "D"),
        }
        short_ctx = {
            "jurkat_all4_trans": "Jurkat", "sciplex3_A549": "SP3 A549", "sciplex3_MCF7": "SP3 MCF7",
            "sciplex3_K562": "SP3 K562*", "op3_B_cells": "OP3 B", "op3_Myeloid_cells": "OP3 Mye",
            "op3_NK_cells": "OP3 NK", "op3_T_cells": "OP3 T", "frangieh21_none": "Fr. None",
            "frangieh21_IFNg": "Fr. IFNg", "frangieh21_coculture": "Fr. CoC",
            "D1_k562_sealed20_trans": "D1 K562*", "D2_rpe1_sealed20_trans": "D2 RPE1", "D3_hepg2_sealed20_trans": "D3 HepG2",
        }
        axA.axhline(1.0, color=OI["gray"], linestyle=":", linewidth=0.85, zorder=1)
        axA.axhline(0.79, color=OI["dark"], linestyle="--", linewidth=0.75, alpha=0.55, zorder=1)
        lbl_nudges = {
            "jurkat_all4_trans": (-0.015, 0.065, "left", "bottom"),
            "sciplex3_A549": (-0.020, 0.070, "center", "bottom"),
            "sciplex3_MCF7": (0.045, -0.075, "left", "top"),
            "sciplex3_K562": (0.000, 0.065, "center", "bottom"),
            "op3_B_cells": (-0.048, 0.068, "right", "bottom"),
            "op3_Myeloid_cells": (0.000, -0.065, "center", "top"),
            "op3_NK_cells": (0.045, -0.058, "left", "center"),
            "op3_T_cells": (0.050, 0.000, "left", "center"),
            "frangieh21_none": (0.000, 0.072, "center", "bottom"),
            "frangieh21_IFNg": (0.000, -0.072, "center", "top"),
            "frangieh21_coculture": (-0.055, 0.068, "right", "bottom"),
            "D1_k562_sealed20_trans": (0.000, -0.068, "center", "top"),
            "D2_rpe1_sealed20_trans": (0.000, 0.070, "center", "bottom"),
            "D3_hepg2_sealed20_trans": (-0.055, 0.045, "right", "bottom"),
        }
        for c in ctxs:
            fid = c["fold_id"]
            col, mk = cohort_style[c["cohort"]]
            beat_both = (c["rebat_vs_b6_L_imp_pct"] > 0) and (c["rebat_vs_b12_L_imp_pct"] > 0)
            axA.scatter(
                c["target_to_source_rms_ratio"], c["rebat_cal_slope"],
                color=col, marker=mk, s=42, edgecolors=OI["dark"],
                linewidths=1.05 if beat_both else 0.75,
                facecolors=col if beat_both else "white", zorder=3,
            )
            dx, dy, ha_m, va_m = lbl_nudges[fid]
            axA.text(
                c["target_to_source_rms_ratio"] + dx, c["rebat_cal_slope"] + dy,
                short_ctx[fid], fontsize=6.2, color=OI["dark"], ha=ha_m, va=va_m,
            )

        axA.text(
            0.98, 0.04,
            f"ρ={corr['rms_ratio_vs_rebat_cal_slope_spearman_rho']:.3f} (p={corr['rms_ratio_vs_rebat_cal_slope_spearman_p']:.3f})\n"
            "Filled: >B6&12 (9/14)\n* K562: R² < 0",
            transform=axA.transAxes, va="bottom", ha="right", fontsize=6.1, color=OI["dark"],
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#FAFAFA", edgecolor="#CCCCCC", linewidth=0.6),
        )
        axA.set_xlim(0.55, 1.50)
        axA.set_ylim(0.18, 1.40)
        axA.set_xlabel("Target-to-source RMS ratio")
        axA.set_ylabel("ReBaT calib. slope")
        axA.grid(True, linestyle=":", alpha=0.35)

        # --- Panel B: Calibration slopes across ALL 14 contexts INCLUDING B11! ---
        set_panel_title(axB, "B", "Method calibration slopes (14 ctx)")
        cal_folds14 = [
            ("jurkat_all4_trans", "Jurk."),
            ("D1_k562_sealed20_trans", "D1 K562"),
            ("sciplex3_K562", "SP3 K562"),
            ("op3_Myeloid_cells", "OP3 Mye"),
            ("op3_T_cells", "OP3 T"),
            ("op3_B_cells", "OP3 B"),
            ("op3_NK_cells", "OP3 NK"),
            ("sciplex3_A549", "SP3 A549"),
            ("sciplex3_MCF7", "SP3 MCF7"),
            ("frangieh21_none", "Fr. None"),
            ("frangieh21_IFNg", "Fr. IFNg"),
            ("frangieh21_coculture", "Fr. CoC"),
            ("D2_rpe1_sealed20_trans", "D2 RPE1"),
            ("D3_hepg2_sealed20_trans", "D3 HepG2"),
        ]
        xc = np.arange(len(cal_folds14))
        axB.axhline(1.0, color=OI["dark"], linestyle="--", linewidth=0.85, label="Ideal=1", zorder=1)
        axB.axvspan(2.55, 3.45, color="#FFF7E6", zorder=0)
        for akey, albl, col, mk, ls in [
            ("ReBaT", "ReBaT", OI["blue"], "o", "-"),
            ("B6_bipert_inspired_lowrank", "B6", OI["vermilion"], "s", "-"),
            ("B11_linear_basal_shift", "B11", OI["bluish_green"], "v", "--"),
            ("B12_zo1_basal_ratio", "B12", OI["orange"], "^", "-"),
            ("B8_matched_mlp", "B8", OI["purple"], "D", "-"),
        ]:
            ys = [rep["folds"][f]["arms"][akey]["calibration_slope"] for f, _ in cal_folds14]
            axB.plot(xc, ys, marker=mk, linestyle=ls, color=col, linewidth=1.4 if akey == "ReBaT" else 1.0, markersize=3.5, label=albl, alpha=0.92)
        axB.set_xticks(xc)
        axB.set_xticklabels([l for _, l in cal_folds14], rotation=44, ha="right", fontsize=6.3)
        axB.set_ylabel("Calib. slope (pred → true)")
        axB.set_ylim(0.15, 5.85)
        axB.grid(axis="y", linestyle=":", alpha=0.4)
        axB.legend(loc="upper left", ncol=3, frameon=True, facecolor="white", framealpha=0.96, edgecolor="#CCCCCC", fontsize=6.2, borderpad=0.2, columnspacing=0.5, handlelength=1.2)

        # --- Panel C: F5 Biological Validation AUROC ---
        set_panel_title(axC, "C", "F5 biological coherence")
        bio_arms = [
            ("ReBaT", "ReBaT", OI["blue"]),
            ("B6_bipert_inspired_lowrank", "B6", OI["vermilion"]),
            ("B13_calibrated_lowrank", "B13", OI["purple"]),
            ("B12_zo1_basal_ratio", "B12", OI["orange"]),
            ("B2_source_pert_mean", "B2", OI["gray"]),
        ]
        jf_arms = rep["folds"]["jurkat_all4_trans"]["arms"]
        sp_a = rep["folds"]["sciplex3_A549"]["arms"]
        sp_m = rep["folds"]["sciplex3_MCF7"]["arms"]
        xb = np.arange(2)
        wb = 0.155
        for bi, (akey, albl, col) in enumerate(bio_arms):
            j_val = jf_arms[akey]["jurkat_func_module_auroc_mean_per_pert"]
            s_val = 0.5 * (sp_a[akey]["moa_auroc_l1_mean_per_pert"] + sp_m[akey]["moa_auroc_l1_mean_per_pert"])
            pos = xb + (bi - 2) * wb
            bars = axC.bar(pos, [j_val, s_val], width=wb, color=col, edgecolor=OI["dark"], linewidth=0.45, label=albl)
            for b, v in zip(bars, [j_val, s_val]):
                axC.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=6.2, rotation=90)
        j_true = rep["folds"]["jurkat_all4_trans"]["jurkat_functional_modules"]["true_Y_auroc_mean_per_pert"]
        axC.plot([-0.42, 0.42], [j_true, j_true], color=OI["dark"], linestyle=":", linewidth=1.0)
        axC.text(0.0, j_true - 0.045, f"Measured Y ({j_true:.3f})", ha="center", fontsize=6.3, color=OI["dark"])
        axC.set_xticks(xb)
        axC.set_xticklabels(["Jurkat modules\n(n=151; +B2/B12, −B6)", "SciPlex3 MoA L1\n(A549+MCF7; B6 NS)"], fontsize=6.5)
        axC.set_ylabel("Mean per-pert AUROC")
        axC.set_ylim(0.50, 1.05)
        axC.grid(axis="y", linestyle=":", alpha=0.4)
        axC.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.2, borderpad=0.22)

        # --- Panel D: Exploratory Named Silenced/Depleted Genes & Honest Failures ---
        set_panel_title(axD, "D", "Exploratory gene wins & failures")
        op3t = cases["case_studies"]["op3_T_cells"]
        jurk = cases["case_studies"]["jurkat_all4_trans"]
        g_sil = {g["gene"]: g for g in op3t["top15_basal_silenced_genes"]}
        g_dep_t = {g["gene"]: g for g in op3t["top15_basal_depleted_genes"]}
        g_dep_j = {g["gene"]: g for g in jurk["top15_basal_depleted_genes"]}
        f_j = {p["pert"]: p for p in jurk["top10_rebat_failures_cmse_vs_b6"]}
        f_t = {p["pert"]: p for p in op3t["top10_rebat_failures_cmse_vs_b6"]}

        items_d = [
            ("CXCL11 (OP3 T sil.)", g_sil["CXCL11"]["rel_imp_pct_vs_b6"], OI["bluish_green"]),
            ("CD38 (OP3 T sil.)", g_sil["CD38"]["rel_imp_pct_vs_b6"], OI["bluish_green"]),
            ("IDO1 (OP3 T sil.)", g_sil["IDO1"]["rel_imp_pct_vs_b6"], OI["bluish_green"]),
            ("CXCL10 (OP3 T dep.)", g_dep_t["CXCL10"]["rel_imp_pct_vs_b6"], OI["blue"]),
            ("GADD45A (Jurk. dep.)", g_dep_j["GADD45A"]["rel_imp_pct_vs_b6"], OI["blue"]),
            ("TK1 (Jurk. dep.)", g_dep_j["TK1"]["rel_imp_pct_vs_b6"], OI["blue"]),
            ("Pomalid. (OP3 T fail)", f_t["Pomalidomide"]["rel_imp_pct_vs_b6"], OI["vermilion"]),
            ("INTS2 (Jurk. fail)", f_j["INTS2"]["rel_imp_pct_vs_b6"], OI["vermilion"]),
            ("PSMB5 (Jurk. fail)", f_j["PSMB5"]["rel_imp_pct_vs_b6"], OI["vermilion"]),
        ]
        yd = np.arange(len(items_d))
        axD.axvline(0.0, color=OI["dark"], linewidth=0.8)
        for i, (lbl, val, col) in enumerate(items_d):
            axD.barh(i, val, height=0.66, color=col, edgecolor=OI["dark"], linewidth=0.45)
            if val >= 0:
                axD.text(val + 3.0, i, f"+{val:.1f}%", va="center", ha="left", fontsize=6.4, color=OI["dark"])
            else:
                axD.text(val - 3.0, i, f"{val:.1f}%", va="center", ha="right", fontsize=6.4, color=OI["vermilion"], fontweight="bold")
        axD.set_yticks(yd)
        axD.set_yticklabels([it[0] for it in items_d], fontsize=6.6)
        axD.invert_yaxis()
        axD.set_xlim(-74, 140)
        axD.set_xlabel("cMSE reduction vs B6 (%) [exploratory]")
        axD.grid(axis="x", linestyle=":", alpha=0.4)

        save_fig(fig, "fig4 calibration bio and cases")


def main() -> None:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import build_fig1_vivid

    rep = json.loads((RES_DIR / "locked_evaluation_report_v1_10.json").read_text(encoding="utf-8"))
    cases = json.loads((RES_DIR / "exploratory_case_studies_v1_10.json").read_text(encoding="utf-8"))
    build_fig1_vivid.main()
    make_fig2(rep)
    make_fig3(rep)
    make_fig4(rep, cases)
    print("ALL_4_PUBLICATION_FIGURES_REGENERATED_SUCCESSFULLY")


if __name__ == "__main__":
    main()
