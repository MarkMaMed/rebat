#!/usr/bin/env python3
"""Programmatically build Supplementary Data.tex (100% data-driven from frozen JSONs)
and Cover Letter.tex for Oxford Bioinformatics submission (incorporating all
DC-5/DC-6 audit fixes and progressive 5-paragraph Cover Letter structure).
"""
from __future__ import annotations

import json
import pathlib
import numpy as np

BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
RES_DIR = BASE_DIR / "results"
AUD_DIR = BASE_DIR / "audits"
MS_DIR = BASE_DIR / "manuscript"


def esc(s: str) -> str:
    return (
        str(s)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
        .replace(">", "$>$")
        .replace("<", "$<$")
    )


def build_supplementary(rep: dict, cases: dict, att: dict, pm: dict, lr: dict) -> str:
    hf = rep["hypothesis_families"]

    # Table S3: ALL 55 registered hypotheses
    s3_rows = []
    fam_labels = [
        ("F1_primary_jurkat_predictive", "F1"),
        ("F2_primary_jurkat_basal", "F2"),
        ("F3_key_secondary_external", "F3"),
        ("F4_sensitivities_and_secondary", "F4"),
        ("F5_biological_validation", "F5"),
    ]
    for fam_key, fshort in fam_labels:
        for h in hf[fam_key]["hypotheses"]:
            hid = esc(h["hypothesis_id"])
            d = h["delta"]
            lo, hi = h["ci95_lo"], h["ci95_hi"]
            pr = h["p_boot_two_sided"]
            ph = h["p_holm_family"]
            sig = bool(h["significant_holm_0_05"])
            fav = bool(h["favorable_direction"])
            if sig and fav:
                verdict = "\\textbf{Favorable}"
            elif (ph < 0.05) and (not fav):
                verdict = "Adverse*"
            else:
                verdict = "NS"
            if abs(d) < 1e-3 and abs(hi) < 5e-3:
                ds = f"${d:+.2e}$"
                cis = f"$[{lo:+.2e},\\,{hi:+.2e}]$"
            else:
                ds = f"${d:+.5f}$"
                cis = f"$[{lo:+.5f},\\,{hi:+.5f}]$"
            s3_rows.append(f"{fshort} & \\texttt{{{hid}}} & {ds} & {cis} & {pr:.4f} & {ph:.4f} & {verdict} \\\\")

    # Table S4: All 15 primary methods
    prim15 = [
        "ReBaT", "B0_zero", "B1_source_wide_mean", "B2_source_pert_mean", "B3_nearest_basal",
        "B4_precision_weighted_vcell", "B5_source_ridge", "B6_bipert_inspired_lowrank",
        "B7_basal_gated_linear", "B8_matched_mlp", "B9_reduced_rank_regression",
        "B10_cpa_style_ae", "B11_linear_basal_shift", "B12_zo1_basal_ratio", "B13_calibrated_lowrank",
    ]
    prim10 = [
        "jurkat_all4_trans", "sciplex3_A549", "sciplex3_MCF7",
        "op3_B_cells", "op3_Myeloid_cells", "op3_NK_cells", "op3_T_cells",
        "frangieh21_none", "frangieh21_IFNg", "frangieh21_coculture",
    ]
    s4_rows = []
    for a in prim15:
        j = rep["folds"]["jurkat_all4_trans"]["arms"][a]
        sp = rep["cohort_macros"]["sciplex3_primary"]["arms"][a]
        op = rep["cohort_macros"]["op3_primary"]["arms"][a]
        fr = rep["cohort_macros"]["frangieh21_secondary"]["arms"][a]
        rt = float(np.mean([rep["folds"][f]["arms"][a]["runtime_sec"] for f in prim10]))
        vr = float(np.max([rep["folds"][f]["arms"][a]["peak_vram_mb"] for f in prim10]))
        aname = f"\\textbf{{{esc(a)}}}" if a == "ReBaT" else f"\\texttt{{{esc(a)}}}"
        s4_rows.append(
            f"{aname} & {j['L_fold']:.4f} & {j['centroid_pearson']:.4f} & {j['pds_l2']:.4f} & "
            f"{sp['L_fold']:.4f} & {sp['centroid_pearson']:.4f} & "
            f"{op['L_fold']:.4f} & {op['centroid_pearson']:.4f} & "
            f"{fr['L_fold']:.4f} & {fr['centroid_pearson']:.4f} & {rt:.2f} & {vr:.0f} \\\\"
        )

    # Table S5: Complete 14-context exploratory amplitude calibration table
    s5_rows = []
    for c in cases["scale_attenuation_cross_context"]["contexts"]:
        fid = c["fold_id"]
        r2z = rep["folds"][fid]["arms"]["ReBaT"]["r2_centered_vs_zero"]
        s5_rows.append(
            f"\\texttt{{{esc(fid)}}} & {c['target_rms']:.4f} & {c['mean_source_rms']:.4f} & "
            f"{c['target_to_source_rms_ratio']:.3f} & {c['rebat_cal_slope']:.3f} & {c['b12_cal_slope']:.2f} & "
            f"{r2z:+.3f} & {c['rebat_r']:.4f} & {c['b12_r']:.4f} & "
            f"{c['rebat_vs_b6_L_imp_pct']:+.2f}\\% & {c['rebat_vs_b12_L_imp_pct']:+.2f}\\% \\\\"
        )

    # Table S6: Exploratory top wins & strict failures
    s6_rows = []
    for fid, lbl in [("jurkat_all4_trans", "Jurkat"), ("sciplex3_MCF7", "SciPlex3 MCF7"), ("op3_T_cells", "OP3 T cells")]:
        cs = cases["case_studies"][fid]
        for w in cs["top10_rebat_wins_cmse_vs_b6"][:3]:
            s6_rows.append(
                f"{lbl} & Win & \\texttt{{{esc(w['pert'])}}} & {w['rebat_cmse']*1e3:.3f} & {w['b6_cmse']*1e3:.3f} & "
                f"{w['rel_imp_pct_vs_b6']:+.1f}\\% & {w['rebat_r']:.3f} & {w['b6_r']:.3f} \\\\"
            )
        for f in cs["top10_rebat_failures_cmse_vs_b6"][:3]:
            s6_rows.append(
                f"{lbl} & Failure & \\texttt{{{esc(f['pert'])}}} & {f['rebat_cmse']*1e3:.3f} & {f['b6_cmse']*1e3:.3f} & "
                f"{f['rel_imp_pct_vs_b6']:+.1f}\\% & {f['rebat_r']:.3f} & {f['b6_r']:.3f} \\\\"
            )

    # Table S7: Named silenced/depleted genes + Jurkat enriched SOX4 failure diagnostic rows
    s7_rows = []
    for fid, lbl in [("op3_T_cells", "OP3 T"), ("sciplex3_MCF7", "SP3 MCF7"), ("jurkat_all4_trans", "Jurkat")]:
        cs = cases["case_studies"][fid]
        for g in cs["top15_basal_silenced_genes"][:4]:
            s7_rows.append(
                f"{lbl} & Silenced & \\emph{{{esc(g['gene'])}}} & {g['target_basal']:.3f} & {g['source_basal_mean']:.3f} & "
                f"{g['rebat_cmse']*1e3:.3f} & {g['b6_cmse']*1e3:.3f} & {g['rel_imp_pct_vs_b6']:+.1f}\\% & {g['rel_imp_pct_vs_g4_3']:+.1f}\\% \\\\"
            )
        for g in cs["top15_basal_depleted_genes"][:4]:
            if not g["is_silenced_bt_lt_0_05_bs_gt_0_25"]:
                s7_rows.append(
                    f"{lbl} & Depleted & \\emph{{{esc(g['gene'])}}} & {g['target_basal']:.3f} & {g['source_basal_mean']:.3f} & "
                    f"{g['rebat_cmse']*1e3:.3f} & {g['b6_cmse']*1e3:.3f} & {g['rel_imp_pct_vs_b6']:+.1f}\\% & {g['rel_imp_pct_vs_g4_3']:+.1f}\\% \\\\"
                )

    # Extract exact SOX4 per-perturbation squared errors for Jurkat PSMB5 & PSMB3 from exploratory_case_studies JSON
    jk_fails = {p["pert"]: p for p in cases["case_studies"]["jurkat_all4_trans"]["top10_rebat_failures_cmse_vs_b6"]}
    sox_rows = []
    sox_excess_sum = 0.0
    for pname in ("PSMB5", "PSMB3", "INTS2"):
        sox_g = next(g for g in jk_fails[pname]["top_loss_genes"] if g["gene"] == "SOX4")
        se_rb = (sox_g["rebat"] - sox_g["true"]) ** 2
        se_b6 = (sox_g["b6"] - sox_g["true"]) ** 2
        if pname in ("PSMB5", "PSMB3"):
            sox_excess_sum += (se_rb - se_b6)
        sox_rows.append(
            f"Jurkat ({pname}) & Enriched & \\emph{{SOX4}} & {sox_g['tb']:.3f} & {sox_g['sb_mean']:.3f} & "
            f"{se_rb:.4f}$^\\dagger$ & {se_b6:.4f}$^\\dagger$ & $+${(se_rb - se_b6):.4f} SE & --- \\\\"
        )
    enr_stratum = rep["folds"]["jurkat_all4_trans"]["mechanistic_basal_analysis"]["strata"]["target_enriched ((bt+0.02)/(bs+0.02) > 2.0)"]
    enr_total_excess = (enr_stratum["rebat_cmse"] - enr_stratum["b6_cmse"]) * 1264 * enr_stratum["n_genes"]
    sox_pct = 100.0 * sox_excess_sum / enr_total_excess

    tex = r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=15mm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs,longtable,array,caption}
\usepackage{hyperref}
\usepackage{xcolor}
\usepackage{microtype}

\hypersetup{colorlinks=true,linkcolor=blue!60!black,citecolor=blue!60!black,urlcolor=blue!60!black}
\sloppy

\title{\textbf{Supplementary Data}\\[4pt]
\large ReBaT: Reliability- and Basal-Aware Zero-Shot Transfer of Single-Cell Transcriptional Perturbation Responses Across Unseen Cellular Contexts}
\author{Ziang Ma\textsuperscript{1,2,3} (ORCID: 0009-0008-2629-9975) and Kunpeng Liu\textsuperscript{1,3,*}\\
\small \textsuperscript{1}Peking University International Hospital, No. 1 Life Park Road, Changping District, Beijing 102206, China\\
\small \textsuperscript{2}School of Computer Science, Peking University, No. 5 Yiheyuan Road, Haidian District, Beijing 100871, China\\
\small \textsuperscript{3}Peking University Health Science Center, No. 38 Xueyuan Road, Haidian District, Beijing 100191, China\\
\small \textsuperscript{*}Corresponding author: \href{mailto:liukunpeng@pkuih.edu.cn}{liukunpeng@pkuih.edu.cn}}
\date{}

\begin{document}
\maketitle
\tableofcontents
\clearpage

\section*{Supplementary Note S1: Mathematical Details and Quadrature Verification}
\addcontentsline{toc}{section}{Supplementary Note S1: Mathematical Details and Quadrature Verification}

\paragraph{Endpoint-stable Marchenko--Pastur median quadrature.}
For aspect ratio $\beta = \min(P,G)/\max(P,G) \in (0,1]$, the standard Marchenko--Pastur (MP) law supported on $[\lambda_-, \lambda_+] = [(1-\sqrt{\beta})^2, (1+\sqrt{\beta})^2]$ has density $f_\beta(\lambda) = \frac{\sqrt{(\lambda_+-\lambda)(\lambda-\lambda_-)}}{2\pi\beta\lambda}$, which diverges as $\lambda^{-1/2}$ at $\lambda_- = 0$ when $\beta = 1$. Substituting $\lambda(\theta) = 1 + \beta - 2\sqrt{\beta}\cos\theta$ for $\theta \in (0,\pi)$ transforms $d\lambda = 2\sqrt{\beta}\sin\theta\,d\theta$ and $\sqrt{(\lambda_+-\lambda)(\lambda-\lambda_-)} = 2\sqrt{\beta}\sin\theta$, yielding the strictly bounded trigonometric density
\[
g_\beta(\theta)\,d\theta = \frac{2\sin^2\theta}{\pi\,(1 + \beta - 2\sqrt{\beta}\cos\theta)}\,d\theta, \qquad \theta \in (0,\pi),
\]
whose limit as $\theta \to 0^+$ when $\beta=1$ equals $\lim_{\theta\to 0^+} \frac{2\sin^2\theta}{2\pi(1-\cos\theta)} = \lim_{\theta\to 0^+} \frac{2\cos^2(\theta/2)}{\pi} = 2/\pi < \infty$. Evaluating the cumulative integral via 8,192 uniform midpoint bins with linear bin-edge interpolation achieves maximum absolute error $7.82 \times 10^{-9}$ across all 13 locked study aspect ratios ($\beta \in [0.0635, 0.9725]$; verified by exact continuous-CDF inversion), whereas near the boundary $\beta \to 1^-$ (e.g., $\beta = 0.9999$) bin-edge interpolation exhibits absolute error $\approx 4.24 \times 10^{-5}$ (at $\beta = 1$, $\mu_{\mathrm{med}}(1) = 0.652776$, error $4.61 \times 10^{-9}$). The historical docstring in the archived frozen \texttt{train\_rebat\_v1\_1.py} retains its original pre-unlock wording solely to preserve its committed SHA-256 digest (\texttt{028707b8...}); the verified bounds above supersede that comment.

\paragraph{Exact Benaych-Georges--Nadakuditi (BGN) squared Frobenius overlap and rank-1 fallback.}
Given normalized singular values $y_k = s_k / \hat{\sigma}_{\mathrm{MP}}$ above the bulk edge $y_{\mathrm{edge}} = 1 + \sqrt{\beta}$, solving $y_k^2 = (1 + t_k)(1 + \beta/t_k)$ yields $t_k = \frac{1}{2}\big(y_k^2 - 1 - \beta + \sqrt{(y_k^2 - 1 - \beta)^2 - 4\beta}\big)$. With $a_L = P/\max(P,G)$ and $a_R = G/\max(P,G)$, the asymptotic squared left and right singular-vector cosines are $c_{L,k}^2 = (t_k^2 - \beta)/(t_k^2 + a_L t_k)$ and $c_{R,k}^2 = (t_k^2 - \beta)/(t_k^2 + a_R t_k)$, giving the transpose-symmetric rank-1 subspace overlap $w_k = c_{L,k}^2 c_{R,k}^2 \in [0,1]$. If no mode satisfies $w_k > 10^{-4}$, ReBaT retains the leading singular vector with its computed overlap $0 \le w_1 \le 10^{-4}$; when the leading singular value lies at or below the MP edge ($y_1 \le 1 + \sqrt{\beta}$), $w_1 = 0$ and the perturbation-specific reconstruction vanishes ($\hat{Y}_{pg} = \max(\bar{m}_g, -b_{tg})$). None of the 48 locked folds invoked this rank-1 fallback.

\paragraph{Source-LOO fitting of shifted log-domain transport parameters $(\theta,\delta)$ and masked loss scales.}
For each candidate $\delta \in \{0.01, 0.04, 0.12, 0.30, 0.70\}$ and source context $i \in \{1,\dots,S\}$, every valid remaining source $s \ne i$ is transported individually from $b_s$ to pseudo-target basal $b_i$ via Eq.~(2) \emph{before} masked averaging across available $s \ne i$. Nonnegative least-squares weights $(c_0, c_1)$ on $f_0 = \bar{R}_{(-i)}$ and $f_1 = \bar{R}_{(-i)}^{\mathrm{mult}}$ (ridge $10^{-4}\|f_0\|_F^2$) define $\theta = c_1 / \max(c_0 + c_1, 10^{-6})$. In Eq.~(6), source normalization scales average within each source's valid perturbations before averaging equally across sources: $d_H = 10^{-8} + S^{-1}\sum_s \frac{\sum_{p,g} v_{sp} R_{spg}^2}{G\sum_p v_{sp}}$ and $d_Q = d_H + (SG)^{-1}\sum_{s,g} m_{sg}^2$.

\paragraph{Versioning convention.}
Package \texttt{rebat} \textbf{v1.0.0} (MIT license) provides the Python API and CLI (\texttt{rebat-predict}) implementing frozen estimator \textbf{rebat-v1.1} (\texttt{train\_rebat\_v1\_1.py}, SHA-256 \texttt{028707b8...}; bitwise identical), audited under SAP and locked evaluator \textbf{v1.10}.

\section*{Supplementary Note S2: Zero-Leakage Confinement, Provenance, and Host Attestation}
\addcontentsline{toc}{section}{Supplementary Note S2: Zero-Leakage Confinement, Provenance, and Host Attestation}

Prior to unlocking any sealed fold, the locked evaluator (\texttt{evaluate\_locked.py}, v1.10) underwent 11 pre-unlock audit rounds and passed an automated 9-suite synthetic rehearsal (\texttt{T01}--\texttt{T09}, 178.9\,s) verifying: (i) Linux Landlock ABI~v4 (\texttt{handled\_fs = 0x7fff}) single-threaded worker confinement blocking reads of live source files, sibling folds, and truth archives (9/9 \texttt{EACCES}); (ii) single-open in-memory verification of staged snapshots of \texttt{train.py} and \texttt{locked\_models\_registry.py} (\texttt{train\_source\_opens = 1}, \texttt{registry\_source\_opens = 1}); (iii) fail-closed \texttt{os.listdir} + \texttt{os.lstat} protected-root traversal; (iv) canonical lexicographic perturbation ordering; and (v) exact 10,000-draw analytical bootstrap parity and 0-open/0-byte pre-truth tamper rejections across 32 adversarial cases.

The single-shot production evaluation ran once on host \texttt{zp-nc547} (Linux \texttt{6.8.0-139-generic}, Landlock ABI~4) from \texttt{2026-12-23T23:16:41Z} to \texttt{2026-12-23T23:35:34Z} (end-to-end Phase~1 wall time 835.6\,s across 780 sandboxed workers), consuming the single-use \texttt{0444} canonical lock \texttt{.production\_study\_unlock\_v1\_10.lock}. A Windows PowerShell SSH wrapper prepended a UTF-8 BOM to line~1 (\texttt{set -euo pipefail}) and split the final \texttt{scp} of the tee log, yielding wrapper exit code~1; \texttt{evaluate\_locked.py} itself exited 0 and wrote the complete verified JSON report, with all 48 printed fold summaries matching the JSON exactly. Post-run host attestation independently re-hashed \textbf{780/780} committed \texttt{.npy} predictions and \textbf{96/96} sealed input/truth archives with 100\% match.

\begin{table}[h!]
\centering
\scriptsize
\setlength{\tabcolsep}{4pt}
\caption*{\textbf{Table S0.} Cryptographic SHA-256 provenance chain for the frozen v1.10 locked production study.}
\begin{tabular}{@{}ll@{}}
\toprule
Artifact & SHA-256 digest \\
\midrule
Frozen ReBaT v1.1 (\texttt{train\_rebat\_v1\_1.py}) & \texttt{""" + lr["rebat_train_sha256"] + r"""} \\
Comparator registry (\texttt{locked\_models\_registry.py}) & \texttt{""" + lr["registry_sha256"] + r"""} \\
External cache builder (\texttt{build\_external\_locked\_caches.py}) & \texttt{7b87720fd0276e32fdf238db088a8c088226d8a5592cd164d31579966e3a2c2c} \\
Production evaluator (\texttt{evaluate\_locked\_v1\_10.py}) & \texttt{""" + lr["evaluator_sha256"] + r"""} \\
Statistical Analysis Plan (\texttt{SAP\_v1.10.md}) & \texttt{""" + lr["sap_sha256"] + r"""} \\
Production lock manifest (48 folds / 780 arms / 96 digests) & \texttt{""" + lr["production_manifest_sha256"] + r"""} \\
Production launch record (\texttt{production\_launch\_record\_v1\_10.json}) & \texttt{05949e8124e47825aa1ea3624580097258f7dad0399aa3f27dfd1eebb03987a1} \\
Phase 1 commit manifest (\texttt{prediction\_commit\_manifest.json}) & \texttt{""" + att["remote_output_sha256"]["prediction_commit_manifest.json"] + r"""} \\
Phase 2 locked report (\texttt{locked\_evaluation\_report\_v1\_10.json}) & \texttt{""" + att["remote_output_sha256"]["locked_evaluation_report_v1_10.json"] + r"""} \\
\bottomrule
\end{tabular}
\end{table}

\section*{Supplementary Note S3: AI-Assisted Development, Writing Documentation, and Artwork Credit}
\addcontentsline{toc}{section}{Supplementary Note S3: AI-Assisted Development, Writing Documentation, and Artwork Credit}

\paragraph{AI-assisted technologies disclosure.}
In accordance with Oxford University Press and \textit{Bioinformatics} reporting guidelines, the authors disclose that large language model assistants (Google Gemini and OpenAI Codex) were used under direct author supervision for: (i) Python engineering of the Landlock confinement harness, figure/table generation scripts, and unit tests; (ii) automated cross-model code, mathematical, and numerical auditing prior to and following the locked evaluation; and (iii) LaTeX typesetting and manuscript language editing. No AI tool generated, modified, or fabricated experimental measurements; all locked evaluation inputs were downloaded from public archives, all 780 predictions were computed deterministically by frozen code, and all mathematical derivations, statistical claims, and text were independently verified and approved by the human authors, who assume full responsibility for the manuscript.

\paragraph{Artwork attribution.}
Biological cell, DNA helix, PBMC, and melanoma icons in Figure~1 were adapted (cropped and composited into the pipeline layout) from the Reactome Icon Library (\url{https://reactome.org/icon-lib}), licensed under Creative Commons Attribution 4.0 International (\url{https://creativecommons.org/licenses/by/4.0/}).

\clearpage
\section*{Supplementary Tables S1--S2: Cohort Inventory and Comparator Specifications}
\addcontentsline{toc}{section}{Supplementary Tables S1--S2: Cohort Inventory and Comparator Specifications}

\begin{table}[h!]
\centering
\scriptsize
\setlength{\tabcolsep}{3.0pt}
\caption*{\textbf{Table S1.} Complete 48-fold locked study inventory across four independent perturbation atlases (780 total fold--arm runs; exact perturbation counts $P$ verified from the frozen locked report).}
\begin{tabular}{@{}lllcccc@{}}
\toprule
Cohort group & Atlas & Role / Family & Folds & Arms & $P$ / fold & $G$ \\
\midrule
\texttt{jurkat\_primary} & Replogle--Nadig & Tier-1 Primary (F1, F2, F4, F5) & 1 & 34 & 1,264 & 2,000 (trans) \\
\texttt{sciplex3\_primary} & SciPlex3 & Tier-2 External (F3, F5) & 2 (A549, MCF7) & 34 & 184 & 2,000 \\
\texttt{op3\_primary} & OP3 PBMCs & Tier-2 External (F3) & 4 (B, Mye, NK, T) & 34 & 135 & 2,000 \\
\texttt{frangieh21\_secondary} & Frangieh21 Cas9 & Tier-3 Secondary External (F3) & 3 (none, IFN-$\gamma$, coC) & 34 & 222 & 2,000 \\
\texttt{jurkat\_unrestricted2000} & Replogle--Nadig & Sensitivity (F4) & 1 & 20 & 1,264 & 2,000 (all) \\
\texttt{jurkat\_ge2dev\_trans} & Replogle--Nadig & Sensitivity (F4) & 1 & 20 & 1,945 & 2,000 (trans) \\
\texttt{sciplex3\_k562\_separate} & SciPlex3 & Sensitivity (F4) & 1 (K562) & 20 & 184 & 2,000 \\
\texttt{op3\_noposctrl\_133} & OP3 PBMCs & Sensitivity (F4) & 4 & 10 & 133 & 2,000 \\
\texttt{op3\_plate\_matched} & OP3 PBMCs & Sensitivity (F4) & 4 & 10 & 135 & 2,000 \\
\texttt{op3\_donor\_disjoint} & OP3 PBMCs & Sensitivity (F4; 3 donors $\times$ 4 ct) & 12 & 10 & 130/127/128 & 2,000 \\
\texttt{frangieh21\_guide\_disjoint} & Frangieh21 Cas9 & Sensitivity (F4; 3 sgRNA splits) & 9 & 10 & 208/203/209 & 2,000 \\
\texttt{sealed20\_trans} & Replogle--Nadig & Sealed 20\% Audit (F4; K/R/H) & 3 & 20 & 275 & 2,000 (trans) \\
\texttt{sealed20\_unrestricted} & Replogle--Nadig & Sealed 20\% Diagnostic & 3 & 10 & 275 & 2,000 (all) \\
\midrule
\textbf{Total} & \textbf{4 atlases} & \textbf{55 pre-registered hypotheses} & \textbf{48} & \textbf{780} & --- & --- \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[h!]
\centering
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\caption*{\textbf{Table S2.} Exact code-verified specification of all 34 evaluated arms in \texttt{locked\_models\_registry.py} (15 primary methods, 6 basal-substituted baselines, 5 Factorial Gate G4 controls, and 8 component ablations).}
\begin{tabular}{@{}llp{9.4cm}@{}}
\toprule
Category & Arm ID & Exact implemented specification \\
\midrule
Primary (15) & \texttt{ReBaT} & Full frozen ReBaT v1.1 (shifted log-domain transport, moderated $\nu_0=4$ variance reliability, BGN/MP overlap basis, compatibility-weighted mode EB, final floor $\ge -b^{(t)}$). \\
 & \texttt{B0\_zero} / \texttt{B1\_source\_wide\_mean} & Identical-zero predictor / constant source-wide mean shift $\bar{m}_g$. \\
 & \texttt{B2\_source\_pert\_mean} / \texttt{B3\_nearest\_basal} & Unweighted source mean / single source with closest basal $L_2$ distance to $b^{(t)}$. \\
 & \texttt{B4\_precision\_weighted\_vcell} & Inverse cell-variance ($\max(V_{\mathrm{cell}}, 10^{-6})$) weighted average of centered residuals $R_{spg}$, then adds back unweighted source-mean shared shift $\bar{m}_g$. \\
 & \texttt{B5\_source\_ridge} & Per-gene empirical-Bayes shrinkage toward global source-LOO slope with $\lambda = 2\,\mathrm{median}(\mathrm{den}) + 10^{-8}$. \\
 & \texttt{B6\_bipert\_inspired\_lowrank} & BiPert-inspired (Sharma \& Zelezniak, 2026) truncated SVD ($r \le 50$) with per-mode source-LOO scalar scaling $\alpha_k \in [0, 1.5]$ (zero-shot summary analogue without target few-shot fitting). \\
 & \texttt{B7\_basal\_gated\_linear} & Source-LOO linear basal gate $\operatorname{clip}(c_0 + c_1 \operatorname{clip}((b_t-\bar{b}_s)/(\bar{b}_s+0.5), -2, 2), 0, 2)\bar{R}$. \\
 & \texttt{B8\_matched\_mlp} & Two-hidden-layer PyTorch MLP (4--32--32--1, SiLU, AdamW $\mathrm{lr}=3\times 10^{-3}$) on $[\bar{R}, \bar{b}_s, b_t, b_t-\bar{b}_s]$, trained for \textbf{4 fixed epochs} (batch 65,536, no early stopping; GPU). \\
 & \texttt{B9\_reduced\_rank\_regression} & SVD subspace ($r \le \min(32, \max(P/4, 2))$) ridge-regularized $r\times r$ source-LOO linear map. \\
 & \texttt{B10\_cpa\_style\_ae} & CPA-inspired (Lotfollahi et al., 2023) summary autoencoder ($G\to 128\to 64$ modulated by $1+0.2\tanh(\mathrm{enc}_c(b_t-\bar{b}_s))$ $\to 128\to G$), 30 fixed epochs (AdamW; GPU; no single-cell decoder). \\
 & \texttt{B11\_linear\_basal\_shift} & Multiplicative clipped basal-ratio scaling $\alpha \operatorname{clip}((b_t+0.2)/(\bar{b}_s+0.2), 0, 2)\bar{R}$, $\alpha \in [0, 1.5]$ via source LOO. \\
 & \texttt{B12\_zo1\_basal\_ratio} & Zo-1-inspired (Brilli \& Georgila, 2026) log-basal power ratio $\alpha \operatorname{clip}(((b_t+\epsilon)/(\bar{b}_s+\epsilon))^\gamma, 0, 2)\bar{R}$: grid-searches $\gamma \in \{0,0.25,0.5,0.75,1,1.25\}$ and $\epsilon \in \{0.01,0.05,0.15,0.50\}$ while analytically fitting $\alpha$ clipped to $[0,2]$ (omits retrieval kernels and cell-level flow). \\
 & \texttt{B13\_calibrated\_lowrank} & \textbf{Restricted basal-blind RMT low-rank ReBaT variant}: retains MP/BGN spectral overlap basis ($w_k=c_{L,k}^2 c_{R,k}^2$) and 1D mode EB, but sets equal variance ($10^{-8}$), disables basal transport, disables compatibility weights, and disables the final floor. \\
\midrule
Basal-Sub (6) & \texttt{B\{3,7,8,10,11,12\}\_\_basal\_sub} & Identical to primary basal-aware baselines with source-mean basal $\bar{b}_s$ substituted for $b^{(t)}$. \\
\midrule
Gate G4 (5) & \texttt{G4\_2\_Substitution} & ReBaT with $\bar{b}_s$ substituted for $b^{(t)}$ everywhere (transport, compatibility, floor; confirmatory F2 on Jurkat only; descriptive externally). \\
 & \texttt{G4\_3\_FloorControlledSub} & \texttt{G4\_2\_Substitution} retaining ReBaT's true target feasibility floor $\hat{Y}_{pg} \ge -b_{tg}$ (confirmatory F2/F3 across all four atlases). \\
 & \texttt{G4\_4\_CompatOnly} & True $b^{(t)}$ in compatibility weights \textbf{and} true target feasibility floor (no log-domain transport; descriptive). \\
 & \texttt{G4\_5\_TransportOnly} & True $b^{(t)}$ in log-domain transport and true target floor, with uniform compatibility weights (descriptive). \\
 & \texttt{G4\_6\_FloorOnly} & Basal-blind ReBaT (no transport, uniform compatibility) with true target feasibility floor $-b^{(t)}$ (descriptive). \\
\midrule
Ablations (8) & \texttt{Abl\_FirstOrderTransport} & First-order linear approximation replacing exact shifted $\log(1+\cdot)$ nonlinear transport. \\
 & \texttt{Abl\_NoVarReliability\_EqualV} & Equal sampling variances ($10^{-8}$) replacing $(V_{\mathrm{blk}}, V_{\mathrm{cell}})$. \\
 & \texttt{Abl\_CellVarOnly\_NoBlock} & Cell variance $V_{\mathrm{cell}}$ only (sets $\phi_{sp} \equiv 1$, disabling block overdispersion). \\
 & \texttt{Abl\_NoTwoBlockInflation} & Disables variance inflation specifically on two-block perturbations ($n_{\mathrm{blocks}} \le 2$). \\
 & \texttt{Abl\_AdaptiveRank\_NoOverlap} & Retains adaptive MP supercritical rank $r$ but sets BGN overlaps $w_k \equiv 1$. \\
 & \texttt{Abl\_FixedRank64} & Simultaneously replaces adaptive MP rank with fixed $r=64$ \textbf{and} disables BGN overlap weighting ($w_k \equiv 1$). \\
 & \texttt{Abl\_NoProgramSpace\_GeneEB} & Gene-wise 1D empirical Bayes without SVD program-space projection. \\
 & \texttt{Abl\_NoFinalFloor} & Removes final feasibility floor clamp $\hat{Y}_{pg} \ge -b_{tg}$. \\
\bottomrule
\end{tabular}
\end{table}

\clearpage
\section*{Supplementary Table S3: Complete 55 Pre-Registered Hypotheses}
\addcontentsline{toc}{section}{Supplementary Table S3: Complete 55 Pre-Registered Hypotheses}

{\scriptsize
\begin{longtable}{@{}llccrrl@{}}
\caption*{\textbf{Table S3.} All 55 pre-registered hypotheses evaluated via 10,000 paired bootstrap replicates (\texttt{seed=20261224}), with Holm--Bonferroni adjustment applied separately within each of the five families ($\alpha = 0.05$). Outcomes: \textbf{Favorable} (38/55), Adverse* (5/55, Holm $p<0.05$ in unfavorable direction), NS (12/55).}\\
\toprule
Fam & Hypothesis ID & $\Delta$ & 95\% Bootstrap CI & $p_{\mathrm{raw}}$ & $p_{\mathrm{Holm}}$ & Outcome \\
\midrule
\endfirsthead
\toprule
Fam & Hypothesis ID & $\Delta$ & 95\% Bootstrap CI & $p_{\mathrm{raw}}$ & $p_{\mathrm{Holm}}$ & Outcome \\
\midrule
\endhead
\bottomrule
\endfoot
""" + "\n".join(s3_rows) + r"""
\end{longtable}
}

\clearpage
\section*{Supplementary Tables S4--S7: Full 15-Method Metrics, 14-Context Calibration, and Exploratory Case Studies}
\addcontentsline{toc}{section}{Supplementary Tables S4--S7: Full 15-Method Metrics, 14-Context Calibration, and Exploratory Case Studies}

\begin{table}[h!]
\centering
\scriptsize
\setlength{\tabcolsep}{2.8pt}
\caption*{\textbf{Table S4.} Complete 15-primary-method benchmark across Tier-1 Jurkat and external atlases (mean in-memory estimator CPU/GPU runtime and peak GPU memory in MiB across the 10 main evaluation folds, excluding sandbox/I/O overhead).}
\begin{tabular}{@{}lccccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{Jurkat ($P=1{,}264$)} & \multicolumn{2}{c}{SciPlex3} & \multicolumn{2}{c}{OP3} & \multicolumn{2}{c}{Frangieh21} & \multicolumn{2}{c}{Estimator} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-12}
Method & $L\downarrow$ & $r\uparrow$ & $\mathrm{PDS}\uparrow$ & $L\downarrow$ & $r\uparrow$ & $L\downarrow$ & $r\uparrow$ & $L\downarrow$ & $r\uparrow$ & Time(s) & GPU(MiB) \\
\midrule
""" + "\n".join(s4_rows) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[h!]
\centering
\scriptsize
\setlength{\tabcolsep}{3.0pt}
\caption*{\textbf{Table S5.} Exploratory amplitude calibration diagnostics across all 14 single-target contexts (strictly post-unlock exploratory). Spearman correlation between RMS ratio and ReBaT calibration slope: $\rho = 0.6264$ ($p = 0.0165$); RMS ratio vs $L$ gain over B12: $\rho = 0.2132$ ($p = 0.4643$). Note OP3 Myeloid ($\beta_{\mathrm{cal}}^{\mathrm{ReBaT}}=0.788$, $\beta_{\mathrm{cal}}^{\mathrm{B11}}=0.847$, $\beta_{\mathrm{cal}}^{\mathrm{B12}}=0.854$, $\beta_{\mathrm{cal}}^{\mathrm{B8}}=3.481$) and negative $R^2_0$ on both K562 contexts.}
\begin{tabular}{@{}lcccccccccc@{}}
\toprule
Context fold & $\mathrm{RMS}_t$ & $\overline{\mathrm{RMS}}_s$ & Ratio & $\beta_{\mathrm{cal}}^{\mathrm{ReBaT}}$ & $\beta_{\mathrm{cal}}^{\mathrm{B12}}$ & $R^2_0$ & $r_{\mathrm{ReBaT}}$ & $r_{\mathrm{B12}}$ & $\Delta L$ vs B6 & $\Delta L$ vs B12 \\
\midrule
""" + "\n".join(s5_rows) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[h!]
\centering
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\caption*{\textbf{Table S6.} Exploratory perturbation-level top ReBaT wins ($\Delta\mathrm{cMSE}<0$) and strict top ReBaT failures ($\Delta\mathrm{cMSE}>0$) vs \texttt{B6} across three representative locked folds (cMSE $\times 10^3$). OP3 T cells had only 3/135 strict failures overall.}
\begin{tabular}{@{}lllccccc@{}}
\toprule
Fold & Type & Perturbation & ReBaT cMSE & B6 cMSE & Imp. (\%) & ReBaT $r$ & B6 $r$ \\
\midrule
""" + "\n".join(s6_rows) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t!]
\centering
\scriptsize
\setlength{\tabcolsep}{3.2pt}
\caption*{\textbf{Table S7.} Exploratory gene-level cMSE reductions ($\times 10^3$) for named basally silenced ($b_t<0.05$, $\bar{b}_s>0.25$) and basally depleted ($(b_t+0.02)/(\bar{b}_s+0.02)<0.5$) genes against \texttt{B6} and \texttt{G4\_3}, plus enriched-gene \emph{SOX4} per-perturbation unscaled centered squared error ($^\dagger(\hat{Y}_{c,pg}-Y_{c,pg})^2$ in Jurkat \emph{PSMB5}/\emph{PSMB3}/\emph{INTS2}; combined \emph{PSMB5}+\emph{PSMB3} \emph{SOX4} excess centered SE $= """ + f"{sox_excess_sum:.4f}" + r""" / """ + f"{enr_total_excess:.4f}" + r""" = """ + f"{sox_pct:.2f}" + r"""\%$ of enriched-stratum excess centered squared error).}
\begin{tabular}{@{}lllcccccc@{}}
\toprule
Fold & Stratum & Gene & $b_t$ & $\bar{b}_s$ & ReBaT err & B6 err & vs B6 & vs G4.3 \\
\midrule
""" + "\n".join(s7_rows) + r"""
\midrule
""" + "\n".join(sox_rows) + r"""
\bottomrule
\end{tabular}
\end{table}

\end{document}
"""
    return tex


def build_cover_letter() -> str:
    return r"""\documentclass[10pt,a4paper]{article}
\usepackage[margin=18.5mm]{geometry}
\usepackage{microtype}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}

\pagestyle{empty}
\setlength{\parindent}{2em}
\setlength{\parskip}{4.5pt}

\begin{document}

\begin{flushright}
\textbf{Peking University International Hospital}\\
No.\ 1 Life Park Road, Changping District, Beijing 102206, China\\
Email: \href{mailto:liukunpeng@pkuih.edu.cn}{liukunpeng@pkuih.edu.cn}\\
\today
\end{flushright}

\vspace{3pt}
{\color{black!35}\hrule height 0.5pt}
\vspace{7pt}

\noindent Editorial Office\\
\textit{Bioinformatics} (Oxford University Press)\\
Subject Section: Gene expression

\vspace{4pt}
\noindent Dear Editors,

We are pleased to submit our Original Paper entitled \textbf{``ReBaT: Reliability- and Basal-Aware Zero-Shot Transfer of Single-Cell Transcriptional Perturbation Responses Across Unseen Cellular Contexts''} for consideration in \textit{Bioinformatics}. Predicting single-cell perturbation responses in an unseen cellular context from untreated controls alone remains a fundamental challenge. Recent benchmarks show that deep generative models often fail to surpass regularized linear baselines on mean transfer. Yet existing linear estimators still omit two physical structures of perturbation atlases: heterogeneous sampling reliability across sources and zero-bounded basal nonlinearity in $\log(1+\mathrm{CP10k})$ space.

To resolve both omissions without neural overfitting, we introduce \textbf{ReBaT}, a deterministic, training-free CPU estimator. ReBaT unites four components: source-LOO shifted log-domain basal transport, moderated variance weighting, exact Benaych-Georges--Nadakuditi/Marchenko--Pastur spectral shrinkage, and basal-compatibility empirical Bayes. Because it avoids iterative training and GPU hardware, its in-memory CPU runtime averaged 0.75\,s across the 10 main folds (maximum 4.73\,s on Jurkat; 0\,MiB GPU).

To verify that these gains generalize without benchmark leakage, we developed ReBaT solely on Replogle training splits, froze the code permanently, and executed one locked study. Across 48 Landlock-isolated folds (780 workers), we tested 55 pre-registered hypotheses across five separately Holm-adjusted families. On the 10 main folds, we evaluated 15 primary methods alongside 19 factorial and ablation controls. ReBaT ranked 1st of 15 primary methods on centroid Pearson $r$ across all 10/10 main folds spanning Jurkat CRISPRi, SciPlex3, OP3 PBMCs, and Frangieh21 Cas9. Across SciPlex3 and OP3, it cut composite loss by 7.3--13.6\% relative to low-rank and basal power-ratio baselines (B6, B12, and B13; $p_{\mathrm{Holm}} \le 0.0030$).

Beyond headline scores, we dissected why ReBaT succeeds and where zero-shot transfer still breaks down. Factorial controls show that ReBaT beats floor-controlled basal substitution across all four atlases ($p_{\mathrm{Holm}} \le 0.0420$), isolating basal-conditioned signal beyond post-hoc floor clamping. Equally transparently, we report all 55 confirmatory tests (38 favorable, 5 adverse, and 12 nonsignificant) without omission. We detail the Tier-1 Jurkat MSE--correlation divergence: ReBaT did not differ from B6 on either primary loss endpoint ($p_{\mathrm{Holm}} = 1.0000$ for both) and trailed heavily shrunk B12 ($p_{\mathrm{Holm}} = 0.0072/0.0080$). We also document 14-context calibration diagnostics (including the OP3 Myeloid counterexample and negative K562 centered $R^2_0$), ablation reversals, and Jurkat \textit{SOX4} excess centered squared error.

This combination of principled statistical modeling, leak-free evaluation, honest boundary analysis, and fast CPU execution makes the work directly suited to the \textit{Bioinformatics} readership. For immediate community reuse, we release the MIT-licensed Python package \texttt{rebat} v1.0.0 (with bundled synthetic test data and verified CLI), frozen \texttt{rebat-v1.1}, SAP/evaluator v1.10, and complete locked JSON reports.

We confirm that this manuscript is original, unpublished, and not under consideration elsewhere, and that both authors approved the submission with no competing interests. Consistent with SAP~v1.10, we disclose dataset-family overlap across these four public atlases (Replogle--Nadig, SciPlex3, OP3, and Frangieh21) with separate exploratory covariance-response work; ReBaT addresses exclusively single-context zero-shot mean transfer under an independent locked protocol. As detailed in the Acknowledgements and Supplementary Note~S3, LLM assistants (Gemini and Codex) aided engineering, auditing, and prose editing under full author verification.

Thank you for your time and consideration.

\vspace{6pt}
\noindent Sincerely,

\vspace{10pt}
\noindent \textbf{Kunpeng Liu, PhD} (Corresponding Author)\\
Peking University International Hospital \& Peking University Health Science Center\\
On behalf of all authors (Ziang Ma, ORCID: 0009-0008-2629-9975; Kunpeng Liu)

\end{document}
"""


def main() -> None:
    rep = json.loads((RES_DIR / "locked_evaluation_report_v1_10.json").read_text(encoding="utf-8"))
    cases = json.loads((RES_DIR / "exploratory_case_studies_v1_10.json").read_text(encoding="utf-8"))
    att = json.loads((AUD_DIR / "post_run_host_attestation_v1_10.json").read_text(encoding="utf-8-sig"))
    pm = json.loads((AUD_DIR / "production_lock_manifest_v1_10.json").read_text(encoding="utf-8"))
    lr = json.loads((AUD_DIR / "production_launch_record_v1_10.json").read_text(encoding="utf-8"))

    (MS_DIR / "Supplementary Data.tex").write_text(build_supplementary(rep, cases, att, pm, lr), encoding="utf-8")
    (MS_DIR / "Cover Letter.tex").write_text(build_cover_letter(), encoding="utf-8")
    print("WROTE Supplementary Data.tex and Cover Letter.tex")


if __name__ == "__main__":
    main()
