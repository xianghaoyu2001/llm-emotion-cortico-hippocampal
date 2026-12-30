#!/usr/bin/env python3
import os
"""
Clean V210 Supplementary Figures 1–6 Builder (450 DPI, 183 mm = 7.20 in):
100% genuine V210 (210-scene / 2,730-passage) data — reproducible supplementary figures
  - Supp Fig. 1: A priori layer-16 selection & five disjoint 8-situation batch reproducibility
  - Supp Fig. 2: Whole-cortex generalization controls (14 films, 100 random subspaces, nokw/PC13/NL20)
  - Supp Fig. 3: Dimensionality (SVD rank sweep), cluster specificity, CPM 37/50 alignment & rater R^2
  - Supp Fig. 4: Cortical modality dissociation across 10 systems & per-animation breakdown
  - Supp Fig. 5: Temporal dynamics controls (FFT vs non-FFT DCT dE/dt, event-locked, viewer-sync controls)
  - Supp Fig. 6: Subcortical reliability (Narratives & Emo-FilM BOLD ISC, LOMO ceiling, alpha=1 vs 30) &
                 cross-model V210 diff vs ctx + shared-Gram-matrix null validation
"""
import itertools
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
RESULTS_DIR = ROOT / "outputs" / "results"
OUT_DIR = ROOT / "outputs" / "supp_figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PAL = {
    "ink": "#1D2228",
    "charcoal": "#3B424A",
    "muted": "#8A94A0",
    "slate": "#5A6572",
    "hairline": "#CDD3D9",
    "grid": "#ECEFF2",
    "tint": "#F4F6F8",
    "blue": "#1F5A8A",
    "blue_lt": "#7AA6CB",
    "teal": "#1B8A7A",
    "teal_lt": "#7EC5BA",
    "vermilion": "#C83E2B",
    "amber": "#D9822B",
    "plum": "#7A4988",
}

FILM_PRETTY = {
    "AfterTheRain": "After The Rain",
    "BetweenViewings": "Between Viewings",
    "BigBuckBunny": "Big Buck Bunny",
    "Chatter": "Chatter",
    "FirstBite": "First Bite",
    "LessonLearned": "Lesson Learned",
    "Payload": "Payload",
    "Sintel": "Sintel",
    "Spaceman": "Spaceman",
    "Superhero": "Superhero",
    "TearsOfSteel": "Tears Of Steel",
    "TheSecretNumber": "The Secret Number",
    "ToClaireFromSonny": "To Claire From Sonny",
    "YouAgain": "You Again",
}
DIALOGUE_FREE = {"AfterTheRain", "BigBuckBunny"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.size": 7.4,
    "axes.edgecolor": "#4A525A",
    "axes.linewidth": 0.72,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": PAL["ink"],
    "ytick.color": PAL["ink"],
    "xtick.major.width": 0.62,
    "ytick.major.width": 0.62,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "text.color": PAL["ink"],
    "savefig.facecolor": "white",
})


def stars(p):
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def save_fig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"{name}.{ext}", dpi=450, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {OUT_DIR / (name + '.png')}")


# ==============================================================================
# SUPP FIG 1: Layer-16 selection & five disjoint 8-situation batch reproducibility
# ==============================================================================
def build_supp1(extras, diag):
    fig = plt.figure(figsize=(7.20, 4.95), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.32, left=0.09, right=0.96, top=0.92, bottom=0.10)

    # a: 210-scene leave-one-situation-out centroid accuracy across all 32 layers (a priori, zero fMRI!)
    axA = fig.add_subplot(gs[0, 0])
    axA.grid(axis="y", color=PAL["grid"], lw=0.6)
    p210 = extras["probe210_layers"]
    lyrs = p210["layers"]
    acc_pct = [100.0 * x for x in p210["loso_acc"]]
    axA.axvline(16, color=PAL["vermilion"], lw=1.0, ls="--", zorder=1)
    axA.plot(lyrs, acc_pct, color=PAL["blue"], lw=1.6, marker="o", ms=2.8, mec="white", mew=0.35, zorder=4)
    axA.set_xlabel("Llama-3.1-8B transformer layer")
    axA.set_ylabel("210-scene centroid accuracy (%)")
    axA.set_ylim(86, 100)
    axA.text(-0.18, 1.07, "a", transform=axA.transAxes, fontsize=10.5, fontweight="bold")

    # b: 210-scene V13 effective rank across all 32 layers
    axB = fig.add_subplot(gs[0, 1])
    axB.grid(axis="y", color=PAL["grid"], lw=0.6)
    axB.axvline(16, color=PAL["vermilion"], lw=1.0, ls="--", zorder=1)
    axB.plot(lyrs, p210["eff_rank"], color=PAL["teal"], lw=1.6, marker="s", ms=2.8, mec="white", mew=0.35, zorder=4)
    axB.set_xlabel("Llama-3.1-8B transformer layer")
    axB.set_ylabel(r"210-scene $V_{13}$ effective rank")
    axB.text(-0.18, 1.07, "b", transform=axB.transAxes, fontsize=10.5, fontweight="bold")

    # c: Disjoint 8-scene sub-batches (zero corpus cherry-picking!)
    axC = fig.add_subplot(gs[1, :])
    axC.grid(axis="y", color=PAL["grid"], lw=0.6)
    axC.axhline(0, color=PAL["charcoal"], lw=0.65)
    batches = diag["part_b_fig1"]["disjoint_8scene_batches"]
    xs = np.arange(len(batches))
    w = 0.25
    axC.bar(xs - w, [b["pva"] for b in batches], width=w, color=PAL["blue"], label="Beyond valence and arousal")
    axC.bar(xs,     [b["wneg"] for b in batches], width=w, color=PAL["vermilion"], label="Within negative")
    axC.bar(xs + w, [b["hipp"] for b in batches], width=w, color=PAL["teal"], label="Hippocampus (controlled)")
    axC.set_xticks(xs)
    axC.set_xticklabels([f"Scenes {b['scenes']}" for b in batches], fontsize=6.6)
    axC.set_ylabel(r"Specificity ($\rho$) / encoding ($r$)")
    axC.legend(loc="upper right", ncol=3, frameon=False, fontsize=6.4)
    axC.text(-0.08, 1.07, "c", transform=axC.transAxes, fontsize=10.5, fontweight="bold")

    save_fig(fig, "SuppFig1_Layer16_and_BatchReproducibility")


# ==============================================================================
# SUPP FIG 2: Whole-cortex generalization controls (14 films, rand100, nokw/PC13/NL20)
# ==============================================================================
def build_supp2(m14, arr):
    fig = plt.figure(figsize=(7.20, 5.40), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0], hspace=0.46, wspace=0.30, left=0.09, right=0.97, top=0.93, bottom=0.10)

    # a: Per-film specificity across all 14 Emo-FilM movies (top full width)
    axA = fig.add_subplot(gs[0, :])
    axA.grid(axis="y", color=PAL["grid"], lw=0.6)
    axA.axhline(0, color=PAL["charcoal"], lw=0.65)
    movies = m14["movies"]
    dh = m14["fig1"]["dh"]
    order = np.argsort(dh["pva_14"])[::-1]
    xs = np.arange(len(movies))
    w = 0.27
    for idx_i, fi in enumerate(order):
        mv = movies[fi]
        col_m = PAL["teal"] if mv in DIALOGUE_FREE else PAL["blue"]
        axA.bar(idx_i - w, dh["spec_14"][fi], width=w, color=PAL["blue_lt"], alpha=0.85, zorder=2)
        axA.bar(idx_i,     dh["pva_14"][fi],  width=w, color=col_m, alpha=0.92, zorder=3)
        axA.bar(idx_i + w, dh["wneg_14"][fi], width=w, color=PAL["vermilion"], alpha=0.85, zorder=2)
    axA.set_xticks(xs)
    axA.set_xticklabels([FILM_PRETTY[movies[fi]] for fi in order], rotation=35, ha="right", fontsize=6.0)
    axA.set_ylabel(r"Specificity ($\rho$)")
    axA.legend(
        handles=[
            Patch(facecolor=PAL["blue_lt"], label="Overall"),
            Patch(facecolor=PAL["blue"], label="Beyond valence and arousal (spoken)"),
            Patch(facecolor=PAL["teal"], label="Beyond valence and arousal (dialogue-free)"),
            Patch(facecolor=PAL["vermilion"], label="Within negative"),
        ],
        loc="upper right", ncol=2, frameon=False, fontsize=5.8,
    )
    axA.text(-0.08, 1.06, "a", transform=axA.transAxes, fontsize=10.5, fontweight="bold")

    # b: 100 random 13-direction orthonormal subspaces in layer 16 vs observed V210
    axB = fig.add_subplot(gs[1, 0])
    axB.grid(axis="y", color=PAL["grid"], lw=0.6)
    axB.hist(arr["rand100_pva"], bins=16, color=PAL["blue_lt"], alpha=0.65, edgecolor="white", label="Beyond valence and arousal")
    axB.hist(arr["rand100_wneg"], bins=16, color=PAL["vermilion"], alpha=0.45, edgecolor="white", label="Within negative")
    axB.axvline(dh["pva"], color=PAL["blue"], lw=1.7, ls="--")
    axB.axvline(dh["wneg"], color=PAL["vermilion"], lw=1.7, ls="-")
    axB.set_xlabel(r"Cross-modal specificity ($\rho$)")
    axB.set_ylabel("Random subspaces (count)")
    axB.legend(loc="upper left", frameon=False, fontsize=5.6)
    axB.text(-0.18, 1.07, "b", transform=axB.transAxes, fontsize=10.5, fontweight="bold")

    # c: Stringent robustness controls (Full V210, Zero-keyword 2,358, Orth PC13, 20-term Nonlinear VA, Drop top film)
    axC = fig.add_subplot(gs[1, 1])
    axC.grid(axis="y", color=PAL["grid"], lw=0.6)
    axC.axhline(0, color=PAL["charcoal"], lw=0.65)
    f1 = m14["fig1"]
    ctrls = [
        ("Full 210\nscenes", f1["dh"]["pva"], f1["dh"]["pva_p2"], f1["dh"]["wneg"], f1["dh"]["wneg_p2"]),
        ("Zero-keyword\n(2,358)", f1["nokw_210"]["pva"], f1["nokw_210"]["pva_p2"], f1["nokw_210"]["wneg"], f1["nokw_210"]["wneg_p2"]),
        ("Orthogonal\nto PC13", f1["orth_pc"]["orth13_pva"], f1["orth_pc"]["orth13_pva_p2"], f1["orth_pc"]["orth13_wneg"], f1["orth_pc"]["orth13_wneg_p2"]),
        ("Nonlinear\n20-term cov.", f1["dh"]["nl20_pva"], f1["dh"]["nl20_pva_p2"], f1["dh"]["nl20_wneg"], f1["dh"]["nl20_wneg_p2"]),
        ("Excl. top\nfilm (13)", f1["no_claire_13films"]["pva"], f1["no_claire_13films"]["pva_p2"], f1["no_claire_13films"]["wneg"], f1["no_claire_13films"]["wneg_p2"]),
    ]
    xc = np.arange(len(ctrls))
    wc = 0.34
    for i, (lbl, pv, pp, wn, wp) in enumerate(ctrls):
        axC.bar(i - wc / 2, pv, width=wc, color=PAL["blue"], alpha=0.90)
        axC.bar(i + wc / 2, wn, width=wc, color=PAL["vermilion"], alpha=0.88)
        axC.text(i - wc / 2, pv + 0.0025, stars(pp), ha="center", va="bottom", fontsize=5.2, fontweight="bold")
        axC.text(i + wc / 2, wn + 0.0025, stars(wp), ha="center", va="bottom", fontsize=5.2, fontweight="bold")
    axC.set_xticks(xc)
    axC.set_xticklabels([c[0] for c in ctrls], fontsize=5.4)
    axC.set_ylim(0, 0.085)
    axC.set_ylabel(r"Specificity ($\rho$)")
    axC.legend(handles=[Patch(facecolor=PAL["blue"], label="Beyond valence and arousal"), Patch(facecolor=PAL["vermilion"], label="Within negative")],
               loc="upper right", frameon=False, fontsize=5.5)
    axC.text(-0.18, 1.07, "c", transform=axC.transAxes, fontsize=10.5, fontweight="bold")

    save_fig(fig, "SuppFig2_Generalization_Controls")


# ==============================================================================
# SUPP FIG 3: SVD rank sweep, affective clusters, CPM 37/50 & rater overlap
# ==============================================================================
def build_supp3(m14):
    fig = plt.figure(figsize=(7.20, 5.25), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.44, wspace=0.32, left=0.09, right=0.96, top=0.93, bottom=0.10)
    f1 = m14["fig1"]

    # a: SVD rank sweep
    axA = fig.add_subplot(gs[0, 0])
    axA.grid(axis="y", color=PAL["grid"], lw=0.6)
    axA.axhline(0, color=PAL["charcoal"], lw=0.65)
    ks = [1, 2, 3, 4, 6, 8, 13]
    sw = f1["svd_sweep"]
    axA.plot(ks, [sw[f"k{k}"]["spec"] for k in ks], color=PAL["blue_lt"], lw=1.4, marker="o", ms=3.8, label="Overall")
    axA.plot(ks, [sw[f"k{k}"]["pva"] for k in ks],  color=PAL["blue"], lw=1.6, marker="s", ms=3.8, label="Beyond valence and arousal")
    axA.plot(ks, [sw[f"k{k}"]["wneg"] for k in ks], color=PAL["vermilion"], lw=1.7, marker="D", ms=3.8, label="Within negative")
    axA.plot(ks, [sw[f"k{k}"]["nl20_wneg"] for k in ks], color=PAL["amber"], lw=1.3, ls="--", marker="^", ms=3.5, label="Within neg. (nonlinear)")
    axA.set_xticks(ks)
    axA.set_ylim(-0.010, 0.085)
    axA.set_xlabel(r"Decoder SVD rank ($k$)")
    axA.set_ylabel(r"Specificity ($\rho$)")
    axA.legend(loc="lower right", bbox_to_anchor=(1.0, 0.14), frameon=False, fontsize=5.3)
    axA.text(-0.18, 1.07, "a", transform=axA.transAxes, fontsize=10.5, fontweight="bold")

    # b: Within-cluster psychological boundary (Threat-3, Threat-4, Neg-6 vs Positive-6 null!)
    axB = fig.add_subplot(gs[0, 1])
    axB.grid(axis="y", color=PAL["grid"], lw=0.6)
    axB.axhline(0, color=PAL["charcoal"], lw=0.65)
    cl = f1["clusters"]
    cspecs = [
        ("threat3", "Threat-3\n(no Surprise)"),
        ("threat4", "Threat-4"),
        ("neg6", "Negative-6"),
        ("pos6", "Positive-6"),
    ]
    w = 0.34
    for i, (ck, lbl) in enumerate(cspecs):
        axB.bar(i - w / 2, cl[ck]["raw"], width=w, color=PAL["blue_lt"], alpha=0.90)
        axB.bar(i + w / 2, cl[ck]["pva"], width=w, color=PAL["vermilion"] if ck != "pos6" else PAL["muted"], alpha=0.88)
        axB.text(i - w / 2, cl[ck]["raw"] + 0.002, stars(cl[ck]["raw_p2"]), ha="center", va="bottom", fontsize=5.6, fontweight="bold")
        axB.text(i + w / 2, cl[ck]["pva"] + 0.002, stars(cl[ck]["pva_p2"]), ha="center", va="bottom", fontsize=5.6, fontweight="bold")
    axB.set_xticks(range(len(cspecs)))
    axB.set_xticklabels([x[1] for x in cspecs], fontsize=6.0)
    axB.set_ylim(0, 0.078)
    axB.set_ylabel(r"Within-cluster specificity ($\rho$)")
    axB.legend(handles=[Patch(facecolor=PAL["blue_lt"], label="Raw"), Patch(facecolor=PAL["vermilion"], label="Beyond valence and arousal")],
               loc="upper right", frameon=False, fontsize=5.6)
    axB.text(-0.18, 1.07, "b", transform=axB.transAxes, fontsize=10.5, fontweight="bold")

    # c: Top & bottom CPM 37 non-discrete/non-VA appraisal descriptors
    axC = fig.add_subplot(gs[1, 0])
    axC.grid(axis="x", color=PAL["grid"], lw=0.6)
    axC.axvline(0, color=PAL["charcoal"], lw=0.65)
    cpm = f1["cpm_beyond_va"]["per_item_37"]
    items_s = sorted(cpm.items(), key=lambda x: x[1], reverse=True)
    show_cpm = items_s[:7] + items_s[-4:]
    ys = np.arange(len(show_cpm))[::-1]
    cols = [PAL["teal"] if v > 0 else PAL["muted"] for _, v in show_cpm]
    axC.barh(ys, [v for _, v in show_cpm], height=0.64, color=cols, alpha=0.88)
    axC.set_yticks(ys)
    axC.set_yticklabels([k for k, _ in show_cpm], fontsize=5.8)
    axC.set_xlabel(r"Partial prediction beyond valence and arousal ($\rho$)")
    axC.text(-0.22, 1.07, "c", transform=axC.transAxes, fontsize=10.5, fontweight="bold")

    # d: Emotion row specificity vs valence-arousal covariate overlap R^2
    axD = fig.add_subplot(gs[1, 1])
    axD.grid(color=PAL["grid"], lw=0.55)
    t1 = f1["table1_emotions"]
    neg_s = {"Anger", "Anxiety", "Fear", "Guilt", "Disgust", "Sad"}
    for emo, rec in t1.items():
        col = PAL["vermilion"] if emo in neg_s else PAL["teal"]
        axD.scatter(rec["va_r2"], rec["pva_row_spec"], s=28, color=col, edgecolors="white", lw=0.45, zorder=4)
        short = "Warmth" if emo == "WarmHeartedness" else ("Satisf." if emo == "Satisfaction" else emo)
        ox, oy = (-10, -11) if emo == "Anger" else ((4, -8) if emo == "Sad" else (4, 2))
        axD.annotate(short, (rec["va_r2"], rec["pva_row_spec"]), xytext=(ox, oy), textcoords="offset points", fontsize=5.3, color=PAL["ink"])
    axD.axhline(0, color=PAL["hairline"], lw=0.7, ls="--")
    axD.set_xlabel(r"Valence and arousal variance explained ($R^2$)")
    axD.set_ylabel(r"Row specificity ($\rho$)")
    axD.text(-0.18, 1.07, "d", transform=axD.transAxes, fontsize=10.5, fontweight="bold")

    save_fig(fig, "SuppFig3_Dimensionality_Clusters_CPM")


# ==============================================================================
# SUPP FIG 4: Cortical 10-system breakdown & per-animation dialogue-free check
# ==============================================================================
def build_supp4(m14, arr):
    fig = plt.figure(figsize=(7.20, 4.95), facecolor="white")
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.0], wspace=0.30, left=0.09, right=0.97, top=0.90, bottom=0.18)

    # a: All 10 cortical systems (including combined Yeo-17 TempPar_all!)
    axA = fig.add_subplot(gs[0, 0])
    axA.grid(axis="y", color=PAL["grid"], lw=0.6)
    axA.axhline(0, color=PAL["charcoal"], lw=0.65)
    nets10 = [
        ("ToM_Core", "ToM Core"), ("Bilat_TPJ", "Bilat. TPJ"), ("Post_TPJ", "Post. TPJ"),
        ("DMN", "DMN"), ("Control", "Control"), ("Salience", "Salience"),
        ("TempPar_all", "TempPar (all)"), ("Ant_STS", "Ant/Mid STS"),
        ("Visual", "Visual"), ("SomMotB", "Aud/Mot"),
    ]
    w = 0.34
    for i, (k, lbl) in enumerate(nets10):
        av = arr[f"f2_{k}_av12"]; si = arr[f"f2_{k}_sil2"]
        axA.bar(i - w / 2, av.mean(), width=w, color=PAL["blue"], alpha=0.88)
        axA.bar(i + w / 2, si.mean(), width=w, color=PAL["teal"], alpha=0.88)
        axA.errorbar(i - w / 2, av.mean(), yerr=av.std(ddof=1) / np.sqrt(len(av)), fmt="none", ecolor=PAL["ink"], lw=0.75, capsize=1.5)
        axA.errorbar(i + w / 2, si.mean(), yerr=si.std(ddof=1) / np.sqrt(len(si)), fmt="none", ecolor=PAL["ink"], lw=0.75, capsize=1.5)
    axA.set_xticks(range(len(nets10)))
    axA.set_xticklabels([x[1] for x in nets10], rotation=38, ha="right", fontsize=5.8)
    axA.set_ylabel(r"Specificity beyond valence and arousal ($\rho$)")
    axA.legend(handles=[Patch(facecolor=PAL["blue"], label="Spoken (12)"), Patch(facecolor=PAL["teal"], label="Dialogue-free (2)")],
               loc="upper right", frameon=False, fontsize=5.8)
    axA.text(-0.16, 1.05, "a", transform=axA.transAxes, fontsize=10.5, fontweight="bold")

    # b: Per-animation breakdown (Big Buck Bunny vs After The Rain individually!)
    axB = fig.add_subplot(gs[0, 1])
    axB.grid(axis="y", color=PAL["grid"], lw=0.6)
    axB.axhline(0, color=PAL["charcoal"], lw=0.65)
    nets_b = [
        ("ToM_Core", "ToM\nCore"), ("Bilat_TPJ", "Bilat.\nTPJ"), ("Post_TPJ", "Post.\nTPJ"),
        ("Control", "Control"), ("DMN", "DMN"), ("Ant_STS", "Ant/Mid\nSTS"), ("Visual", "Visual"),
    ]
    for i, (k, lbl) in enumerate(nets_b):
        bbb = arr[f"f2_{k}_bbb"]; atr = arr[f"f2_{k}_atr"]
        axB.bar(i - w / 2, bbb.mean(), width=w, color=PAL["teal"], alpha=0.90)
        axB.bar(i + w / 2, atr.mean(), width=w, color=PAL["amber"], alpha=0.88)
        axB.errorbar(i - w / 2, bbb.mean(), yerr=bbb.std(ddof=1) / np.sqrt(len(bbb)), fmt="none", ecolor=PAL["ink"], lw=0.75, capsize=1.5)
        axB.errorbar(i + w / 2, atr.mean(), yerr=atr.std(ddof=1) / np.sqrt(len(atr)), fmt="none", ecolor=PAL["ink"], lw=0.75, capsize=1.5)
    axB.set_xticks(range(len(nets_b)))
    axB.set_xticklabels([x[1] for x in nets_b], fontsize=5.8)
    axB.set_ylabel(r"Single-animation specificity ($\rho$)")
    axB.legend(handles=[Patch(facecolor=PAL["teal"], label="Big Buck Bunny"), Patch(facecolor=PAL["amber"], label="After The Rain")],
               loc="upper right", frameon=False, fontsize=5.8)
    axB.text(-0.16, 1.05, "b", transform=axB.transAxes, fontsize=10.5, fontweight="bold")

    save_fig(fig, "SuppFig4_Cortical_Modality_Breakdown")


# ==============================================================================
# SUPP FIG 5: Temporal dynamics controls (FFT vs DCT, viewer-sync controls)
# ==============================================================================
def build_supp5(m14):
    fig = plt.figure(figsize=(7.20, 4.95), facecolor="white")
    gs = gridspec.GridSpec(1, 3, figure=fig, width_ratios=[1.15, 1.15, 1.0], wspace=0.32, left=0.08, right=0.97, top=0.89, bottom=0.18)

    # a: FFT vs DCT directional derivative dE/dt at 2*dt = 10.4 s
    axA = fig.add_subplot(gs[0, 0])
    axA.grid(axis="y", color=PAL["grid"], lw=0.6)
    axA.axhline(0, color=PAL["charcoal"], lw=0.65)
    vnets = [("DMN", "DMN"), ("ToM_Core", "ToM"), ("Control", "Ctrl"), ("Salience", "Sal"), ("Bilat_TPJ", "TPJ"), ("Ant_STS", "STS"), ("Visual", "Vis")]
    v_fft = m14["fig3"]["velocity_dEdt"]["FFT"]
    v_dct = m14["fig3"]["velocity_dEdt"]["DCT"]
    w = 0.34
    for i, (k, lbl) in enumerate(vnets):
        axA.bar(i - w / 2, v_fft[k]["dt_4"]["mean"], width=w, color=PAL["blue"], alpha=0.88)
        axA.bar(i + w / 2, v_dct[k]["dt_4"]["mean"], width=w, color=PAL["teal"], alpha=0.88)
        axA.errorbar(i - w / 2, v_fft[k]["dt_4"]["mean"], yerr=v_fft[k]["dt_4"]["sem"], fmt="none", ecolor=PAL["ink"], lw=0.7, capsize=1.4)
        axA.errorbar(i + w / 2, v_dct[k]["dt_4"]["mean"], yerr=v_dct[k]["dt_4"]["sem"], fmt="none", ecolor=PAL["ink"], lw=0.7, capsize=1.4)
    axA.set_xticks(range(len(vnets)))
    axA.set_xticklabels([x[1] for x in vnets], fontsize=5.8)
    axA.set_ylabel(r"$\mathrm{d}E/\mathrm{d}t$ ($2\Delta t = 10.4$ s, partial $\rho$)")
    axA.legend(handles=[Patch(facecolor=PAL["blue"], label="FFT high-pass"), Patch(facecolor=PAL["teal"], label="DCT detrend")],
               loc="upper right", frameon=False, fontsize=5.4)
    axA.text(-0.22, 1.06, "a", transform=axA.transAxes, fontsize=10.5, fontweight="bold")

    # b: FFT vs DCT event-locked peak responses (t = 0 s & +1.3 s/+2.6 s)
    axB = fig.add_subplot(gs[0, 1])
    axB.grid(axis="y", color=PAL["grid"], lw=0.6)
    axB.axhline(0, color=PAL["charcoal"], lw=0.65)
    ef = m14["fig3"]["event_locked"]["FFT"]
    ed = m14["fig3"]["event_locked"]["DCT"]
    ev_items = [
        ("Control_speed", "z0", "Ctrl\n0 s"),
        ("ToM_Core_speed", "z0", "ToM\n0 s"),
        ("DMN_speed", "zp1", "DMN\n+1.3 s"),
        ("Salience_sync", "zp2", "Sal sync\n+2.6 s"),
        ("Visual_speed", "z0", "Visual\n0 s"),
    ]
    for i, (k, fk, lbl) in enumerate(ev_items):
        axB.bar(i - w / 2, ef[k][fk], width=w, color=PAL["blue"], alpha=0.88)
        axB.bar(i + w / 2, ed[k][fk], width=w, color=PAL["teal"], alpha=0.88)
    axB.set_xticks(range(len(ev_items)))
    axB.set_xticklabels([x[2] for x in ev_items], fontsize=5.6)
    axB.set_ylabel(r"Event-locked response ($z$)")
    axB.text(-0.22, 1.06, "b", transform=axB.transAxes, fontsize=10.5, fontweight="bold")

    # c: Viewer synchrony sensitivity controls
    axC = fig.add_subplot(gs[0, 2])
    axC.grid(axis="y", color=PAL["grid"], lw=0.6)
    axC.axhline(0, color=PAL["charcoal"], lw=0.65)
    vs = m14["fig3"]["viewer_sync"]
    v_bars = [
        ("Ctrl visual\nISC (df=25)", vs["sal_to_dc_pva_ctrl_vis"]["rp"], vs["sal_to_dc_pva_ctrl_vis"]["p"], PAL["vermilion"]),
        ("Spearman\nrank", vs["sal_to_dc_pva_ctrl_vis"]["rho"], vs["sal_to_dc_pva_ctrl_vis"]["p_rho"], PAL["amber"]),
        ("Drop min\nviewer", vs["sal_to_dc_pva_drop_min"]["rp"], vs["sal_to_dc_pva_drop_min"]["p"], PAL["blue"]),
        ("Ctrl all 3\nISCs (raw)", vs["sal_to_dc_raw_ctrl_all3"]["rp"], vs["sal_to_dc_raw_ctrl_all3"]["p"], PAL["teal"]),
        ("Ctrl all 3\n(controlled)", vs["sal_to_dc_pva_ctrl_all3"]["rp"], vs["sal_to_dc_pva_ctrl_all3"]["p"], PAL["slate"]),
    ]
    for i, (lbl, rv, pv, col) in enumerate(v_bars):
        axC.bar(i, rv, width=0.58, color=col, alpha=0.88)
        axC.text(i, rv + 0.015, stars(pv), ha="center", va="bottom", fontsize=5.4, fontweight="bold" if pv < 0.05 else "normal",
                 color=PAL["ink"] if pv < 0.05 else PAL["muted"])
    axC.set_xticks(range(len(v_bars)))
    axC.set_xticklabels([x[0] for x in v_bars], rotation=28, ha="right", fontsize=5.2)
    axC.set_ylim(0, 0.72)
    axC.set_ylabel(r"Partial $r_p$ / Spearman $\rho$")
    axC.text(-0.24, 1.06, "c", transform=axC.transAxes, fontsize=10.5, fontweight="bold")

    save_fig(fig, "SuppFig5_Dynamics_and_Synchrony_Controls")


# ==============================================================================
# SUPP FIG 6: Subcortical reliability, alpha sensitivity & cross-model V210 check
# ==============================================================================
def build_supp6(m14, f5_json):
    fig = plt.figure(figsize=(7.20, 5.25), facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.32, left=0.09, right=0.97, top=0.93, bottom=0.11)

    b8_a1 = m14["fig4"]["encoding"]["a1"]["bilateral"]
    b8_a30 = m14["fig4"]["encoding"]["a30"]["bilateral"]
    order8 = [
        ("Hippocampus", "Hipp"), ("Amygdala", "Amyg"), ("Thalamus", "Thal"), ("Putamen", "Putam"),
        ("Pallidum", "Pall"), ("Caudate", "Caud"), ("Accumbens", "Accumb"), ("Brainstem", "BStem"),
    ]
    w = 0.34

    # a: Subcortical BOLD ISC in BOTH Narratives & Emo-FilM (proving Amygdala & Thalamus are high-SNR!)
    axA = fig.add_subplot(gs[0, 0])
    axA.grid(axis="y", color=PAL["grid"], lw=0.6)
    for i, (k, lbl) in enumerate(order8):
        axA.bar(i - w / 2, b8_a1[k]["narr_bold_isc"], width=w, color=PAL["blue"], alpha=0.88)
        axA.bar(i + w / 2, b8_a1[k]["emo_bold_isc"],  width=w, color=PAL["teal"], alpha=0.88)
    axA.set_xticks(range(len(order8)))
    axA.set_xticklabels([x[1] for x in order8], fontsize=5.8)
    axA.set_ylabel(r"Leave-one-out BOLD ISC ($r$)")
    axA.legend(handles=[Patch(facecolor=PAL["blue"], label="Narratives"), Patch(facecolor=PAL["teal"], label="Emo-FilM")],
               loc="upper right", frameon=False, fontsize=5.8)
    axA.text(-0.18, 1.07, "a", transform=axA.transAxes, fontsize=10.5, fontweight="bold")

    # b: Regularization sensitivity (alpha = 1 vs alpha = 30) across all 8 subcortical structures
    axB = fig.add_subplot(gs[0, 1])
    axB.grid(axis="y", color=PAL["grid"], lw=0.6)
    axB.axhline(0, color=PAL["charcoal"], lw=0.65)
    for i, (k, lbl) in enumerate(order8):
        axB.bar(i - w / 2, b8_a1[k]["raw_u28"],  width=w, color=PAL["teal"], alpha=0.90)
        axB.bar(i + w / 2, b8_a30[k]["raw_u28"], width=w, color=PAL["blue_lt"], alpha=0.88)
    axB.set_xticks(range(len(order8)))
    axB.set_xticklabels([x[1] for x in order8], fontsize=5.8)
    axB.set_ylabel(r"Zero-shot LLM encoding ($r$)")
    axB.legend(handles=[Patch(facecolor=PAL["teal"], label=r"$\alpha = 1$ (primary)"), Patch(facecolor=PAL["blue_lt"], label=r"$\alpha = 30$")],
               loc="upper right", frameon=False, fontsize=5.8)
    axB.text(-0.18, 1.07, "b", transform=axB.transAxes, fontsize=10.5, fontweight="bold")

    # c: Cross-model V210 diff vs ctx comparison across all 8 checkpoints
    axC = fig.add_subplot(gs[1, 0])
    axC.grid(axis="y", color=PAL["grid"], lw=0.6)
    axC.axhline(0, color=PAL["charcoal"], lw=0.65)
    m8 = [
        ("Llama-3.1-8B-Base", 16, "L3.1\nBase"),
        ("Llama-3.1-8B-Instruct", 16, "L3.1\nInst"),
        ("Llama-3.2-3B-Instruct", 16, "L3.2\nInst"),
        ("Qwen2.5-3B-Base", 24, "Q2.5\nBase"),
        ("Qwen2.5-3B-Instruct", 24, "Q2.5\nInst"),
        ("Qwen3-4B-Base", 24, "Q3\nBase"),
        ("Qwen3-4B", 24, "Q3\nInst"),
        ("Qwen3-4B-Abliterated", 24, "Q3\nAbl"),
    ]
    for i, (mn, ln, lbl) in enumerate(m8):
        axC.bar(i - w / 2, f5_json["models"][mn]["ctx"][f"L{ln}"]["wc_pva"],  width=w, color=PAL["blue"], alpha=0.88)
        axC.bar(i + w / 2, f5_json["models"][mn]["diff"][f"L{ln}"]["wc_pva"], width=w, color=PAL["teal"], alpha=0.88)
    axC.set_xticks(range(len(m8)))
    axC.set_xticklabels([x[2] for x in m8], fontsize=5.2)
    axC.set_ylabel(r"Specificity beyond valence and arousal ($\rho$)")
    axC.legend(handles=[Patch(facecolor=PAL["blue"], label=r"$h_{\mathrm{ctx}}$"), Patch(facecolor=PAL["teal"], label=r"$\Delta h$")],
               loc="upper right", frameon=False, fontsize=5.8)
    axC.text(-0.18, 1.07, "c", transform=axC.transAxes, fontsize=10.5, fontweight="bold")

    # d: Same-backbone intermediate vs final-layer cortical weight preservation + shared-Gram-matrix null
    axD = fig.add_subplot(gs[1, 1])
    axD.grid(axis="y", color=PAL["grid"], lw=0.6)
    sb = f5_json["same_backbone_paired"]["ctx"]
    gn = f5_json["gram_null"]
    p_items = [
        ("L3.1\nB / I", sb["Llama-3.1-8B"]["W_r"], sb["Llama-3.1-8B"]["W_r_final_layer"]),
        ("Q2.5\nB / I", sb["Qwen2.5-3B"]["W_r"],   sb["Qwen2.5-3B"]["W_r_final_layer"]),
        ("Q3\nB / I",   sb["Qwen3-4B_BvI"]["W_r"], sb["Qwen3-4B_BvI"]["W_r_final_layer"]),
        ("Q3\nI / Abl", sb["Qwen3-4B_IvA"]["W_r"], sb["Qwen3-4B_IvA"]["W_r_final_layer"]),
    ]
    for i, (lbl, r_mid, r_end) in enumerate(p_items):
        axD.bar(i - w / 2, r_mid, width=w, color=PAL["blue"], alpha=0.90)
        axD.bar(i + w / 2, r_end, width=w, color=PAL["vermilion"], alpha=0.86)
    axD.axhline(gn["max_abs_r"], color=PAL["muted"], lw=0.95, ls="--")
    axD.text(0.02, 0.09, f"Gram-matrix null max |r| = {gn['max_abs_r']:.2f}", transform=axD.transAxes, ha="left", va="bottom", fontsize=5.1, color=PAL["slate"],
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92))
    axD.set_xticks(range(len(p_items)))
    axD.set_xticklabels([x[0] for x in p_items], fontsize=5.6)
    axD.set_ylim(0, 1.18)
    axD.set_ylabel(r"Cortical decoder weight correlation ($r_W$)")
    axD.legend(handles=[Patch(facecolor=PAL["blue"], label="Intermediate layer"), Patch(facecolor=PAL["vermilion"], label="Final output layer")],
               loc="upper right", ncol=2, frameon=False, fontsize=5.3)
    axD.text(-0.18, 1.07, "d", transform=axD.transAxes, fontsize=10.5, fontweight="bold")

    save_fig(fig, "SuppFig6_Subcortical_and_CrossModel_Controls")


def main():
    m14 = json.loads((RESULTS_DIR / "exp_v210_master_figs1to4.json").read_text(encoding="utf-8"))
    arr = np.load(RESULTS_DIR / "exp_v210_master_arrays.npz", allow_pickle=True)
    diag = json.loads((RESULTS_DIR / "exp_diag_fig4_fig1.json").read_text(encoding="utf-8"))
    extras = json.loads((ROOT / "outputs" / "results" / "si_extras.json").read_text(encoding="utf-8"))
    f5_json = json.loads((RESULTS_DIR / "exp_v210_fig5_8models.json").read_text(encoding="utf-8"))

    build_supp1(extras, diag)
    build_supp2(m14, arr)
    build_supp3(m14)
    build_supp4(m14, arr)
    build_supp5(m14)
    build_supp6(m14, f5_json)


if __name__ == "__main__":
    main()
