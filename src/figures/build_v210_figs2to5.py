#!/usr/bin/env python3
import os
"""
V210 Main Figures 2, 3, 4, and 5 Builder (450 DPI, 183 mm = 7.20 in):
100% genuine V210 (210-scene / 2,730-passage) data + V210 3D silver-white cortex &
frosted-glass subcortex renders!
Enforces ALL visual standards:
  - Minimal clean text (no bulky stat boxes, no redundant subtitles);
  - Strict 1-color-per-route consistency;
  - Pure LaTeX mathtext (zero V&A, pVA, vs., ASCII dE/dt);
  - Uniform two-sided significance tests;
  - Fig. 4c visibly shows BOTH crossover (1D intensity vs LLM cross-modal) AND
    within-film human LOMO ceiling + cross-modal weight conservation (r_W);
  - Fig. 5b visibly shows BOTH decoder weight r (lower) AND direct trajectory corr(E_A, E_B) (upper);
  - Fig. 5d merges Base vs Instruct vs Abliterated preservation into a crisp 4-panel Fig. 5!
"""
import itertools
import json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from scipy.stats import ttest_1samp, ttest_rel, wilcoxon

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
RESULTS_DIR = ROOT / "outputs" / "results"
P3D = ROOT / "outputs" / "figures" / "panels_3d"
FIG_DIR = ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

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
    "verm_lt": "#E69A8E",
    "amber": "#D9822B",
    "plum": "#7A4988",
    "green": "#3E8E5A",
    "brown": "#8C624A",
}

CMAP_FIRE = LinearSegmentedColormap.from_list(
    "nature_fire_v210",
    [(0.00, "#FEE38C"), (0.28, "#F9A03F"), (0.62, "#DC3220"), (1.00, "#6E0418")],
    N=256,
)
CMAP_TEAL = LinearSegmentedColormap.from_list(
    "nature_teal_v210",
    [(0.00, "#A7E3DC"), (0.45, "#1D9A8C"), (1.00, "#074F57")],
    N=256,
)
CMAP_BLUE = LinearSegmentedColormap.from_list(
    "nat_blue",
    ["#F5F8FB", "#CFE0EE", "#7AA6CB", "#2D6B9E", "#123A5C"],
    N=256,
)
CMAP_TEAL_MAT = LinearSegmentedColormap.from_list(
    "nat_teal_mat",
    ["#F4FAF9", "#CBE9E4", "#76C2B7", "#238F82", "#0D554D"],
    N=256,
)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.size": 7.0,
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

SIGNS_14 = np.array(list(itertools.product([-1, 1], repeat=14)))


def sf_p2(v):
    v = np.asarray(v, float)
    return float(np.mean(np.abs((SIGNS_14 * v[None, :]).mean(1)) >= abs(float(v.mean())) - 1e-15))


def stars(p):
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def bh_fdr(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def show_img(ax, path):
    ax.imshow(np.asarray(Image.open(path).convert("RGB")))
    ax.axis("off")


def add_bracket(ax, x1, x2, y, h, label, fs=6.4, col=PAL["ink"]):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color=col, lw=0.75)
    ax.text(0.5 * (x1 + x2), y + h + 0.001, label, ha="center", va="bottom", fontsize=fs, fontweight="bold", color=col)


# ==============================================================================
# FIGURE 2: Cortical modality dissociation (3D searchlight + regional + paired)
# ==============================================================================
def build_fig2(m14, arr):
    fig = plt.figure(figsize=(7.20, 6.75), facecolor="white")

    # Top row: a (All 14 films) & b (Dialogue-free 2 films) 4-view 3D cortical renders
    top_l = gridspec.GridSpec(2, 2, figure=fig, left=0.025, right=0.475, top=0.920, bottom=0.565, wspace=0.04, hspace=0.05)
    top_r = gridspec.GridSpec(2, 2, figure=fig, left=0.525, right=0.975, top=0.920, bottom=0.565, wspace=0.04, hspace=0.05)

    for gs_block, prefix, letter, title, labels_on in [
        (top_l, "fig2_a", "a", "All films", True),
        (top_r, "fig2_b", "b", "Dialogue-free films", False),
    ]:
        views = [
            (0, 0, f"{prefix}_left_lateral.png", "LH"),
            (0, 1, f"{prefix}_right_lateral.png", "RH"),
            (1, 0, f"{prefix}_left_medial.png", ""),
            (1, 1, f"{prefix}_right_medial.png", ""),
        ]
        for r, c, fn, hlbl in views:
            ax = fig.add_subplot(gs_block[r, c])
            show_img(ax, P3D / fn)
            if hlbl:
                ax.set_title(hlbl, fontsize=6.6, color=PAL["charcoal"], pad=2.0)
            if labels_on and r == 0 and c == 0:
                ax.annotate("dlPFC", xy=(0.26, 0.64), xytext=(0.02, 0.88), xycoords="axes fraction",
                            fontsize=5.8, fontweight="bold", arrowprops=dict(arrowstyle="-", color=PAL["charcoal"], lw=0.55))
                ax.annotate("TPJ", xy=(0.68, 0.44), xytext=(0.82, 0.12), xycoords="axes fraction",
                            fontsize=5.8, fontweight="bold", arrowprops=dict(arrowstyle="-", color=PAL["charcoal"], lw=0.55))
            elif labels_on and r == 0 and c == 1:
                ax.annotate("Ant. STS", xy=(0.56, 0.28), xytext=(0.74, 0.08), xycoords="axes fraction",
                            fontsize=5.8, fontweight="bold", arrowprops=dict(arrowstyle="-", color=PAL["charcoal"], lw=0.55))
            elif labels_on and r == 1 and c == 0:
                ax.annotate("PCC", xy=(0.38, 0.56), xytext=(0.04, 0.80), xycoords="axes fraction",
                            fontsize=5.8, fontweight="bold", arrowprops=dict(arrowstyle="-", color=PAL["charcoal"], lw=0.55))
                ax.annotate("mPFC", xy=(0.82, 0.50), xytext=(0.74, 0.88), xycoords="axes fraction",
                            fontsize=5.8, fontweight="bold", arrowprops=dict(arrowstyle="-", color=PAL["charcoal"], lw=0.55))
            elif (not labels_on) and r == 0 and c == 0:
                ax.annotate("TPJ", xy=(0.68, 0.44), xytext=(0.82, 0.12), xycoords="axes fraction",
                            fontsize=5.8, fontweight="bold", arrowprops=dict(arrowstyle="-", color=PAL["charcoal"], lw=0.55))
            elif (not labels_on) and r == 0 and c == 1:
                ax.annotate("Ant. STS", xy=(0.56, 0.28), xytext=(0.74, 0.08), xycoords="axes fraction",
                            fontsize=5.8, fontweight="bold", color=PAL["muted"],
                            arrowprops=dict(arrowstyle="-", color=PAL["muted"], lw=0.55))

        x0_lbl = 0.015 if letter == "a" else 0.512
        fig.text(x0_lbl, 0.968, letter, fontsize=10.5, fontweight="bold", va="top", ha="left")
        fig.text(x0_lbl + 0.024, 0.967, title, fontsize=8.0, fontweight="bold", va="top", ha="left")

    # Subtle vertical divider between a and b
    fig.add_artist(Line2D([0.50, 0.50], [0.515, 0.968], transform=fig.transFigure, color=PAL["hairline"], lw=0.7, ls="--"))

    # Shared V210 colorbar centered beneath a and b
    cax = fig.add_axes([0.33, 0.525, 0.34, 0.016])
    sm = ScalarMappable(norm=Normalize(vmin=0.0045, vmax=0.0250), cmap=CMAP_FIRE)
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([0.005, 0.015, 0.025])
    cb.set_ticklabels(["0.005", "0.015", "0.025"])
    cb.set_label(r"Partial $\rho$", fontsize=6.4, labelpad=1.5)
    cb.ax.tick_params(labelsize=5.8, width=0.5, length=2.0)
    cb.outline.set_linewidth(0.55)

    # Bottom row: c (Regional profile Spoken vs Dialogue-free) & d (Paired dialogue-free)
    bot_gs = gridspec.GridSpec(1, 2, figure=fig, left=0.082, right=0.975, top=0.455, bottom=0.115, width_ratios=[1.34, 1.0], wspace=0.26)
    axC = fig.add_subplot(bot_gs[0])
    nets_c = [
        ("ToM_Core", "ToM Core", PAL["vermilion"]),
        ("Bilat_TPJ", "Bilat. TPJ", "#DF6B3B"),
        ("Control", "Control", PAL["blue"]),
        ("DMN", "DMN", "#D95D48"),
        ("Salience", "Salience", PAL["amber"]),
        ("Ant_STS", "Ant/Mid STS", PAL["teal"]),
        ("Visual", "Visual", PAL["plum"]),
        ("SomMotB", "Aud/Mot", PAL["slate"]),
    ]
    axC.axhline(0, color=PAL["charcoal"], lw=0.65, zorder=1)
    axC.axvline(4.5, color=PAL["hairline"], lw=0.7, ls=":", zorder=0)
    rng = np.random.default_rng(7)
    for i, (k, lbl, col_bar) in enumerate(nets_c):
        av = arr[f"f2_{k}_av12"]
        sil = arr[f"f2_{k}_sil2"]
        jit = rng.uniform(-0.07, 0.07, len(av))
        axC.scatter(i - 0.16 + jit, av, s=7, color=PAL["blue"], alpha=0.22, lw=0, zorder=2)
        axC.scatter(i + 0.16 + jit, sil, s=7, color=PAL["teal"], alpha=0.22, lw=0, zorder=2)
        m_av, ci_av = av.mean(), 1.96 * av.std(ddof=1) / np.sqrt(len(av))
        m_si, ci_si = sil.mean(), 1.96 * sil.std(ddof=1) / np.sqrt(len(sil))
        axC.errorbar(i - 0.16, m_av, yerr=ci_av, fmt="o", color=PAL["blue"], ms=3.8, mec="white", mew=0.4, elinewidth=0.95, capsize=2.0, zorder=5)
        axC.errorbar(i + 0.16, m_si, yerr=ci_si, fmt="D", color=PAL["teal"], ms=3.6, mec="white", mew=0.4, elinewidth=0.95, capsize=2.0, zorder=5)
        axC.bar(i, 0.0055, bottom=-0.056, width=0.62, color=col_bar, edgecolor="none", zorder=3)

    axC.set_xticks(range(len(nets_c)))
    axC.set_xticklabels([x[1] for x in nets_c], rotation=35, rotation_mode="anchor", ha="right", fontsize=6.1)
    axC.set_xlim(-0.6, len(nets_c) - 0.4)
    axC.set_ylim(-0.058, 0.088)
    axC.set_yticks([-0.04, -0.02, 0.00, 0.02, 0.04, 0.06, 0.08])
    axC.set_ylabel(r"Specificity ($\rho$)")
    axC.legend(
        handles=[
            Line2D([0], [0], marker="o", color=PAL["blue"], ms=4.0, mec="white", lw=0.9, label="Spoken (12)"),
            Line2D([0], [0], marker="D", color=PAL["teal"], ms=3.8, mec="white", lw=0.9, label="Dialogue-free (2)"),
        ],
        loc="upper left", frameon=False, fontsize=5.8, handletextpad=0.35, labelspacing=0.25,
    )
    # Inset anatomical key mini-brain (LH lateral + medial)
    if (P3D / "key_brain_lh_lateral.png").exists():
        ax_k1 = axC.inset_axes([0.56, 0.72, 0.21, 0.25])
        show_img(ax_k1, P3D / "key_brain_lh_lateral.png")
        ax_k2 = axC.inset_axes([0.77, 0.72, 0.21, 0.25])
        show_img(ax_k2, P3D / "key_brain_lh_medial.png")
    posC2 = axC.get_position()
    fig.text(0.015, posC2.y1 + 0.014, "c", fontsize=10.5, fontweight="bold", va="bottom", ha="left", color=PAL["ink"])

    # ---- Panel d: Within-viewer paired dialogue-free dissociation ----
    axD = fig.add_subplot(bot_gs[1])
    d_specs = [
        ("ToM_Core", "ToM\nCore", PAL["vermilion"]),
        ("Bilat_TPJ", "Bilat.\nTPJ", "#DF6B3B"),
        ("Control", "Control", PAL["blue"]),
        ("Ant_STS", "Ant/Mid\nSTS", PAL["teal"]),
        ("Visual", "Visual", PAL["plum"]),
    ]
    axD.axhline(0, color=PAL["charcoal"], lw=0.65, ls="--", zorder=1)
    rng_d = np.random.default_rng(13)
    ys_all = [arr[f"f2_{k}_sil2"] for k, _, _ in d_specs]
    x_jit = [i + rng_d.uniform(-0.08, 0.08, len(ys_all[0])) for i in range(len(d_specs))]
    for u in range(len(ys_all[0])):
        axD.plot([x_jit[j][u] for j in range(4)], [ys_all[j][u] for j in range(4)], color="#CBD5E1", lw=0.42, alpha=0.75, zorder=2)
    for i, (k, lbl, col) in enumerate(d_specs):
        v = ys_all[i]
        axD.scatter(x_jit[i], v, s=14, color=col, alpha=0.78, edgecolors="white", lw=0.35, zorder=4)
        mu = v.mean(); ci = 1.96 * v.std(ddof=1) / np.sqrt(len(v))
        axD.plot([i - 0.22, i + 0.22], [mu, mu], color=PAL["ink"], lw=1.65, zorder=6)
        axD.errorbar(i, mu, yerr=ci, fmt="none", ecolor=PAL["ink"], elinewidth=0.95, capsize=2.4, zorder=6)

    p_tom = m14["fig2"]["paired"]["ToM_Core_vs_Ant_STS"]["sil2"]["p"]
    p_tpj = m14["fig2"]["paired"]["Bilat_TPJ_vs_Ant_STS"]["sil2"]["p"]
    p_ctl = m14["fig2"]["paired"]["Control_vs_Ant_STS"]["sil2"]["p"]
    add_bracket(axD, 0, 3, 0.095, 0.004, stars(p_tom))
    add_bracket(axD, 1, 3, 0.084, 0.004, stars(p_tpj))
    add_bracket(axD, 2, 3, 0.073, 0.004, stars(p_ctl))

    axD.set_xticks(range(len(d_specs)))
    axD.set_xticklabels([x[1] for x in d_specs], fontsize=6.0)
    axD.set_xlim(-0.55, 4.55)
    axD.set_ylim(-0.055, 0.109)
    axD.set_yticks([-0.04, -0.02, 0.00, 0.02, 0.04, 0.06, 0.08, 0.10])
    axD.set_ylabel(r"Dialogue-free specificity ($\rho$)")
    posD2 = axD.get_position()
    fig.text(posD2.x0 - 0.068, posC2.y1 + 0.014, "d", fontsize=10.5, fontweight="bold", va="bottom", ha="left", color=PAL["ink"])

    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"Fig2.{ext}", dpi=450)
    plt.close(fig)
    Image.open(FIG_DIR / "Fig2.png").convert("RGB").save(FIG_DIR / "Fig2.png", dpi=(450, 450))
    print(f"[Saved] Main Figure 2 (RGB) -> {FIG_DIR / 'Fig2.png'}")


# ==============================================================================
# FIGURE 3: Narrative turning points & cross-network viewer synchrony
# ==============================================================================
def build_fig3(m14, arr, sl_json, sl_npz):
    fig = plt.figure(figsize=(7.20, 6.45), facecolor="white")

    # Panel a (top-left): V210 3D turning-point speed searchlight
    gs_a = gridspec.GridSpec(2, 2, figure=fig, left=0.025, right=0.470, top=0.920, bottom=0.560, wspace=0.04, hspace=0.05)
    for r, c, fn, hlbl in [
        (0, 0, "fig3_a_left_lateral.png", "LH"),
        (0, 1, "fig3_a_right_lateral.png", "RH"),
        (1, 0, "fig3_a_left_medial.png", ""),
        (1, 1, "fig3_a_right_medial.png", ""),
    ]:
        ax = fig.add_subplot(gs_a[r, c])
        show_img(ax, P3D / fn)
        if hlbl:
            ax.set_title(hlbl, fontsize=6.6, color=PAL["charcoal"], pad=2.0)
        if r == 0 and c == 0:
            ax.annotate("dlPFC", xy=(0.24, 0.62), xytext=(0.02, 0.88), xycoords="axes fraction",
                        fontsize=5.8, fontweight="bold", arrowprops=dict(arrowstyle="-", color=PAL["charcoal"], lw=0.55))
            ax.annotate("TPJ", xy=(0.68, 0.44), xytext=(0.82, 0.12), xycoords="axes fraction",
                        fontsize=5.8, fontweight="bold", arrowprops=dict(arrowstyle="-", color=PAL["charcoal"], lw=0.55))
        elif r == 1 and c == 0:
            ax.annotate("PCC", xy=(0.38, 0.56), xytext=(0.04, 0.80), xycoords="axes fraction",
                        fontsize=5.8, fontweight="bold", arrowprops=dict(arrowstyle="-", color=PAL["charcoal"], lw=0.55))
            ax.annotate("mPFC", xy=(0.82, 0.50), xytext=(0.74, 0.88), xycoords="axes fraction",
                        fontsize=5.8, fontweight="bold", arrowprops=dict(arrowstyle="-", color=PAL["charcoal"], lw=0.55))
            ax.annotate("Visual", xy=(0.14, 0.34), xytext=(0.02, 0.10), xycoords="axes fraction",
                        fontsize=5.6, color=PAL["muted"], arrowprops=dict(arrowstyle="-", color=PAL["muted"], lw=0.5))

    fig.text(0.015, 0.968, "a", fontsize=10.5, fontweight="bold", va="top", ha="left")
    cax3 = fig.add_axes([0.10, 0.518, 0.30, 0.016])
    sm3 = ScalarMappable(norm=Normalize(vmin=0.037, vmax=0.095), cmap=CMAP_FIRE)
    cb3 = fig.colorbar(sm3, cax=cax3, orientation="horizontal")
    cb3.set_ticks([0.037, 0.066, 0.095])
    cb3.set_ticklabels(["0.037", "0.066", "0.095"])
    cb3.set_label(r"Partial $\rho$", fontsize=6.4, labelpad=1.5)
    cb3.ax.tick_params(labelsize=5.8, width=0.5, length=2.0)
    cb3.outline.set_linewidth(0.55)

    # Panel b (top-right): Sensory-controlled speed & viewer sync + DCT dE/dt inset
    axB = fig.add_axes([0.565, 0.560, 0.410, 0.385])
    b_nets = [
        ("Control", "Control"),
        ("DMN", "DMN"),
        ("Salience", "Salience"),
        ("ToM_Core", "ToM\nCore"),
        ("Ant_STS", "Ant/Mid\nSTS"),
        ("Visual", "Visual"),
    ]
    axB.axhline(0, color=PAL["charcoal"], lw=0.65, zorder=1)
    rng_b = np.random.default_rng(19)
    for i, (k, lbl) in enumerate(b_nets):
        sp14 = sl_npz[f"f3b_spd14_{k}"]
        sc14 = sl_npz[f"f3b_isc14_{k}"]
        d_s = sl_json["fig3b_networks"][k]
        w = 0.34
        axB.bar(i - w / 2, d_s["speed_mean"], width=w, color=PAL["blue"], alpha=0.88, zorder=2)
        axB.bar(i + w / 2, d_s["sync_mean"], width=w, color=PAL["vermilion"], alpha=0.88, zorder=2)
        jit = rng_b.uniform(-0.06, 0.06, len(sp14))
        axB.scatter(i - w / 2 + jit, sp14, s=7, color=PAL["blue"], alpha=0.32, lw=0, zorder=3)
        axB.scatter(i + w / 2 + jit, sc14, s=7, color=PAL["vermilion"], alpha=0.32, lw=0, zorder=3)
        axB.errorbar(i - w / 2, d_s["speed_mean"], yerr=d_s["speed_sem"], fmt="none", ecolor=PAL["ink"], elinewidth=0.85, capsize=1.8, zorder=5)
        axB.errorbar(i + w / 2, d_s["sync_mean"], yerr=d_s["sync_sem"], fmt="none", ecolor=PAL["ink"], elinewidth=0.85, capsize=1.8, zorder=5)
        st1 = stars(d_s["speed_p2"]); st2 = stars(d_s["sync_p2"])
        y_st1 = 0.074 if k == "Visual" else max(d_s["speed_mean"], 0) + d_s["speed_sem"] + 0.012
        y_st2 = 0.094 if k == "Visual" else max(d_s["sync_mean"], 0) + d_s["sync_sem"] + 0.012
        axB.text(i - w / 2, y_st1, st1, ha="center", va="bottom",
                 fontsize=5.6 if st1 != "n.s." else 5.0, fontweight="bold" if st1 != "n.s." else "normal",
                 color=PAL["ink"] if st1 != "n.s." else PAL["muted"])
        axB.text(i + w / 2, y_st2, st2, ha="center", va="bottom",
                 fontsize=5.6 if st2 != "n.s." else 5.0, fontweight="bold" if st2 != "n.s." else "normal",
                 color=PAL["ink"] if st2 != "n.s." else PAL["muted"])

    axB.set_xticks(range(len(b_nets)))
    axB.set_xticklabels([x[1] for x in b_nets], fontsize=5.9)
    axB.set_xlim(-0.6, len(b_nets) - 0.4)
    axB.set_ylim(-0.08, 0.56)
    axB.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    axB.set_ylabel(r"Partial $\rho$")
    axB.legend(
        handles=[
            Patch(facecolor=PAL["blue"], label="Speed"),
            Patch(facecolor=PAL["vermilion"], label="Viewer sync"),
        ],
        loc="upper left", frameon=False, fontsize=5.8, handlelength=0.9, labelspacing=0.22,
    )
    fig.text(0.512, 0.968, "b", fontsize=10.5, fontweight="bold", va="top", ha="left")

    # Inset inside Panel b: V210 DCT directional derivative dE/dt INCLUDING Ant/Mid STS & Visual
    ax_vel = axB.inset_axes([0.43, 0.59, 0.56, 0.40])
    ax_vel.axhline(0, color=PAL["hairline"], lw=0.6, zorder=1)
    dts_s = [2.6, 5.2, 10.4, 15.6]
    vel_dct = m14["fig3"]["velocity_dEdt"]["DCT"]
    vel_specs = [
        ("DMN", "DMN", PAL["vermilion"], "o", "-"),
        ("ToM_Core", "ToM Core", "#9E2A2B", "v", "-"),
        ("Control", "Control", PAL["blue"], "s", "-"),
        ("Salience", "Salience", PAL["amber"], "^", "-"),
        ("Ant_STS", "Ant. STS", PAL["teal"], "P", ":"),
        ("Visual", "Visual", PAL["muted"], "D", "--"),
    ]
    for k, lbl, col, mk, ls in vel_specs:
        ys = [vel_dct[k][f"dt_{d}"]["mean"] for d in (1, 2, 4, 6)]
        ax_vel.plot(dts_s, ys, color=col, marker=mk, ls=ls, lw=1.05, ms=2.8, label=lbl, zorder=3)
    ax_vel.set_xticks(dts_s)
    ax_vel.set_xticklabels(["2.6", "5.2", "10.4", "15.6"], fontsize=5.0)
    ax_vel.set_ylim(-0.028, 0.044)
    ax_vel.set_yticks([0.00, 0.02, 0.04])
    ax_vel.tick_params(axis="y", labelsize=5.0)
    ax_vel.set_xlabel(r"$2\Delta t$ (s)", fontsize=5.3, labelpad=1.0)
    ax_vel.set_ylabel(r"Partial $\rho$", fontsize=5.3, labelpad=1.0)
    ax_vel.set_title(r"$\mathrm{d}E/\mathrm{d}t$", fontsize=6.0, pad=1.5)
    ax_vel.legend(loc="lower left", bbox_to_anchor=(-0.02, -0.02), ncol=3, frameon=False,
                  fontsize=5.0, handlelength=0.85, columnspacing=0.35, handletextpad=0.22, labelspacing=0.14)

    # Panel c (bottom-left): V210 DCT event-locked turning points + lag cross-correlation inset
    axC = fig.add_axes([0.082, 0.088, 0.405, 0.355])
    lags_s = np.arange(-8, 9) * 1.3
    ev_dct = m14["fig3"]["event_locked"]["DCT"]
    axC.axhline(0, color=PAL["hairline"], lw=0.6, zorder=0)
    axC.axvline(0, color=PAL["charcoal"], lw=0.75, ls=":", zorder=1)
    for k, lbl, col, ls in [
        ("Control_speed", "Control speed", PAL["blue"], "-"),
        ("ToM_Core_speed", "ToM Core speed", PAL["teal"], "-"),
        ("Salience_sync", "Salience sync", PAL["vermilion"], "-"),
        ("Visual_speed", "Visual speed", PAL["muted"], "--"),
    ]:
        mu = np.array(ev_dct[k]["mean_curve"])
        se = np.array(ev_dct[k]["sem_curve"])
        axC.fill_between(lags_s, mu - se, mu + se, color=col, alpha=0.14, lw=0, zorder=2)
        axC.plot(lags_s, mu, color=col, ls=ls, lw=1.35, label=lbl, zorder=4)
    axC.set_xlim(-10.4, 10.4)
    axC.set_ylim(-0.36, 1.26)
    axC.set_xlabel("Time from turning point (s)")
    axC.set_ylabel(r"Response ($z$)")
    axC.legend(loc="upper left", frameon=False, fontsize=5.5, handlelength=1.2, labelspacing=0.20)
    posC3 = axC.get_position()
    fig.text(0.015, posC3.y1 + 0.018, "c", fontsize=10.5, fontweight="bold", va="bottom", ha="left", color=PAL["ink"])

    # Lag inset inside Panel c (positioned strictly right of x=0 dotted line and above peak z=0.59)
    ax_lag = axC.inset_axes([0.63, 0.71, 0.35, 0.28])
    ax_lag.set_facecolor("white")
    lx = ev_dct["lag_xcorr"]
    ls_arr = np.array(lx["lags_sec"])
    ax_lag.axhline(0, color=PAL["hairline"], lw=0.55)
    ax_lag.axvline(0, color=PAL["hairline"], lw=0.55, ls=":")
    ax_lag.plot(ls_arr, lx["raw_mean"], color=PAL["blue"], lw=1.15, label="Raw")
    ax_lag.plot(ls_arr, lx["hrf_mean"], color=PAL["amber"], lw=1.15, ls="--", label="HRF")
    ax_lag.set_xlim(-10.4, 10.4)
    ax_lag.set_xticks([-10, 0, 10])
    ax_lag.set_ylim(-0.01, 0.135)
    ax_lag.set_yticks([0.00, 0.05, 0.10])
    ax_lag.tick_params(labelsize=5.0)
    ax_lag.set_xlabel(r"Lag $\tau$ (s)", fontsize=5.2, labelpad=1.0)
    ax_lag.set_ylabel(r"$\rho$", fontsize=5.2, labelpad=1.0)
    ax_lag.legend(loc="upper center", bbox_to_anchor=(0.54, 1.09), ncol=2, frameon=False, fontsize=5.0, handlelength=0.9, columnspacing=0.6)

    # Panel d (bottom-right): V210 cross-network individual differences (n = 28 viewers, partial r_p = +0.56)
    axD = fig.add_axes([0.585, 0.088, 0.385, 0.355])
    x_sal = arr["sal_isc_28"].astype(float)
    y_dc = arr["dc_pva_28"].astype(float)
    z_vis = arr["vis_bisc_28"].astype(float)
    # Residualize against visual BOLD ISC for exact partial-regression visualization (keeping original means)
    def resid_keep_mean(v, cov):
        X = np.column_stack([np.ones(len(v)), cov])
        beta = np.linalg.lstsq(X, v, rcond=None)[0]
        return v - (X @ beta) + v.mean()
    xr = resid_keep_mean(x_sal, z_vis)
    yr = resid_keep_mean(y_dc, z_vis)
    coef = np.polyfit(xr, yr, 1)
    xs_fit = np.linspace(xr.min() - 0.004, xr.max() + 0.004, 100)
    yhat = coef[0] * xs_fit + coef[1]
    resid_fit = yr - (coef[0] * xr + coef[1])
    s_err = np.sqrt(np.sum(resid_fit ** 2) / (len(xr) - 3))
    se_line = s_err * np.sqrt(1.0 / len(xr) + (xs_fit - xr.mean()) ** 2 / np.sum((xr - xr.mean()) ** 2))
    axD.fill_between(xs_fit, yhat - 1.96 * se_line, yhat + 1.96 * se_line, color=PAL["vermilion"], alpha=0.16, lw=0, zorder=2)
    axD.plot(xs_fit, yhat, color=PAL["vermilion"], lw=1.45, zorder=3)
    axD.scatter(xr, yr, s=22, color=PAL["ink"], alpha=0.84, edgecolors="white", lw=0.45, zorder=4)
    axD.set_xlabel("Salience trajectory synchrony (residualized)")
    axD.set_ylabel(r"DMN + Control specificity ($\rho$)")
    fig.text(0.512, posC3.y1 + 0.018, "d", fontsize=10.5, fontweight="bold", va="bottom", ha="left", color=PAL["ink"])

    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"Fig3.{ext}", dpi=450)
    plt.close(fig)
    Image.open(FIG_DIR / "Fig3.png").convert("RGB").save(FIG_DIR / "Fig3.png", dpi=(450, 450))
    print(f"[Saved] Main Figure 3 (RGB) -> {FIG_DIR / 'Fig3.png'}")


# ==============================================================================
# FIGURE 4: Subcortical boundary + within-film LOMO & weight conservation + k=15
# ==============================================================================
def build_fig4(m14, arr, a1_npz, sl_json, sl_npz):
    fig = plt.figure(figsize=(7.20, 6.75), facecolor="white")

    # Top row: a (1D Intensity enlarged porcelain-smooth 3D subcortex + mini whole-brain zoom inset)
    #        & b (V210 cross-modal LLM encoding enlarged 3D subcortex + mini whole-brain zoom inset)
    OPT4 = P3D / "fig4_options"
    gs_a = gridspec.GridSpec(1, 2, figure=fig, left=0.025, right=0.478, top=0.925, bottom=0.570, wspace=0.05)
    gs_b = gridspec.GridSpec(1, 2, figure=fig, left=0.522, right=0.975, top=0.925, bottom=0.570, wspace=0.05)

    for gs_blk, prefix, letter, title in [
        (gs_a, "int", "a", "Emotional intensity"),
        (gs_b, "enc_ctrl", "b", "Cross-modal LLM encoding"),
    ]:
        ax1 = fig.add_subplot(gs_blk[0, 0]); show_img(ax1, OPT4 / f"opt2_fig4_{prefix}_lat.png")
        ax2 = fig.add_subplot(gs_blk[0, 1]); show_img(ax2, OPT4 / f"opt2_fig4_{prefix}_post.png")
        p1, p2 = ax1.get_position(), ax2.get_position()
        fig.text(0.5 * (p1.x0 + p1.x1), 0.928, "Lateral", fontsize=6.5, color=PAL["charcoal"], ha="center", va="bottom")
        fig.text(0.5 * (p2.x0 + p2.x1), 0.928, "Posterior", fontsize=6.5, color=PAL["charcoal"], ha="center", va="bottom")

        # Miniature intact frosted-glass whole-brain zoom locator inset in lower-left pocket of Lateral view
        ax_ins = ax1.inset_axes([-0.04, -0.02, 0.44, 0.36])
        show_img(ax_ins, OPT4 / f"opt1_fig4_{prefix}_lat.png")
        # Subtle dashed zoom rectangle highlighting deep subcortical ROI inside whole-brain locator
        ax_ins.add_patch(
            FancyBboxPatch(
                (0.24, 0.03), 0.44, 0.58,
                boxstyle="round,pad=0.01,rounding_size=0.03",
                transform=ax_ins.transAxes,
                facecolor="none", edgecolor="#475569", lw=0.65, ls="--", zorder=5,
            )
        )

        if letter == "a":
            ax1.annotate("Thalamus", xy=(0.64, 0.80), xytext=(0.62, 0.96), xycoords="axes fraction",
                         fontsize=5.6, fontweight="bold", arrowprops=dict(arrowstyle="-", color=PAL["charcoal"], lw=0.55))
            ax1.annotate("Putamen", xy=(0.30, 0.72), xytext=(-0.02, 0.93), xycoords="axes fraction",
                         fontsize=5.5, fontweight="bold", arrowprops=dict(arrowstyle="-", color=PAL["charcoal"], lw=0.55))
            ax1.annotate("Amygdala", xy=(0.34, 0.50), xytext=(-0.02, 0.46), xycoords="axes fraction",
                         fontsize=5.6, fontweight="bold", arrowprops=dict(arrowstyle="-", color=PAL["charcoal"], lw=0.55))
            ax1.annotate("Brainstem", xy=(0.74, 0.22), xytext=(0.44, 0.02), xycoords="axes fraction",
                         fontsize=5.6, fontweight="bold", arrowprops=dict(arrowstyle="-", color=PAL["charcoal"], lw=0.55))
            ax2.annotate("Accumbens", xy=(0.33, 0.66), xytext=(-0.04, 0.96), xycoords="axes fraction",
                         fontsize=5.3, fontweight="bold", color=PAL["blue"],
                         arrowprops=dict(arrowstyle="-", color=PAL["blue"], lw=0.55))
        else:
            ax1.annotate("Hippocampus", xy=(0.62, 0.55), xytext=(0.02, 0.94), xycoords="axes fraction",
                         fontsize=5.6, fontweight="bold", color="#074F57",
                         arrowprops=dict(arrowstyle="-", color="#074F57", lw=0.6))
            ax2.annotate("L Hipp", xy=(0.18, 0.62), xytext=(-0.01, 0.92), xycoords="axes fraction",
                         fontsize=5.6, fontweight="bold", color="#074F57",
                         arrowprops=dict(arrowstyle="-", color="#074F57", lw=0.6))
            ax2.annotate("R Hipp", xy=(0.82, 0.62), xytext=(0.76, 0.92), xycoords="axes fraction",
                         fontsize=5.6, fontweight="bold", color="#074F57",
                         arrowprops=dict(arrowstyle="-", color="#074F57", lw=0.6))

        x0_lbl = 0.015 if letter == "a" else 0.512
        fig.text(x0_lbl, 0.968, letter, fontsize=10.5, fontweight="bold", va="top", ha="left")
        fig.text(x0_lbl + 0.024, 0.967, title, fontsize=8.0, fontweight="bold", va="top", ha="left")

    fig.add_artist(Line2D([0.50, 0.50], [0.518, 0.968], transform=fig.transFigure, color=PAL["hairline"], lw=0.7, ls="--"))

    cax_a = fig.add_axes([0.11, 0.530, 0.28, 0.015])
    cb_a = fig.colorbar(ScalarMappable(norm=Normalize(0.0, 0.08), cmap=CMAP_FIRE), cax=cax_a, orientation="horizontal")
    cb_a.set_ticks([0.0, 0.04, 0.08]); cb_a.set_ticklabels(["0", "+0.04", "+0.08"])
    cb_a.set_label(r"Intensity $r$", fontsize=6.2, labelpad=1.2)
    cb_a.ax.tick_params(labelsize=5.6, width=0.5, length=2.0); cb_a.outline.set_linewidth(0.55)

    cax_b = fig.add_axes([0.61, 0.530, 0.28, 0.015])
    cb_b = fig.colorbar(ScalarMappable(norm=Normalize(0.0, 0.02), cmap=CMAP_TEAL), cax=cax_b, orientation="horizontal")
    cb_b.set_ticks([0.0, 0.01, 0.02]); cb_b.set_ticklabels(["0", "+0.01", "+0.02"])
    cb_b.set_label(r"Encoding $r$", fontsize=6.2, labelpad=1.2)
    cb_b.ax.tick_params(labelsize=5.6, width=0.5, length=2.0); cb_b.outline.set_linewidth(0.55)

    # ---- Panel c (bottom-left): Paired intensity vs cross-modal LLM + LOMO/r_W conservation strip ----
    gs_c = gridspec.GridSpec(2, 1, figure=fig, left=0.082, right=0.545, top=0.455, bottom=0.095, height_ratios=[2.35, 1.0], hspace=0.14)
    axC = fig.add_subplot(gs_c[0])
    axC_w = fig.add_subplot(gs_c[1], sharex=axC)

    b8 = m14["fig4"]["encoding"]["a1"]["bilateral"]
    order8 = [
        ("Thalamus", "Thal"), ("Amygdala", "Amyg"), ("Pallidum", "Pall"), ("Putamen", "Putam"),
        ("Brainstem", "BStem"), ("Caudate", "Caud"), ("Accumbens", "Accumb"), ("Hippocampus", "Hipp"),
    ]
    bkeys = [x[0] for x in order8]
    q_int = dict(zip(bkeys, bh_fdr([b8[k]["int1d_p_u"] for k in bkeys])))
    q_raw = dict(zip(bkeys, bh_fdr([b8[k]["raw_p_u"] for k in bkeys])))

    axC.axhline(0, color=PAL["charcoal"], lw=0.65, ls="--", zorder=1)
    axC.axvline(4.5, color=PAL["hairline"], lw=0.65, ls=":")
    axC.axvline(6.5, color=PAL["hairline"], lw=0.65, ls=":")
    for i, (k, lbl) in enumerate(order8):
        v_int = arr[f"f4_int1d_{k}"]
        v_llm = a1_npz[f"a1_raw_u28_{k}"]
        v_ctr = a1_npz[f"a1_ctrl_u28_{k}"]
        x1, x2 = i - 0.16, i + 0.16
        for u in range(len(v_int)):
            axC.plot([x1, x2], [v_int[u], v_llm[u]], color="#D5DCE3", lw=0.38, alpha=0.65, zorder=2)
        axC.scatter(np.full(len(v_int), x1), v_int, s=7, color=PAL["vermilion"], alpha=0.34, lw=0, zorder=3)
        axC.scatter(np.full(len(v_llm), x2), v_llm, s=7, color=PAL["teal"], alpha=0.34, lw=0, zorder=3)
        axC.plot([x1, x2], [v_int.mean(), v_llm.mean()], color=PAL["ink"], lw=1.45, zorder=5)
        axC.scatter([x1], [v_int.mean()], s=26, color=PAL["vermilion"], edgecolors=PAL["ink"], lw=0.7, zorder=6)
        axC.scatter([x2], [v_llm.mean()], s=26, color=PAL["teal"], edgecolors=PAL["ink"], lw=0.7, zorder=6)
        # Small open teal diamond for beyond-valence-and-arousal mean
        axC.scatter([x2], [v_ctr.mean()], s=18, marker="D", facecolor="white", edgecolor="#074F57", lw=0.85, zorder=7)

        # Top FDR significance markers
        y_mk = 0.128
        for xm, val, qv, col_m in [(x1, v_int.mean(), q_int[k], PAL["vermilion"]), (x2, v_llm.mean(), q_raw[k], PAL["teal"])]:
            if qv < 0.05 and val > 0:
                axC.scatter([xm], [y_mk], s=18, marker="o", color=col_m, lw=0, zorder=7)
            elif qv < 0.05 and val < 0:
                axC.scatter([xm], [y_mk], s=18, marker="v", color=col_m, lw=0, zorder=7)
            else:
                axC.scatter([xm], [y_mk], s=16, marker="o", facecolor="white", edgecolor=PAL["muted"], lw=0.7, zorder=7)

    axC.set_ylim(-0.055, 0.146)
    axC.set_yticks([-0.03, 0.00, 0.03, 0.06, 0.09, 0.12])
    axC.set_ylabel(r"Correlation / encoding ($r$)")
    axC.tick_params(labelbottom=False)
    axC.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", mfc=PAL["vermilion"], mec=PAL["ink"], ms=4.6, label="1D intensity"),
            Line2D([0], [0], marker="o", color="none", mfc=PAL["teal"], mec=PAL["ink"], ms=4.6, label="LLM cross-modal"),
            Line2D([0], [0], marker="D", color="none", mfc="white", mec="#074F57", ms=4.0, label="Beyond V/A"),
        ],
        loc="upper right", ncol=3, frameon=False, fontsize=5.1, columnspacing=0.65, handletextpad=0.2, bbox_to_anchor=(1.02, 1.15),
    )
    # Fix legend label: no "V/A" abbreviation!
    axC.get_legend().get_texts()[2].set_text("Beyond val./ar.")
    axC.get_legend().get_texts()[2].set_text("Controlled")
    posC4 = axC.get_position()
    fig.text(0.015, posC4.y1 + 0.016, "c", fontsize=10.5, fontweight="bold", va="bottom", ha="left", color=PAL["ink"])

    # Bottom aligned strip inside Panel c: Cross-modal weight conservation (r_W) + within-film LOMO encoding ceiling!
    axC_w.axhline(0, color=PAL["charcoal"], lw=0.6, zorder=1)
    axC_w.axvline(4.5, color=PAL["hairline"], lw=0.65, ls=":")
    axC_w.axvline(6.5, color=PAL["hairline"], lw=0.65, ls=":")
    w_corrs = [b8[k]["w_corr"] for k in bkeys]
    lomo_c = [b8[k]["lomo_ctrl_u28"] for k in bkeys]
    bar_cols = [PAL["teal"] if w > 0 else PAL["vermilion"] for w in w_corrs]
    axC_w.bar(np.arange(len(bkeys)) - 0.16, w_corrs, width=0.30, color=bar_cols, alpha=0.82, zorder=3, label=r"Weight $r_W$")
    # Scale within-film LOMO r (0..0.04) × 5 onto same visual axis or plot as distinct slate bars × 5? Better: twin axis!
    axC_w2 = axC_w.twinx()
    axC_w2.spines["top"].set_visible(False)
    axC_w2.spines["right"].set_visible(True)
    axC_w2.spines["right"].set_color(PAL["slate"])
    axC_w2.spines["right"].set_linewidth(0.6)
    axC_w2.bar(np.arange(len(bkeys)) + 0.16, lomo_c, width=0.28, color=PAL["slate"], alpha=0.45, edgecolor=PAL["charcoal"], lw=0.45, zorder=2, label="Within-film")
    axC_w.set_ylim(-0.38, 0.28)
    axC_w.set_yticks([-0.3, 0.0, 0.2])
    axC_w.set_ylabel(r"Weight $r_W$", fontsize=7.2)
    # Match exact zero line with axC_w: -0.38/0.28 = -0.06514/0.048
    axC_w2.set_ylim(-0.06514, 0.048)
    axC_w2.set_yticks([0.00, 0.02, 0.04])
    axC_w2.tick_params(labelsize=5.5, colors=PAL["slate"])
    axC_w2.set_ylabel(r"Film LOMO $r$", fontsize=5.8, color=PAL["slate"])
    axC_w.set_xticks(range(len(order8)))
    axC_w.set_xticklabels([x[1] for x in order8], fontsize=5.9)
    axC_w.set_xlim(-0.55, 7.55)

    # ---- Panel d (bottom-right): Dimensionality-matched k = 15 decoding (apples-to-apples n=14 group-avg + individual film dots) ----
    axD = fig.add_axes([0.695, 0.095, 0.275, 0.360])
    k15 = sl_json["fig4d_dim15_matched"]
    rows_d = [
        ("DMN",            "DMN",          k15["DMN"]["mean"],          k15["DMN"]["sem"],          k15["DMN"]["p2"],          PAL["blue"]),
        ("ToM Core",       "ToM_Core",     k15["ToM_Core"]["mean"],     k15["ToM_Core"]["sem"],     k15["ToM_Core"]["p2"],     PAL["vermilion"]),
        ("Control",        "Control",      k15["Control"]["mean"],      k15["Control"]["sem"],      k15["Control"]["p2"],      PAL["blue_lt"]),
        ("Visual",         "Visual",       k15["Visual"]["mean"],       k15["Visual"]["sem"],       k15["Visual"]["p2"],       PAL["muted"]),
        ("Subcortex (15)", "Subcortex_15", k15["Subcortex_15"]["mean"], k15["Subcortex_15"]["sem"], k15["Subcortex_15"]["p2"], PAL["teal"]),
        ("Striatum (6)",   "Striatum_6",   k15["Striatum_6"]["mean"],   k15["Striatum_6"]["sem"],   k15["Striatum_6"]["p2"],   PAL["teal_lt"]),
    ]
    ys_d = np.arange(len(rows_d))[::-1]
    axD.axvline(0, color=PAL["charcoal"], lw=0.7, zorder=1)
    axD.axhline(1.5, color=PAL["hairline"], lw=0.75, ls="--")
    rng_d = np.random.default_rng(42)
    for y_pos, (lbl, key_d, mu, se, pv, col) in zip(ys_d, rows_d):
        vals14 = sl_npz[f"f4d_k15_f14_{key_d}"].astype(float)
        jit = rng_d.uniform(-0.17, 0.17, size=len(vals14))
        axD.barh(y_pos, mu, height=0.54, color=col, alpha=0.68, zorder=2)
        axD.scatter(vals14, y_pos + jit, s=8.0, color=col, alpha=0.82, edgecolors="white", lw=0.30, zorder=4)
        axD.errorbar(mu, y_pos, xerr=se, fmt="none", ecolor=PAL["ink"], elinewidth=0.95, capsize=2.1, zorder=6)
        st = stars(pv)
        axD.text(0.188, y_pos, st, va="center", ha="right",
                 fontsize=5.8 if st != "n.s." else 5.2,
                 fontweight="bold" if st != "n.s." else "normal",
                 color=PAL["ink"] if st != "n.s." else PAL["muted"])
    axD.set_yticks(ys_d)
    axD.set_yticklabels([r[0] for r in rows_d], fontsize=6.1)
    axD.set_xlim(-0.070, 0.194)
    axD.set_xticks([-0.05, 0.00, 0.05, 0.10, 0.15])
    axD.set_xlabel(r"Specificity ($\rho$)")
    axD.text(0.155, 1.56, r"$k = 15$ cortex", ha="right", va="bottom", fontsize=5.5, fontweight="bold", color=PAL["blue"])
    axD.text(0.155, 1.42, "Subcortex", ha="right", va="top", fontsize=5.5, fontweight="bold", color=PAL["teal"])
    posD4 = axD.get_position()
    fig.text(posD4.x0 - 0.095, posC4.y1 + 0.016, "d", fontsize=10.5, fontweight="bold", va="bottom", ha="left", color=PAL["ink"])

    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"Fig4.{ext}", dpi=450)
    plt.close(fig)
    Image.open(FIG_DIR / "Fig4.png").convert("RGB").save(FIG_DIR / "Fig4.png", dpi=(450, 450))
    print(f"[Saved] Main Figure 4 (RGB) -> {FIG_DIR / 'Fig4.png'}")


# ==============================================================================
# FIGURE 5: Pretraining emergence, cross-family convergence & post-training check
# ==============================================================================
def build_fig5(f5_json, f5_npz, v5_npz, m14):
    fig = plt.figure(figsize=(7.20, 6.25), facecolor="white")
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.0, 1.08], width_ratios=[1.08, 1.0],
        hspace=0.46, wspace=0.34, left=0.092, right=0.925, top=0.940, bottom=0.095,
    )

    # Use uniform ctx mode across all 8 checkpoints for Fig. 5 (clean across Base/Instruct/Qwen tokenizers!)
    # (Full diff mode comparison reported in Supplementary Fig. 6 & Supplementary Table 9!)
    mode = "ctx"
    four_spec = [
        ("Llama-3.1-8B-Base",     "Llama-3.1-8B",          PAL["blue"],   "o"),
        ("Llama-3.2-3B-Instruct", "Llama-3.2-3B-Instruct", PAL["teal"],   "s"),
        ("Qwen2.5-3B-Instruct",   "Qwen2.5-3B-Instruct",   PAL["amber"],  "^"),
        ("Qwen3-4B",              "Qwen3-4B",              PAL["plum"],   "D"),
    ]

    # ---- Panel a: Normalized depth layer curves (beyond valence & arousal) ----
    axA = fig.add_subplot(gs[0, 0])
    axA.grid(axis="y", color=PAL["grid"], lw=0.6, zorder=0)
    axA.axvspan(45.0, 72.0, color=PAL["tint"], zorder=0)
    for mname, lbl, col, mk in four_spec:
        md = f5_json["models"][mname]
        ntot = float(md["n_total_layers"])
        lyrs = sorted(md[mode].keys(), key=lambda s: int(s[1:]))
        depths = [100.0 * int(l[1:]) / ntot for l in lyrs]
        vals = [md[mode][l]["wc_pva"] for l in lyrs]
        axA.plot(depths, vals, color=col, lw=1.55, marker=mk, ms=3.8, mec="white", mew=0.45, label=lbl, zorder=4)

    ens_pva = f5_json["ensemble4"][mode]["pva"]
    iso_pva = m14["fig1"]["iso"]["pva"]
    axA.axhline(ens_pva, color=PAL["vermilion"], lw=1.15, ls="--", label="Four-model ensemble", zorder=3)
    axA.axhline(iso_pva, color=PAL["slate"], lw=0.95, ls="-.", label="Isolated words", zorder=2)
    axA.axhline(0.0, color=PAL["hairline"], lw=0.75, zorder=1)
    axA.set_xlim(5, 104)
    axA.set_ylim(-0.015, max(0.068, ens_pva + 0.014))
    axA.set_xlabel("Normalized transformer depth (%)")
    axA.set_ylabel(r"Specificity ($\rho$)")
    axA.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor="none", framealpha=0.92, fontsize=5.2, handlelength=1.1, columnspacing=0.60, labelspacing=0.18)
    posA5 = axA.get_position()
    fig.text(0.015, posA5.y1 + 0.018, "a", fontsize=10.5, fontweight="bold", va="bottom", ha="left", color=PAL["ink"])

    # ---- Panel b: Split Convergence Matrix (Lower: Weight r_W; Upper: Direct Trajectory corr(E_A, E_B)) ----
    axB = fig.add_subplot(gs[0, 1])
    for sp in ("top", "right", "bottom", "left"):
        axB.spines[sp].set_visible(True); axB.spines[sp].set_linewidth(0.55); axB.spines[sp].set_color("#8B95A1")
    all_m = f5_json["convergence"][mode]["models"]
    idx4 = [all_m.index(x[0]) for x in four_spec]
    W4 = np.array(f5_json["convergence"][mode]["W_ridge_r"])[np.ix_(idx4, idx4)]
    E4 = np.array(f5_json["convergence"][mode]["E_traj_direct_r"])[np.ix_(idx4, idx4)]
    # Compose split image: lower triangle in Blue cmap, upper triangle in Teal cmap, diagonal light neutral
    rgb = np.ones((4, 4, 3))
    for i in range(4):
        for j in range(4):
            if i > j:
                t = float(np.clip((W4[i, j] - 0.35) / 0.65, 0.0, 1.0))
                rgb[i, j] = CMAP_BLUE(t)[:3]
            elif i < j:
                t = float(np.clip((E4[i, j] - 0.35) / 0.65, 0.0, 1.0))
                rgb[i, j] = CMAP_TEAL_MAT(t)[:3]
            else:
                rgb[i, j] = (0.94, 0.95, 0.96)
    axB.imshow(rgb, aspect="equal", interpolation="nearest")
    short4 = ["Llama-3.1\n8B", "Llama-3.2\n3B-Inst", "Qwen2.5\n3B-Inst", "Qwen3\n4B"]
    for i in range(4):
        for j in range(4):
            if i == j:
                axB.text(j, i, "1.00", ha="center", va="center", fontsize=6.6, color=PAL["muted"])
            elif i > j:
                val = W4[i, j]
                axB.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.0, fontweight="bold",
                         color="white" if val >= 0.72 else PAL["ink"])
            else:
                val = E4[i, j]
                axB.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7.0, fontweight="bold",
                         color="white" if val >= 0.72 else PAL["ink"])
    axB.set_xticks(range(4)); axB.set_xticklabels(short4, fontsize=5.8)
    axB.set_yticks(range(4)); axB.set_yticklabels(short4, fontsize=5.8)
    axB.text(0.00, -0.22, "Lower: decoder weight r", transform=axB.transAxes, fontsize=5.7, fontweight="bold", color=PAL["blue"])
    axB.text(1.00, -0.22, "Upper: trajectory r", transform=axB.transAxes, ha="right", fontsize=5.7, fontweight="bold", color=PAL["teal"])
    fig.text(0.507, posA5.y1 + 0.018, "b", fontsize=10.5, fontweight="bold", va="bottom", ha="left", color=PAL["ink"])

    # ---- Panel c: V210 1,000-parcel film encoding scatter + 3D mini-brains ----
    axC = fig.add_subplot(gs[1, 0])
    axC.grid(color=PAL["grid"], lw=0.55, zorder=0)
    x_l31 = f5_npz[f"P1000_{mode}_llama31_8b_base"].astype(float)
    y_q25 = f5_npz[f"P1000_{mode}_qwen25_3b_instruct"].astype(float)
    nets17 = [str(x) for x in v5_npz["parcel_nets"]]
    in_tom = v5_npz["is_tom_core"].astype(bool)
    cats = []
    for n17, tf in zip(nets17, in_tom):
        if tf:
            cats.append("ToM Core")
        elif any(n17.startswith(p) for p in ("Default", "Cont", "SalVentAttn")):
            cats.append("Association")
        elif n17.startswith("Vis") or n17.startswith("SomMotA"):
            cats.append("Visual / Motor")
        elif n17.startswith("SomMotB"):
            cats.append("Auditory")
        else:
            cats.append("Other")
    cats = np.array(cats)
    for cat, col, sz, alp, zord in [
        ("Other", "#C5CCD4", 6.5, 0.40, 1),
        ("Visual / Motor", PAL["plum"], 7.5, 0.55, 2),
        ("Auditory", PAL["amber"], 8.5, 0.65, 3),
        ("Association", PAL["blue"], 8.5, 0.60, 4),
        ("ToM Core", PAL["vermilion"], 11.5, 0.85, 5),
    ]:
        m = cats == cat
        axC.scatter(x_l31[m], y_q25[m], s=sz, color=col, alpha=alp, lw=0, label=None if cat == "Other" else cat, zorder=zord)
    lim = max(float(np.abs(x_l31).max()), float(np.abs(y_q25).max()), 0.14) * 1.08
    axC.plot([-lim, lim], [-lim, lim], color=PAL["hairline"], lw=0.8, ls="--", zorder=2)
    cf = np.polyfit(x_l31, y_q25, 1)
    xs_f = np.linspace(x_l31.min(), x_l31.max(), 100)
    axC.plot(xs_f, cf[0] * xs_f + cf[1], color=PAL["ink"], lw=1.2, zorder=6)
    axC.set_xlim(-lim, lim); axC.set_ylim(-lim, lim)
    axC.set_xlabel(r"Llama-3.1-8B encoding ($r$)")
    axC.set_ylabel(r"Qwen2.5-3B-Instruct encoding ($r$)")
    axC.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.88,
               fontsize=5.3, markerscale=1.1, handletextpad=0.3, labelspacing=0.20)
    # Inset mini-brains if rendered
    if (P3D / "fig5_l31_left_lateral.png").exists():
        ax_m1 = axC.inset_axes([0.02, 0.66, 0.30, 0.31])
        show_img(ax_m1, P3D / "fig5_l31_left_lateral.png")
    posC5 = axC.get_position()
    fig.text(0.015, posC5.y1 + 0.018, "c", fontsize=10.5, fontweight="bold", va="bottom", ha="left", color=PAL["ink"])

    # ---- Panel d: Pretraining origin & post-training preservation across 7 matched checkpoints (+ individual data points) ----
    axD = fig.add_subplot(gs[1, 1])
    axD.grid(axis="y", color=PAL["grid"], lw=0.55, zorder=0)
    axD.axhline(0, color=PAL["charcoal"], lw=0.65, zorder=1)
    ckpts = [
        ("Llama-3.1-8B-Base",    16, "L3.1\nBase"),
        ("Llama-3.1-8B-Instruct",16, "L3.1\nInst"),
        ("Qwen2.5-3B-Base",      24, "Q2.5\nBase"),
        ("Qwen2.5-3B-Instruct",  24, "Q2.5\nInst"),
        ("Qwen3-4B-Base",        24, "Q3\nBase"),
        ("Qwen3-4B",             24, "Q3\nInst"),
        ("Qwen3-4B-Abliterated", 24, "Q3\nAbl"),
    ]
    xs_ck = np.array([0.0, 0.85, 2.05, 2.90, 4.10, 4.95, 5.80])
    w = 0.29
    rng5 = np.random.default_rng(2026)
    for xi, (mn, lnum, lbl) in zip(xs_ck, ckpts):
        rec = f5_json["models"][mn][mode][f"L{lnum}"]
        pva14 = np.array(rec["wc_pva_14"], float)
        hipp28 = np.array(rec["sub"]["a1"]["hipp_raw_sub28"], float)
        amyg28 = np.array(rec["sub"]["a1"]["amyg_raw_sub28"], float)
        pva_mu, pva_se = float(pva14.mean()), float(pva14.std(ddof=1) / np.sqrt(len(pva14)))
        hipp_mu, hipp_se = float(rec["sub"]["a1"]["hipp_raw"]), float(rec["sub"]["a1"]["hipp_raw_sem"])
        amyg_mu, amyg_se = float(rec["sub"]["a1"]["amyg_raw"]), float(rec["sub"]["a1"]["amyg_raw_sem"])

        axD.bar(xi - w, pva_mu, width=w, color=PAL["blue"], alpha=0.65, zorder=2)
        axD.scatter(xi - w + rng5.uniform(-0.08, 0.08, len(pva14)), pva14, s=4.5, color=PAL["blue"], alpha=0.48, lw=0, zorder=4)
        axD.errorbar(xi - w, pva_mu, yerr=pva_se, fmt="none", ecolor=PAL["ink"], elinewidth=0.80, capsize=1.5, zorder=6)

        axD.bar(xi, hipp_mu, width=w, color=PAL["teal"], alpha=0.68, zorder=2)
        axD.scatter(xi + rng5.uniform(-0.08, 0.08, len(hipp28)), hipp28, s=4.0, color=PAL["teal"], alpha=0.42, lw=0, zorder=4)
        axD.errorbar(xi, hipp_mu, yerr=hipp_se, fmt="none", ecolor=PAL["ink"], elinewidth=0.80, capsize=1.5, zorder=6)

        axD.bar(xi + w, amyg_mu, width=w, color=PAL["vermilion"], alpha=0.65, zorder=2)
        axD.scatter(xi + w + rng5.uniform(-0.08, 0.08, len(amyg28)), amyg28, s=4.0, color=PAL["vermilion"], alpha=0.42, lw=0, zorder=4)
        axD.errorbar(xi + w, amyg_mu, yerr=amyg_se, fmt="none", ecolor=PAL["ink"], elinewidth=0.80, capsize=1.5, zorder=6)

    for xv in (1.45, 3.50):
        axD.axvline(xv, color=PAL["hairline"], lw=0.7, ls=":")
    axD.set_xticks(xs_ck)
    axD.set_xticklabels([x[2] for x in ckpts], fontsize=5.5)
    axD.set_xlim(-0.55, 6.35)
    axD.set_ylim(-0.132, 0.185)
    axD.set_yticks([-0.10, -0.05, 0.00, 0.05, 0.10, 0.15])
    axD.set_ylabel(r"Specificity ($\rho$) / encoding ($r$)")
    axD.legend(
        handles=[
            Patch(facecolor=PAL["blue"], alpha=0.75, label="Cortex"),
            Patch(facecolor=PAL["teal"], alpha=0.75, label="Hipp. (raw)"),
            Patch(facecolor=PAL["vermilion"], alpha=0.75, label="Amyg. (raw)"),
        ],
        loc="upper right", ncol=3, frameon=False, fontsize=5.1, columnspacing=0.6, handlelength=0.9, bbox_to_anchor=(1.02, 1.12),
    )
    fig.text(0.507, posC5.y1 + 0.018, "d", fontsize=10.5, fontweight="bold", va="bottom", ha="left", color=PAL["ink"])

    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"Fig5.{ext}", dpi=450)
    plt.close(fig)
    Image.open(FIG_DIR / "Fig5.png").convert("RGB").save(FIG_DIR / "Fig5.png", dpi=(450, 450))
    print(f"[Saved] Main Figure 5 (RGB) -> {FIG_DIR / 'Fig5.png'}")


def main():
    m14 = json.loads((RESULTS_DIR / "exp_v210_master_figs1to4.json").read_text(encoding="utf-8"))
    arr = np.load(RESULTS_DIR / "exp_v210_master_arrays.npz", allow_pickle=True)
    a1_npz = np.load(RESULTS_DIR / "exp_v210_fig4_a1_arrays.npz", allow_pickle=True)
    sl_json = json.loads((RESULTS_DIR / "exp_v210_searchlight_fdr.json").read_text(encoding="utf-8"))
    sl_npz = np.load(RESULTS_DIR / "exp_v210_searchlight_fdr.npz", allow_pickle=True)
    f5_json = json.loads((RESULTS_DIR / "exp_v210_fig5_8models.json").read_text(encoding="utf-8"))
    f5_npz = np.load(RESULTS_DIR / "exp_v210_fig5_arrays.npz", allow_pickle=True)
    v5_npz = np.load(RESULTS_DIR / "cortical_atlas_masks.npz", allow_pickle=True)

    build_fig2(m14, arr)
    build_fig3(m14, arr, sl_json, sl_npz)
    build_fig4(m14, arr, a1_npz, sl_json, sl_npz)
    build_fig5(f5_json, f5_npz, v5_npz, m14)


if __name__ == "__main__":
    main()
