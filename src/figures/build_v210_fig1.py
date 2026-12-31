#!/usr/bin/env python3
import os
"""
V210 Main Figure 1 Builder (450 DPI, 183 mm = 7.20 in):
- Panel a: Snowflake-free Architectural Symmetry Triptych (_fig1a_raster.png, zero cards/formulas)
- Panels b, c: V210 group-averaged decoded trajectories overlaid on human ratings for
  Big Buck Bunny (dialogue-free animation) and To Claire From Sonny (spoken drama)
- Panel d: V210 14-film specificity (Overall, Beyond valence & arousal, Within negative)
  for contextual shifts (Delta h) vs isolated word states (h_iso) and circular time-shift nulls
- Panel e: V210 hierarchically clustered 13 x 13 partial Spearman matrix controlling for valence & arousal
100% V210 data; uniform two-sided exact 2^14 sign-flip tests; zero V&A/pVA abbreviations.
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
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import linkage, dendrogram, leaves_list, optimal_leaf_ordering
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial.distance import squareform

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
RESULTS_DIR = ROOT / "outputs" / "results"
FIG_DIR = ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

PAL = {
    "ink": "#1D2228",
    "charcoal": "#3B424A",
    "muted": "#8A94A0",
    "slate": "#5A6572",
    "hairline": "#CDD3D9",
    "grid": "#ECEFF2",
    "blue": "#1F5A8A",
    "teal": "#1B8A7A",
    "vermilion": "#C83E2B",
    "amber": "#D9822B",
    "plum": "#7A4988",
}
CMAP_DIV = LinearSegmentedColormap.from_list(
    "nat_div",
    ["#1A4B78", "#4D88B8", "#B6D2E8", "#F9FAFB", "#F4B9A2", "#D1533A", "#8B1F16"],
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

EMOTIONS_FULL = [
    "Anger", "Anxiety", "Fear", "Surprise", "Guilt", "Disgust", "Sad",
    "Regard", "Satisfaction", "WarmHeartedness", "Happiness", "Pride", "Love",
]
EMOTIONS_SHORT = [
    "Anger", "Anxiety", "Fear", "Surprise", "Guilt", "Disgust", "Sad",
    "Regard", "Satisfaction", "Warm-heart", "Happiness", "Pride", "Love",
]
NEG_SET = {"Anger", "Anxiety", "Fear", "Guilt", "Disgust", "Sad"}
DIALOGUE_FREE = {"AfterTheRain", "BigBuckBunny"}
SIGNS_14 = np.array(list(itertools.product([-1, 1], repeat=14)))


def zscore_1d(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-12)


def sf_p2(v):
    v = np.asarray(v, float)
    return float(np.mean(np.abs((SIGNS_14 * v[None, :]).mean(1)) >= abs(float(v.mean())) - 1e-15))


def stars_str(p):
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 0.05:
        return "*"
    return "n.s."


def main():
    m14 = json.loads((RESULTS_DIR / "exp_v210_master_figs1to4.json").read_text(encoding="utf-8"))
    arr = np.load(RESULTS_DIR / "exp_v210_master_arrays.npz", allow_pickle=True)
    v4 = np.load(RESULTS_DIR / "narratives_summary_arrays.npz", allow_pickle=True)
    movies = m14["movies"]

    fig = plt.figure(figsize=(7.20, 8.65), facecolor="white")
    outer = gridspec.GridSpec(
        3, 1, figure=fig, height_ratios=[1.24, 1.12, 1.08],
        hspace=0.23, left=0.072, right=0.968, top=0.972, bottom=0.068,
    )

    # ---- Panel a: Snowflake-free architectural schematic ----
    axA = fig.add_subplot(outer[0])
    posA = axA.get_position()
    axA.set_position([0.036, posA.y0 - 0.006, 0.946, posA.height + 0.010])
    axA.imshow(np.asarray(Image.open(FIG_DIR / "_fig1a_raster.png").convert("RGB")))
    axA.axis("off")
    fig.text(0.015, 0.976, "a", fontsize=10.5, fontweight="bold", va="top", ha="left", color=PAL["ink"])

    # ---- Panels b & c: V210 decoded timelines (Big Buck Bunny & To Claire From Sonny) ----
    mid_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.22)
    show_specs = [
        ("BigBuckBunny", "b", "Big Buck Bunny", "Fear", "WarmHeartedness"),
        ("ToClaireFromSonny", "c", "To Claire From Sonny", "Fear", "Sad"),
    ]
    for col, (mv, letter, title, emo1, emo2) in enumerate(show_specs):
        sub_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=mid_gs[col], hspace=0.18)
        Ye = arr[f"tl_hum_{mv}"].astype(float)
        P_m = arr[f"tl_pred_{mv}"].astype(float)
        t_min = np.arange(len(Ye)) * 1.3 / 60.0
        h_spd = v4[f"show_wc_{mv}_h_spd"].astype(float)
        t_spd = v4[f"show_wc_{mv}_t_spd_min"].astype(float)

        sl = slice(5, len(t_min) - 5)
        t_v = t_min[sl]
        hs_sm = zscore_1d(gaussian_filter1d(h_spd, sigma=2.0))
        pks, _ = find_peaks(hs_sm[6:-6], height=1.1, distance=38)
        pks = pks + 6
        if len(pks) > 3:
            pks = np.sort(pks[np.argsort(hs_sm[pks])[-3:]])
        pk_times = t_spd[pks]

        for r_i, (emo, col_line, lbl_short) in enumerate([
            (emo1, PAL["vermilion"], emo1),
            (emo2, PAL["teal"], "Warm-hearted" if emo2 == "WarmHeartedness" else emo2),
        ]):
            ax = fig.add_subplot(sub_gs[r_i])
            ei = EMOTIONS_FULL.index(emo)
            y_sm = zscore_1d(gaussian_filter1d(Ye[:, ei], sigma=1.8))[sl]
            p_sm = zscore_1d(gaussian_filter1d(P_m[:, ei], sigma=1.8))[sl]

            for pt in pk_times:
                ax.axvline(pt, color=PAL["hairline"], ls="--", lw=0.65, zorder=0)
            ax.axhline(0, color=PAL["hairline"], lw=0.5, zorder=0)
            ax.plot(t_v, y_sm, color=PAL["ink"], lw=1.0, label="Human", zorder=3)
            ax.plot(t_v, p_sm, color=col_line, lw=1.22, label="Predicted", zorder=4)

            ax.set_xlim(t_v[0], t_v[-1])
            ax.set_ylim(-3.6, 4.1)
            ax.set_yticks([-3, 0, 3])
            ax.set_ylabel(f"{lbl_short} ($z$)")
            if r_i == 0:
                ax.set_xticklabels([])
                pos_cur = ax.get_position()
                x_lbl = 0.015 if col == 0 else pos_cur.x0 - 0.036
                fig.text(x_lbl, pos_cur.y1 + 0.013, letter, fontsize=10.5, fontweight="bold", va="bottom", ha="left", color=PAL["ink"])
                ax.text(-0.04, 1.11, title, transform=ax.transAxes, fontsize=7.5, fontweight="bold", va="bottom", ha="left")
                ax.legend(loc="upper left", ncol=2, frameon=False, borderaxespad=0.15, fontsize=5.5, handlelength=1.1, columnspacing=0.8)
            else:
                ax.set_xlabel("Time (min)")
                ax.legend(loc="upper left", ncol=2, frameon=False, borderaxespad=0.15, fontsize=5.5, handlelength=1.1, columnspacing=0.8)

    # ---- Panel d: V210 14-film cross-modal specificity ----
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[2], width_ratios=[1.16, 1.04], wspace=0.28)
    axD = fig.add_subplot(bot_gs[0])
    dh = m14["fig1"]["dh"]
    iso = m14["fig1"]["iso"]
    metrics = [
        ("Overall",                     np.array(dh["spec_14"]), np.array(iso["spec_14"]), v4["null_sf_spec"].mean(1)),
        ("Beyond valence\nand arousal", np.array(dh["pva_14"]),  np.array(iso["pva_14"]),  v4["null_sf_pva"].mean(1)),
        ("Within\nnegative",            np.array(dh["wneg_14"]), np.array(iso["wneg_14"]), v4["null_sf_wneg"].mean(1)),
    ]
    axD.axhline(0, color=PAL["charcoal"], lw=0.65, zorder=1)

    for mi, (mlbl, obs14, iso14, null_dist) in enumerate(metrics):
        x_dh = mi - 0.12
        x_iso = mi + 0.24
        vp = axD.violinplot([null_dist], positions=[x_dh], widths=0.38, showmeans=False, showextrema=False, showmedians=False)
        for body in vp["bodies"]:
            body.set_facecolor("#E2E6EC")
            body.set_edgecolor("#A5B0BC")
            body.set_linewidth(0.60)
            body.set_alpha(0.92)
            body.set_zorder(1)

        order_j = np.argsort(obs14)
        offs = np.linspace(-0.12, 0.12, len(obs14))
        inter = np.zeros(len(obs14))
        inter[order_j] = offs[np.array([0, 13, 2, 11, 4, 9, 6, 7, 5, 8, 3, 10, 1, 12])]
        for fi, mv in enumerate(movies):
            val = float(obs14[fi])
            if mv in DIALOGUE_FREE:
                axD.scatter(x_dh + inter[fi], val, s=22, marker="D", color=PAL["teal"], edgecolors="white", lw=0.45, zorder=5)
            elif mv == "ToClaireFromSonny":
                axD.scatter(x_dh + inter[fi], val, s=24, marker="o", color=PAL["vermilion"], edgecolors="white", lw=0.45, zorder=6)
            else:
                axD.scatter(x_dh + inter[fi], val, s=17, marker="o", color=PAL["blue"], alpha=0.84, edgecolors="white", lw=0.40, zorder=4)

        mu = float(obs14.mean())
        ci = float(1.96 * obs14.std(ddof=1) / np.sqrt(len(obs14)))
        axD.plot([x_dh - 0.17, x_dh + 0.17], [mu, mu], color=PAL["ink"], lw=1.60, zorder=7)
        axD.errorbar(x_dh, mu, yerr=ci, fmt="none", ecolor=PAL["ink"], elinewidth=0.90, capsize=2.2, zorder=7)

        st_obs = stars_str(sf_p2(obs14))
        y_top = max(float(obs14.max()), mu + ci) + 0.009
        axD.text(x_dh, y_top, st_obs, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=PAL["ink"])

        mu_i = float(iso14.mean())
        ci_i = float(1.96 * iso14.std(ddof=1) / np.sqrt(len(iso14)))
        st_i = stars_str(sf_p2(iso14))
        axD.errorbar(
            x_iso, mu_i, yerr=ci_i, fmt="s", color=PAL["slate"], mfc="white", mec="#475569",
            mew=1.05, ms=4.0, elinewidth=0.90, capsize=2.0, zorder=7,
        )
        axD.text(
            x_iso, mu_i + ci_i + 0.007, st_i, ha="center", va="bottom",
            fontsize=5.5, fontweight="bold" if st_i != "n.s." else "normal",
            color="#475569" if st_i != "n.s." else PAL["muted"],
        )

    axD.set_xticks([0, 1, 2])
    axD.set_xticklabels([m[0] for m in metrics], fontsize=6.2)
    axD.set_xlim(-0.52, 2.62)
    axD.set_ylim(-0.115, 0.245)
    axD.set_yticks([-0.05, 0.0, 0.05, 0.10, 0.15, 0.20])
    axD.set_ylabel(r"Specificity ($\rho$)")
    axD.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", mfc=PAL["blue"], mec="white", ms=4.2, label="Spoken"),
            Line2D([0], [0], marker="D", color="none", mfc=PAL["teal"], mec="white", ms=4.0, label="Dialogue-free"),
            Line2D([0], [0], marker="o", color="none", mfc=PAL["vermilion"], mec="white", ms=4.3, label="Showcase (c)"),
            Line2D([0], [0], marker="s", color="#475569", mfc="white", mec="#475569", lw=0.8, ms=3.8, label="Isolated words"),
            Patch(facecolor="#E2E6EC", edgecolor="#A5B0BC", lw=0.55, label="Null"),
        ],
        loc="lower center", bbox_to_anchor=(0.50, 0.004), ncol=2, frameon=False,
        columnspacing=1.00, fontsize=5.5, handletextpad=0.30, borderaxespad=0.10, labelspacing=0.18,
    )
    posD = axD.get_position()
    fig.text(0.015, posD.y1 + 0.015, "d", fontsize=10.5, fontweight="bold", va="bottom", ha="left", color=PAL["ink"])

    # ---- Panel e: V210 clustered 13 x 13 partial Spearman matrix ----
    Mp = arr["Mp_14"].mean(0)
    M_sym = 0.5 * (Mp + Mp.T)
    dist_mat = np.clip(1.0 - np.corrcoef(M_sym), 0.0, 2.0)
    np.fill_diagonal(dist_mat, 0.0)
    Z = linkage(squareform(dist_mat, checks=False), method="average")
    Z_opt = optimal_leaf_ordering(Z, squareform(dist_mat, checks=False))
    raw_lv = leaves_list(Z_opt)
    is_flipped = sum(EMOTIONS_SHORT[i] in NEG_SET for i in raw_lv[:6]) < 4
    order_e = raw_lv[::-1] if is_flipped else raw_lv
    Mp_ord = Mp[np.ix_(order_e, order_e)]
    emos_ord = [EMOTIONS_SHORT[i] for i in order_e]

    e_box = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=bot_gs[1], height_ratios=[0.22, 1.0], width_ratios=[1.0, 0.14], hspace=0.0, wspace=0.0
    )
    axE = fig.add_subplot(e_box[1, 0])
    im = axE.imshow(Mp_ord, cmap=CMAP_DIV, vmin=-0.16, vmax=0.16, aspect="equal", interpolation="nearest")
    axE.set_xticks(range(13))
    axE.set_xticklabels(emos_ord, rotation=45, rotation_mode="anchor", ha="right", fontsize=5.5)
    axE.set_yticks(range(13))
    axE.set_yticklabels(emos_ord, fontsize=5.5)
    for tl in axE.get_xticklabels():
        tl.set_color(PAL["vermilion"] if tl.get_text() in NEG_SET else PAL["teal"])
    for tl in axE.get_yticklabels():
        tl.set_color(PAL["vermilion"] if tl.get_text() in NEG_SET else PAL["teal"])
    axE.set_xlabel("Human rating", labelpad=2.0)
    axE.set_ylabel("Predicted emotion", labelpad=2.0)
    for sp in axE.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.55)
        sp.set_color(PAL["charcoal"])

    axE_den = axE.inset_axes([0.0, 1.015, 1.0, 0.165])
    dendrogram(Z_opt, ax=axE_den, orientation="top", color_threshold=0, above_threshold_color=PAL["charcoal"], no_labels=True)
    axE_den.margins(x=0.0, y=0.05)
    if is_flipped:
        axE_den.set_xlim(130.0, 0.0)
    else:
        axE_den.set_xlim(0.0, 130.0)
    for line in axE_den.collections + axE_den.lines:
        line.set_linewidth(0.72)
    axE_den.axis("off")
    # Laser-align panel e label vertically with panel d label in figure coordinates
    posD = axD.get_position()
    posE = axE.get_position()
    y_de = posD.y1 + 0.015
    fig.text(posE.x0 - 0.065, y_de, "e", fontsize=10.5, fontweight="bold", va="bottom", ha="left", color=PAL["ink"])

    caxE = axE.inset_axes([1.05, 0.0, 0.058, 1.0])
    cb = fig.colorbar(im, cax=caxE)
    cb.set_ticks([-0.15, 0, 0.15])
    cb.set_ticklabels(["−0.15", "0", "+0.15"])
    cb.set_label(r"Partial $\rho$", fontsize=6.0)
    cb.ax.tick_params(labelsize=5.4, width=0.5, length=2.0)
    cb.outline.set_linewidth(0.55)

    for ext in ("png", "pdf", "svg"):
        fig.savefig(FIG_DIR / f"Fig1.{ext}", dpi=450)
    plt.close(fig)
    png_p = FIG_DIR / "Fig1.png"
    Image.open(png_p).convert("RGB").save(png_p, dpi=(450, 450))
    print(f"[Saved] Main Figure 1 (RGB) -> {png_p}")


if __name__ == "__main__":
    main()
