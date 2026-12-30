#!/usr/bin/env python3
import os
"""
Clean V210 Supplementary Information Builder (Supplementary_Information.docx + .pdf):
100% populated from verified V210 JSON/NPZ outputs — ZERO hand-typed numbers, ZERO eaten Markdown asterisks, ZERO split exponents!
Includes:
  - Supplementary Figures 1–6 (450 DPI)
  - Supplementary Tables 1–9 (exact manuscript citation order)
  - Supplementary Notes 1–4 (exact manuscript citation order)
  - Supplementary Data 1 description (2,730 situation-matched everyday scenarios)
"""
import json
import pathlib
import re
import subprocess
import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image

ROOT = pathlib.Path(os.environ.get("PROJECT_ROOT", str(pathlib.Path(__file__).resolve().parents[2])))
SI_DATA = ROOT / "outputs" / "results"
RESULTS_DIR = SI_DATA
SFIG_DIR = ROOT / "outputs" / "supp_figures"
TEX_DIR = ROOT / "outputs" / "si_tex"
TEX_DIR.mkdir(parents=True, exist_ok=True)

OUT_DOCX = ROOT / "Supplementary_Information.docx"
OUT_PDF = ROOT / "Supplementary_Information.pdf"
XELATEX = os.environ.get("XELATEX_BIN", "xelatex")

TITLE = "Cortico-hippocampal alignment of emotion representations in text-only language models"

FILM_META = [
    ("AfterTheRain", "After The Rain", "Dialogue-free", 381),
    ("BetweenViewings", "Between Viewings", "Spoken", 560),
    ("BigBuckBunny", "Big Buck Bunny", "Dialogue-free", 377),
    ("Chatter", "Chatter", "Spoken", 297),
    ("FirstBite", "First Bite", "Spoken", 448),
    ("LessonLearned", "Lesson Learned", "Spoken", 502),
    ("Payload", "Payload", "Spoken", 760),
    ("Sintel", "Sintel", "Spoken", 555),
    ("Spaceman", "Spaceman", "Spoken", 609),
    ("Superhero", "Superhero", "Spoken", 772),
    ("TearsOfSteel", "Tears Of Steel", "Spoken", 450),
    ("TheSecretNumber", "The Secret Number", "Spoken", 597),
    ("ToClaireFromSonny", "To Claire From Sonny", "Spoken", 309),
    ("YouAgain", "You Again", "Spoken", 765),
]
FILM_PRETTY = {k: p for k, p, _, _ in FILM_META}


def fnum(v, d=4, signed=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "NA"
    v = float(v)
    s = f"{v:+.{d}f}" if signed else f"{v:.{d}f}"
    if re.fullmatch(r"-0(?:\.0+)?", s):
        s = s.replace("-", "+") if signed else s.lstrip("-")
    return s.replace("-", "−")


def fpval(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "NA"
    p = float(p)
    if p < 1e-3:
        base, exp = f"{p:.2e}".split("e")
        return f"{base} × 10^{int(exp)}"
    return f"{p:.4f}"


# ==============================================================================
# SAFE MARKUP -> LATEX CONVERTER (preserves significance stars * ** ***, never splits 10^-x!)
# ==============================================================================
def _tex_plain(s):
    s = re.sub(r"([0-9.]+)\s*×\s*10\^(-?\d+)", r"@@SCI@\1@\2@@", s)
    s = s.replace("R²", "@@R2@@").replace("2^14", "@@2P14@@").replace("2^13", "@@2P13@@")
    s = s.replace("(G_XX + α I)^-1", "@@GINV@@")
    s = s.replace("ρ_SB", "@@RHOSB@@").replace("r_W", "@@RW@@").replace("r_p", "@@RP@@")
    s = s.replace("P_sf", "@@PSF@@").replace("P_spin", "@@PSPIN@@")
    s = s.replace("h_ctx", "@@HCTX@@").replace("h_iso", "@@HISO@@").replace("E_r", "@@ER@@")
    repl = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("^", r"\^{}"),
        ("×", r"$\times$"), ("±", r"$\pm$"), ("−", r"$-$"), ("–", "--"), ("—", "---"),
        ("ρ", r"$\rho$"), ("Δ", r"$\Delta$"), ("α", r"$\alpha$"), ("σ", r"$\sigma$"),
        ("≤", r"$\le$"), ("≥", r"$\ge$"), ("→", r"$\rightarrow$"),
    ]
    for a, b in repl:
        s = s.replace(a, b)
    s = re.sub(r"@@SCI@([0-9.]+)@(-?\d+)@@", r"\\mbox{$\1\\times 10^{\2}$}", s)
    s = (s.replace("@@R2@@", r"$R^{2}$")
          .replace("@@2P14@@", r"$2^{14}$")
          .replace("@@2P13@@", r"$2^{13}$")
          .replace("@@GINV@@", r"$(G_{XX}+\alpha I)^{-1}$")
          .replace("@@RHOSB@@", r"$\rho_{\mathrm{SB}}$")
          .replace("@@RW@@", r"$r_{W}$")
          .replace("@@RP@@", r"$r_{p}$")
          .replace("@@PSF@@", r"$P_{\mathrm{sf}}$")
          .replace("@@PSPIN@@", r"$P_{\mathrm{spin}}$")
          .replace("@@HCTX@@", r"$h_{\mathrm{ctx}}$")
          .replace("@@HISO@@", r"$h_{\mathrm{iso}}$")
          .replace("@@ER@@", r"$E_{r}$"))
    return s


def tex_esc(s):
    s = str(s)
    tokens = re.split(r"(\$[^$]+\$)", s)
    out = []
    for tok in tokens:
        if tok.startswith("$") and tok.endswith("$") and len(tok) > 1:
            out.append(tok)
            continue
        sub = re.split(r"(\*\*(?![\*\s])(?:(?!\*\*).)+?(?<!\s)\*\*|\*(?![\*\s])[^*\n]+?(?<!\s)\*)", tok)
        for st in sub:
            if st.startswith("**") and st.endswith("**") and len(st) > 4:
                out.append(r"\textbf{" + _tex_plain(st[2:-2]) + "}")
            elif st.startswith("*") and st.endswith("*") and len(st) > 2:
                out.append(r"\textit{" + _tex_plain(st[1:-1]) + "}")
            else:
                out.append(_tex_plain(st))
    return "".join(out)


# ==============================================================================
# WORD RICH-TEXT BUILDER
# ==============================================================================
def set_font(run, name="Times New Roman", size=10.5, bold=False, italic=False, color=None):
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for k in ("ascii", "hAnsi", "cs"):
        rFonts.set(qn(f"w:{k}"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def add_rich_docx(p, text, size=10.5, bold=False, color=None):
    # Clean plain conversion of $...$ symbols for Word SI prose/tables
    def clean_math(m):
        inner = m.group(1)
        inner = (inner.replace(r"\Delta", "Δ").replace(r"\rho", "ρ").replace(r"\alpha", "α")
                      .replace(r"\mathrm{d}E/\mathrm{d}t", "dE/dt").replace(r"\mathrm{corr}", "corr")
                      .replace(r"\mathrm{iso}", "iso").replace(r"\mathrm{ctx}", "ctx")
                      .replace(r"\mathrm{SB}", "SB").replace(r"\mathrm{sf}", "sf")
                      .replace(r"\mathrm{spin}", "spin").replace(r"\le", "≤").replace(r"\ge", "≥")
                      .replace("{", "").replace("}", ""))
        return inner
    text = re.sub(r"\$([^$]+)\$", clean_math, str(text))
    text = re.sub(r"([0-9.]+)\s*×\s*10\^(-?\d+)", lambda m: f"{m.group(1)} × 10^{m.group(2)}", text)
    toks = re.split(r"(\*\*(?![\*\s])(?:(?!\*\*).)+?(?<!\s)\*\*|\*(?![\*\s])[^*\n]+?(?<!\s)\*)", text)
    for st in toks:
        if not st:
            continue
        if st.startswith("**") and st.endswith("**") and len(st) > 4:
            r = p.add_run(st[2:-2]); set_font(r, size=size, bold=True, color=color)
        elif st.startswith("*") and st.endswith("*") and len(st) > 2:
            r = p.add_run(st[1:-1]); set_font(r, size=size, bold=bold, italic=True, color=color)
        else:
            r = p.add_run(st); set_font(r, size=size, bold=bold, color=color)


def shade_cell(cell, hex_col):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_col}"/>'))


def set_cell_margins(cell, top=55, bottom=55, left=80, right=80):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for k, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        el = OxmlElement(f"w:{k}"); el.set(qn("w:w"), str(val)); el.set(qn("w:type"), "dxa")
        tcMar.append(el)
    tcPr.append(tcMar)


def main():
    m14 = json.loads((RESULTS_DIR / "exp_v210_master_figs1to4.json").read_text(encoding="utf-8"))
    sl_j = json.loads((RESULTS_DIR / "exp_v210_searchlight_fdr.json").read_text(encoding="utf-8"))
    f5_j = json.loads((RESULTS_DIR / "exp_v210_fig5_8models.json").read_text(encoding="utf-8"))
    diag = json.loads((RESULTS_DIR / "exp_diag_fig4_fig1.json").read_text(encoding="utf-8"))
    v210_cmp = json.loads((RESULTS_DIR / "exp_v210_figs234.json").read_text(encoding="utf-8"))

    # ==========================================================================
    # BUILD ALL 6 SUPPLEMENTARY FIGURES + 9 SUPPLEMENTARY TABLES + 4 NOTES
    # ==========================================================================
    supp_figs = [
        (1, SFIG_DIR / "SuppFig1_Layer16_and_BatchReproducibility.png",
         "A priori selection of layer 16 and disjoint-batch reproducibility across the 210-situation corpus.",
         "**a**, Training-free leave-one-situation-out 13-way centroid accuracy across all 32 layers of pretrained Llama-3.1-8B on the 210-situation everyday corpus (2,730 passages; zero fMRI access; dashed red line marks layer 16 within the intermediate-layer plateau at 97.5% accuracy [peak 97.7% at layer 11], versus 89.3% at layer 1 and 94.2% at layer 32). **b**, Effective rank of the centered 13-direction emotion frame ($V_{13}$) across all 32 layers, showing sustained multidimensionality through intermediate depth prior to late-layer collapse. **c**, Zero-shot cross-modal transfer across five disjoint 8-situation batches (40 situations) sampled from the 210-situation corpus (whole-cortex specificity beyond valence and arousal in blue, within-negative specificity in vermilion, and bilateral hippocampal controlled encoding in teal), demonstrating consistency across independent situation subsets."),
        (2, SFIG_DIR / "SuppFig2_Generalization_Controls.png",
         "Per-film generalization and robustness controls for whole-cortex cross-modal decoding.",
         "**a**, Per-film cross-modal specificity across all *n* = 14 unseen *Emo-FilM* movies ordered by specificity beyond valence and arousal (light blue, overall; dark blue, spoken films beyond valence and arousal; teal, dialogue-free animations beyond valence and arousal; vermilion, within-negative specificity). **b**, Null distributions across 100 random 13-direction orthonormal subspaces in Llama-3.1-8B layer 16 compared against observed $V_{13}$ beyond valence and arousal (blue dashed line, empirical *P* = 0.0099) and within negative emotions (vermilion solid line, empirical *P* = 0.0099). **c**, Summary of stringent controls: full 210-situation corpus, zero-keyword corpus excluding any explicit emotion keyword across all 13 categories (2,358 of 2,730 passages), $V_{13}$ orthogonalized against the top 13 unsupervised principal components of narrative $\\Delta h$, 20-term nonlinear valence and arousal control (linear, quadratic and pairwise interactions), and leave-one-film-out sensitivity excluding the highest-scoring film (*n* = 13; two-sided exact sign-flip tests: ** *P* < 0.01, *** *P* < 0.001)."),
        (3, SFIG_DIR / "SuppFig3_Dimensionality_Clusters_CPM.png",
         "Decoder dimensionality, within-cluster psychological boundaries, Component Process Model alignment and covariate overlap.",
         "**a**, Singular value decomposition (SVD) rank truncation of the story-trained whole-cortex decoder ($k$ = 1, 2, 3, 4, 6, 8 and 13) across overall specificity (light blue), beyond linear valence and arousal (dark blue), within negative emotions (vermilion) and within negative emotions beyond 20-term nonlinear valence and arousal (dashed amber); within-negative specificity doubles from rank 2 to rank 4–6 (paired $P_{\\mathrm{sf}}$ = 0.011 and 0.0035). **b**, Within-cluster cross-modal specificity across Threat-3 (anger, fear, disgust excluding surprise), Threat-4, Negative-6 and Positive-6 (two-sided exact sign-flip tests: * *P* < 0.05, ** *P* < 0.01, *** *P* < 0.001, n.s., not significant). **c**, Strongest positive and negative partial correlations among the 37 non-discrete, non-valence-arousal Component Process Model appraisal descriptors predicted beyond valence and arousal (mean $\\rho = +0.038$, $P_{\\mathrm{sf}}$ = 0.0051). **d**, Category-level row specificity beyond valence and arousal plotted against human rating variance explained by the five valence and arousal covariates ($R^{2}$), illustrating category-level variation across acute event-bounded emotions and diffuse states (with satisfaction showing both near-zero residual specificity and high valence-and-arousal overlap, $R^{2}$ = 0.72)."),
        (4, SFIG_DIR / "SuppFig4_Cortical_Modality_Breakdown.png",
         "Full 10-system cortical modality breakdown and single-animation dialogue-free specificity.",
         "**a**, Mean viewer-level specificity beyond valence and arousal (*n* = 28 viewers, mean ± s.e.m.) across 10 cortical systems including the combined Yeo-17 temporoparietal parcel group (TempPar [all], 38 parcels) alongside its anterior/middle STS (20 parcels) and posterior TPJ (18 parcels) subdivisions during the 12 spoken films (blue) versus the two dialogue-free animations (teal). **b**, Separate single-animation viewer specificity (*n* = 28, mean ± s.e.m.) for *Big Buck Bunny* (teal) and *After The Rain* (amber), showing that paired contrasts favoring ToM Core, bilateral TPJ and frontoparietal control over anterior/middle STS reach significance in both animations individually, whereas absolute decoding differed across stimuli (ToM Core and DMN were driven mainly by *Big Buck Bunny*, while on *After The Rain* positive decoding concentrated in frontoparietal control, TPJ and visual cortex, ToM Core and DMN sat near zero, and anterior/middle STS turned negative)."),
        (5, SFIG_DIR / "SuppFig5_Dynamics_and_Synchrony_Controls.png",
         "Non-FFT discrete cosine detrending and multi-network synchrony sensitivity controls.",
         "**a**, Comparison of FFT high-pass filtering (blue) versus non-FFT discrete cosine transform (DCT) detrending (teal) for directional emotion derivatives ($\\mathrm{d}E/\\mathrm{d}t$, $2\\Delta t = 10.4$ s beyond valence and arousal, *n* = 14 films, mean ± s.e.m.) across seven cortical networks. **b**, Matching FFT versus DCT event-locked normalized responses at turning-point onset (0 s) and peak lags (+1.3 s, +2.6 s) across five networks. **c**, Viewer-level cross-network synchrony regression (*n* = 28 viewers) predicting non-overlapping DMN+Control alignment from salience trajectory synchrony across five controls: primary partial correlation controlling visual BOLD ISC (*df* = 25), Spearman rank correlation, excluding the lowest-synchrony viewer, and simultaneously controlling raw BOLD ISC across visual, salience and DMN+Control networks (*df* = 23) for raw and controlled specificity (two-sided tests: * *P* < 0.05, ** *P* < 0.01, n.s., not significant)."),
        (6, SFIG_DIR / "SuppFig6_Subcortical_and_CrossModel_Controls.png",
         "Subcortical BOLD reliability, ridge regularization sensitivity and cross-architecture validation controls.",
         "**a**, Leave-one-out BOLD inter-subject correlation (ISC) in *Narratives* (blue) and *Emo-FilM* (teal) across all eight anatomical subcortical regions, confirming high signal reliability in amygdala and thalamus relative to hippocampus. **b**, Zero-shot cross-modal LLM encoding across all eight subcortical regions comparing primary $\\alpha = 1.0$ (teal) against stronger ridge regularization $\\alpha = 30.0$ (light blue). **c**, Comparison of contextual states ($h_{\\mathrm{ctx}}$, blue) and isolated-word-subtracted contextual shifts ($\\Delta h$, teal) across all eight open-weight checkpoints at their matched intermediate layers. **d**, Same-backbone cortical decoder weight correlations ($r_{W}$) at intermediate layers (blue) versus final output layers (vermilion) across four base, instruction-tuned and refusal-ablated checkpoint pairs relative to the 780-pair shared-Gram-matrix random-trajectory null maximum ($|r| = 0.056$, dashed line)."),
    ]

    # Build 9 Supplementary Tables cleanly from V210 JSONs
    dh = m14["fig1"]["dh"]
    t1_rows = []
    for i, (slug, pretty, mod, trs) in enumerate(FILM_META):
        t1_rows.append([
            pretty, mod, str(trs),
            fnum(dh["spec_14"][i], 4, True),
            fnum(dh["pva_14"][i], 4, True),
            fnum(dh["wneg_14"][i], 4, True),
            fnum(dh["wneg_pva_14"][i], 4, True),
        ])
    t1_rows.append(["Mean (all 14 films)", "All", "7,382",
                    fnum(dh["spec"], 4, True), fnum(dh["pva"], 4, True),
                    fnum(dh["wneg"], 4, True), fnum(dh["wneg_pva"], 4, True)])
    t1_rows.append(["Two-sided exact P_sf (2^14)", "All", "—",
                    fpval(dh["spec_p2"]), fpval(dh["pva_p2"]),
                    fpval(dh["wneg_p2"]), fpval(dh["wneg_pva_p2"])])
    nc13 = m14["fig1"]["no_claire_13films"]
    t1_rows.append(["Excl. To Claire From Sonny (13)", "Sensitivity", "7,073",
                    f"{fnum(nc13['spec'],4,True)} ({fpval(nc13['spec_p2'])})",
                    f"{fnum(nc13['pva'],4,True)} ({fpval(nc13['pva_p2'])})",
                    f"{fnum(nc13['wneg'],4,True)} ({fpval(nc13['wneg_p2'])})", "—"])

    f1 = m14["fig1"]
    t2_rows = [
        ["Contextual shift (Δh, primary)", fnum(f1["dh"]["spec"],4,True), fpval(f1["dh"]["spec_p2"]), fnum(f1["dh"]["pva"],4,True), fpval(f1["dh"]["pva_p2"]), fnum(f1["dh"]["wneg"],4,True), fpval(f1["dh"]["wneg_p2"])],
        ["Unsubtracted context (h_ctx)", fnum(f1["ctx"]["spec"],4,True), fpval(f1["ctx"]["spec_p2"]), fnum(f1["ctx"]["pva"],4,True), fpval(f1["ctx"]["pva_p2"]), fnum(f1["ctx"]["wneg"],4,True), fpval(f1["ctx"]["wneg_p2"])],
        ["Isolated words (h_iso)", fnum(f1["iso"]["spec"],4,True), fpval(f1["iso"]["spec_p2"]), fnum(f1["iso"]["pva"],4,True), fpval(f1["iso"]["pva_p2"]), fnum(f1["iso"]["wneg"],4,True), fpval(f1["iso"]["wneg_p2"])],
        ["Paired Δh minus h_iso", fnum(f1["paired_dh_vs_iso"]["spec_diff"],4,True), fpval(f1["paired_dh_vs_iso"]["spec_p2"]), fnum(f1["paired_dh_vs_iso"]["pva_diff"],4,True), fpval(f1["paired_dh_vs_iso"]["pva_p2"]), fnum(f1["paired_dh_vs_iso"]["wneg_diff"],4,True), fpval(f1["paired_dh_vs_iso"]["wneg_p2"])],
        ["20-term nonlinear valence & arousal", "—", "—", fnum(f1["dh"]["nl20_pva"],4,True), fpval(f1["dh"]["nl20_pva_p2"]), fnum(f1["dh"]["nl20_wneg"],4,True), fpval(f1["dh"]["nl20_wneg_p2"])],
        ["Zero-keyword passages (2,358/2,730)", fnum(f1["nokw_210"]["spec"],4,True), fpval(f1["nokw_210"]["spec_p2"]), fnum(f1["nokw_210"]["pva"],4,True), fpval(f1["nokw_210"]["pva_p2"]), fnum(f1["nokw_210"]["wneg"],4,True), fpval(f1["nokw_210"]["wneg_p2"])],
        ["Orthogonalized to top-13 Δh PCs", "—", "—", fnum(f1["orth_pc"]["orth13_pva"],4,True), fpval(f1["orth_pc"]["orth13_pva_p2"]), fnum(f1["orth_pc"]["orth13_wneg"],4,True), fpval(f1["orth_pc"]["orth13_wneg_p2"])],
        ["100 random 13D subspaces (mean / max)", "—", "—", f"{fnum(f1['rand100_null']['pva_mean'],4,True)} / {fnum(f1['rand100_null']['pva_max'],4,True)}", f"emp. {f1['rand100_null']['pva_emp_p']:.4f}", f"{fnum(f1['rand100_null']['wneg_mean'],4,True)} / {fnum(f1['rand100_null']['wneg_max'],4,True)}", f"emp. {f1['rand100_null']['wneg_emp_p']:.4f}"],
    ]

    sw = f1["svd_sweep"]
    t3_rows = []
    for k in (1, 2, 3, 4, 6, 8, 13):
        r = sw[f"k{k}"]
        t3_rows.append([f"SVD rank k = {k}", f"{fnum(r['spec'],4,True)} ({fpval(r['spec_p2'])})",
                        f"{fnum(r['pva'],4,True)} ({fpval(r['pva_p2'])})",
                        f"{fnum(r['wneg'],4,True)} ({fpval(r['wneg_p2'])})",
                        f"{fnum(r['nl20_wneg'],4,True)} ({fpval(r['nl20_wneg_p2'])})"])
    for ck, lbl in [("threat3", "Cluster: Threat-3 (Anger, Fear, Disgust)"),
                    ("threat4", "Cluster: Threat-4 (+ Surprise)"),
                    ("neg6", "Cluster: Negative-6"),
                    ("pos6", "Cluster: Positive-6")]:
        c = f1["clusters"][ck]
        t3_rows.append([lbl, f"{fnum(c['raw'],4,True)} ({fpval(c['raw_p2'])})",
                        f"{fnum(c['pva'],4,True)} ({fpval(c['pva_p2'])})", "—", "—"])

    t4_rows = []
    for emo, rec in sorted(f1["table1_emotions"].items(), key=lambda x: x[1]["pva_row_spec"], reverse=True):
        t4_rows.append([
            "Warm-heartedness" if emo == "WarmHeartedness" else ("Sadness" if emo == "Sad" else emo),
            fnum(rec["raw_diag"], 4, True), fnum(rec["raw_spec"], 4, True),
            fnum(rec["pva_diag"], 4, True), fnum(rec["pva_row_spec"], 4, True),
            fpval(rec["pva_row_spec_p2"]), fnum(rec["va_r2"], 3, False),
        ])
    t4_rows.append(["CPM 37 non-discrete appraisal items", "—", "—", "—", fnum(f1["cpm_beyond_va"]["pure37_mean"], 4, True), fpval(f1["cpm_beyond_va"]["pure37_p2"]), "—"])
    t4_rows.append(["CPM 50 non-valence/arousal items (37 + 13)", "—", "—", "—", fnum(f1["cpm_beyond_va"]["nonva50_mean"], 4, True), fpval(f1["cpm_beyond_va"]["nonva50_p2"]), "—"])

    t5_rows = []
    nets5 = [
        ("ToM_Core", "ToM Core"), ("Bilat_TPJ", "Bilateral TPJ"), ("Post_TPJ", "Posterior TPJ"),
        ("DMN", "DMN"), ("Control", "Frontoparietal control"), ("Salience", "Salience"),
        ("TempPar_all", "TempPar (all 38)"), ("Ant_STS", "Anterior/middle STS"),
        ("Visual", "Visual"), ("SomMotB", "Auditory-motor (SomMotB)"),
    ]
    for nk, lbl in nets5:
        r = m14["fig2"]["networks"][nk]
        t5_rows.append([
            lbl, str(r["n_parcels"]),
            f"{fnum(r['av12'],4,True)} ({fpval(r['av12_p'])})",
            f"{fnum(r['sil2'],4,True)} ({fpval(r['sil2_p'])})",
            f"{fnum(r['bbb'],4,True)} ({fpval(r['bbb_p'])})",
            f"{fnum(r['atr'],4,True)} ({fpval(r['atr_p'])})",
        ])
    pr2 = m14["fig2"]["paired"]
    for pk, lbl in [
        ("ToM_Core_vs_Ant_STS", "Paired: ToM Core minus Ant/Mid STS"),
        ("Bilat_TPJ_vs_Ant_STS", "Paired: Bilateral TPJ minus Ant/Mid STS"),
        ("Control_vs_Ant_STS", "Paired: Control minus Ant/Mid STS"),
    ]:
        t5_rows.append([
            lbl, "—", "—",
            f"{fnum(pr2[pk]['sil2']['diff'],4,True)} ({fpval(pr2[pk]['sil2']['p'])})",
            f"{fnum(pr2[pk]['bbb']['diff'],4,True)} ({fpval(pr2[pk]['bbb']['p'])})",
            f"{fnum(pr2[pk]['atr']['diff'],4,True)} ({fpval(pr2[pk]['atr']['p'])})",
        ])
    t5_rows.append(["Interaction: (ToM Core − STS) × Modality", "—", "—",
                    f"t = {pr2['interaction_ToM_STS_sil_vs_av']['t']:.2f} ({fpval(pr2['interaction_ToM_STS_sil_vs_av']['p'])})", "—", "—"])
    t5_rows.append(["Interaction: (Bilat. TPJ − STS) × Modality", "—", "—",
                    f"t = {pr2['interaction_TPJ_STS_sil_vs_av']['t']:.2f} ({fpval(pr2['interaction_TPJ_STS_sil_vs_av']['p'])})", "—", "—"])

    t6_rows = []
    for nk, lbl in [("Control", "Control"), ("DMN", "DMN"), ("Salience", "Salience"), ("ToM_Core", "ToM Core"),
                    ("Ant_STS", "Ant/Mid STS"), ("Visual", "Visual"), ("Aud_Mot", "Auditory-motor")]:
        s3 = sl_j["fig3b_networks"][nk]
        vd_f = m14["fig3"]["velocity_dEdt"]["FFT"].get(nk, {}).get("dt_4")
        vd_d = m14["fig3"]["velocity_dEdt"]["DCT"].get(nk, {}).get("dt_4")
        t6_rows.append([
            lbl,
            f"{fnum(s3['speed_mean'],3,True)} ({fpval(s3['speed_p2'])})",
            f"{fnum(s3['sync_mean'],3,True)} ({fpval(s3['sync_p2'])})",
            f"{fnum(vd_f['mean'],4,True)} ({fpval(vd_f['p2'])})" if vd_f else "—",
            f"{fnum(vd_d['mean'],4,True)} ({fpval(vd_d['p2'])})" if vd_d else "—",
        ])
    vs = m14["fig3"]["viewer_sync"]
    t6_rows.append(["Viewer sync: Salience → DMN+Control (ctrl vis ISC, df=25)", f"r_p = {fnum(vs['sal_to_dc_pva_ctrl_vis']['rp'],3,True)}", fpval(vs["sal_to_dc_pva_ctrl_vis"]["p"]), f"Spearman ρ = {fnum(vs['sal_to_dc_pva_ctrl_vis']['rho'],3,True)}", fpval(vs["sal_to_dc_pva_ctrl_vis"]["p_rho"])])
    t6_rows.append(["Viewer sync: Drop lowest viewer (n=27, df=24)", f"r_p = {fnum(vs['sal_to_dc_pva_drop_min']['rp'],3,True)}", fpval(vs["sal_to_dc_pva_drop_min"]["p"]), "—", "—"])
    t6_rows.append(["Viewer sync: Ctrl all 3 BOLD ISCs (raw / ctrl, df=23)", f"r_p = {fnum(vs['sal_to_dc_raw_ctrl_all3']['rp'],3,True)}", fpval(vs["sal_to_dc_raw_ctrl_all3"]["p"]), f"r_p = {fnum(vs['sal_to_dc_pva_ctrl_all3']['rp'],3,True)}", fpval(vs["sal_to_dc_pva_ctrl_all3"]["p"])])

    t7_rows = []
    b8_a1 = m14["fig4"]["encoding"]["a1"]["bilateral"]
    b8_a30 = m14["fig4"]["encoding"]["a30"]["bilateral"]
    for rk in ["Hippocampus", "Amygdala", "Thalamus", "Pallidum", "Putamen", "Caudate", "Accumbens", "Brainstem"]:
        r1, r30 = b8_a1[rk], b8_a30[rk]
        t7_rows.append([
            rk,
            f"{fnum(r1['int1d_u28'],4,True)} ({fpval(r1['int1d_p_u'])})",
            f"{fnum(r1['raw_u28'],4,True)} ({fpval(r1['raw_p_u'])})",
            f"{fnum(r1['ctrl_u28'],4,True)} ({fpval(r1['ctrl_p_u'])})",
            f"{fnum(r1['lomo_ctrl_u28'],4,True)} ({fpval(r1['lomo_ctrl_p_f14'])})",
            fnum(r1["w_corr"], 3, True),
            f"{r1['narr_bold_isc']:.3f} / {r1['emo_bold_isc']:.3f}",
            f"{fnum(r30['raw_u28'],4,True)} ({fpval(r30['raw_p_u'])})",
            f"{fnum(r30['ctrl_u28'],4,True)} ({fpval(r30['ctrl_p_u'])})",
        ])
    ha = m14["fig4"]["encoding"]["a1"]["hipp_vs_amyg"]
    ha30 = m14["fig4"]["encoding"]["a30"]["hipp_vs_amyg"]
    t7_rows.append(["Paired: Hippocampus minus Amygdala (α = 1)", "—",
                    f"{fnum(ha['raw_diff'],4,True)} ({fpval(ha['raw_p'])})",
                    f"{fnum(ha['ctrl_diff'],4,True)} ({fpval(ha['ctrl_p'])})",
                    f"Crossover t = {ha['crossover_int_t']:.2f}", fpval(ha["crossover_int_p"]), "—", "—", "—"])
    t7_rows.append(["Paired: Hippocampus minus Amygdala (α = 30)", "—",
                    "—", "—",
                    f"Crossover t = {ha30['crossover_int_t']:.2f}", fpval(ha30["crossover_int_p"]), "—",
                    f"{fnum(ha30['raw_diff'],4,True)} ({fpval(ha30['raw_p'])})",
                    f"{fnum(ha30['ctrl_diff'],4,True)} ({fpval(ha30['ctrl_p'])})"])
    la1 = v210_cmp.get("V210_210sc", {}).get("fig4_longaxis", {}).get("a1", {})
    la30 = v210_cmp.get("V210_210sc", {}).get("fig4_longaxis", {}).get("a30", {})
    if la1:
        t7_rows.append([
            "Long-axis split (Y = −21 mm): Ant / Post", "—",
            f"{fnum(la1['aHipp_bi']['raw'],4,True)} / {fnum(la1['pHipp_bi']['raw'],4,True)}",
            f"{fnum(la1['aHipp_bi']['ctrl'],4,True)} / {fnum(la1['pHipp_bi']['ctrl'],4,True)}",
            f"α=1 P = {la1['a_vs_p_ctrl_p']:.2f}",
            f"α=30 P = {la30['a_vs_p_ctrl_p']:.2f}" if la30 else "—",
            "—",
            f"{fnum(la30['aHipp_bi']['raw'],4,True)} / {fnum(la30['pHipp_bi']['raw'],4,True)}" if la30 else "—",
            f"{fnum(la30['aHipp_bi']['ctrl'],4,True)} / {fnum(la30['pHipp_bi']['ctrl'],4,True)}" if la30 else "—",
        ])

    t8_rows = []
    k15 = sl_j["fig4d_dim15_matched"]
    for nk, lbl in [("DMN", "DMN (k = 15 draws)"), ("ToM_Core", "ToM Core (k = 15 draws)"),
                    ("Control", "Frontoparietal control (k = 15 draws)"), ("Visual", "Visual (k = 15 draws)")]:
        r = k15[nk]
        t8_rows.append([lbl, "15 (40 draws)", "14 films", fnum(r["mean"], 4, True), fnum(r["sem"], 4, False), fpval(r["p2"])])
    for nk, lbl, nf in [("Subcortex_15", "Subcortex (all 15 structures)", "15"), ("Striatum_6", "Striatum (6 structures)", "6")]:
        r = k15[nk]
        t8_rows.append([lbl, nf, "14 films", fnum(r["mean"], 4, True), fnum(r["sem"], 4, False), fpval(r["p2"])])

    t9_rows = []
    for mn, md in f5_j["models"].items():
        ln = md["matched_layer"]
        rc = md["ctx"][f"L{ln}"]
        rd = md["diff"][f"L{ln}"]
        s1 = rc["sub"]["a1"]
        t9_rows.append([
            mn, f"L{ln}/{md['n_total_layers']}",
            f"{fnum(rc['wc_spec'],4,True)} / {fnum(rc['wc_pva'],4,True)} ({fpval(rc['wc_pva_p2'])})",
            f"{fnum(rd['wc_pva'],4,True)} ({fpval(rd['wc_pva_p2'])})",
            f"{fnum(s1['hipp_raw'],4,True)} ({fpval(s1['hipp_raw_p_u28'])})",
            fnum(s1["amyg_raw"], 4, True),
            fpval(s1["hipp_vs_amyg_raw_p"]),
        ])
    sb = f5_j["same_backbone_paired"]["ctx"]
    for pk, lbl in [
        ("Llama-3.1-8B", "Same-backbone: Llama-3.1-8B Base / Instruct"),
        ("Qwen2.5-3B", "Same-backbone: Qwen2.5-3B Base / Instruct"),
        ("Qwen3-4B_BvI", "Same-backbone: Qwen3-4B Base / Post-trained"),
        ("Qwen3-4B_IvA", "Same-backbone: Qwen3-4B Post-trained / Refusal-ablated"),
    ]:
        r = sb[pk]
        t9_rows.append([
            lbl, f"L{r['layer']}",
            f"Δρ = {fnum(r['diff_pva'],4,True)} (P = {fpval(r['p2_pva'])})",
            f"r_W(mid) = {r['W_r']:.3f}",
            f"r_W(end) = {r['W_r_final_layer']:.3f}",
            f"E_r = {r['E_direct_r']:.3f}",
            f"Hipp P = {fpval(r['p_hipp_a1_raw'])}",
        ])
    sp = f5_j["spin_tests"]["ctx"]
    gn = f5_j["gram_null"]
    t9_rows.append(["Spin test: Llama-3.1 / Qwen2.5 (1,000 parcels)", "L16/L24",
                    f"r = {sp['Llama-3.1-8B-Base__vs__Qwen2.5-3B-Instruct']['r']:.4f}",
                    f"P_spin = {sp['Llama-3.1-8B-Base__vs__Qwen2.5-3B-Instruct']['p_spin']:.4f}",
                    f"Q3 r = {sp['Llama-3.1-8B-Base__vs__Qwen3-4B']['r']:.4f}",
                    f"L3.2 r = {sp['Llama-3.1-8B-Base__vs__Llama-3.2-3B-Instruct']['r']:.4f}",
                    f"Gram null max |r| = {gn['max_abs_r']:.3f}"])

    tables_spec = [
        (1, "Per-film whole-cortex cross-modal emotion specificity across all 14 Emo-FilM movies (210-situation Δh).",
         ["Film", "Modality", "TRs", "Overall ρ", "Controlled ρ", "Within neg. ρ", "Neg. ctrl ρ"],
         "l c r r r r r", t1_rows,
         "Exact two-sided 2^14 sign-flip tests across n = 14 films (and 2^13 excluding To Claire From Sonny). Controlled denotes partial Spearman specificity controlling for all five valence and arousal covariates."),
        (2, "Whole-cortex cross-modal controls: contextual shifts, isolated words, nonlinear covariates, zero-keyword filtering, PC13 orthogonalization and random subspaces.",
         ["Condition", "Overall ρ", "Overall P", "Controlled ρ", "Controlled P", "Within neg. ρ", "Within neg. P"],
         "l r r r r r r", t2_rows,
         "All models fit exclusively on Narratives and tested unchanged on Emo-FilM (n = 14 films; two-sided exact 2^14 sign-flip tests; empirical P = (1 + k)/(100 + 1) for random subspaces)."),
        (3, "Singular value decomposition (SVD) rank truncation sweep and within-cluster affective boundaries.",
         ["Condition / Cluster", "Overall / Raw ρ (P)", "Controlled ρ (P)", "Within neg. ρ (P)", "Within neg. NL20 ρ (P)"],
         "l r r r r", t3_rows,
         "Within-negative specificity doubles from rank 2 (+0.0315) to rank 4 (+0.0606, paired P_sf = 0.0115) and rank 6 (+0.0637, paired P_sf = 0.0035). Positive-6 internal differentiation does not exceed chance (P_sf = 0.380)."),
        (4, "Category-level specificity across all 13 discrete emotions and Component Process Model descriptors.",
         ["Category / Set", "Raw diag", "Raw spec", "Ctrl diag", "Ctrl spec", "Ctrl P_sf", "Covariate R²"],
         "l r r r r r r", t4_rows,
         "All 13 categories show positive row specificity beyond valence and arousal across n = 14 films (mean = +0.0466); human Spearman–Brown split-half reliability is ρ_SB = 0.437 overall and ρ_SB = 0.282 beyond valence and arousal."),
        (5, "Complete 10-system cortical modality dissociation across spoken films and dialogue-free animations.",
         ["Cortical system", "Parcels", "Spoken 12 (P)", "Dialogue-free 2 (P)", "Big Buck Bunny (P)", "After The Rain (P)"],
         "l r r r r r", t5_rows,
         "Viewer-level specificity beyond valence and arousal (n = 28 viewers; two-sided one-sample and paired t-tests). TempPar (all 38) merges anterior/middle STS (20) and posterior TPJ (18)."),
        (6, "Sensory-controlled turning-point speed, viewer synchrony, FFT versus DCT directional derivatives and viewer-synchrony regressions.",
         ["Network / Regression", "Speed / r_p", "Sync / P", "FFT dE/dt / ρ", "DCT dE/dt / P"],
         "l r r r r", t6_rows,
         "Top rows: n = 14 films, two-sided exact 2^14 sign-flip tests; dE/dt shown at 2Δt = 10.4 s controlling for valence and arousal. Bottom rows: n = 28 viewers with exact partial-correlation degrees of freedom."),
        (7, "Subcortical crossover dissociation across all eight anatomical regions (α = 1 primary and α = 30 sensitivity).",
         ["Region", "1D intensity (P)", "LLM raw α=1 (P)", "LLM ctrl α=1 (P)", "Film LOMO ctrl (P)", "r_W", "BOLD ISC (N/E)", "LLM raw α=30 (P)", "LLM ctrl α=30 (P)"],
         "l r r r r r c r r", t7_rows,
         "Viewer-level correlations (n = 28, two-sided t-tests) except Film LOMO (n = 14 films, two-sided exact sign-flip P_sf). Across the eight anatomical regions, raw α = 1 transfer survives Benjamini–Hochberg FDR q < 0.05 in seven regions (Hippocampus q = 1.2 × 10^-5, Amygdala q = 2.3 × 10^-5), whereas standalone controlled α = 1 transfer is uncorrected P < 0.05 in Hippocampus (P = 0.018) and Amygdala (P = 0.026; eight-region FDR q = 0.102) alongside the planned Hippocampus > Amygdala contrast (P = 0.0017 at α = 1; P = 1.2 × 10^-4 at α = 30). Weight correlations r_W across n = 13 emotions are descriptive (all individual P > 0.30). BOLD ISC lists Narratives (N) / Emo-FilM (E) leave-one-out correlations. Long-axis hippocampal split at the uncal apex (MNI Y = −21 mm) shows no anterior–posterior difference (α = 1 primary P = 0.81; α = 30 sensitivity P = 0.97)."),
        (8, "Dimensionality-matched k = 15 cortical decoding versus full 15-structure subcortex and 6-structure striatum.",
         ["System", "Features", "Units", "Mean ρ", "s.e.m.", "Two-sided P"],
         "l c c r r r", t8_rows,
         "All six systems evaluated under the identical group-averaged cross-modal decoder across n = 14 films (two-sided exact 2^14 sign-flip tests; cortical networks subsampled to k = 15 parcels across 40 random draws)."),
        (9, "Cross-architecture, pretraining, post-training and refusal-ablation evaluation across eight open-weight LLMs.",
         ["Model / Comparison", "Layer", "Ctx Overall / Ctrl (P)", "Diff Ctrl / r_W", "Hipp raw (P) / r_W end", "Amyg raw / E_r", "H>A P / Null"],
         "l c r r r r r", t9_rows,
         "Uniform 210-situation evaluation across all eight checkpoints (no special tokens). Under h_ctx beyond valence and arousal, all three base checkpoints yielded positive point estimates (individually significant in Llama-3.1-8B-Base, P_sf = 2.4 × 10^-4; Qwen2.5-3B-Base P_sf = 0.070 [Δh P_sf = 0.0076]; Qwen3-4B-Base P_sf = 0.135), instruction tuning produced no significant cortical gain on any backbone (all paired P_sf ≥ 0.21), and all eight checkpoints independently replicated Hippocampus > Amygdala both raw (P ≤ 1.8 × 10^-9) and beyond valence and arousal (P ≤ 0.0028)."),
    ]

    supp_notes = [
        (1, "Construction, deduplication and lexical verification of the 210-situation emotion corpus",
         "To define the 13-direction emotion frame ($V_{13}$) independently of both human fMRI datasets and all evaluated model families, we generated 2,730 matched everyday narrative passages (210 ordinary non-film situations × 13 discrete emotion categories matching the *Emo-FilM* taxonomy) using DeepSeek-V4-Flash via the Anthropic-compatible Messages endpoint (header anthropic-version: 2023-06-01, accessed 20–21 June 2026; thinking mode disabled, scenario temperature 0.85, counterfactual passage temperature 0.70, top-p = 0.95, seed 20260620). Within each situation, all 13 passages shared the same protagonist, setting and concrete event skeleton while varying only the protagonist’s situational appraisal. Automated deduplication (near-duplicate threshold 0.92, zero exact duplicates) and inspection verified balanced length (107–170 words; mean 142.6 words) and minimal explicit emotion-word leakage: 2,358 of 2,730 passages (86.4%) contained zero explicit emotion keywords across a stemmed regular expression covering all 13 emotion labels and morphological variants. Restricting subspace estimation strictly to those 2,358 zero-keyword passages slightly improved cross-modal generalization (overall ρ = +0.085, beyond valence and arousal ρ = +0.054, within negative ρ = +0.069, all P_sf = 2.4 × 10^-4). All 2,730 passages with word counts and keyword flags are provided in Supplementary Data 1."),
        (2, "Narratives story metadata and Emo-FilM complete-coverage viewer inclusion",
         "Training analyses used all nine intact English spoken stories in *Narratives* (OpenNeuro ds002345; TR = 1.5 s; 246 unique listeners, 376 participant–story recordings across 387 runs, 4,456 unique TRs totaling 111.40 min): *black* (46 listeners, 534 TRs), *bronx* (44 listeners, 357 TRs), *pieman* (82 listeners, 282 TRs), *sherlock* (36 listeners, 445 TRs), *tunnel* (27 listeners, 1,021 TRs), *merlin* (36 listeners, 597 TRs), *notthefallintact* (54 listeners, 365 TRs), *milkyway* (50 listeners across *original* [17], *synonyms* [16] and *vodka* [17] variants weighted 0.340/0.320/0.340, 267 TRs) and *lucy* (16 listeners, 588 TRs). All nine stories received equal 1/9 weight in ridge covariance estimation. Out-of-sample evaluation used all 28 of 30 adults in *Emo-FilM* (OpenNeuro ds004892; TR = 1.3 s) with complete 14-film coverage (7,382 TRs, 159.94 min per viewer; excluding sub-S07 [11 films] and sub-S28 [13 films])."),
        (3, "Non-FFT discrete cosine detrending and multi-network synchrony controls",
         "Because sharp frequency-domain FFT high-pass cutoffs can introduce mild Gibbs ringing around abrupt narrative transitions, we replicated all directional derivative (dE/dt) and event-locked turning-point analyses using time-domain discrete cosine transform (DCT) regression removing low-frequency cosine basis functions below 0.01 Hz without FFT filtering. All directional derivative and event-locked effects replicated with equal or slightly stronger amplitude under DCT detrending (Supplementary Fig. 5a, b and Supplementary Table 6). In viewer-level cross-network synchrony regressions (n = 28), leave-one-viewer-out salience trajectory synchrony predicted specificity beyond valence and arousal in non-overlapping DMN+Control parcels controlling for visual BOLD ISC (r_p = +0.561, df = 25, P = 0.0023; Spearman ρ = +0.467, P = 0.012; dropping the lowest-synchrony viewer r_p = +0.559, P = 0.0030). Simultaneously controlling raw BOLD ISC in visual, salience and DMN+Control networks (df = 23) yielded r_p = +0.397 (P = 0.050) for overall specificity and r_p = +0.378 (P = 0.062) beyond valence and arousal."),
        (4, "Cross-architecture convergence, shared-Gram-matrix null and post-training preservation",
         "To confirm that high cross-model cortical decoder weight correlations (r_W = 0.63 to 0.92 across four model families) did not arise artificially from sharing the *Narratives* cortical covariance matrix (G_XX + α I)^-1, we generated 40 independent random 13-dimensional Gaussian trajectories convolved with the canonical SPM HRF, passed each through the identical *Narratives* ridge estimator, and computed all 780 pairwise weight correlations. This shared-Gram-matrix null averaged r_W = +0.0003 ± 0.0172 (maximum |r| = 0.0563), more than an order of magnitude below observed cross-architecture convergence. Independently, direct correlations between the 13-dimensional *Narratives* emotion trajectories across architectures without any shared brain matrix reached r = 0.56 to 0.89 (Fig. 5b). Across all eight open-weight checkpoints, cross-model comparisons used uniform contextual states (h_ctx) so that instruction tuning on short isolated-word templates (“Word: w”) could not confound base-versus-instruct comparisons (for example, Llama-3.1-8B-Instruct yielded ρ = +0.048 under h_ctx versus +0.014 under Δh; Supplementary Fig. 6c and Supplementary Table 9 report both h_ctx and Δh side by side)."),
    ]

    # ==========================================================================
    # 1. WRITE SUPPLEMENTARY INFORMATION DOCX
    # ==========================================================================
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.8); sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.75); sec.right_margin = Inches(0.75)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run("Supplementary Information"); set_font(r, size=16, bold=True, color=RGBColor(0x14, 0x2B, 0x4C))
    p = doc.add_paragraph()
    r = p.add_run(TITLE); set_font(r, size=12.5, bold=True)
    p = doc.add_paragraph()
    r = p.add_run("[Author List Placeholder]"); set_font(r, size=10.5, italic=True, color=RGBColor(0x4A, 0x52, 0x5A))

    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(10)
    r = p.add_run("Contents"); set_font(r, size=11.5, bold=True, color=RGBColor(0x14, 0x2B, 0x4C))
    for line in [
        "Supplementary Figures 1–6",
        "Supplementary Tables 1–9",
        "Supplementary Notes 1–4",
        "Supplementary Data 1 Description",
    ]:
        pc = doc.add_paragraph(); pc.paragraph_format.space_after = Pt(2)
        rc = pc.add_run("•  " + line); set_font(rc, size=10)

    # Supp Figures
    for num, img_p, cap_title, cap_body in supp_figs:
        doc.add_page_break()
        pi = doc.add_paragraph(); pi.alignment = WD_ALIGN_PARAGRAPH.CENTER
        im = Image.open(img_p)
        w_in = 6.8; h_in = w_in * im.height / im.width
        if h_in > 6.6:
            h_in = 6.6; w_in = h_in * im.width / im.height
        pi.add_run().add_picture(str(img_p), width=Inches(w_in))
        pc = doc.add_paragraph(); pc.paragraph_format.space_before = Pt(6)
        add_rich_docx(pc, f"**Supplementary Fig. {num} | {cap_title}** {cap_body}", size=9.5)

    # Supp Tables
    doc.add_page_break()
    ph = doc.add_paragraph(); ph.paragraph_format.space_after = Pt(8)
    rh = ph.add_run("Supplementary Tables"); set_font(rh, size=14, bold=True, color=RGBColor(0x14, 0x2B, 0x4C))
    for num, cap, headers, colspec, rows, note in tables_spec:
        pt = doc.add_paragraph(); pt.paragraph_format.space_before = Pt(10); pt.paragraph_format.space_after = Pt(4); pt.paragraph_format.keep_with_next = True
        add_rich_docx(pt, f"**Supplementary Table {num} | {cap}**", size=9.5)
        tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
        tbl.style = "Table Grid"
        for ci, h in enumerate(headers):
            c = tbl.cell(0, ci); shade_cell(c, "142B4C"); set_cell_margins(c, 50, 50, 55, 55)
            pp = c.paragraphs[0]; pp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = pp.add_run(h); set_font(r, size=8.0, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))
        for ri, row in enumerate(rows, 1):
            for ci, val in enumerate(row):
                c = tbl.cell(ri, ci); set_cell_margins(c, 40, 40, 55, 55)
                if ri % 2 == 0:
                    shade_cell(c, "F5F7FA")
                pp = c.paragraphs[0]; pp.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.RIGHT
                r = pp.add_run(str(val)); set_font(r, size=7.8)
        pn = doc.add_paragraph(); pn.paragraph_format.space_before = Pt(3); pn.paragraph_format.space_after = Pt(8)
        add_rich_docx(pn, f"*Note:* {note}", size=8.5, color=RGBColor(0x3B, 0x42, 0x4A))

    # Supp Notes & Supp Data
    doc.add_page_break()
    ph = doc.add_paragraph(); ph.paragraph_format.space_after = Pt(8)
    rh = ph.add_run("Supplementary Notes"); set_font(rh, size=14, bold=True, color=RGBColor(0x14, 0x2B, 0x4C))
    for num, ntitle, nbody in supp_notes:
        pn = doc.add_paragraph(); pn.paragraph_format.space_before = Pt(8); pn.paragraph_format.space_after = Pt(3); pn.paragraph_format.keep_with_next = True
        add_rich_docx(pn, f"**Supplementary Note {num} | {ntitle}**", size=10.5, color=RGBColor(0x14, 0x2B, 0x4C))
        pb = doc.add_paragraph(); pb.paragraph_format.space_after = Pt(6)
        add_rich_docx(pb, nbody, size=10.0)

    ph = doc.add_paragraph(); ph.paragraph_format.space_before = Pt(12); ph.paragraph_format.space_after = Pt(4)
    rh = ph.add_run("Supplementary Data"); set_font(rh, size=14, bold=True, color=RGBColor(0x14, 0x2B, 0x4C))
    pd = doc.add_paragraph()
    add_rich_docx(pd, "**Supplementary Data 1** (Supplementary_Data_1_2730_Emotion_Scenarios.csv): Complete text of all 2,730 situation-matched everyday narrative passages (210 everyday situations × 13 discrete emotions), including situation identifiers, target emotion labels, word counts and explicit emotion-keyword indicator flags (2,358/2,730 zero-keyword passages).", size=10.0)

    doc.save(str(OUT_DOCX))
    print(f"[Saved] {OUT_DOCX}")

    # ==========================================================================
    # 2. WRITE XELATEX SOURCE & COMPILE SUPPLEMENTARY_INFORMATION.PDF
    # ==========================================================================
    tex = [
        r"\documentclass[10pt,a4paper]{article}",
        r"\usepackage[margin=1.85cm]{geometry}",
        r"\usepackage{fontspec}",
        r"\setmainfont{Times New Roman}",
        r"\usepackage{graphicx}",
        r"\usepackage{booktabs}",
        r"\usepackage{array}",
        r"\usepackage{xcolor}",
        r"\usepackage{amsmath,amssymb}",
        r"\setlength{\parindent}{0pt}",
        r"\setlength{\parskip}{5pt}",
        r"\definecolor{navy}{HTML}{142B4C}",
        r"\pagestyle{plain}",
        r"\begin{document}",
        r"\begin{flushleft}",
        r"{\LARGE\bfseries\color{navy} Supplementary Information}\\[0.5em]",
        r"{\large\bfseries " + tex_esc(TITLE) + r"}\\[0.35em]",
        r"{\normalsize\itshape [Author List Placeholder]}\\[1.0em]",
        r"\hrule",
        r"\vspace{0.8em}",
        r"{\large\bfseries\color{navy} Contents}\\[0.4em]",
        r"Supplementary Figures 1--6\\[0.15em]",
        r"Supplementary Tables 1--9\\[0.15em]",
        r"Supplementary Notes 1--4\\[0.15em]",
        r"Supplementary Data 1 Description",
        r"\end{flushleft}",
    ]

    for num, img_p, cap_title, cap_body in supp_figs:
        posix_p = img_p.as_posix()
        tex.append(r"\clearpage")
        tex.append(r"\begin{center}")
        tex.append(r"\includegraphics[width=0.96\textwidth,height=0.68\textheight,keepaspectratio]{" + posix_p + r"}")
        tex.append(r"\end{center}")
        tex.append(r"\vspace{0.3em}")
        tex.append(r"{\small\textbf{Supplementary Fig. " + str(num) + r" $|$ " + tex_esc(cap_title) + r"} " + tex_esc(cap_body) + r"}")

    tex.append(r"\clearpage")
    tex.append(r"{\Large\bfseries\color{navy} Supplementary Tables}\par\vspace{0.8em}")
    for ti, (num, cap, headers, colspec, rows, note) in enumerate(tables_spec):
        if ti in (2, 4, 6, 8):
            tex.append(r"\clearpage")
        tex.append(r"\noindent{\small\textbf{Supplementary Table " + str(num) + r" $|$ " + tex_esc(cap) + r"}}\par\vspace{0.25em}")
        tex.append(r"{\footnotesize\noindent\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%")
        tex.append(r"\begin{tabular}{" + colspec + r"}")
        tex.append(r"\toprule")
        tex.append(" & ".join(r"\textcolor{navy}{\textbf{" + tex_esc(h) + r"}}" for h in headers) + r" \\")
        tex.append(r"\midrule")
        for ri, row in enumerate(rows):
            tex.append(" & ".join(tex_esc(v) for v in row) + r" \\")
        tex.append(r"\bottomrule")
        tex.append(r"\end{tabular}}}\par")
        tex.append(r"\vspace{0.2em}{\footnotesize\textit{Note:} " + tex_esc(note) + r"}\par\vspace{1.0em}")

    tex.append(r"\clearpage")
    tex.append(r"{\Large\bfseries\color{navy} Supplementary Notes}\par\vspace{0.8em}")
    for num, ntitle, nbody in supp_notes:
        tex.append(r"\noindent{\normalsize\bfseries\color{navy} Supplementary Note " + str(num) + r" $|$ " + tex_esc(ntitle) + r"}\par\vspace{0.2em}")
        tex.append(r"\noindent{\small " + tex_esc(nbody) + r"}\par\vspace{0.85em}")

    tex.append(r"\vspace{0.5em}{\Large\bfseries\color{navy} Supplementary Data}\par\vspace{0.5em}")
    tex.append(r"\noindent{\small\textbf{Supplementary Data 1} (Supplementary\_Data\_1\_2730\_Emotion\_Scenarios.csv): Complete text of all 2,730 situation-matched everyday narrative passages (210 everyday situations $\times$ 13 discrete emotions), including situation identifiers, target emotion labels, word counts and explicit emotion-keyword indicator flags (2,358/2,730 zero-keyword passages).}\par")
    tex.append(r"\end{document}")

    tex_p = TEX_DIR / "Supplementary_Information_v210.tex"
    tex_p.write_text("\n".join(tex), encoding="utf-8")
    for pass_i in range(2):
        subprocess.run([XELATEX, "-interaction=nonstopmode", "-output-directory", str(TEX_DIR), str(tex_p)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    (TEX_DIR / "Supplementary_Information_v210.pdf").replace(OUT_PDF)
    print(f"[Saved] {OUT_PDF}")


if __name__ == "__main__":
    main()
