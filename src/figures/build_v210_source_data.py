#!/usr/bin/env python3
import os
"""
V210 Complete Per-Unit Source Data Builder (Source_Data.xlsx):
Generates clean, Nature Communications-compliant Source Data with raw per-unit rows
for EVERY SINGLE PANEL of Main Figures 1–5 (100% V210 data, zero blank cells, zero stale Fig. 6/7!).
"""
import json
from pathlib import Path
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
RESULTS_DIR = ROOT / "outputs" / "results"
OUT_XLSX = ROOT / "Source_Data.xlsx"

NAVY_FILL = PatternFill("solid", fgColor="142B4C")
ZEBRA_FILL = PatternFill("solid", fgColor="F8FAFC")
HDR_FONT = Font(name="Arial", size=10, bold=True, color="FFFFFF")
BODY_FONT = Font(name="Arial", size=9.5, color="1A1A1A")
THIN_BORDER = Border(bottom=Side(style="thin", color="D9E2EC"))
HDR_BORDER = Border(top=Side(style="medium", color="142B4C"), bottom=Side(style="medium", color="142B4C"))

FILM_PRETTY = {
    "AfterTheRain": "After The Rain", "BetweenViewings": "Between Viewings",
    "BigBuckBunny": "Big Buck Bunny", "Chatter": "Chatter", "FirstBite": "First Bite",
    "LessonLearned": "Lesson Learned", "Payload": "Payload", "Sintel": "Sintel",
    "Spaceman": "Spaceman", "Superhero": "Superhero", "TearsOfSteel": "Tears Of Steel",
    "TheSecretNumber": "The Secret Number", "ToClaireFromSonny": "To Claire From Sonny",
    "YouAgain": "You Again",
}
DIALOGUE_FREE = {"AfterTheRain", "BigBuckBunny"}


def style_sheet(ws):
    ws.views.sheetView[0].showGridLines = True
    ws.freeze_panes = "A2"
    for r_idx, row in enumerate(ws.iter_rows(), 1):
        is_hdr = (r_idx == 1)
        for cell in row:
            if is_hdr:
                cell.fill = NAVY_FILL
                cell.font = HDR_FONT
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                cell.border = HDR_BORDER
            else:
                cell.font = BODY_FONT
                if isinstance(cell.value, float):
                    cell.number_format = "0.00E+00" if (0 < abs(cell.value) < 1e-3) else "0.0000"
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                elif isinstance(cell.value, int):
                    cell.alignment = Alignment(horizontal="right", vertical="center")
                else:
                    cell.alignment = Alignment(horizontal="left", vertical="center")
                cell.border = THIN_BORDER
                if r_idx % 2 == 1:
                    cell.fill = ZEBRA_FILL
    for col in ws.columns:
        col_letter = get_column_letter(col[0].column)
        max_len = 0
        for cell in col[:250]:
            v = "" if cell.value is None else (f"{cell.value:.4f}" if isinstance(cell.value, float) else str(cell.value))
            max_len = max(max_len, len(v))
        ws.column_dimensions[col_letter].width = min(max(max_len + 3, 10), 46)


def add_table(ws, headers, rows):
    for c_i, h in enumerate(headers, 1):
        ws.cell(row=1, column=c_i, value=h)
    for r_i, row in enumerate(rows, 2):
        for c_i, val in enumerate(row, 1):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                val = "NA"
            elif isinstance(val, (np.floating, np.float32, np.float64)):
                val = float(val)
            elif isinstance(val, (np.integer, np.int32, np.int64)):
                val = int(val)
            elif isinstance(val, np.bool_):
                val = bool(val)
            ws.cell(row=r_i, column=c_i, value=val)
    style_sheet(ws)
    return len(rows)


def main():
    m14 = json.loads((RESULTS_DIR / "exp_v210_master_figs1to4.json").read_text(encoding="utf-8"))
    arr = np.load(RESULTS_DIR / "exp_v210_master_arrays.npz", allow_pickle=True)
    a1 = np.load(RESULTS_DIR / "exp_v210_fig4_a1_arrays.npz", allow_pickle=True)
    sl_j = json.loads((RESULTS_DIR / "exp_v210_searchlight_fdr.json").read_text(encoding="utf-8"))
    sl_z = np.load(RESULTS_DIR / "exp_v210_searchlight_fdr.npz", allow_pickle=True)
    f5_j = json.loads((RESULTS_DIR / "exp_v210_fig5_8models.json").read_text(encoding="utf-8"))
    f5_z = np.load(RESULTS_DIR / "exp_v210_fig5_arrays.npz", allow_pickle=True)
    v5 = np.load(RESULTS_DIR / "cortical_atlas_masks.npz", allow_pickle=True)

    movies = m14["movies"]
    subs = m14["subs"]
    emos = m14["emotions"]

    wb = openpyxl.Workbook()
    ws_idx = wb.active
    ws_idx.title = "README"
    idx_rows = []

    def add_sheet(name, fig_ref, desc, headers, rows):
        ws = wb.create_sheet(title=name)
        n = add_table(ws, headers, rows)
        idx_rows.append([name, fig_ref, desc, n])

    # 1. Fig 1b: Big Buck Bunny time series (Fear & WarmHeartedness)
    ei_f, ei_w, ei_s = emos.index("Fear"), emos.index("WarmHeartedness"), emos.index("Sad")
    hb, pb = arr["tl_hum_BigBuckBunny"], arr["tl_pred_BigBuckBunny"]
    rows_1b = [[t, t * 1.3 / 60.0, float(hb[t, ei_f]), float(pb[t, ei_f]), float(hb[t, ei_w]), float(pb[t, ei_w])] for t in range(len(hb))]
    add_sheet("Fig1b_BigBuckBunny", "Fig. 1b", "Dialogue-free animation (Big Buck Bunny) TR-by-TR human vs 210-situation decoded Fear and WarmHeartedness",
              ["TR_index", "Time_min", "Human_Fear_z", "Decoded_Fear_z", "Human_WarmHeartedness_z", "Decoded_WarmHeartedness_z"], rows_1b)

    # 2. Fig 1c: To Claire From Sonny time series (Fear & Sad)
    hc, pc = arr["tl_hum_ToClaireFromSonny"], arr["tl_pred_ToClaireFromSonny"]
    rows_1c = [[t, t * 1.3 / 60.0, float(hc[t, ei_f]), float(pc[t, ei_f]), float(hc[t, ei_s]), float(pc[t, ei_s])] for t in range(len(hc))]
    add_sheet("Fig1c_ToClaireFromSonny", "Fig. 1c", "Spoken drama (To Claire From Sonny) TR-by-TR human vs 210-situation decoded Fear and Sad",
              ["TR_index", "Time_min", "Human_Fear_z", "Decoded_Fear_z", "Human_Sad_z", "Decoded_Sad_z"], rows_1c)

    # 3. Fig 1d: 14-film cross-modal specificity (Delta h vs h_iso & 100 random subspaces)
    dh, iso = m14["fig1"]["dh"], m14["fig1"]["iso"]
    rows_1d = [
        [FILM_PRETTY[m], "Dialogue-free" if m in DIALOGUE_FREE else "Spoken",
         dh["spec_14"][i], dh["pva_14"][i], dh["wneg_14"][i], dh["wneg_pva_14"][i],
         iso["spec_14"][i], iso["pva_14"][i], iso["wneg_14"][i]]
        for i, m in enumerate(movies)
    ]
    add_sheet("Fig1d_14Films_Specificity", "Fig. 1d", "Per-film (n=14) cross-modal emotion specificity for contextual shifts (Delta h) and isolated words (h_iso)",
              ["Film", "Modality", "DeltaH_Overall", "DeltaH_BeyondValenceArousal", "DeltaH_WithinNegative", "DeltaH_WithinNegative_Controlled",
               "Iso_Overall", "Iso_BeyondValenceArousal", "Iso_WithinNegative"], rows_1d)

    # 4. Fig 1e: 13x13 partial Spearman matrix (mean across 14 films)
    Mp = arr["Mp_14"].mean(0)
    rows_1e = [[emos[i]] + [float(Mp[i, j]) for j in range(13)] for i in range(13)]
    add_sheet("Fig1e_13x13_PartialMatrix", "Fig. 1e", "Group-mean 13x13 partial Spearman correlation matrix controlling for valence and arousal across 14 films",
              ["Predicted_Emotion"] + [f"Human_{e}" for e in emos], rows_1e)

    # 5. Fig 2c & 2d: Per-viewer (n=28) regional specificity across 10 cortical systems
    nets2 = ["ToM_Core", "Bilat_TPJ", "Post_TPJ", "DMN", "Control", "Salience", "TempPar_all", "Ant_STS", "Visual", "SomMotB"]
    rows_2cd = []
    for ui, s in enumerate(subs):
        for nk in nets2:
            rows_2cd.append([
                s, nk, float(arr[f"f2_{nk}_all14"][ui]), float(arr[f"f2_{nk}_av12"][ui]),
                float(arr[f"f2_{nk}_sil2"][ui]), float(arr[f"f2_{nk}_bbb"][ui]), float(arr[f"f2_{nk}_atr"][ui]),
            ])
    add_sheet("Fig2cd_ViewerNetworks", "Fig. 2c, d", "Per-viewer (n=28) regional specificity beyond valence and arousal across 10 cortical systems and modalities",
              ["Viewer_ID", "Network", "All_14_Films", "Spoken_12_Films", "DialogueFree_2_Films", "BigBuckBunny", "AfterTheRain"], rows_2cd)

    # 6. Fig 3b: Per-film (n=14) sensory-controlled speed and viewer synchrony across 7 networks
    nets3b = ["Control", "DMN", "Salience", "ToM_Core", "Ant_STS", "Visual", "Aud_Mot"]
    rows_3b = []
    for fi, m in enumerate(movies):
        for nk in nets3b:
            rows_3b.append([FILM_PRETTY[m], nk, float(sl_z[f"f3b_spd14_{nk}"][fi]), float(sl_z[f"f3b_isc14_{nk}"][fi])])
    add_sheet("Fig3b_Speed_and_Sync", "Fig. 3b", "Per-film (n=14) sensory-controlled trajectory speed and visual-ISC-controlled viewer trajectory synchrony",
              ["Film", "Network", "SensoryControlled_Speed_PartialRho", "VisualISCControlled_Sync_PartialRho"], rows_3b)

    # 7. Fig 3b inset: DCT & FFT directional derivatives dE/dt
    rows_3bv = []
    for filt in ("DCT", "FFT"):
        for nk, dmap in m14["fig3"]["velocity_dEdt"][filt].items():
            for dt_k, dt_s in [("dt_1", 2.6), ("dt_2", 5.2), ("dt_4", 10.4), ("dt_6", 15.6)]:
                rec = dmap[dt_k]
                rows_3bv.append([filt, nk, dt_s, rec["mean"], rec["sem"], rec["pos"], rec["p2"]])
    add_sheet("Fig3b_Inset_dEdt", "Fig. 3b inset", "Directional emotion derivative dE/dt beyond valence and arousal across central-difference intervals (DCT and FFT)",
              ["Detrend_Method", "Network", "Interval_2dt_sec", "Mean_PartialRho", "SEM", "Positive_Films_of_14", "TwoSided_SignFlip_P"], rows_3bv)

    # 8. Fig 3c: Event-locked turning-point responses (per-film n=14 x 17 lags, DCT)
    lags_s = [round((k - 8) * 1.3, 2) for k in range(17)]
    rows_3c = []
    for fi, m in enumerate(movies):
        for li, ls in enumerate(lags_s):
            rows_3c.append([
                FILM_PRETTY[m], ls,
                float(arr["DCT_Control_speed"][fi, li]), float(arr["DCT_ToM_Core_speed"][fi, li]),
                float(arr["DCT_DMN_speed"][fi, li]), float(arr["DCT_Salience_sync"][fi, li]),
                float(arr["DCT_Visual_speed"][fi, li]),
            ])
    add_sheet("Fig3c_EventLocked_DCT", "Fig. 3c", "Per-film (n=14) DCT event-locked turning-point z-responses across -10.4 to +10.4 s",
              ["Film", "Lag_sec", "Control_Speed_z", "ToM_Core_Speed_z", "DMN_Speed_z", "Salience_Sync_z", "Visual_Speed_z"], rows_3c)

    # 9. Fig 3d: Per-viewer (n=28) cross-network synchrony & decoding alignment
    rows_3d = [
        [subs[u], float(arr["sal_isc_28"][u]), float(arr["dc_pva_28"][u]), float(arr["dc_raw_28"][u]),
         float(arr["vis_bisc_28"][u]), float(arr["sal_bisc_28"][u]), float(arr["dc_bisc_28"][u])]
        for u in range(len(subs))
    ]
    add_sheet("Fig3d_ViewerSync_n28", "Fig. 3d", "Per-viewer (n=28) zero-overlap salience trajectory synchrony, DMN+Control specificity, and BOLD ISC covariates",
              ["Viewer_ID", "Salience_Traj_Sync", "DMN_Control_Specificity_Controlled", "DMN_Control_Specificity_Raw",
               "Visual_BOLD_ISC", "Salience_BOLD_ISC", "DMN_Control_BOLD_ISC"], rows_3d)

    # 10. Fig 4c: Per-viewer (n=28) subcortical intensity, primary alpha=1 LLM encoding, & LOMO/weight conservation
    regs8 = ["Thalamus", "Amygdala", "Pallidum", "Putamen", "Brainstem", "Caudate", "Accumbens", "Hippocampus"]
    b8 = m14["fig4"]["encoding"]["a1"]["bilateral"]
    rows_4c = []
    for u, s in enumerate(subs):
        for rk in regs8:
            rows_4c.append([
                s, rk, float(arr[f"f4_int1d_{rk}"][u]), float(a1[f"a1_raw_u28_{rk}"][u]),
                float(a1[f"a1_ctrl_u28_{rk}"][u]), float(arr[f"f4_lomo_ctrl_{rk}"][u]),
                float(b8[rk]["w_corr"]), float(b8[rk]["narr_bold_isc"]), float(b8[rk]["emo_bold_isc"]),
            ])
    add_sheet("Fig4c_Subcortex_n28", "Fig. 4a-c", "Per-viewer (n=28) subcortical 1D intensity, primary alpha=1 cross-modal LLM encoding, LOMO ceiling, r_W, and BOLD ISC",
              ["Viewer_ID", "Region", "Intensity_1D_r", "LLM_CrossModal_Raw_r", "LLM_CrossModal_Controlled_r",
               "WithinFilm_Human_LOMO_Controlled_r", "Region_CrossModal_Weight_rW", "Region_Narratives_BOLD_ISC", "Region_EmoFilM_BOLD_ISC"], rows_4c)

    # 11. Fig 4d: Dimensionality-matched k=15 cortical decoding & subcortex/striatum (all n=14 group-avg!)
    rows_4d = []
    for fi, m in enumerate(movies):
        rows_4d.append([
            FILM_PRETTY[m],
            float(sl_z["f4d_k15_f14_DMN"][fi]), float(sl_z["f4d_k15_f14_ToM_Core"][fi]),
            float(sl_z["f4d_k15_f14_Control"][fi]), float(sl_z["f4d_k15_f14_Visual"][fi]),
            float(sl_z["f4d_k15_f14_Subcortex_15"][fi]), float(sl_z["f4d_k15_f14_Striatum_6"][fi]),
        ])
    add_sheet("Fig4d_DimMatched_k15", "Fig. 4d", "Per-film (n=14) group-averaged cross-modal decoding beyond valence and arousal comparing k=15 cortical network draws against all 15 subcortical structures and 6-region striatum",
              ["Film", "DMN_k15", "ToM_Core_k15", "Control_k15", "Visual_k15", "Subcortex_15", "Striatum_6"], rows_4d)

    # 12. Fig 5a: Layer-depth curves across all 8 open-weight checkpoints (ctx & diff)
    rows_5a = []
    for mn, md in f5_j["models"].items():
        nt = md["n_total_layers"]
        for mode in ("ctx", "diff"):
            for lk in sorted(md[mode].keys(), key=lambda x: int(x[1:])):
                r = md[mode][lk]
                rows_5a.append([
                    mn, mode, r["layer"], nt, round(100.0 * r["layer"] / nt, 2),
                    r["wc_spec"], r["wc_pva"], r["wc_pva_p2"], r["wc_wneg"], r["wc_wneg_p2"],
                    r["sub"]["a1"]["hipp_raw"], r["sub"]["a1"]["hipp_ctrl"], r["sub"]["a1"]["amyg_raw"],
                ])
    add_sheet("Fig5a_LayerCurves_8Models", "Fig. 5a", "Layer-depth specificity and subcortical encoding across all 8 open-weight models (ctx and diff)",
              ["Model", "Mode", "Layer", "Total_Layers", "Normalized_Depth_Pct", "Overall_Spec", "BeyondVA_Spec", "BeyondVA_P2",
               "WithinNeg_Spec", "WithinNeg_P2", "Hipp_a1_Raw", "Hipp_a1_Controlled", "Amyg_a1_Raw"], rows_5a)

    # 13. Fig 5b: Cross-model convergence matrices (W_ridge_r, Direct E_traj_r, Parcel_1000_r)
    m8 = f5_j["convergence"]["ctx"]["models"]
    W_m = f5_j["convergence"]["ctx"]["W_ridge_r"]
    E_m = f5_j["convergence"]["ctx"]["E_traj_direct_r"]
    P_m = f5_j["convergence"]["ctx"]["parcel_enc_1000_r"]
    rows_5b = []
    for i in range(len(m8)):
        for j in range(len(m8)):
            rows_5b.append([m8[i], m8[j], W_m[i][j], E_m[i][j], P_m[i][j]])
    add_sheet("Fig5b_CrossModelConvergence", "Fig. 5b", "Pairwise cross-model decoder weight r_W, direct Narratives trajectory corr(E_A, E_B), and 1000-parcel map r (ctx)",
              ["Model_A", "Model_B", "Cortical_Weight_rW", "Direct_Trajectory_r", "Parcel_1000_Encoding_r"], rows_5b)

    # 14. Fig 5c: All 1,000 Schaefer cortical parcels (Llama-3.1-8B vs Qwen2.5-3B-Instruct vs Qwen3-4B)
    pnames = [str(x) for x in v5["parcel_names"]]
    pnets = [str(x) for x in v5["parcel_nets"]]
    itom = v5["is_tom_core"].astype(bool)
    p_l31 = f5_z["P1000_ctx_llama31_8b_base"]
    p_q25 = f5_z["P1000_ctx_qwen25_3b_instruct"]
    p_q3 = f5_z["P1000_ctx_qwen3_4b"]
    rows_5c = [[i + 1, pnames[i], pnets[i], bool(itom[i]), float(p_l31[i]), float(p_q25[i]), float(p_q3[i])] for i in range(1000)]
    add_sheet("Fig5c_1000Parcel_Maps", "Fig. 5c", "Parcel-wise 13->1 unseen film encoding r beyond valence and arousal across all 1,000 Schaefer parcels",
              ["Parcel_Index", "Parcel_Name", "Yeo17_Network", "In_ToM_Core", "Llama31_8B_r", "Qwen25_3B_Instruct_r", "Qwen3_4B_r"], rows_5c)

    # 15. Fig 5d: Per-unit (n=14 films + n=28 viewers) matched-backbone pretraining/post-training preservation
    ck7 = [
        ("Llama-3.1-8B-Base", 16), ("Llama-3.1-8B-Instruct", 16),
        ("Qwen2.5-3B-Base", 24), ("Qwen2.5-3B-Instruct", 24),
        ("Qwen3-4B-Base", 24), ("Qwen3-4B", 24), ("Qwen3-4B-Abliterated", 24),
    ]
    rows_5d = []
    for mn, ln in ck7:
        rec = f5_j["models"][mn]["ctx"][f"L{ln}"]
        for fi, m in enumerate(movies):
            rows_5d.append([mn, ln, "Film_Cortex", FILM_PRETTY[m], rec["wc_pva_14"][fi], "NA", "NA"])
        s1 = rec["sub"]["a1"]
        for ui, s in enumerate(subs):
            rows_5d.append([mn, ln, "Viewer_Subcortex", s, "NA", s1["hipp_raw_sub28"][ui], s1["amyg_raw_sub28"][ui]])
    add_sheet("Fig5d_Pretrain_Posttrain", "Fig. 5d", "Per-film cortical specificity and per-viewer hippocampal/amygdala encoding across 7 matched-backbone checkpoints (ctx)",
              ["Checkpoint", "Layer", "Unit_Type", "Unit_ID", "Cortex_BeyondVA_Rho", "Hippocampus_Raw_r", "Amygdala_Raw_r"], rows_5d)

    # 16. Exact P values summary table for all statistical panels in Figs. 1–5
    from scipy.stats import false_discovery_control as bh_fdr
    rows_p = [
        ["Fig. 1d", "Delta h Overall", "Two-sided exact 2^14 sign-flip", "14 films", dh["spec"], dh["spec_p2"], "NA"],
        ["Fig. 1d", "Delta h Beyond valence & arousal", "Two-sided exact 2^14 sign-flip", "14 films", dh["pva"], dh["pva_p2"], "NA"],
        ["Fig. 1d", "Delta h Within negative", "Two-sided exact 2^14 sign-flip", "14 films", dh["wneg"], dh["wneg_p2"], "NA"],
        ["Fig. 1d", "Delta h Within negative (controlled)", "Two-sided exact 2^14 sign-flip", "14 films", dh["wneg_pva"], dh["wneg_pva_p2"], "NA"],
        ["Fig. 1d", "h_iso Overall", "Two-sided exact 2^14 sign-flip", "14 films", iso["spec"], iso["spec_p2"], "NA"],
        ["Fig. 1d", "h_iso Beyond valence & arousal", "Two-sided exact 2^14 sign-flip", "14 films", iso["pva"], iso["pva_p2"], "NA"],
        ["Fig. 1d", "h_iso Within negative", "Two-sided exact 2^14 sign-flip", "14 films", iso["wneg"], iso["wneg_p2"], "NA"],
        ["Fig. 1d", "Paired Delta h minus h_iso (Beyond V/A)", "Two-sided exact 2^14 sign-flip", "14 films", m14["fig1"]["paired_dh_vs_iso"]["pva_diff"], m14["fig1"]["paired_dh_vs_iso"]["pva_p2"], "NA"],
        ["Fig. 1d", "Paired Delta h minus h_iso (Within neg)", "Two-sided exact 2^14 sign-flip", "14 films", m14["fig1"]["paired_dh_vs_iso"]["wneg_diff"], m14["fig1"]["paired_dh_vs_iso"]["wneg_p2"], "NA"],
    ]
    pr2 = m14["fig2"]["paired"]
    for pk, lbl in [("ToM_Core_vs_Ant_STS", "ToM Core minus Ant/Mid STS (dialogue-free)"),
                    ("Bilat_TPJ_vs_Ant_STS", "Bilateral TPJ minus Ant/Mid STS (dialogue-free)"),
                    ("Control_vs_Ant_STS", "Control minus Ant/Mid STS (dialogue-free)")]:
        rows_p.append(["Fig. 2d", lbl, "Two-sided paired t-test (df=27)", "28 viewers", pr2[pk]["sil2"]["diff"], pr2[pk]["sil2"]["p"], "NA"])
    rows_p.append(["Fig. 2c", "Interaction (ToM Core - STS) x Modality", "Two-sided paired t-test (df=27)", "28 viewers", pr2["interaction_ToM_STS_sil_vs_av"]["t"], pr2["interaction_ToM_STS_sil_vs_av"]["p"], "NA"])
    rows_p.append(["Fig. 2c", "Interaction (Bilat TPJ - STS) x Modality", "Two-sided paired t-test (df=27)", "28 viewers", pr2["interaction_TPJ_STS_sil_vs_av"]["t"], pr2["interaction_TPJ_STS_sil_vs_av"]["p"], "NA"])
    for nk in nets3b:
        s3 = sl_j["fig3b_networks"][nk]
        rows_p.append(["Fig. 3b", f"{nk} sensory-controlled speed", "Two-sided exact 2^14 sign-flip", "14 films", s3["speed_mean"], s3["speed_p2"], "NA"])
        rows_p.append(["Fig. 3b", f"{nk} visual-ISC-controlled synchrony", "Two-sided exact 2^14 sign-flip", "14 films", s3["sync_mean"], s3["sync_p2"], "NA"])
    vs = m14["fig3"]["viewer_sync"]
    rows_p.append(["Fig. 3d", "Salience sync -> DMN+Control (ctrl vis ISC)", "Two-sided partial Pearson (df=25)", "28 viewers", vs["sal_to_dc_pva_ctrl_vis"]["rp"], vs["sal_to_dc_pva_ctrl_vis"]["p"], "NA"])
    q_int = dict(zip(regs8, [float(x) for x in bh_fdr([b8[k]["int1d_p_u"] for k in regs8])]))
    q_raw = dict(zip(regs8, [float(x) for x in bh_fdr([b8[k]["raw_p_u"] for k in regs8])]))
    q_ctr = dict(zip(regs8, [float(x) for x in bh_fdr([b8[k]["ctrl_p_u"] for k in regs8])]))
    for rk in regs8:
        rows_p.append(["Fig. 4a,c", f"{rk} 1D intensity", "Two-sided one-sample t-test (df=27)", "28 viewers", b8[rk]["int1d_u28"], b8[rk]["int1d_p_u"], q_int[rk]])
        rows_p.append(["Fig. 4c", f"{rk} LLM raw cross-modal (a=1)", "Two-sided one-sample t-test (df=27)", "28 viewers", b8[rk]["raw_u28"], b8[rk]["raw_p_u"], q_raw[rk]])
        rows_p.append(["Fig. 4b,c", f"{rk} LLM controlled cross-modal (a=1)", "Two-sided one-sample t-test (df=27)", "28 viewers", b8[rk]["ctrl_u28"], b8[rk]["ctrl_p_u"], q_ctr[rk]])
    ha = m14["fig4"]["encoding"]["a1"]["hipp_vs_amyg"]
    rows_p.append(["Fig. 4c", "Hippocampus minus Amygdala (raw, a=1)", "Two-sided paired t-test (df=27)", "28 viewers", ha["raw_diff"], ha["raw_p"], "NA"])
    rows_p.append(["Fig. 4c", "Hippocampus minus Amygdala (controlled, a=1)", "Two-sided paired t-test (df=27)", "28 viewers", ha["ctrl_diff"], ha["ctrl_p"], "NA"])
    rows_p.append(["Fig. 4c", "Structure x Predictor crossover interaction", "Two-sided paired t-test (df=27)", "28 viewers", ha["crossover_int_t"], ha["crossover_int_p"], "NA"])
    for nk in ["DMN", "ToM_Core", "Control", "Visual", "Subcortex_15", "Striatum_6"]:
        r4d = sl_j["fig4d_dim15_matched"][nk]
        rows_p.append(["Fig. 4d", f"{nk} dimensionality-matched decoding", "Two-sided exact 2^14 sign-flip", "14 films", r4d["mean"], r4d["p2"], "NA"])
    sp = f5_j["spin_tests"]["ctx"]
    rows_p.append(["Fig. 5c", "Llama-3.1-8B vs Qwen2.5-3B-Instruct 1000-parcel map", "1,000 spherical spin permutations", "1,000 parcels", sp["Llama-3.1-8B-Base__vs__Qwen2.5-3B-Instruct"]["r"], sp["Llama-3.1-8B-Base__vs__Qwen2.5-3B-Instruct"]["p_spin"], "NA"])
    for mn, ln in ck7:
        rec = f5_j["models"][mn]["ctx"][f"L{ln}"]
        s1 = rec["sub"]["a1"]
        rows_p.append(["Fig. 5d", f"{mn} L{ln} Cortex (controlled)", "Two-sided exact 2^14 sign-flip", "14 films", rec["wc_pva"], rec["wc_pva_p2"], "NA"])
        rows_p.append(["Fig. 5d", f"{mn} L{ln} Hippocampus > Amygdala (raw)", "Two-sided paired t-test (df=27)", "28 viewers", s1["hipp_raw"] - s1["amyg_raw"], s1["hipp_vs_amyg_raw_p"], "NA"])
    add_sheet("Exact_P_Values", "Figs. 1-5", "Exact two-sided P values and Benjamini-Hochberg FDR q values for all statistical tests in Figs. 1-5",
              ["Panel", "Comparison", "Statistical_Test", "Sample_Size", "Effect_or_Stat", "Exact_P_Value", "BH_FDR_q"], rows_p)

    # Populate README index sheet
    add_table(ws_idx, ["Worksheet", "Main_Figure", "Description", "Data_Rows"], idx_rows)
    wb.save(OUT_XLSX)
    print(f"[Saved] Source Data ({len(wb.sheetnames)} sheets, incl. Exact_P_Values) -> {OUT_XLSX}")


if __name__ == "__main__":
    main()
