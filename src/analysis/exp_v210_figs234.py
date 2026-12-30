#!/usr/bin/env python3
"""
Step 2 (CPU, ~90s): Full verification of Figs. 1, 2, 3, and 4 under the FULL 210-scene corpus
(V210, 2,730 passages) side-by-side with the original 8-scene basis (V13_ref, 104 passages).
"""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "12"

import json, sys, time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.stats import pearsonr, spearmanr, ttest_1samp, ttest_rel, wilcoxon

ROOT = Path(os.environ.get("DATA_ROOT", "./data_raw"))
OUT_MAIN = Path(os.environ.get("OUTPUT_ROOT", "./outputs"))
ADV = OUT_MAIN / "v210"
ADV_RES = ADV / "results"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(OUT_MAIN / "scripts"))

from neuro_utils import (
    CTRL_VA, EMOTIONS_13, SILENT_FILMS, SUB_NAMES, TR_EMO, TR_NARR,
    evaluate_narratives_13d_on_emofilm, filt001_fft, fit_ridge_loso,
    load_brain_env, partial_spearman_mat, sf_p2, spearman_mat, spec_metrics, zscore,
)
from neuro_utils import (
    BILAT_PAIRS, TRAIN210_DIR, build_tr_traj_all, eval_sub_matrix, fit_sub_Wenc_narr, fit_wc_W,
)

NARR_LA_CACHE = ROOT / "v3/subcortex_longaxis"
EMO_LA_CACHE = OUT_MAIN / "emofilm_hipp_longaxis"

_SIGNS_CACHE = {}
def sf_p2_any(v):
    v = np.asarray(v, dtype=float)
    n = len(v)
    if n not in _SIGNS_CACHE:
        _SIGNS_CACHE[n] = ((np.arange(1 << n)[:, None] >> np.arange(n)[None, :]) & 1) * 2.0 - 1.0
    S = _SIGNS_CACHE[n]
    return float(np.mean(np.abs((S * v[None, :]).mean(1)) >= abs(float(v.mean())) - 1e-15))


def filt001_dct(m, tr=TR_EMO, cutoff=0.01):
    """Exact cosine drift regression (no zero-phase FFT) matching run_v7."""
    m = np.asarray(m, dtype=float)
    T = m.shape[0]
    dur = T * tr
    n_cos = int(np.floor(2.0 * dur * cutoff))
    t = np.arange(T, dtype=float)
    cols = [np.ones(T)]
    for k in range(1, max(n_cos + 1, 2)):
        cols.append(np.cos(np.pi * (t + 0.5) * k / T))
    B = np.column_stack(cols)
    Q, _ = np.linalg.qr(B, mode="reduced")
    return m - Q @ (Q.T @ m)


def partial_corr_1d(x, y, Z):
    x = np.asarray(x, float); y = np.asarray(y, float)
    Z = np.column_stack([np.ones(len(x)), np.asarray(Z, float)])
    Q, _ = np.linalg.qr(Z, mode="reduced")
    xr = x - Q @ (Q.T @ x)
    yr = y - Q @ (Q.T @ y)
    r, p = pearsonr(xr, yr)
    # Exact df = n - 2 - k_cov for partial correlation
    df = len(x) - Z.shape[1] - 1
    from scipy.stats import t as tdist
    tval = r * np.sqrt(df / max(1.0 - r * r, 1e-12))
    p_exact = float(2.0 * tdist.sf(abs(tval), df))
    return float(r), p_exact


def eval_full_suite(env, delta_words, ctx_words, iso_words, V_mat, label, raw_emofilm_c, raw_y_emo, raw_y_va, la_narr, la_emo, parcel_nets, is_tom, is_tpj, is_ant_sts):
    print(f"\n{'='*76}\nEVALUATING BASIS: {label}\n{'='*76}", flush=True)
    movies = env["movies"]; subs = env["subs"]; prep = env["prep"]; stories = env["stories"]
    gxx = env["gxx"]; gxx_m = gxx.mean(0)

    w_dh = {k: delta_words[k] @ V_mat.T for k in delta_words}
    w_cx = {k: ctx_words[k] @ V_mat.T for k in ctx_words}
    w_is = {k: iso_words[k] @ V_mat.T for k in iso_words}

    E_dh = build_tr_traj_all(env, w_dh)
    E_cx = build_tr_traj_all(env, w_cx)
    E_is = build_tr_traj_all(env, w_is)

    # ---- FIG 1: Whole cortex (diff vs ctx vs iso), nonlinear 20-term VA, within-cluster, leave-Claire-out ----
    W_dh = fit_wc_W(env, w_dh)
    W_cx = fit_wc_W(env, w_cx)
    W_is = fit_wc_W(env, w_is)

    def eval_wc_full(W):
        sp14, pva14, wn14, wnp14, nl20_pva14, nl20_wn14 = [], [], [], [], [], []
        M_pva_list, M_raw_list = [], []
        for mv in movies:
            gp = np.mean([zscore(env["X_c"][(mv, s)] @ W) for s in subs], axis=0)
            Mr = spearman_mat(gp, env["Y_emo"][mv])
            Mp = partial_spearman_mat(gp, env["Y_emo"][mv], env["Y_va"][mv])
            M_raw_list.append(Mr); M_pva_list.append(Mp)
            _, sp, wn = spec_metrics(Mr)
            _, pv, wnp = spec_metrics(Mp)
            C5 = zscore(env["Y_va"][mv])
            C20 = np.column_stack([C5] + [C5[:, i] * C5[:, j] for i in range(5) for j in range(i, 5)])
            _, pnl, wnnl = spec_metrics(partial_spearman_mat(gp, env["Y_emo"][mv], C20))
            sp14.append(sp); pva14.append(pv); wn14.append(wn); wnp14.append(wnp)
            nl20_pva14.append(pnl); nl20_wn14.append(wnnl)
        idx_no_claire = [i for i, m in enumerate(movies) if m != "ToClaireFromSonny"]
        M_raw = np.stack(M_raw_list); M_pva = np.stack(M_pva_list)
        # Clusters
        cl_idx = {
            "threat3": [EMOTIONS_13.index(e) for e in ["Anger", "Fear", "Disgust"]],
            "neg6": [EMOTIONS_13.index(e) for e in ["Anger", "Anxiety", "Fear", "Guilt", "Disgust", "Sad"]],
            "pos6": [EMOTIONS_13.index(e) for e in ["Regard", "Satisfaction", "WarmHeartedness", "Happiness", "Pride", "Love"]],
        }
        cl_res = {}
        for cn, ix in cl_idx.items():
            k = len(ix)
            rv = [np.diag(M_raw[i][np.ix_(ix, ix)]).mean() - (M_raw[i][np.ix_(ix, ix)].sum() - np.diag(M_raw[i][np.ix_(ix, ix)]).sum()) / (k * (k - 1)) for i in range(14)]
            pv_ = [np.diag(M_pva[i][np.ix_(ix, ix)]).mean() - (M_pva[i][np.ix_(ix, ix)].sum() - np.diag(M_pva[i][np.ix_(ix, ix)]).sum()) / (k * (k - 1)) for i in range(14)]
            cl_res[cn] = {"raw": float(np.mean(rv)), "raw_p2": float(sf_p2(rv)), "pva": float(np.mean(pv_)), "pva_p2": float(sf_p2(pv_))}
        # Per-emotion partial diag & row spec
        per_e = {}
        for ei, emo in enumerate(EMOTIONS_13):
            d14 = M_pva[:, ei, ei]
            o14 = (M_pva[:, ei, :].sum(1) - d14) / 12.0
            per_e[emo] = {"pdiag": float(d14.mean()), "pdiag_p2": float(sf_p2(d14)), "rspec": float((d14 - o14).mean()), "rspec_p2": float(sf_p2(d14 - o14))}
        return {
            "spec": float(np.mean(sp14)), "spec_p2": float(sf_p2(sp14)), "spec_14": sp14,
            "pva": float(np.mean(pva14)), "pva_p2": float(sf_p2(pva14)), "pva_14": pva14,
            "wneg": float(np.mean(wn14)), "wneg_p2": float(sf_p2(wn14)), "wneg_14": wn14,
            "wneg_pva": float(np.mean(wnp14)), "wneg_pva_p2": float(sf_p2(wnp14)),
            "nl20_pva": float(np.mean(nl20_pva14)), "nl20_pva_p2": float(sf_p2(nl20_pva14)),
            "nl20_wneg": float(np.mean(nl20_wn14)), "nl20_wneg_p2": float(sf_p2(nl20_wn14)),
            "no_claire_pva": float(np.mean([pva14[i] for i in idx_no_claire])),
            "no_claire_pva_p2": float(sf_p2_any([pva14[i] for i in idx_no_claire])),
            "no_claire_wneg": float(np.mean([wn14[i] for i in idx_no_claire])),
            "no_claire_wneg_p2": float(sf_p2_any([wn14[i] for i in idx_no_claire])),
            "clusters": cl_res,
            "per_emotion": per_e,
        }

    f1_dh = eval_wc_full(W_dh)
    f1_cx = eval_wc_full(W_cx)
    f1_is = eval_wc_full(W_is)
    # Paired diff vs iso
    p_dh_vs_is_pva = sf_p2(np.array(f1_dh["pva_14"]) - np.array(f1_is["pva_14"]))
    p_dh_vs_is_wneg = sf_p2(np.array(f1_dh["wneg_14"]) - np.array(f1_is["wneg_14"]))
    print(f"[FIG 1] dh  : spec={f1_dh['spec']:+.4f}(P={f1_dh['spec_p2']:.4f}) pva={f1_dh['pva']:+.4f}(P={f1_dh['pva_p2']:.4f}) wneg={f1_dh['wneg']:+.4f}(P={f1_dh['wneg_p2']:.4f}) wneg_pva={f1_dh['wneg_pva']:+.4f}(P={f1_dh['wneg_pva_p2']:.4f}) nl20={f1_dh['nl20_pva']:+.4f}(P={f1_dh['nl20_pva_p2']:.4f})", flush=True)
    print(f"[FIG 1] ctx : spec={f1_cx['spec']:+.4f} pva={f1_cx['pva']:+.4f} wneg={f1_cx['wneg']:+.4f} | iso: spec={f1_is['spec']:+.4f} pva={f1_is['pva']:+.4f} wneg={f1_is['wneg']:+.4f} (dh vs iso: pva P={p_dh_vs_is_pva:.4f}, wneg P={p_dh_vs_is_wneg:.4f})", flush=True)
    print(f"[FIG 1] clusters(dh): threat3_pva={f1_dh['clusters']['threat3']['pva']:+.4f}(P={f1_dh['clusters']['threat3']['pva_p2']:.4f}) | pos6_pva={f1_dh['clusters']['pos6']['pva']:+.4f}(P={f1_dh['clusters']['pos6']['pva_p2']:.4f}) | noClaire_pva={f1_dh['no_claire_pva']:+.4f}(P={f1_dh['no_claire_pva_p2']:.4f})", flush=True)

    # ---- FIG 2: Networks across all14, av12, sil2, BBB, ATR ----
    cross = np.zeros((len(stories), 1000, 13))
    tcov = np.zeros((len(stories), 13, 13))
    for gm in prep["groups"]:
        gn = gm["name"]; si = stories.index(gm["story"]); m = gm["mass_within_story"]
        std = E_dh[gn]; Xs = env["group_xsum"][gn]; L = min(len(std), len(Xs))
        cross[si] += (Xs[:L].T @ std[:L]) / L
        tcov[si] += m * (std[:L].T @ std[:L]) / L

    net_masks = {
        "ToM_Core": is_tom,
        "Bilat_TPJ": is_tpj,
        "Ant_STS": is_ant_sts,
        "DMN": np.isin(parcel_nets, ["DefaultA", "DefaultB", "DefaultC"]),
        "Control": np.isin(parcel_nets, ["ContA", "ContB", "ContC"]),
        "Salience": np.isin(parcel_nets, ["SalVentAttnA", "SalVentAttnB"]),
        "Visual": np.isin(parcel_nets, ["VisCent", "VisPeri"]),
        "SomMotB": np.isin(parcel_nets, ["SomMotB"]),
    }
    fig2 = {}
    W_net = {}
    print("\n[FIG 2] Network | All14 (P_u28) | AV12 (P_u28) | Sil2 (P_u28) | BBB (P_u28) | ATR (P_u28)", flush=True)
    for rname, rm in net_masks.items():
        W_r, _ = fit_ridge_loso(gxx[:, rm][:, :, rm], cross[:, rm, :], tcov)
        W_net[rname] = (rm, W_r)
        mat = np.zeros((len(subs), len(movies)))
        for ui, s in enumerate(subs):
            for mi, mv in enumerate(movies):
                pred = zscore(env["X_c"][(mv, s)][:, rm] @ W_r)
                _, pv, _ = spec_metrics(partial_spearman_mat(pred, env["Y_emo"][mv], env["Y_va"][mv]))
                mat[ui, mi] = pv
        av_idx = [i for i, m in enumerate(movies) if m not in SILENT_FILMS]
        sil_idx = [i for i, m in enumerate(movies) if m in SILENT_FILMS]
        bbb_i = movies.index("BigBuckBunny"); atr_i = movies.index("AfterTheRain")
        u_all = mat.mean(1); u_av = mat[:, av_idx].mean(1); u_sil = mat[:, sil_idx].mean(1)
        u_bbb = mat[:, bbb_i]; u_atr = mat[:, atr_i]
        fig2[rname] = {
            "all14": float(u_all.mean()), "all14_p": float(ttest_1samp(u_all, 0).pvalue),
            "av12": float(u_av.mean()), "av12_p": float(ttest_1samp(u_av, 0).pvalue),
            "sil2": float(u_sil.mean()), "sil2_p": float(ttest_1samp(u_sil, 0).pvalue),
            "bbb": float(u_bbb.mean()), "bbb_p": float(ttest_1samp(u_bbb, 0).pvalue),
            "atr": float(u_atr.mean()), "atr_p": float(ttest_1samp(u_atr, 0).pvalue),
            "sil2_sub28": u_sil.tolist(), "bbb_sub28": u_bbb.tolist(), "atr_sub28": u_atr.tolist(),
        }
        print(f"  {rname:10s} | {u_all.mean():+.4f} ({fig2[rname]['all14_p']:.1e}) | {u_av.mean():+.4f} ({fig2[rname]['av12_p']:.1e}) | {u_sil.mean():+.4f} ({fig2[rname]['sil2_p']:.1e}) | {u_bbb.mean():+.4f} ({fig2[rname]['bbb_p']:.1e}) | {u_atr.mean():+.4f} ({fig2[rname]['atr_p']:.1e})", flush=True)

    # Paired ToM/TPJ vs Ant_STS on Sil2, BBB, ATR
    for a in ["ToM_Core", "Bilat_TPJ"]:
        for key_s in ["sil2_sub28", "bbb_sub28", "atr_sub28"]:
            t_v, p_v = ttest_rel(fig2[a][key_s], fig2["Ant_STS"][key_s])
            print(f"  Paired {a} > Ant_STS ({key_s[:3]}): diff={np.mean(fig2[a][key_s])-np.mean(fig2['Ant_STS'][key_s]):+.4f}, t={t_v:.2f}, P={p_v:.2e}", flush=True)

    # ---- FIG 3: Directed dE/dt (FFT & DCT) + Viewer Alignment vs Viewer ISC ----
    print("\n[FIG 3] Directed dE/dt (dt=4, 5.2s) FFT vs DCT_noFFT:", flush=True)
    fig3_vel = {}
    for nm in ["Control", "DMN", "ToM_Core", "Salience", "Bilat_TPJ", "Ant_STS", "Visual"]:
        rm = net_masks[nm]
        pidx = np.where(rm)[0]
        ev_d, ec_d = eigh(gxx_m[np.ix_(pidx, pidx)], check_finite=False); ev_d = np.maximum(ev_d, 0.0)
        Wd = ec_d @ ((ec_d.T @ cross.mean(0)[pidx]) / (ev_d[:, None] + 1.0))
        fig3_vel[nm] = {}
        for mode, X_src, Ye_src, Yv_src in [
            ("FFT", env["X_c"], env["Y_emo"], env["Y_va"]),
            ("DCT", raw_emofilm_c, raw_y_emo, raw_y_va),
        ]:
            vals = []
            for mv in movies:
                gp = np.mean([zscore(X_src[(mv, s)][:, pidx].astype(float) @ Wd) for s in subs], axis=0)
                pz = zscore(gp); yz = zscore(Ye_src[mv]); vz = zscore(Yv_src[mv])
                _, pv, _ = spec_metrics(partial_spearman_mat(pz[4:] - pz[:-4], yz[4:] - yz[:-4], vz[4:] - vz[:-4]))
                vals.append(pv)
            fig3_vel[nm][mode] = {"mean": float(np.mean(vals)), "p2": float(sf_p2(vals)), "pos": int(sum(x > 0 for x in vals))}
        print(f"  {nm:10s}: FFT={fig3_vel[nm]['FFT']['mean']:+.4f} (P={fig3_vel[nm]['FFT']['p2']:.4f}, {fig3_vel[nm]['FFT']['pos']}/14) | DCT={fig3_vel[nm]['DCT']['mean']:+.4f} (P={fig3_vel[nm]['DCT']['p2']:.4f}, {fig3_vel[nm]['DCT']['pos']}/14)", flush=True)

    # Viewer-level Brain-LLM Alignment vs Inter-Subject Synchronization (Salience & WholeCortex)
    # 1. Per-viewer whole-cortex alignment (beyond VA)
    u_align_pva = np.zeros(len(subs))
    u_align_raw = np.zeros(len(subs))
    u_isc_sal = np.zeros(len(subs))
    u_isc_dmn = np.zeros(len(subs))
    u_isc_wc = np.zeros(len(subs))
    sal_idx_p = np.where(net_masks["Salience"])[0]
    dmn_idx_p = np.where(net_masks["DMN"])[0]
    for mv in movies:
        # Whole-cortex decoded 13D trajectory per subject
        preds_wc = np.stack([zscore(env["X_c"][(mv, s)] @ W_dh) for s in subs], axis=0)  # (28, T, 13)
        tot_wc = preds_wc.sum(0)
        # Salience & DMN raw BOLD ISC per subject
        sal_b = np.stack([zscore(env["X_c"][(mv, s)][:, sal_idx_p]) for s in subs], axis=0)
        dmn_b = np.stack([zscore(env["X_c"][(mv, s)][:, dmn_idx_p]) for s in subs], axis=0)
        tot_sal = sal_b.sum(0); tot_dmn = dmn_b.sum(0)
        for ui in range(len(subs)):
            _, sp_r, _ = spec_metrics(spearman_mat(preds_wc[ui], env["Y_emo"][mv]))
            _, sp_p, _ = spec_metrics(partial_spearman_mat(preds_wc[ui], env["Y_emo"][mv], env["Y_va"][mv]))
            u_align_raw[ui] += sp_r / 14.0
            u_align_pva[ui] += sp_p / 14.0
            oth_wc = zscore((tot_wc - preds_wc[ui]) / 27.0)
            u_isc_wc[ui] += float(np.mean((preds_wc[ui] * oth_wc).mean(0))) / 14.0
            oth_sal = zscore((tot_sal - sal_b[ui]) / 27.0)
            u_isc_sal[ui] += float(np.mean((sal_b[ui] * oth_sal).mean(0))) / 14.0
            oth_dmn = zscore((tot_dmn - dmn_b[ui]) / 27.0)
            u_isc_dmn[ui] += float(np.mean((dmn_b[ui] * oth_dmn).mean(0))) / 14.0

    r_sal, p_sal = pearsonr(u_isc_sal, u_align_pva)
    rho_sal, prho_sal = spearmanr(u_isc_sal, u_align_pva)
    r_dmn, p_dmn = pearsonr(u_isc_dmn, u_align_pva)
    r_wc, p_wc = pearsonr(u_isc_wc, u_align_pva)
    # Leave lowest ISC viewer out
    keep27 = np.arange(len(subs)) != int(np.argmin(u_isc_sal))
    r_sal_27, p_sal_27 = pearsonr(u_isc_sal[keep27], u_align_pva[keep27])
    print(f"[FIG 3 ISC] Viewer Align(pVA) vs Salience BOLD ISC: r={r_sal:+.4f} (P={p_sal:.4f}), rho={rho_sal:+.4f} (P={prho_sal:.4f}), excl-min27 r={r_sal_27:+.4f} (P={p_sal_27:.4f})", flush=True)
    print(f"[FIG 3 ISC] Viewer Align(pVA) vs DMN BOLD ISC={r_dmn:+.4f} (P={p_dmn:.4f}) | Decoded-Traj ISC={r_wc:+.4f} (P={p_wc:.4f})", flush=True)

    # ---- FIG 4: Subcortex (8 bilateral structures, RAW & ctrl VA, alpha=1 & 30) + Long-Axis (aHipp vs pHipp) ----
    # Compute Emo-FilM human W_emo_ctrl for weight correlation
    Xsub_grp_emo = {mv: zscore(np.mean([env["X_s"][(mv, s)].astype(float) for s in subs], axis=0)) for mv in movies}
    gee_ec = np.zeros((13, 13)); ges_ec = np.zeros((13, 15))
    for mv in movies:
        Q = env["Q_lin"][mv]
        Yr = zscore(env["Y_emo"][mv] - Q @ (Q.T @ env["Y_emo"][mv]))
        Xr = zscore(Xsub_grp_emo[mv] - Q @ (Q.T @ Xsub_grp_emo[mv]))
        gee_ec += (Yr.T @ Yr) / len(Yr) / 14.0; ges_ec += (Yr.T @ Xr) / len(Yr) / 14.0
    ev, ec = eigh(gee_ec); W_emo_ctrl = ec @ ((ec.T @ ges_ec) / (np.maximum(ev, 0)[:, None] + 1.0))

    fig4 = {}
    for al_tag, al in [("a1", 1.0), ("a30", 30.0)]:
        W_enc, _, _ = fit_sub_Wenc_narr(env, E_dh, alpha=al)
        Rc = eval_sub_matrix(env, W_enc, use_va_ctrl=True)
        Rr = eval_sub_matrix(env, W_enc, use_va_ctrl=False)
        fig4[al_tag] = {}
        print(f"\n[FIG 4, alpha={al}] Structure | Ctrl u28 (P_u, P_f14) | RAW u28 (P_u, P_f14) | W_corr", flush=True)
        for bname, cols in BILAT_PAIRS:
            ix = [SUB_NAMES.index(c) for c in cols]
            cu = Rc[:, :, ix].mean((1, 2)); cf = Rc[:, :, ix].mean((0, 2))
            ru = Rr[:, :, ix].mean((1, 2)); rf = Rr[:, :, ix].mean((0, 2))
            rw = float(np.corrcoef(W_enc[:, ix].mean(1), W_emo_ctrl[:, ix].mean(1))[0, 1])
            fig4[al_tag][bname] = {
                "ctrl_u28": float(cu.mean()), "ctrl_p_u": float(ttest_1samp(cu, 0).pvalue), "ctrl_p_f14": float(sf_p2(cf)), "ctrl_pos": int((cf > 0).sum()),
                "raw_u28": float(ru.mean()), "raw_p_u": float(ttest_1samp(ru, 0).pvalue), "raw_p_f14": float(sf_p2(rf)), "raw_pos": int((rf > 0).sum()),
                "w_corr": rw,
            }
            print(f"  {bname:12s} | {cu.mean():+.4f} ({fig4[al_tag][bname]['ctrl_p_u']:.1e}, f14={fig4[al_tag][bname]['ctrl_p_f14']:.4f} {fig4[al_tag][bname]['ctrl_pos']:2d}/14) | "
                  f"{ru.mean():+.4f} ({fig4[al_tag][bname]['raw_p_u']:.1e}, f14={fig4[al_tag][bname]['raw_p_f14']:.4f} {fig4[al_tag][bname]['raw_pos']:2d}/14) | {rw:+.3f}", flush=True)

    # Long-axis aHipp vs pHipp (alpha=1 and alpha=30, ctrl & raw)
    # la_narr[gn] columns: [aHipp_bi, pHipp_bi, Head_bi, Body_bi, Tail_bi]
    fig4_la = {}
    for al_tag, al in [("a1", 1.0), ("a30", 30.0)]:
        n_st = len(stories)
        gee = np.zeros((n_st, 13, 13)); ge_la = np.zeros((n_st, 13, 5))
        for gm in prep["groups"]:
            gn = gm["name"]; si = stories.index(gm["story"]); m = gm["mass_within_story"]
            std = E_dh[gn]; Xla = la_narr[gn]; L = min(len(std), len(Xla))
            gee[si] += m * (std[:L].T @ std[:L]) / L
            ge_la[si] += m * (std[:L].T @ Xla[:L]) / L
        ev, ec = eigh(gee.mean(0)); W_la = ec @ ((ec.T @ ge_la.mean(0)) / (np.maximum(ev, 0)[:, None] + al))
        Rc_la = np.zeros((len(subs), 14, 5)); Rr_la = np.zeros((len(subs), 14, 5))
        for mi, mv in enumerate(movies):
            Ps = zscore(env["Y_emo"][mv]) @ W_la
            Q = env["Q_lin"][mv]
            Pp = Ps - Q @ (Q.T @ Ps); Ppn = np.linalg.norm(Pp, axis=0) + 1e-12
            Pr = Ps - Ps.mean(0, keepdims=True); Prn = np.linalg.norm(Pr, axis=0) + 1e-12
            for ui, s in enumerate(subs):
                Xla = la_emo[(mv, s)]
                Xp = Xla - Q @ (Q.T @ Xla)
                Xr = Xla - Xla.mean(0, keepdims=True)
                Rc_la[ui, mi] = (Pp * Xp).sum(0) / (Ppn * (np.linalg.norm(Xp, axis=0) + 1e-12))
                Rr_la[ui, mi] = (Pr * Xr).sum(0) / (Prn * (np.linalg.norm(Xr, axis=0) + 1e-12))
        names_la = ["aHipp_bi", "pHipp_bi", "Head_bi", "Body_bi", "Tail_bi"]
        fig4_la[al_tag] = {}
        for j, nm in enumerate(names_la):
            cu = Rc_la[:, :, j].mean(1); ru = Rr_la[:, :, j].mean(1)
            fig4_la[al_tag][nm] = {
                "ctrl": float(cu.mean()), "ctrl_p": float(ttest_1samp(cu, 0).pvalue),
                "raw": float(ru.mean()), "raw_p": float(ttest_1samp(ru, 0).pvalue),
            }
        # Paired aHipp vs pHipp
        t_c, p_c = ttest_rel(Rc_la[:, :, 0].mean(1), Rc_la[:, :, 1].mean(1))
        t_r, p_r = ttest_rel(Rr_la[:, :, 0].mean(1), Rr_la[:, :, 1].mean(1))
        fig4_la[al_tag]["a_vs_p_ctrl_p"] = float(p_c); fig4_la[al_tag]["a_vs_p_raw_p"] = float(p_r)
        print(f"[FIG 4 LA, alpha={al}] aHipp ctrl={fig4_la[al_tag]['aHipp_bi']['ctrl']:+.4f} (P={fig4_la[al_tag]['aHipp_bi']['ctrl_p']:.1e}) raw={fig4_la[al_tag]['aHipp_bi']['raw']:+.4f} | "
              f"pHipp ctrl={fig4_la[al_tag]['pHipp_bi']['ctrl']:+.4f} (P={fig4_la[al_tag]['pHipp_bi']['ctrl_p']:.1e}) raw={fig4_la[al_tag]['pHipp_bi']['raw']:+.4f} | a>p P_ctrl={p_c:.4f}, P_raw={p_r:.4f}", flush=True)

    return {
        "fig1_dh": f1_dh, "fig1_ctx": f1_cx, "fig1_iso": f1_is,
        "fig2_nets": {k: {kk: vv for kk, vv in v.items() if not kk.endswith("_sub28")} for k, v in fig2.items()},
        "fig3_vel": fig3_vel,
        "fig3_isc": {"r_sal": float(r_sal), "p_sal": float(p_sal), "rho_sal": float(rho_sal), "prho_sal": float(prho_sal), "r_sal_excl_min": float(r_sal_27), "p_sal_excl_min": float(p_sal_27), "r_dmn": float(r_dmn), "p_dmn": float(p_dmn), "r_wc": float(r_wc), "p_wc": float(p_wc)},
        "fig4_sub": fig4,
        "fig4_longaxis": fig4_la,
    }


def main():
    t0 = time.time()
    env = load_brain_env()
    prep = env["prep"]; movies = env["movies"]; subs = env["subs"]

    # Load raw DCT-detrended Emo-FilM cortical BOLD directly from prep["movie_inventory"] row["source"]
    raw_emofilm_c = {}
    for row in prep["movie_inventory"]:
        mv, s, n = row["movie"], row["sub"], row["n_samples"]
        with np.load(row["source"], allow_pickle=False) as z:
            arr_k = "bold" if "bold" in z.files else [k for k in z.files if z[k].ndim == 2][0]
            raw_emofilm_c[(mv, s)] = filt001_dct(zscore(z[arr_k][:n].astype(float))).astype(np.float32)

    # Apply DCT to Y_emo and Y_va
    raw_y_emo = {mv: filt001_dct(env["Y_emo"][mv]) for mv in movies}
    raw_y_va = {mv: filt001_dct(env["Y_va"][mv]) for mv in movies}

    # Load Schaefer 1000 17-network names from cortical_atlas_masks.npz
    v5 = np.load(OUT_MAIN / "results/cortical_atlas_masks.npz", allow_pickle=True)
    parcel_nets = np.array([str(x) for x in v5["parcel_nets"]])
    is_tom = env["masks"]["ToM_Core"]
    is_tpj = env["masks"]["Bilat_TPJ"]
    is_ant_sts = env["masks"]["Ant_STS"]

    # Load long-axis hippocampus (Narratives & Emo-FilM)
    la_narr = {}
    for gm in prep["groups"]:
        gn, st, f0, stp = gm["name"], gm["story"], gm["first_audio_tr"], gm["stop_audio_tr"]
        raw_m = np.load(NARR_LA_CACHE / f"{st}_la.npz", allow_pickle=True)["bold"][:, f0:stp, :].mean(0).astype(float)
        la_narr[gn] = np.column_stack([
            zscore(0.5 * (raw_m[:, 0] + raw_m[:, 2])),
            zscore(0.5 * (raw_m[:, 1] + raw_m[:, 3])),
            zscore(0.5 * (raw_m[:, 4] + raw_m[:, 7])),
            zscore(0.5 * (raw_m[:, 5] + raw_m[:, 8])),
            zscore(0.5 * (raw_m[:, 6] + raw_m[:, 9])),
        ])
    la_emo = {}
    for row in prep["movie_inventory"]:
        mv, s, n = row["movie"], row["sub"], row["n_samples"]
        raw10 = np.load(EMO_LA_CACHE / f"{s}_{mv}.npz", allow_pickle=True)["bold"][:n].astype(float)
        la_emo[(mv, s)] = np.column_stack([
            filt001_fft(zscore(0.5 * (raw10[:, 0] + raw10[:, 2]))),
            filt001_fft(zscore(0.5 * (raw10[:, 1] + raw10[:, 3]))),
            filt001_fft(zscore(0.5 * (raw10[:, 4] + raw10[:, 7]))),
            filt001_fft(zscore(0.5 * (raw10[:, 5] + raw10[:, 8]))),
            filt001_fft(zscore(0.5 * (raw10[:, 6] + raw10[:, 9]))),
        ])

    # Load Narratives L16 word representations
    z16 = np.load(ADV_RES / "llama31_8b_L16_full4096_words.npz", allow_pickle=True)
    V13_ref = z16["V13_L16"].astype(np.float64)
    H_iso = z16["H_uniq_iso_L16"].astype(np.float32)
    delta_words, ctx_words, iso_words = {}, {}, {}
    for gm in prep["groups"]:
        key = f"{gm['story']}_{gm['variant']}"
        if key in delta_words: continue
        hc = z16[f"{key}_hctx_L16"].astype(np.float32)
        hi = H_iso[z16[f"{key}_uidx"].astype(np.int64)]
        ctx_words[key] = hc; iso_words[key] = hi; delta_words[key] = hc - hi

    cm210 = np.load(TRAIN210_DIR / "concept_metrics.npz", allow_pickle=True)
    emos210 = [str(e).lower() for e in cm210["emotions"]]
    perm210 = [emos210.index(e.lower()) for e in EMOTIONS_13]
    V210 = cm210["relative_vectors"][15, perm210, :].astype(np.float64)
    V210 /= np.maximum(np.linalg.norm(V210, axis=1, keepdims=True), 1e-12)

    out = {
        "V13_ref_8sc": eval_full_suite(env, delta_words, ctx_words, iso_words, V13_ref, "V13_ref (8 scenes, 104 passages)", raw_emofilm_c, raw_y_emo, raw_y_va, la_narr, la_emo, parcel_nets, is_tom, is_tpj, is_ant_sts),
        "V210_210sc": eval_full_suite(env, delta_words, ctx_words, iso_words, V210, "V210 (210 scenes, 2,730 passages)", raw_emofilm_c, raw_y_emo, raw_y_va, la_narr, la_emo, parcel_nets, is_tom, is_tpj, is_ant_sts),
        "elapsed_sec": time.time() - t0,
    }
    out_p = ADV_RES / "exp_v210_figs234.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDONE exp_v210_figs234 in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
