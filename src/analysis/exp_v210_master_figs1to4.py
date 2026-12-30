#!/usr/bin/env python3
"""
V210 Master Analysis Script for Figs. 1-4, SI, and Source Data (CPU pipeline).
Uses the exact standardized V210 cache (llama31_8b_base_v210_narratives_13d.npz) produced by
exp_v210_all8models.py, plus full-4096 L16 states for PC orthogonalization & 100-random-subspace nulls.
Saves:
  - exp_v210_master_figs1to4.json   (all verified summary statistics, exact two-sided P-values, tables)
  - exp_v210_master_arrays.npz      (all raw per-film, per-viewer, confusion, turning-point, timeline arrays for plotting & Source_Data.xlsx)
  - exp_v210_searchlight_maps.npz   (1,000-parcel true out-of-sample V210 searchlight cortical maps for 3D brain renders)
"""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "12"

import csv, json, re, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh, qr
from scipy.signal import fftconvolve, find_peaks
from scipy.spatial.distance import cdist
from scipy.stats import gamma, pearsonr, rankdata, spearmanr, t as tdist, ttest_1samp, ttest_rel, wilcoxon

ROOT = Path(os.environ.get("DATA_ROOT", "./data_raw"))
SRC = ROOT / "preprocessed/emofilm_construct"
OUT_MAIN = Path(os.environ.get("OUTPUT_ROOT", "./outputs"))
ADV = OUT_MAIN / "v210"
ADV_RES = ADV / "results"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neuro_utils import (
    CTRL_VA, EMOTIONS_13, SILENT_FILMS, SUB_NAMES, TR_EMO, TR_NARR,
    filt001_fft, fit_ridge_loso, load_brain_env, partial_spearman_mat,
    sf_p2, spearman_mat, spec_metrics, zscore,
)
from neuro_utils import (
    BILAT_PAIRS, TRAIN210_DIR, build_tr_traj_all, eval_sub_matrix, fit_sub_Wenc_narr, fit_wc_W,
)

RECORDS_210 = Path(os.environ.get("SCENARIO_JSONL", "./data/records_210.jsonl"))
RATINGS_CSV = Path(os.environ.get("RATINGS_CSV", "./data_raw/emofilm_ratings/consensus_ratings_wide.csv"))
CENT_PATH = ROOT / "v3/parcel_centroids_mni.npy"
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
    m = np.asarray(m, dtype=float)
    T = m.shape[0]
    dur = T * tr
    n_cos = int(np.floor(2.0 * dur * cutoff))
    t = np.arange(T, dtype=float)
    cols = [np.ones(T)]
    for k in range(1, max(n_cos + 1, 2)):
        cols.append(np.cos(np.pi * (t + 0.5) * k / T))
    Q, _ = np.linalg.qr(np.column_stack(cols), mode="reduced")
    return m - Q @ (Q.T @ m)


def partial_corr_exact(x, y, Z):
    """Exact partial Pearson r & two-sided P with df = n - 2 - k_cov (NO inflated df!)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    Z = np.asarray(Z, float)
    if Z.ndim == 1:
        Z = Z[:, None]
    k_cov = Z.shape[1]
    X = np.column_stack([np.ones(len(x)), Z])
    Q, _ = np.linalg.qr(X, mode="reduced")
    xr = x - Q @ (Q.T @ x)
    yr = y - Q @ (Q.T @ y)
    r = float(np.dot(xr, yr) / (np.linalg.norm(xr) * np.linalg.norm(yr) + 1e-12))
    df = len(x) - 2 - k_cov
    tval = r * np.sqrt(df / max(1.0 - r * r, 1e-12))
    p = float(2.0 * tdist.sf(abs(tval), df))
    rho, prho = spearmanr(xr, yr)
    return r, p, int(df), float(rho), float(prho), xr, yr


def rank_cols(A):
    Ar = np.apply_along_axis(rankdata, 0, A)
    Ar -= Ar.mean(0)
    return Ar / (np.sqrt((Ar ** 2).sum(0)) + 1e-12)


def partial_rank_cols(A, Q):
    Ar = np.apply_along_axis(rankdata, 0, A)
    Ar = Ar - Q @ (Q.T @ Ar)
    return Ar / (np.sqrt((Ar ** 2).sum(0)) + 1e-12)


def main():
    t0 = time.time()
    env = load_brain_env()
    prep = env["prep"]; stories = env["stories"]; movies = env["movies"]; subs = env["subs"]
    gxx = env["gxx"]; gxx_m = gxx.mean(0)
    n_st = len(stories)

    # Load standardized V210 cache for Llama-3.1-8B-Base (L16) AND full-4096 L16 word states
    c_l31 = np.load(ADV_RES / "v210_caches/llama31_8b_base_v210_narratives_13d.npz", allow_pickle=True)
    V210 = c_l31["V13_L16"].astype(np.float64)  # (13, 4096), row-unit normalized

    z16 = np.load(ADV_RES / "llama31_8b_L16_full4096_words.npz", allow_pickle=True)
    H_iso = z16["H_uniq_iso_L16"].astype(np.float32)
    delta_words, ctx_words, iso_words = {}, {}, {}
    w_dh, w_cx, w_is = {}, {}, {}
    for gm in prep["groups"]:
        key = f"{gm['story']}_{gm['variant']}"
        if key in delta_words:
            continue
        hc = z16[f"{key}_hctx_L16"].astype(np.float32)
        hi = H_iso[z16[f"{key}_uidx"].astype(np.int64)]
        ctx_words[key] = hc; iso_words[key] = hi; delta_words[key] = hc - hi
        w_dh[key] = c_l31[f"diff_L16_{key}"].astype(np.float64)
        w_cx[key] = c_l31[f"ctx_L16_{key}"].astype(np.float64)
        w_is[key] = c_l31[f"iso_L16_{key}"].astype(np.float64)

    E_dh = build_tr_traj_all(env, w_dh)
    E_cx = build_tr_traj_all(env, w_cx)
    E_is = build_tr_traj_all(env, w_is)

    # Load raw 1 Hz ratings + DCT-detrended Emo-FilM BOLD (for Fig 1 CPM + Fig 3 DCT controls)
    df_r = pd.read_csv(RATINGS_CSV)
    t_e = np.arange(0., 32., 1.0); hrf_e = gamma.pdf(t_e, 6) - gamma.pdf(t_e, 16) / 6.0; hrf_e /= hrf_e.sum()
    ALL_META = {"movie", "time"}
    ALL_CPM_COLS = [c for c in df_r.columns if c not in ALL_META]
    NON_DISC_CPM = [c for c in ALL_CPM_COLS if c not in set(EMOTIONS_13)]
    NON_VA_CPM = [c for c in ALL_CPM_COLS if c not in set(CTRL_VA)]
    PURE_APPRAISAL_CPM = [c for c in ALL_CPM_COLS if c not in set(EMOTIONS_13) and c not in set(CTRL_VA)]
    print(f"CPM columns: total={len(ALL_CPM_COLS)}, non_disc={len(NON_DISC_CPM)}, non_va={len(NON_VA_CPM)}, pure_appraisal={len(PURE_APPRAISAL_CPM)}", flush=True)

    Y_raw_1hz = {}; Y_cpm_55 = {}; Y_emo_dct = {}; Y_va_dct = {}; n_tr_map = {}
    for mv in movies:
        sd = df_r[df_r["movie"] == mv].sort_values("time")
        t1 = sd["time"].to_numpy(float)
        n_tr = next(r["n_samples"] for r in prep["movie_inventory"] if r["movie"] == mv)
        n_tr_map[mv] = n_tr
        raw_13 = sd[EMOTIONS_13].to_numpy(float)
        raw_va = sd[CTRL_VA].to_numpy(float)
        Y_raw_1hz[mv] = (t1, raw_13)
        # HRF-convolved 1Hz -> TR grid -> DCT (true non-FFT ratings!)
        c13 = fftconvolve(raw_13, hrf_e[:, None], mode="full", axes=0)[:len(sd)]
        cva = fftconvolve(raw_va, hrf_e[:, None], mode="full", axes=0)[:len(sd)]
        Y_emo_dct[mv] = filt001_dct(np.column_stack([np.interp(np.arange(n_tr) * TR_EMO, t1, c13[:, k]) for k in range(13)]))
        Y_va_dct[mv] = filt001_dct(np.column_stack([np.interp(np.arange(n_tr) * TR_EMO, t1, cva[:, k]) for k in range(5)]))
        # All 55 CPM items (HRF-convolved -> TR grid -> FFT matching main Emo-FilM BOLD)
        raw_all = sd[ALL_CPM_COLS].to_numpy(float)
        call = fftconvolve(raw_all, hrf_e[:, None], mode="full", axes=0)[:len(sd)]
        Y_cpm_55[mv] = filt001_fft(np.column_stack([np.interp(np.arange(n_tr) * TR_EMO, t1, call[:, k]) for k in range(len(ALL_CPM_COLS))]))

    X_c_dct = {}
    for row in prep["movie_inventory"]:
        mv, s, n = row["movie"], row["sub"], row["n_samples"]
        with np.load(row["source"], allow_pickle=False) as z:
            ak = "bold" if "bold" in z.files else [k for k in z.files if z[k].ndim == 2][0]
            X_c_dct[(mv, s)] = filt001_dct(zscore(z[ak][:n].astype(float))).astype(np.float32)

    # Precompute brain eigendecomposition ONCE for fast ridge fits
    full_ev, full_ec = eigh(gxx_m, check_finite=False); full_ev = np.maximum(full_ev, 0.0)
    folds = []
    for si in range(n_st):
        ev, ec = eigh(np.mean(np.delete(gxx, si, axis=0), axis=0), check_finite=False)
        folds.append((np.maximum(ev, 0.0), ec))
    ALPHAS = np.asarray([0.001, 0.01, 0.1, 1.0, 10.0, 100.0])

    def fit_wc_fast(E_grp):
        cross = np.zeros((n_st, 1000, 13)); tcov = np.zeros((n_st, 13, 13))
        for gm in prep["groups"]:
            gn = gm["name"]; si = stories.index(gm["story"]); m = gm["mass_within_story"]
            std = E_grp[gn]; Xs = env["group_xsum"][gn]; L = min(len(std), len(Xs))
            cross[si] += (Xs[:L].T @ std[:L]) / L
            tcov[si] += m * (std[:L].T @ std[:L]) / L
        losses = np.zeros((n_st, len(ALPHAS)))
        for i in range(n_st):
            ev, ec = folds[i]
            pt_tr = ec.T @ np.mean(np.delete(cross, i, axis=0), axis=0)
            pt_te = ec.T @ cross[i]
            w = pt_tr[:, None, :] / (ev[:, None, None] + ALPHAS[None, :, None])
            cp = (gxx[i] @ w.reshape(1000, -1)).reshape(w.shape)
            losses[i] = (np.trace(tcov[i]) - 2 * np.sum(w * pt_te[:, None, :], axis=(0, 2)) + np.sum(w * cp, axis=(0, 2))) / 13.0
        al = float(ALPHAS[int(np.argmin(losses.mean(0)))])
        W = full_ec @ ((full_ec.T @ cross.mean(0)) / (full_ev[:, None] + al))
        return W, al, cross, tcov

    # =========================================================================
    # SECTION 1: FIG. 1 & TABLE 1 & ALL SENSITIVITY CONTROLS (V210)
    # =========================================================================
    print("\n=== [1] FIG. 1 & TABLE 1 & SENSITIVITY CONTROLS (V210) ===", flush=True)
    W_dh, al_dh, cross_dh, tcov_dh = fit_wc_fast(E_dh)
    W_cx, al_cx, _, _ = fit_wc_fast(E_cx)
    W_is, al_is, _, _ = fit_wc_fast(E_is)

    def eval_wc(W):
        sp14, pva14, wn14, wnp14, nl20_pva14, nl20_wn14 = [], [], [], [], [], []
        Mr_list, Mp_list = [], []
        G_by_mv = {}
        for mv in movies:
            gp = np.mean([zscore(env["X_c"][(mv, s)] @ W) for s in subs], axis=0)
            G_by_mv[mv] = gp
            Mr = spearman_mat(gp, env["Y_emo"][mv])
            Mp = partial_spearman_mat(gp, env["Y_emo"][mv], env["Y_va"][mv])
            Mr_list.append(Mr); Mp_list.append(Mp)
            _, sp, wn = spec_metrics(Mr)
            _, pv, wnp = spec_metrics(Mp)
            C5 = zscore(env["Y_va"][mv])
            C20 = np.column_stack([C5] + [C5[:, i] * C5[:, j] for i in range(5) for j in range(i, 5)])
            _, pnl, wnnl = spec_metrics(partial_spearman_mat(gp, env["Y_emo"][mv], C20))
            sp14.append(sp); pva14.append(pv); wn14.append(wn); wnp14.append(wnp)
            nl20_pva14.append(pnl); nl20_wn14.append(wnnl)
        return {
            "spec": float(np.mean(sp14)), "spec_p2": sf_p2_any(sp14), "spec_14": sp14,
            "pva": float(np.mean(pva14)), "pva_p2": sf_p2_any(pva14), "pva_14": pva14,
            "wneg": float(np.mean(wn14)), "wneg_p2": sf_p2_any(wn14), "wneg_14": wn14,
            "wneg_pva": float(np.mean(wnp14)), "wneg_pva_p2": sf_p2_any(wnp14), "wneg_pva_14": wnp14,
            "nl20_pva": float(np.mean(nl20_pva14)), "nl20_pva_p2": sf_p2_any(nl20_pva14),
            "nl20_wneg": float(np.mean(nl20_wn14)), "nl20_wneg_p2": sf_p2_any(nl20_wn14),
            "Mr_14": np.stack(Mr_list), "Mp_14": np.stack(Mp_list), "G_by_mv": G_by_mv,
        }

    f1_dh = eval_wc(W_dh); f1_cx = eval_wc(W_cx); f1_is = eval_wc(W_is)
    # Leave out To Claire From Sonny (n=13)
    idx_nc = [i for i, m in enumerate(movies) if m != "ToClaireFromSonny"]
    no_claire = {
        "spec": float(np.mean([f1_dh["spec_14"][i] for i in idx_nc])), "spec_p2": sf_p2_any([f1_dh["spec_14"][i] for i in idx_nc]),
        "pva": float(np.mean([f1_dh["pva_14"][i] for i in idx_nc])), "pva_p2": sf_p2_any([f1_dh["pva_14"][i] for i in idx_nc]),
        "wneg": float(np.mean([f1_dh["wneg_14"][i] for i in idx_nc])), "wneg_p2": sf_p2_any([f1_dh["wneg_14"][i] for i in idx_nc]),
    }
    # Paired dh vs iso
    paired_dh_iso = {
        "spec_diff": f1_dh["spec"] - f1_is["spec"], "spec_p2": sf_p2_any(np.array(f1_dh["spec_14"]) - np.array(f1_is["spec_14"])),
        "pva_diff": f1_dh["pva"] - f1_is["pva"], "pva_p2": sf_p2_any(np.array(f1_dh["pva_14"]) - np.array(f1_is["pva_14"])),
        "wneg_diff": f1_dh["wneg"] - f1_is["wneg"], "wneg_p2": sf_p2_any(np.array(f1_dh["wneg_14"]) - np.array(f1_is["wneg_14"])),
    }
    print(f"  V210 dh: spec={f1_dh['spec']:+.4f}(P={f1_dh['spec_p2']:.4f}) pva={f1_dh['pva']:+.4f}(P={f1_dh['pva_p2']:.4f}) wneg={f1_dh['wneg']:+.4f}(P={f1_dh['wneg_p2']:.4f}) wneg_pva={f1_dh['wneg_pva']:+.4f}(P={f1_dh['wneg_pva_p2']:.4f}) nl20={f1_dh['nl20_pva']:+.4f}", flush=True)
    print(f"  dh vs iso: spec P={paired_dh_iso['spec_p2']:.4f}, pva P={paired_dh_iso['pva_p2']:.4f}, wneg P={paired_dh_iso['wneg_p2']:.4f}", flush=True)

    # Table 1 per-emotion stats + human rating VA R^2 + within-clusters
    va_r2 = {}
    for ei, emo in enumerate(EMOTIONS_13):
        r2s = []
        for mv in movies:
            y = zscore(env["Y_emo"][mv][:, ei])
            Q = env["Q_lin"][mv]
            yhat = Q @ (Q.T @ y)
            r2s.append(float(np.var(yhat) / max(np.var(y), 1e-12)))
        va_r2[emo] = float(np.mean(r2s))

    table1_emo = {}
    for ei, emo in enumerate(EMOTIONS_13):
        d14 = f1_dh["Mp_14"][:, ei, ei]
        o14 = (f1_dh["Mp_14"][:, ei, :].sum(1) - d14) / 12.0
        r_d14 = f1_dh["Mr_14"][:, ei, ei]
        r_o14 = (f1_dh["Mr_14"][:, ei, :].sum(1) - r_d14) / 12.0
        table1_emo[emo] = {
            "raw_diag": float(r_d14.mean()), "raw_spec": float((r_d14 - r_o14).mean()),
            "pva_diag": float(d14.mean()), "pva_diag_p2": sf_p2_any(d14),
            "pva_row_spec": float((d14 - o14).mean()), "pva_row_spec_p2": sf_p2_any(d14 - o14),
            "va_r2": va_r2[emo],
        }
    clusters = {}
    cl_defs = {
        "threat3": ["Anger", "Fear", "Disgust"],
        "threat4": ["Anger", "Fear", "Disgust", "Surprise"],
        "neg6": ["Anger", "Anxiety", "Fear", "Guilt", "Disgust", "Sad"],
        "pos6": ["Regard", "Satisfaction", "WarmHeartedness", "Happiness", "Pride", "Love"],
    }
    for cn, elist in cl_defs.items():
        ix = [EMOTIONS_13.index(e) for e in elist]; k = len(ix)
        rv = [np.diag(f1_dh["Mr_14"][i][np.ix_(ix, ix)]).mean() - (f1_dh["Mr_14"][i][np.ix_(ix, ix)].sum() - np.diag(f1_dh["Mr_14"][i][np.ix_(ix, ix)]).sum()) / (k * (k - 1)) for i in range(14)]
        pv = [np.diag(f1_dh["Mp_14"][i][np.ix_(ix, ix)]).mean() - (f1_dh["Mp_14"][i][np.ix_(ix, ix)].sum() - np.diag(f1_dh["Mp_14"][i][np.ix_(ix, ix)]).sum()) / (k * (k - 1)) for i in range(14)]
        clusters[cn] = {"raw": float(np.mean(rv)), "raw_p2": sf_p2_any(rv), "pva": float(np.mean(pv)), "pva_p2": sf_p2_any(pv)}
    print("  Clusters:", {k: (round(v["raw"], 4), round(v["pva"], 4), round(v["pva_p2"], 4)) for k, v in clusters.items()}, flush=True)

    # SVD Rank Sweep (k = 1, 2, 3, 4, 6, 8, 13) under BOTH linear 5-VA and 20-term nonlinear VA
    U_w, S_w, Vt_w = np.linalg.svd(W_dh, full_matrices=False)
    svd_sweep = {}
    wn_by_k = {}
    for rk in [1, 2, 3, 4, 6, 8, 13]:
        Wk = (U_w[:, :rk] * S_w[:rk]) @ Vt_w[:rk, :]
        sp14, pv14, wn14, nl_pv14, nl_wn14 = [], [], [], [], []
        for mv in movies:
            gp = np.mean([zscore(env["X_c"][(mv, s)] @ Wk) for s in subs], axis=0)
            _, sp, wn = spec_metrics(spearman_mat(gp, env["Y_emo"][mv]))
            _, pv, _ = spec_metrics(partial_spearman_mat(gp, env["Y_emo"][mv], env["Y_va"][mv]))
            C5 = zscore(env["Y_va"][mv])
            C20 = np.column_stack([C5] + [C5[:, i] * C5[:, j] for i in range(5) for j in range(i, 5)])
            _, pnl, wnnl = spec_metrics(partial_spearman_mat(gp, env["Y_emo"][mv], C20))
            sp14.append(sp); pv14.append(pv); wn14.append(wn); nl_pv14.append(pnl); nl_wn14.append(wnnl)
        wn_by_k[rk] = np.array(wn14)
        svd_sweep[f"k{rk}"] = {
            "spec": float(np.mean(sp14)), "spec_p2": sf_p2_any(sp14),
            "pva": float(np.mean(pv14)), "pva_p2": sf_p2_any(pv14),
            "wneg": float(np.mean(wn14)), "wneg_p2": sf_p2_any(wn14),
            "nl20_pva": float(np.mean(nl_pv14)), "nl20_pva_p2": sf_p2_any(nl_pv14),
            "nl20_wneg": float(np.mean(nl_wn14)), "nl20_wneg_p2": sf_p2_any(nl_wn14),
        }
    svd_k4_vs_k2_p2 = sf_p2_any(wn_by_k[4] - wn_by_k[2])
    svd_k6_vs_k2_p2 = sf_p2_any(wn_by_k[6] - wn_by_k[2])
    print(f"  SVD wneg: k1={svd_sweep['k1']['wneg']:+.4f}, k2={svd_sweep['k2']['wneg']:+.4f}, k4={svd_sweep['k4']['wneg']:+.4f}(vs k2 P={svd_k4_vs_k2_p2:.4f}), k6={svd_sweep['k6']['wneg']:+.4f}(vs k2 P={svd_k6_vs_k2_p2:.4f}), k13={svd_sweep['k13']['wneg']:+.4f}", flush=True)

    # Zero-keyword sensitivity INSIDE the 210-scene corpus (2,730 passages)
    recs210 = [json.loads(l) for l in RECORDS_210.read_text(encoding="utf-8").splitlines() if l.strip()]
    kw_patterns = [
        r"\banger\b", r"\bangry\b", r"\banxiety\b", r"\banxious\b", r"\bfear\w*\b", r"\bafraid\b",
        r"\bsurpris\w*\b", r"\bguilt\w*\b", r"\bdisgust\w*\b", r"\bsad\w*\b", r"\bregard\w*\b",
        r"\bsatisf\w*\b", r"\bwarm[- ]?heart\w*\b", r"\bhapp\w*\b", r"\bpride\b", r"\bproud\b", r"\blove\w*\b",
    ]
    kw_re = re.compile("|".join(kw_patterns), re.IGNORECASE)
    kw_flags = np.array([bool(kw_re.search(r["text"])) for r in recs210])
    # Rebuild V210_nokw from s210_l16 excluding ALL passages matching ANY explicit emotion keyword!
    cm210 = np.load(TRAIN210_DIR / "concept_metrics.npz", allow_pickle=True)
    emos210 = [str(e).lower() for e in cm210["emotions"]]
    perm210 = [emos210.index(e.lower()) for e in EMOTIONS_13]
    s210 = np.load(TRAIN210_DIR / "sentence_mean_states.npy", mmap_mode="r")
    s210_l16 = np.asarray(s210[:, 15, :], dtype=np.float64)  # (2730, 4096) in recs210 order!
    emo_to_idx = {e.lower(): i for i, e in enumerate(EMOTIONS_13)}
    g_map = defaultdict(list)
    for i, r in enumerate(recs210):
        g_map[r["group_id"]].append((i, emo_to_idx[r["emotion"].lower()], kw_flags[i]))
    V_nokw = np.zeros((13, 4096)); cnt_nk = np.zeros(13)
    for gid, items in g_map.items():
        ok_i = [i for i, _, kf in items if not kf]
        if len(ok_i) < 3:
            continue
        mu = s210_l16[ok_i].mean(0)
        for i, ei, kf in items:
            if not kf:
                V_nokw[ei] += (s210_l16[i] - mu); cnt_nk[ei] += 1
    V_nokw /= np.maximum(cnt_nk[:, None], 1.0)
    V_nokw /= np.maximum(np.linalg.norm(V_nokw, axis=1, keepdims=True), 1e-12)
    W_nk, _, _, _ = fit_wc_fast(build_tr_traj_all(env, {k: delta_words[k] @ V_nokw.T for k in delta_words}))
    f1_nokw = eval_wc(W_nk)
    print(f"  V210_nokw ({int((~kw_flags).sum())}/2730 zero-keyword passages): spec={f1_nokw['spec']:+.4f}(P={f1_nokw['spec_p2']:.4f}) pva={f1_nokw['pva']:+.4f}(P={f1_nokw['pva_p2']:.4f}) wneg={f1_nokw['wneg']:+.4f}(P={f1_nokw['wneg_p2']:.4f})", flush=True)

    # Unsupervised PC13 & PC50 orthogonalization + 100 random 13D orthonormal subspaces
    cov_d = np.zeros((4096, 4096), dtype=np.float64)
    st_w = {}
    for gm in prep["groups"]:
        k = f"{gm['story']}_{gm['variant']}"
        st_w[k] = st_w.get(k, 0.0) + gm["mass_within_story"] / 9.0
    for k, wt in st_w.items():
        D = delta_words[k].astype(np.float64); D = D - D.mean(0, keepdims=True)
        cov_d += wt * (D.T @ D) / len(D)
    _, U_d = eigh(cov_d)
    PC13 = U_d[:, -13:][:, ::-1].T
    PC50 = U_d[:, -50:][:, ::-1].T
    r2_pc13 = float(np.mean(np.sum((V210 @ PC13.T) ** 2, axis=1)))
    r2_pc50 = float(np.mean(np.sum((V210 @ PC50.T) ** 2, axis=1)))
    W_o13, _, _, _ = fit_wc_fast(build_tr_traj_all(env, {k: (delta_words[k] - (delta_words[k] @ PC13.T) @ PC13) @ V210.T for k in delta_words}))
    W_o50, _, _, _ = fit_wc_fast(build_tr_traj_all(env, {k: (delta_words[k] - (delta_words[k] @ PC50.T) @ PC50) @ V210.T for k in delta_words}))
    f1_o13 = eval_wc(W_o13); f1_o50 = eval_wc(W_o50)
    print(f"  V210 var in PC13={r2_pc13:.4f}, PC50={r2_pc50:.4f} | orth(PC13): pva={f1_o13['pva']:+.4f}(P={f1_o13['pva_p2']:.4f}) wneg={f1_o13['wneg']:+.4f}(P={f1_o13['wneg_p2']:.4f}) | orth(PC50): pva={f1_o50['pva']:+.4f}(P={f1_o50['pva_p2']:.4f})", flush=True)

    # 100 random 13D orthonormal subspaces zero-shot null
    rng = np.random.default_rng(2026)
    rand100_pva, rand100_wneg, rand100_spec = [], [], []
    for _ in range(100):
        Qr, _ = qr(rng.standard_normal((4096, 13)), mode="economic")
        Wr, _, _, _ = fit_wc_fast(build_tr_traj_all(env, {k: delta_words[k] @ Qr for k in delta_words}))
        sp_r, pv_r, wn_r = [], [], []
        for mv in movies:
            gp = np.mean([zscore(env["X_c"][(mv, s)] @ Wr) for s in subs], axis=0)
            _, sp, wn = spec_metrics(spearman_mat(gp, env["Y_emo"][mv]))
            _, pv, _ = spec_metrics(partial_spearman_mat(gp, env["Y_emo"][mv], env["Y_va"][mv]))
            sp_r.append(sp); pv_r.append(pv); wn_r.append(wn)
        rand100_spec.append(float(np.mean(sp_r))); rand100_pva.append(float(np.mean(pv_r))); rand100_wneg.append(float(np.mean(wn_r)))
    p_emp_pva = float((1 + sum(x >= f1_dh["pva"] for x in rand100_pva)) / 101.0)
    p_emp_wneg = float((1 + sum(x >= f1_dh["wneg"] for x in rand100_wneg)) / 101.0)
    print(f"  100 random 13D subspaces: pva mean={np.mean(rand100_pva):+.4f} max={np.max(rand100_pva):+.4f} (emp P={p_emp_pva:.4f}) | wneg mean={np.mean(rand100_wneg):+.4f} max={np.max(rand100_wneg):+.4f} (emp P={p_emp_wneg:.4f})", flush=True)

    # 50-item / 37-pure-appraisal CPM LOMO encoding from decoded cortical 13D trajectories (beyond 5 VA!)
    G_dh = f1_dh["G_by_mv"]
    cpm_idx_pure = [ALL_CPM_COLS.index(c) for c in PURE_APPRAISAL_CPM]
    cpm_idx_nonva = [ALL_CPM_COLS.index(c) for c in NON_VA_CPM]
    cpm_r_pure = np.zeros((14, len(cpm_idx_pure)))
    cpm_r_nonva = np.zeros((14, len(cpm_idx_nonva)))
    for mi, mv_te in enumerate(movies):
        tr = [m for m in movies if m != mv_te]
        gxx_f = np.mean([(G_dh[m].T @ G_dh[m]) / len(G_dh[m]) for m in tr], axis=0)
        gxy_f = np.mean([(G_dh[m].T @ zscore(Y_cpm_55[m])) / len(G_dh[m]) for m in tr], axis=0)
        ev_c, ec_c = eigh(gxx_f); B_c = ec_c @ ((ec_c.T @ gxy_f) / (np.maximum(ev_c, 0)[:, None] + 1.0))
        P_cpm = G_dh[mv_te] @ B_c
        Q = env["Q_lin"][mv_te]
        Pp = P_cpm - Q @ (Q.T @ P_cpm)
        Yp = Y_cpm_55[mv_te] - Q @ (Q.T @ Y_cpm_55[mv_te])
        # Spearman partial correlation per CPM item
        for j, ci in enumerate(cpm_idx_pure):
            cpm_r_pure[mi, j] = float(spearmanr(Pp[:, ci], Yp[:, ci])[0])
        for j, ci in enumerate(cpm_idx_nonva):
            cpm_r_nonva[mi, j] = float(spearmanr(Pp[:, ci], Yp[:, ci])[0])
    cpm_pure_14 = cpm_r_pure.mean(1); cpm_nonva_14 = cpm_r_nonva.mean(1)
    cpm_per_item = {PURE_APPRAISAL_CPM[j]: float(cpm_r_pure[:, j].mean()) for j in range(len(PURE_APPRAISAL_CPM))}
    print(f"  CPM encoding (beyond 5 VA): 37 non-discrete/non-VA items rho={cpm_pure_14.mean():+.4f} (P={sf_p2_any(cpm_pure_14):.4f}) | 50 non-VA items rho={cpm_nonva_14.mean():+.4f} (P={sf_p2_any(cpm_nonva_14):.4f})", flush=True)

    # =========================================================================
    # SECTION 2: FIG. 2 — 1,000-PARCEL SEARCHLIGHT + 8 NETWORKS + 18-PARCEL MATCHED
    # =========================================================================
    print("\n=== [2] FIG. 2: V210 1,000-PARCEL SEARCHLIGHT + NETWORKS ===", flush=True)
    v5 = np.load(OUT_MAIN / "results/cortical_atlas_masks.npz", allow_pickle=True)
    parcel_nets = np.array([str(x) for x in v5["parcel_nets"]])
    cent = np.load(CENT_PATH)
    K_SL = 15
    neighbors = np.zeros((1000, K_SL), dtype=int)
    for hs, he in [(0, 500), (500, 1000)]:
        D = cdist(cent[hs:he], cent[hs:he])
        for i in range(500):
            neighbors[hs + i] = hs + np.argsort(D[i])[:K_SL]
    cross_m = cross_dh.mean(0)
    W_local = np.zeros((1000, K_SL, 13), dtype=np.float32)
    for p in range(1000):
        idx = neighbors[p]
        ev, ec = eigh(gxx_m[np.ix_(idx, idx)], check_finite=False)
        W_local[p] = (ec @ ((ec.T @ cross_m[idx]) / (np.maximum(ev, 0)[:, None] + 0.1))).astype(np.float32)

    X_cort_grp = {mv: np.mean([env["X_c"][(mv, s)].astype(float) for s in subs], axis=0) for mv in movies}
    Y_rank = {}; Y_prank = {}; Q_va_r = {}
    for mv in movies:
        Y_rank[mv] = rank_cols(env["Y_emo"][mv])
        Cr = np.apply_along_axis(rankdata, 0, env["Y_va"][mv])
        Q_r, _ = np.linalg.qr(np.column_stack([np.ones(len(Cr)), Cr]), mode="reduced")
        Q_va_r[mv] = Q_r
        Y_prank[mv] = partial_rank_cols(env["Y_emo"][mv], Q_r)

    OFF = ~np.eye(13, dtype=bool)
    sl_all14_spec = np.zeros(1000); sl_all14_pva = np.zeros(1000)
    sl_av12_pva = np.zeros(1000); sl_sil2_pva = np.zeros(1000)
    for p in range(1000):
        idx = neighbors[p]; Wp = W_local[p]
        s_all, p_all, p_av, p_sil = [], [], [], []
        for mv in movies:
            pred = X_cort_grp[mv][:, idx] @ Wp
            Mr = rank_cols(pred).T @ Y_rank[mv]
            Mp = partial_rank_cols(pred, Q_va_r[mv]).T @ Y_prank[mv]
            sp = float(np.diag(Mr).mean() - Mr[OFF].mean())
            pv = float(np.diag(Mp).mean() - Mp[OFF].mean())
            s_all.append(sp); p_all.append(pv)
            (p_sil if mv in SILENT_FILMS else p_av).append(pv)
        sl_all14_spec[p] = np.mean(s_all); sl_all14_pva[p] = np.mean(p_all)
        sl_av12_pva[p] = np.mean(p_av); sl_sil2_pva[p] = np.mean(p_sil)
    print(f"  Searchlight (1000 parcels) max: av12_pva={sl_av12_pva.max():+.4f}, sil2_pva={sl_sil2_pva.max():+.4f}, all14_pva={sl_all14_pva.max():+.4f}", flush=True)

    # 8 Networks + Post_TPJ + 18-parcel matched controls
    net_masks = {
        "ToM_Core": env["masks"]["ToM_Core"],
        "Bilat_TPJ": env["masks"]["Bilat_TPJ"],
        "Ant_STS": env["masks"]["Ant_STS"],
        "Post_TPJ": env["masks"]["Post_TPJ"],
        "DMN": np.isin(parcel_nets, ["DefaultA", "DefaultB", "DefaultC"]),
        "Control": np.isin(parcel_nets, ["ContA", "ContB", "ContC"]),
        "Salience": np.isin(parcel_nets, ["SalVentAttnA", "SalVentAttnB"]),
        "Visual": np.isin(parcel_nets, ["VisCent", "VisPeri"]),
        "SomMotB": np.isin(parcel_nets, ["SomMotB"]),
        "TempPar_all": np.isin(parcel_nets, ["TempPar"]),
    }
    # Build 18-parcel matched ToM_Core (18 closest to Saxe/bilateral TPJ/mPFC/PCC? Use top-18 Narratives-internal or random-seed matched? Better: use exact 18-parcel Bilat_TPJ=18, Ant_STS=20, Post_TPJ=18!)
    print("  Parcel counts:", {k: int(v.sum()) for k, v in net_masks.items()}, flush=True)

    fig2_res = {}; fig2_sub28 = {}
    av_idx = [i for i, m in enumerate(movies) if m not in SILENT_FILMS]
    sil_idx = [i for i, m in enumerate(movies) if m in SILENT_FILMS]
    bbb_i = movies.index("BigBuckBunny"); atr_i = movies.index("AfterTheRain")

    for rname, rm in net_masks.items():
        W_r, _ = fit_ridge_loso(gxx[:, rm][:, :, rm], cross_dh[:, rm, :], tcov_dh)
        mat = np.zeros((len(subs), 14))
        for ui, s in enumerate(subs):
            for mi, mv in enumerate(movies):
                pred = zscore(env["X_c"][(mv, s)][:, rm] @ W_r)
                _, pv, _ = spec_metrics(partial_spearman_mat(pred, env["Y_emo"][mv], env["Y_va"][mv]))
                mat[ui, mi] = pv
        u_all = mat.mean(1); u_av = mat[:, av_idx].mean(1); u_sil = mat[:, sil_idx].mean(1)
        u_bbb = mat[:, bbb_i]; u_atr = mat[:, atr_i]
        fig2_sub28[rname] = {"all14": u_all, "av12": u_av, "sil2": u_sil, "bbb": u_bbb, "atr": u_atr}
        fig2_res[rname] = {
            "n_parcels": int(rm.sum()),
            "all14": float(u_all.mean()), "all14_sem": float(u_all.std(ddof=1)/np.sqrt(28)), "all14_p": float(ttest_1samp(u_all, 0).pvalue),
            "av12": float(u_av.mean()), "av12_sem": float(u_av.std(ddof=1)/np.sqrt(28)), "av12_p": float(ttest_1samp(u_av, 0).pvalue),
            "sil2": float(u_sil.mean()), "sil2_sem": float(u_sil.std(ddof=1)/np.sqrt(28)), "sil2_p": float(ttest_1samp(u_sil, 0).pvalue),
            "bbb": float(u_bbb.mean()), "bbb_sem": float(u_bbb.std(ddof=1)/np.sqrt(28)), "bbb_p": float(ttest_1samp(u_bbb, 0).pvalue),
            "atr": float(u_atr.mean()), "atr_sem": float(u_atr.std(ddof=1)/np.sqrt(28)), "atr_p": float(ttest_1samp(u_atr, 0).pvalue),
            "av12_minus_sil2_p": float(ttest_rel(u_av, u_sil).pvalue),
        }
    fig2_paired = {}
    for a in ["ToM_Core", "Bilat_TPJ", "Post_TPJ", "DMN", "Control"]:
        fig2_paired[f"{a}_vs_Ant_STS"] = {}
        for tag in ["sil2", "bbb", "atr"]:
            tv, pv = ttest_rel(fig2_sub28[a][tag], fig2_sub28["Ant_STS"][tag])
            fig2_paired[f"{a}_vs_Ant_STS"][tag] = {"diff": float(np.mean(fig2_sub28[a][tag] - fig2_sub28["Ant_STS"][tag])), "t": float(tv), "p": float(pv)}
    # Interaction: (ToM_Core - Ant_STS) on Sil2 vs AV12
    int_tom = (fig2_sub28["ToM_Core"]["sil2"] - fig2_sub28["Ant_STS"]["sil2"]) - (fig2_sub28["ToM_Core"]["av12"] - fig2_sub28["Ant_STS"]["av12"])
    int_tpj = (fig2_sub28["Bilat_TPJ"]["sil2"] - fig2_sub28["Ant_STS"]["sil2"]) - (fig2_sub28["Bilat_TPJ"]["av12"] - fig2_sub28["Ant_STS"]["av12"])
    fig2_paired["interaction_ToM_STS_sil_vs_av"] = {"diff": float(int_tom.mean()), "t": float(ttest_1samp(int_tom, 0).statistic), "p": float(ttest_1samp(int_tom, 0).pvalue)}
    fig2_paired["interaction_TPJ_STS_sil_vs_av"] = {"diff": float(int_tpj.mean()), "t": float(ttest_1samp(int_tpj, 0).statistic), "p": float(ttest_1samp(int_tpj, 0).pvalue)}
    print(f"  Network x Modality Interaction: ToM-STS t={fig2_paired['interaction_ToM_STS_sil_vs_av']['t']:.2f} (P={fig2_paired['interaction_ToM_STS_sil_vs_av']['p']:.2e}) | TPJ-STS t={fig2_paired['interaction_TPJ_STS_sil_vs_av']['t']:.2f} (P={fig2_paired['interaction_TPJ_STS_sil_vs_av']['p']:.2e})", flush=True)

    # =========================================================================
    # SECTION 3: FIG. 3 — DYNAMICS (dE/dt FFT & DCT), EVENT-LOCKED, LAG, VIEWER SYNC
    # =========================================================================
    print("\n=== [3] FIG. 3: V210 DYNAMICS, TURNING POINTS & VIEWER SYNC ===", flush=True)
    W_dyn = {}
    for nm in ["Control", "DMN", "ToM_Core", "Salience", "Bilat_TPJ", "Ant_STS", "Visual"]:
        pidx = np.where(net_masks[nm])[0]
        ev_d, ec_d = eigh(gxx_m[np.ix_(pidx, pidx)], check_finite=False)
        W_dyn[nm] = (pidx, ec_d @ ((ec_d.T @ cross_m[pidx]) / (np.maximum(ev_d, 0)[:, None] + 1.0)))

    # 3a. Directed dE/dt across lags 1, 2, 4, 6 TRs (FFT & DCT)
    fig3_vel = {"FFT": {}, "DCT": {}}
    fig3_vel_14 = {}
    for mode_tag, X_src, Ye_src, Yv_src in [("FFT", env["X_c"], env["Y_emo"], env["Y_va"]), ("DCT", X_c_dct, Y_emo_dct, Y_va_dct)]:
        for nm in ["Control", "DMN", "ToM_Core", "Salience", "Bilat_TPJ", "Ant_STS", "Visual"]:
            pidx, Wd = W_dyn[nm]
            fig3_vel[mode_tag][nm] = {}
            for dt in [1, 2, 4, 6]:
                vals = []
                for mv in movies:
                    gp = np.mean([zscore(X_src[(mv, s)][:, pidx].astype(float) @ Wd) for s in subs], axis=0)
                    pz = zscore(gp); yz = zscore(Ye_src[mv]); vz = zscore(Yv_src[mv])
                    _, pv, _ = spec_metrics(partial_spearman_mat(pz[dt:] - pz[:-dt], yz[dt:] - yz[:-dt], vz[dt:] - vz[:-dt]))
                    vals.append(pv)
                fig3_vel[mode_tag][nm][f"dt_{dt}"] = {"mean": float(np.mean(vals)), "sem": float(np.std(vals, ddof=1)/np.sqrt(14)), "pos": int(sum(x > 0 for x in vals)), "p2": sf_p2_any(vals)}
                if dt == 4:
                    fig3_vel_14[f"{mode_tag}_{nm}_dt4"] = np.array(vals)

    # 3b. Event-locked +-8 TR turning points + Lag cross-correlation (FFT & DCT)
    win = 8
    vis_mask = net_masks["Visual"]; aud_mask = net_masks["SomMotB"]
    fig3_ev = {}; fig3_ev_arrs = {}
    for mode_tag, X_src, Ye_src in [("FFT", env["X_c"], env["Y_emo"]), ("DCT", X_c_dct, Y_emo_dct)]:
        h_spd, raw_v_spd, raw_a_spd, raw_v_isc = {}, {}, {}, {}
        for mv in movies:
            yz = zscore(Ye_src[mv])
            h_spd[mv] = np.linalg.norm(yz[2:] - yz[:-2], axis=1)
            vg = np.mean([X_src[(mv, s)][:, vis_mask].astype(float) for s in subs], axis=0)
            ag = np.mean([X_src[(mv, s)][:, aud_mask].astype(float) for s in subs], axis=0)
            raw_v_spd[mv] = np.linalg.norm(vg[2:] - vg[:-2], axis=1)
            raw_a_spd[mv] = np.linalg.norm(ag[2:] - ag[:-2], axis=1)
            vs = np.stack([X_src[(mv, s)][:, vis_mask].astype(float) for s in subs], axis=0)
            vs = vs - vs.mean(2, keepdims=True)
            vs = vs / (np.linalg.norm(vs, axis=2, keepdims=True) + 1e-12)
            vtot = vs.sum(0)
            raw_v_isc[mv] = (np.sum(vtot ** 2, axis=1) - 28.0) / (28.0 * 27.0)

        ev_m = {}
        for nm in ["Control", "DMN", "ToM_Core", "Visual"]:
            pidx, Wd = W_dyn[nm]
            curves, n0, np1 = [], [], []
            for mv in movies:
                hs = h_spd[mv]; hsz = (hs - hs.mean()) / (hs.std() + 1e-12)
                peaks, _ = find_peaks(hsz, height=1.0, distance=15)
                peaks = [p for p in peaks if win <= p < len(hs) - win]
                gp = np.mean([zscore(X_src[(mv, s)][:, pidx].astype(float) @ Wd) for s in subs], axis=0)
                pz = zscore(gp); spd = np.linalg.norm(pz[2:] - pz[:-2], axis=1)
                Z = np.column_stack([np.ones(len(spd)), raw_v_spd[mv], raw_a_spd[mv]])
                sr = spd - Z @ np.linalg.lstsq(Z, spd, rcond=None)[0]
                sr = (sr - sr.mean()) / (sr.std() + 1e-12)
                segs = np.stack([sr[p - win:p + win + 1] for p in peaks], axis=0)
                curves.append(segs.mean(0))
                T = len(sr)
                nv = [np.mean([sr[(p + sh) % T] for p in peaks]) for sh in np.linspace(int(0.2 * T), int(0.8 * T), 20, dtype=int)]
                n0.append(float(segs[:, win].mean() - np.mean(nv)))
                np1.append(float(segs[:, win + 1].mean() - np.mean(nv)))
            curves = np.stack(curves)
            fig3_ev_arrs[f"{mode_tag}_{nm}_speed"] = curves
            ev_m[f"{nm}_speed"] = {
                "z0": float(curves[:, win].mean()), "sem0": float(curves[:, win].std(ddof=1)/np.sqrt(14)), "p2_0": sf_p2_any(n0),
                "zp1": float(curves[:, win + 1].mean()), "p2_p1": sf_p2_any(np1),
                "mean_curve": curves.mean(0).tolist(), "sem_curve": (curves.std(0, ddof=1)/np.sqrt(14)).tolist(),
            }
        # Salience synchrony event-locked
        pidx_s, W_sal = W_dyn["Salience"]
        sal_c, sn0, snp2 = [], [], []
        for mv in movies:
            hs = h_spd[mv]; hsz = (hs - hs.mean()) / (hs.std() + 1e-12)
            peaks, _ = find_peaks(hsz, height=1.0, distance=15)
            peaks = [p for p in peaks if win <= p < len(hs) - win]
            P28 = np.stack([zscore(X_src[(mv, s)][:, pidx_s].astype(float) @ W_sal) for s in subs], axis=0)
            Pn = P28 - P28.mean(2, keepdims=True); Pn /= (np.linalg.norm(Pn, axis=2, keepdims=True) + 1e-12)
            Ptot = Pn.sum(0)
            sync_t = ((np.sum(Ptot ** 2, axis=1) - 28.0) / (28.0 * 27.0))[1:-1]
            Zs = np.column_stack([np.ones(len(sync_t)), raw_v_isc[mv][1:-1]])
            sr = sync_t - Zs @ np.linalg.lstsq(Zs, sync_t, rcond=None)[0]
            sr = (sr - sr.mean()) / (sr.std() + 1e-12)
            segs = np.stack([sr[p - win:p + win + 1] for p in peaks], axis=0)
            sal_c.append(segs.mean(0))
            T = len(sr)
            nv = [np.mean([sr[(p + sh) % T] for p in peaks]) for sh in np.linspace(int(0.2 * T), int(0.8 * T), 20, dtype=int)]
            sn0.append(float(segs[:, win].mean() - np.mean(nv)))
            snp2.append(float(segs[:, win + 2].mean() - np.mean(nv)))
        sal_c = np.stack(sal_c); fig3_ev_arrs[f"{mode_tag}_Salience_sync"] = sal_c
        ev_m["Salience_sync"] = {
            "z0": float(sal_c[:, win].mean()), "p2_0": sf_p2_any(sn0),
            "zp2": float(sal_c[:, win + 2].mean()), "p2_p2": sf_p2_any(snp2),
            "mean_curve": sal_c.mean(0).tolist(), "sem_curve": (sal_c.std(0, ddof=1)/np.sqrt(14)).tolist(),
        }
        # Lag xcorr (-8..+8 TRs)
        lags_tr = list(range(-8, 9))
        lag_h = np.zeros((14, len(lags_tr))); lag_r = np.zeros((14, len(lags_tr)))
        for mi, mv in enumerate(movies):
            gp = np.mean([zscore(X_src[(mv, s)].astype(float) @ W_dh) for s in subs], axis=0)
            t1, raw_v = Y_raw_1hz[mv]; n_tr = n_tr_map[mv]
            yr_tr = np.column_stack([np.interp(np.arange(n_tr) * TR_EMO, t1, raw_v[:, k]) for k in range(13)])
            yr_f = filt001_fft(yr_tr) if mode_tag == "FFT" else filt001_dct(yr_tr)
            yh_f = Ye_src[mv]
            for li, lag in enumerate(lags_tr):
                if lag > 0: a, bh, br = gp[lag:], yh_f[:-lag], yr_f[:-lag]
                elif lag < 0: a, bh, br = gp[:lag], yh_f[-lag:], yr_f[-lag:]
                else: a, bh, br = gp, yh_f, yr_f
                _, lag_h[mi, li], _ = spec_metrics(spearman_mat(a, bh))
                _, lag_r[mi, li], _ = spec_metrics(spearman_mat(a, br))
        pk_h = int(np.argmax(lag_h.mean(0))); pk_r = int(np.argmax(lag_r.mean(0)))
        ev_m["lag_xcorr"] = {
            "lags_sec": [round(l * TR_EMO, 2) for l in lags_tr],
            "hrf_mean": lag_h.mean(0).tolist(), "hrf_sem": (lag_h.std(0, ddof=1)/np.sqrt(14)).tolist(),
            "hrf_peak_sec": round(lags_tr[pk_h] * TR_EMO, 2), "hrf_peak_rho": float(lag_h[:, pk_h].mean()),
            "raw_mean": lag_r.mean(0).tolist(), "raw_sem": (lag_r.std(0, ddof=1)/np.sqrt(14)).tolist(),
            "raw_peak_sec": round(lags_tr[pk_r] * TR_EMO, 2), "raw_peak_rho": float(lag_r[:, pk_r].mean()),
        }
        fig3_ev[mode_tag] = ev_m
        print(f"  [EventLock {mode_tag}] Ctrl@0={ev_m['Control_speed']['z0']:+.3f}(P={ev_m['Control_speed']['p2_0']:.4f}) DMN@0={ev_m['DMN_speed']['z0']:+.3f}(P={ev_m['DMN_speed']['p2_0']:.4f}) ToM@0={ev_m['ToM_Core_speed']['z0']:+.3f}(P={ev_m['ToM_Core_speed']['p2_0']:.4f}) Vis@0={ev_m['Visual_speed']['z0']:+.3f}(P={ev_m['Visual_speed']['p2_0']:.4f}) | SalSync@+2.6s={ev_m['Salience_sync']['zp2']:+.3f}(P={ev_m['Salience_sync']['p2_p2']:.4f}) | Lag HRF={ev_m['lag_xcorr']['hrf_peak_sec']:+.1f}s Raw={ev_m['lag_xcorr']['raw_peak_sec']:+.1f}s", flush=True)

    # 3c. Zero-Overlap Out-of-Network Viewer Sync (Salience decoded traj ISC -> DMN+Control alignment, ctrl Visual & BOLD ISCs!)
    dc_mask = net_masks["DMN"] | net_masks["Control"]
    pidx_dc = np.where(dc_mask)[0]
    ev_dc, ec_dc = eigh(gxx_m[np.ix_(pidx_dc, pidx_dc)], check_finite=False)
    W_dc = ec_dc @ ((ec_dc.T @ cross_m[pidx_dc]) / (np.maximum(ev_dc, 0)[:, None] + 1.0))
    pidx_sal, W_sal = W_dyn["Salience"]
    pidx_vis = np.where(vis_mask)[0]

    sal_isc_28 = np.zeros(28); dc_pva_28 = np.zeros(28); dc_raw_28 = np.zeros(28)
    vis_bisc_28 = np.zeros(28); sal_bisc_28 = np.zeros(28); dc_bisc_28 = np.zeros(28)
    wc_tisc_28 = np.zeros(28); wc_pva_28 = np.zeros(28)
    for mv in movies:
        P_sal = np.stack([zscore(env["X_c"][(mv, s)][:, pidx_sal].astype(float) @ W_sal) for s in subs], axis=0)
        P_dc = np.stack([zscore(env["X_c"][(mv, s)][:, pidx_dc].astype(float) @ W_dc) for s in subs], axis=0)
        P_wc = np.stack([zscore(env["X_c"][(mv, s)].astype(float) @ W_dh) for s in subs], axis=0)
        B_vis = np.stack([zscore(env["X_c"][(mv, s)][:, pidx_vis].astype(float)) for s in subs], axis=0)
        B_sal = np.stack([zscore(env["X_c"][(mv, s)][:, pidx_sal].astype(float)) for s in subs], axis=0)
        B_dc = np.stack([zscore(env["X_c"][(mv, s)][:, pidx_dc].astype(float)) for s in subs], axis=0)
        tot_ps = P_sal.sum(0); tot_pw = P_wc.sum(0)
        tot_bv = B_vis.sum(0); tot_bs = B_sal.sum(0); tot_bd = B_dc.sum(0)
        for ui in range(28):
            oth_ps = zscore((tot_ps - P_sal[ui]) / 27.0)
            sal_isc_28[ui] += float(np.mean((P_sal[ui] * oth_ps).mean(0))) / 14.0
            oth_pw = zscore((tot_pw - P_wc[ui]) / 27.0)
            wc_tisc_28[ui] += float(np.mean((P_wc[ui] * oth_pw).mean(0))) / 14.0
            _, dc_r, _ = spec_metrics(spearman_mat(P_dc[ui], env["Y_emo"][mv]))
            _, dc_p, _ = spec_metrics(partial_spearman_mat(P_dc[ui], env["Y_emo"][mv], env["Y_va"][mv]))
            _, wc_p, _ = spec_metrics(partial_spearman_mat(P_wc[ui], env["Y_emo"][mv], env["Y_va"][mv]))
            dc_raw_28[ui] += dc_r / 14.0; dc_pva_28[ui] += dc_p / 14.0; wc_pva_28[ui] += wc_p / 14.0
            vis_bisc_28[ui] += float(np.mean((B_vis[ui] * zscore((tot_bv - B_vis[ui]) / 27.0)).mean(0))) / 14.0
            sal_bisc_28[ui] += float(np.mean((B_sal[ui] * zscore((tot_bs - B_sal[ui]) / 27.0)).mean(0))) / 14.0
            dc_bisc_28[ui] += float(np.mean((B_dc[ui] * zscore((tot_bd - B_dc[ui]) / 27.0)).mean(0))) / 14.0

    r_dc_pva_vis, p_dc_pva_vis, df1, rho_dc_pva_vis, prho_dc_pva_vis, _, _ = partial_corr_exact(sal_isc_28, dc_pva_28, vis_bisc_28)
    r_dc_pva_all3, p_dc_pva_all3, df3, _, _, _, _ = partial_corr_exact(sal_isc_28, dc_pva_28, np.column_stack([vis_bisc_28, sal_bisc_28, dc_bisc_28]))
    r_dc_raw_vis, p_dc_raw_vis, _, rho_dc_raw_vis, prho_dc_raw_vis, _, _ = partial_corr_exact(sal_isc_28, dc_raw_28, vis_bisc_28)
    r_dc_raw_all3, p_dc_raw_all3, _, _, _, _, _ = partial_corr_exact(sal_isc_28, dc_raw_28, np.column_stack([vis_bisc_28, sal_bisc_28, dc_bisc_28]))
    r_wc_tisc, p_wc_tisc, _, rho_wc_tisc, prho_wc_tisc, _, _ = partial_corr_exact(wc_tisc_28, wc_pva_28, vis_bisc_28)
    # Drop lowest viewer sensitivity for primary Salience->DMN+Control (beyond VA, ctrl Vis ISC)
    drop_i = int(np.argmin(sal_isc_28)); kp = np.arange(28) != drop_i
    r_drop_pva, p_drop_pva, _, rho_drop_pva, prho_drop_pva, _, _ = partial_corr_exact(sal_isc_28[kp], dc_pva_28[kp], vis_bisc_28[kp])
    r_drop_raw, p_drop_raw, _, _, _, _, _ = partial_corr_exact(sal_isc_28[kp], dc_raw_28[kp], vis_bisc_28[kp])
    print(f"  [Viewer Sync] Sal_ISC -> DMN+Ctrl (pVA) | ctrl Vis: rp={r_dc_pva_vis:+.4f}(df={df1}, P={p_dc_pva_vis:.4f}, rho={rho_dc_pva_vis:+.4f}) | ctrl All3: rp={r_dc_pva_all3:+.4f}(df={df3}, P={p_dc_pva_all3:.4f}) | dropMin: rp={r_drop_pva:+.4f}(P={p_drop_pva:.4f})", flush=True)
    print(f"  [Viewer Sync] Sal_ISC -> DMN+Ctrl (RAW) | ctrl Vis: rp={r_dc_raw_vis:+.4f}(P={p_dc_raw_vis:.4f}, rho={rho_dc_raw_vis:+.4f}) | ctrl All3: rp={r_dc_raw_all3:+.4f}(P={p_dc_raw_all3:.4f}) | dropMin: rp={r_drop_raw:+.4f}(P={p_drop_raw:.4f})", flush=True)
    print(f"  [Viewer Sync] WC_TrajISC -> WC_pVA      | ctrl Vis: rp={r_wc_tisc:+.4f}(P={p_wc_tisc:.4f}, rho={rho_wc_tisc:+.4f})", flush=True)

    # =========================================================================
    # SECTION 4: FIG. 4 — SUBCORTEX BOUNDARY (WEIGHT CONSERVATION, CEILINGS, RAW & CTRL)
    # =========================================================================
    print("\n=== [4] FIG. 4: V210 SUBCORTEX BOUNDARY, HUMAN CEILING & WEIGHT CONSERVATION ===", flush=True)
    # Narratives subcortical BOLD ISC (9 stories) + Emo-FilM subcortical BOLD ISC (28 viewers)
    narr_sub_isc = {}
    per_st_isc = []
    for st in stories:
        z = np.load(ROOT / f"v3/subcortex/{st}_bold.npz", allow_pickle=True)
        arr = z["bold"].astype(float)
        arr = (arr - arr.mean(1, keepdims=True)) / np.maximum(arr.std(1, keepdims=True), 1e-8)
        tot = arr.sum(0); n_s = len(arr)
        isc_s = np.array([(arr[u] * zscore((tot - arr[u]) / (n_s - 1))).mean(0) for u in range(n_s)])
        per_st_isc.append(isc_s.mean(0))
    m_nisc = np.mean(per_st_isc, axis=0)
    emo_sub_isc_28 = np.zeros((28, 15))
    for mv in movies:
        arr = np.stack([zscore(env["X_s"][(mv, s)].astype(float)) for s in subs], axis=0)
        tot = arr.sum(0)
        for u in range(28):
            emo_sub_isc_28[u] += (arr[u] * zscore((tot - arr[u]) / 27.0)).mean(0) / 14.0

    # Within-Emo-FilM LOMO human-rating ceiling (RAW & beyond VA) + full W_emo_ctrl + 1D IntenseEmotion tracking
    Xsub_grp_emo = {mv: zscore(np.mean([env["X_s"][(mv, s)].astype(float) for s in subs], axis=0)) for mv in movies}
    gee_ec = np.zeros((13, 13)); ges_ec = np.zeros((13, 15))
    for mv in movies:
        Q = env["Q_lin"][mv]
        Yr = zscore(env["Y_emo"][mv] - Q @ (Q.T @ env["Y_emo"][mv]))
        Xr = zscore(Xsub_grp_emo[mv] - Q @ (Q.T @ Xsub_grp_emo[mv]))
        gee_ec += (Yr.T @ Yr) / len(Yr) / 14.0; ges_ec += (Yr.T @ Xr) / len(Yr) / 14.0
    ev_ce, ec_ce = eigh(gee_ec); W_emo_ctrl = ec_ce @ ((ec_ce.T @ ges_ec) / (np.maximum(ev_ce, 0)[:, None] + 1.0))

    R_lomo_c = np.zeros((28, 14, 15)); R_lomo_r = np.zeros((28, 14, 15)); R_int1d = np.zeros((28, 14, 15))
    for mi, mv_te in enumerate(movies):
        tr = [m for m in movies if m != mv_te]
        gee_tr = np.mean([(zscore(env["Y_emo"][m]).T @ zscore(env["Y_emo"][m])) / len(env["Y_emo"][m]) for m in tr], axis=0)
        ges_tr = np.mean([(zscore(env["Y_emo"][m]).T @ Xsub_grp_emo[m]) / len(env["Y_emo"][m]) for m in tr], axis=0)
        ev, ec = eigh(gee_tr); W_l = ec @ ((ec.T @ ges_tr) / (np.maximum(ev, 0)[:, None] + 1.0))
        Ps = zscore(env["Y_emo"][mv_te]) @ W_l; Q = env["Q_lin"][mv_te]
        Pp = Ps - Q @ (Q.T @ Ps); Ppn = np.linalg.norm(Pp, axis=0) + 1e-12
        Pr = Ps - Ps.mean(0, keepdims=True); Prn = np.linalg.norm(Pr, axis=0) + 1e-12
        iy = zscore(env["Y_va"][mv_te][:, 2]); iyn = np.linalg.norm(iy) + 1e-12
        for ui, s in enumerate(subs):
            Xs_m = env["X_s"][(mv_te, s)].astype(float)
            Xp = Xs_m - Q @ (Q.T @ Xs_m); Xr = Xs_m - Xs_m.mean(0, keepdims=True)
            R_lomo_c[ui, mi] = (Pp * Xp).sum(0) / (Ppn * (np.linalg.norm(Xp, axis=0) + 1e-12))
            R_lomo_r[ui, mi] = (Pr * Xr).sum(0) / (Prn * (np.linalg.norm(Xr, axis=0) + 1e-12))
            R_int1d[ui, mi] = (iy[:, None] * Xr).sum(0) / (iyn * (np.linalg.norm(Xr, axis=0) + 1e-12))

    # Narratives LOSO optimal alpha across all 15 subcortical structures (strictly leakage-free inside Narratives!)
    gee_st = np.zeros((n_st, 13, 13)); ges_st = np.zeros((n_st, 13, 15))
    st_E_list, st_S_list = [[] for _ in range(n_st)], [[] for _ in range(n_st)]
    for gm in prep["groups"]:
        gn = gm["name"]; si = stories.index(gm["story"]); m = gm["mass_within_story"]
        std = E_dh[gn]; Xs = env["group_submean"][gn]; L = min(len(std), len(Xs))
        gee_st[si] += m * (std[:L].T @ std[:L]) / L
        ges_st[si] += m * (std[:L].T @ Xs[:L]) / L
        st_E_list[si].append(std[:L]); st_S_list[si].append(Xs[:L])
    loso_sub_alphas = {}
    for al in [0.1, 1.0, 3.0, 10.0, 30.0, 100.0]:
        rs = []
        for si in range(n_st):
            tr = [j for j in range(n_st) if j != si]
            ev, ec = eigh(gee_st[tr].mean(0)); W = ec @ ((ec.T @ ges_st[tr].mean(0)) / (np.maximum(ev, 0)[:, None] + al))
            for std, Xs in zip(st_E_list[si], st_S_list[si]):
                P = std @ W
                rs.append(float(np.mean([np.corrcoef(P[:, k], Xs[:, k])[0, 1] for k in range(15)])))
        loso_sub_alphas[al] = float(np.mean(rs))
    print("  Narratives 15-subcortex LOSO alpha curve:", {k: round(v, 4) for k, v in loso_sub_alphas.items()}, flush=True)

    # Evaluate BOTH alpha=1.0 and alpha=30.0 for all 8 bilateral & 15 unilateral structures!
    sub_results = {}; sub_raw_u28 = {}
    for al_tag, al in [("a1", 1.0), ("a30", 30.0)]:
        W_enc, _, _ = fit_sub_Wenc_narr(env, E_dh, alpha=al)
        Rc = eval_sub_matrix(env, W_enc, use_va_ctrl=True)
        Rr = eval_sub_matrix(env, W_enc, use_va_ctrl=False)
        sub_results[al_tag] = {"bilateral": {}, "unilateral": {}}
        for bname, cols in BILAT_PAIRS:
            ix = [SUB_NAMES.index(c) for c in cols]
            cu = Rc[:, :, ix].mean((1, 2)); cf = Rc[:, :, ix].mean((0, 2))
            ru = Rr[:, :, ix].mean((1, 2)); rf = Rr[:, :, ix].mean((0, 2))
            lu_c = R_lomo_c[:, :, ix].mean((1, 2)); lf_c = R_lomo_c[:, :, ix].mean((0, 2))
            lu_r = R_lomo_r[:, :, ix].mean((1, 2))
            iu = R_int1d[:, :, ix].mean((1, 2)); if14 = R_int1d[:, :, ix].mean((0, 2))
            rw = float(np.corrcoef(W_enc[:, ix].mean(1), W_emo_ctrl[:, ix].mean(1))[0, 1])
            sub_results[al_tag]["bilateral"][bname] = {
                "ctrl_u28": float(cu.mean()), "ctrl_sem": float(cu.std(ddof=1)/np.sqrt(28)), "ctrl_p_u": float(ttest_1samp(cu, 0).pvalue), "ctrl_p_f14": sf_p2_any(cf), "ctrl_pos14": int((cf > 0).sum()),
                "raw_u28": float(ru.mean()), "raw_sem": float(ru.std(ddof=1)/np.sqrt(28)), "raw_p_u": float(ttest_1samp(ru, 0).pvalue), "raw_p_f14": sf_p2_any(rf), "raw_pos14": int((rf > 0).sum()),
                "lomo_ctrl_u28": float(lu_c.mean()), "lomo_ctrl_p_f14": sf_p2_any(lf_c),
                "lomo_raw_u28": float(lu_r.mean()),
                "int1d_u28": float(iu.mean()), "int1d_sem": float(iu.std(ddof=1)/np.sqrt(28)), "int1d_p_u": float(ttest_1samp(iu, 0).pvalue), "int1d_p_f14": sf_p2_any(if14),
                "w_corr": rw,
                "narr_bold_isc": float(np.mean(m_nisc[ix])),
                "emo_bold_isc": float(np.mean(emo_sub_isc_28[:, ix])),
            }
            if al_tag == "a30":
                sub_raw_u28[f"ctrl_{bname}"] = cu; sub_raw_u28[f"raw_{bname}"] = ru; sub_raw_u28[f"int1d_{bname}"] = iu
                sub_raw_u28[f"lomo_ctrl_{bname}"] = lu_c; sub_raw_u28[f"ctrl_f14_{bname}"] = cf; sub_raw_u28[f"raw_f14_{bname}"] = rf
        # Paired Hippocampus vs Amygdala (RAW & Ctrl)
        hi = [SUB_NAMES.index("Hippocampus_L"), SUB_NAMES.index("Hippocampus_R")]
        ai = [SUB_NAMES.index("Amygdala_L"), SUB_NAMES.index("Amygdala_R")]
        hc_u = Rc[:, :, hi].mean((1, 2)); ac_u = Rc[:, :, ai].mean((1, 2))
        hr_u = Rr[:, :, hi].mean((1, 2)); ar_u = Rr[:, :, ai].mean((1, 2))
        hi_u = R_int1d[:, :, hi].mean((1, 2)); ai_u = R_int1d[:, :, ai].mean((1, 2))
        sub_results[al_tag]["hipp_vs_amyg"] = {
            "ctrl_diff": float((hc_u - ac_u).mean()), "ctrl_t": float(ttest_rel(hc_u, ac_u).statistic), "ctrl_p": float(ttest_rel(hc_u, ac_u).pvalue),
            "raw_diff": float((hr_u - ar_u).mean()), "raw_t": float(ttest_rel(hr_u, ar_u).statistic), "raw_p": float(ttest_rel(hr_u, ar_u).pvalue),
            "crossover_int_t": float(ttest_rel((hc_u - ac_u), (hi_u - ai_u)).statistic),
            "crossover_int_p": float(ttest_rel((hc_u - ac_u), (hi_u - ai_u)).pvalue),
        }
        for ui_n, sname in enumerate(SUB_NAMES):
            cu = Rc[:, :, ui_n].mean(1); ru = Rr[:, :, ui_n].mean(1); iu = R_int1d[:, :, ui_n].mean(1)
            sub_results[al_tag]["unilateral"][sname] = {
                "ctrl_u28": float(cu.mean()), "ctrl_p_u": float(ttest_1samp(cu, 0).pvalue),
                "raw_u28": float(ru.mean()), "raw_p_u": float(ttest_1samp(ru, 0).pvalue),
                "int1d_u28": float(iu.mean()), "int1d_p_u": float(ttest_1samp(iu, 0).pvalue),
            }
    print(f"  [Subcortex a30] Hipp vs Amyg: RAW diff={sub_results['a30']['hipp_vs_amyg']['raw_diff']:+.4f} (P={sub_results['a30']['hipp_vs_amyg']['raw_p']:.2e}) | Ctrl diff={sub_results['a30']['hipp_vs_amyg']['ctrl_diff']:+.4f} (P={sub_results['a30']['hipp_vs_amyg']['ctrl_p']:.2e}) | Crossover P={sub_results['a30']['hipp_vs_amyg']['crossover_int_p']:.2e}", flush=True)

    # Subcortical 15->13 decoding vs Cortical decoding (Fig. 4d: DMN, ToM, Visual, Subcortex 15, Striatum 6)
    gxx_sub = np.zeros((n_st, 15, 15)); cross_sub = np.zeros((n_st, 15, 13))
    for gm in prep["groups"]:
        gn = gm["name"]; si = stories.index(gm["story"]); m = gm["mass_within_story"]
        std = E_dh[gn]; Xs = env["group_submean"][gn]; L = min(len(std), len(Xs))
        gxx_sub[si] += m * (Xs[:L].T @ Xs[:L]) / L
        cross_sub[si] += m * (Xs[:L].T @ std[:L]) / L
    striat_idx = [SUB_NAMES.index(c) for c in ["Caudate_L", "Caudate_R", "Putamen_L", "Putamen_R", "Accumbens_L", "Accumbens_R"]]
    W_sub15, _ = fit_ridge_loso(gxx_sub, cross_sub, tcov_dh)
    W_str6, _ = fit_ridge_loso(gxx_sub[:, striat_idx][:, :, striat_idx], cross_sub[:, striat_idx, :], tcov_dh)
    u_sub15 = np.zeros(28); u_str6 = np.zeros(28)
    for ui, s in enumerate(subs):
        v15, v6 = [], []
        for mv in movies:
            p15 = zscore(env["X_s"][(mv, s)].astype(float) @ W_sub15)
            p6 = zscore(env["X_s"][(mv, s)][:, striat_idx].astype(float) @ W_str6)
            _, pv15, _ = spec_metrics(partial_spearman_mat(p15, env["Y_emo"][mv], env["Y_va"][mv]))
            _, pv6, _ = spec_metrics(partial_spearman_mat(p6, env["Y_emo"][mv], env["Y_va"][mv]))
            v15.append(pv15); v6.append(pv6)
        u_sub15[ui] = np.mean(v15); u_str6[ui] = np.mean(v6)
    sub_decode_cmp = {
        "DMN": {"mean": fig2_res["DMN"]["all14"], "sem": fig2_res["DMN"]["all14_sem"], "p": fig2_res["DMN"]["all14_p"]},
        "ToM_Core": {"mean": fig2_res["ToM_Core"]["all14"], "sem": fig2_res["ToM_Core"]["all14_sem"], "p": fig2_res["ToM_Core"]["all14_p"]},
        "Control": {"mean": fig2_res["Control"]["all14"], "sem": fig2_res["Control"]["all14_sem"], "p": fig2_res["Control"]["all14_p"]},
        "Visual": {"mean": fig2_res["Visual"]["all14"], "sem": fig2_res["Visual"]["all14_sem"], "p": fig2_res["Visual"]["all14_p"]},
        "Subcortex_15": {"mean": float(u_sub15.mean()), "sem": float(u_sub15.std(ddof=1)/np.sqrt(28)), "p": float(ttest_1samp(u_sub15, 0).pvalue)},
        "Striatum_6": {"mean": float(u_str6.mean()), "sem": float(u_str6.std(ddof=1)/np.sqrt(28)), "p": float(ttest_1samp(u_str6, 0).pvalue)},
    }
    print("  13D Decoding comparison (all14 beyond VA):", {k: round(v["mean"], 4) for k, v in sub_decode_cmp.items()}, flush=True)

    # Save representative film timelines (Sintel & BigBuckBunny) for Fig. 1b-c!
    tl_save = {}
    for mv in ["Sintel", "BigBuckBunny", "ToClaireFromSonny", "AfterTheRain"]:
        tl_save[f"tl_pred_{mv}"] = f1_dh["G_by_mv"][mv].astype(np.float32)
        tl_save[f"tl_hum_{mv}"] = zscore(env["Y_emo"][mv]).astype(np.float32)

    # Save ALL outputs cleanly!
    master_json = {
        "movies": movies, "subs": subs, "emotions": EMOTIONS_13,
        "fig1": {
            "dh": {k: v for k, v in f1_dh.items() if k not in ("Mr_14", "Mp_14", "G_by_mv")},
            "ctx": {k: v for k, v in f1_cx.items() if k not in ("Mr_14", "Mp_14", "G_by_mv")},
            "iso": {k: v for k, v in f1_is.items() if k not in ("Mr_14", "Mp_14", "G_by_mv")},
            "alpha_dh": al_dh, "alpha_ctx": al_cx, "alpha_iso": al_is,
            "paired_dh_vs_iso": paired_dh_iso,
            "no_claire_13films": no_claire,
            "table1_emotions": table1_emo,
            "clusters": clusters,
            "svd_sweep": svd_sweep, "svd_k4_vs_k2_p2": svd_k4_vs_k2_p2, "svd_k6_vs_k2_p2": svd_k6_vs_k2_p2,
            "nokw_210": {"n_zero_kw": int((~kw_flags).sum()), "n_total": len(kw_flags), "spec": f1_nokw["spec"], "spec_p2": f1_nokw["spec_p2"], "pva": f1_nokw["pva"], "pva_p2": f1_nokw["pva_p2"], "wneg": f1_nokw["wneg"], "wneg_p2": f1_nokw["wneg_p2"]},
            "orth_pc": {"v210_var_pc13": r2_pc13, "v210_var_pc50": r2_pc50, "orth13_pva": f1_o13["pva"], "orth13_pva_p2": f1_o13["pva_p2"], "orth13_wneg": f1_o13["wneg"], "orth13_wneg_p2": f1_o13["wneg_p2"], "orth50_pva": f1_o50["pva"], "orth50_pva_p2": f1_o50["pva_p2"]},
            "rand100_null": {"pva_mean": float(np.mean(rand100_pva)), "pva_max": float(np.max(rand100_pva)), "pva_emp_p": p_emp_pva, "wneg_mean": float(np.mean(rand100_wneg)), "wneg_max": float(np.max(rand100_wneg)), "wneg_emp_p": p_emp_wneg},
            "cpm_beyond_va": {"pure37_mean": float(cpm_pure_14.mean()), "pure37_p2": sf_p2_any(cpm_pure_14), "nonva50_mean": float(cpm_nonva_14.mean()), "nonva50_p2": sf_p2_any(cpm_nonva_14), "per_item_37": cpm_per_item},
        },
        "fig2": {"networks": fig2_res, "paired": fig2_paired},
        "fig3": {
            "velocity_dEdt": fig3_vel,
            "event_locked": fig3_ev,
            "viewer_sync": {
                "sal_to_dc_pva_ctrl_vis": {"rp": r_dc_pva_vis, "p": p_dc_pva_vis, "df": df1, "rho": rho_dc_pva_vis, "p_rho": prho_dc_pva_vis},
                "sal_to_dc_pva_ctrl_all3": {"rp": r_dc_pva_all3, "p": p_dc_pva_all3, "df": df3},
                "sal_to_dc_pva_drop_min": {"rp": r_drop_pva, "p": p_drop_pva, "rho": rho_drop_pva, "p_rho": prho_drop_pva, "dropped_idx": drop_i},
                "sal_to_dc_raw_ctrl_vis": {"rp": r_dc_raw_vis, "p": p_dc_raw_vis, "df": df1, "rho": rho_dc_raw_vis, "p_rho": prho_dc_raw_vis},
                "sal_to_dc_raw_ctrl_all3": {"rp": r_dc_raw_all3, "p": p_dc_raw_all3, "df": df3},
                "sal_to_dc_raw_drop_min": {"rp": r_drop_raw, "p": p_drop_raw},
                "wc_traj_isc_to_wc_pva_ctrl_vis": {"rp": r_wc_tisc, "p": p_wc_tisc, "df": df1, "rho": rho_wc_tisc, "p_rho": prho_wc_tisc},
            },
        },
        "fig4": {
            "loso_subcortex_alpha_curve": loso_sub_alphas,
            "encoding": sub_results,
            "decoding_comparison": sub_decode_cmp,
        },
        "elapsed_sec": time.time() - t0,
    }
    (ADV_RES / "exp_v210_master_figs1to4.json").write_text(json.dumps(master_json, indent=2), encoding="utf-8")

    # Save raw arrays npz for exact figure rendering & Source_Data.xlsx!
    arr_dict = {
        "Mr_14": f1_dh["Mr_14"], "Mp_14": f1_dh["Mp_14"],
        "rand100_pva": np.array(rand100_pva), "rand100_wneg": np.array(rand100_wneg),
        "sal_isc_28": sal_isc_28, "dc_pva_28": dc_pva_28, "dc_raw_28": dc_raw_28,
        "vis_bisc_28": vis_bisc_28, "sal_bisc_28": sal_bisc_28, "dc_bisc_28": dc_bisc_28,
        "wc_tisc_28": wc_tisc_28, "wc_pva_28": wc_pva_28,
        "u_sub15_dec": u_sub15, "u_str6_dec": u_str6,
    }
    for rn, dsub in fig2_sub28.items():
        for tag, vec in dsub.items():
            arr_dict[f"f2_{rn}_{tag}"] = vec
    arr_dict.update(fig3_vel_14)
    arr_dict.update(fig3_ev_arrs)
    arr_dict.update({f"f4_{k}": v for k, v in sub_raw_u28.items()})
    arr_dict.update(tl_save)
    np.savez_compressed(ADV_RES / "exp_v210_master_arrays.npz", **arr_dict)

    np.savez_compressed(
        ADV_RES / "exp_v210_searchlight_maps.npz",
        all14_spec=sl_all14_spec, all14_pva=sl_all14_pva,
        av12_pva=sl_av12_pva, sil2_pva=sl_sil2_pva,
    )
    print(f"\nDONE exp_v210_master_figs1to4 in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
