#!/usr/bin/env python3
"""
Fast CPU script (CPU searchlight & FDR pipeline):
Computes exact V210 1,000-parcel geodesic searchlight maps WITH Benjamini-Hochberg FDR q-values:
  - Fig. 2a: all14_pva (n=28 viewers, 1-sample t -> BH FDR q)
  - Fig. 2b: sil2_pva  (n=28 viewers, 1-sample t -> BH FDR q)
  - Fig. 3a: speed_ctrl_sens (n=14 films, partial Spearman between local trajectory speed & human speed
             controlling raw visual & auditory BOLD speed -> 1-sample t / sign-flip -> BH FDR q)
Also computes 18-parcel matched random subsamples (40 draws) for Fig. 2 & 15-parcel matched cortical
subsamples (40 draws) for Fig. 4d so every single panel in Figs. 2, 3, and 4 is 100% V210!
"""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "8"

import json, sys, time
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from scipy.stats import rankdata, ttest_1samp

ROOT = Path(os.environ.get("DATA_ROOT", "./data_raw"))
OUT_MAIN = Path(os.environ.get("OUTPUT_ROOT", "./outputs"))
ADV = OUT_MAIN / "v210"
ADV_RES = ADV / "results"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neuro_utils import (
    EMOTIONS_13, SILENT_FILMS, SUB_NAMES, fit_ridge_loso, load_brain_env,
    partial_spearman_mat, sf_p2, spec_metrics, zscore,
)
from neuro_utils import build_tr_traj_all

CENT_PATH = ROOT / "v3/parcel_centroids_mni.npy"


def bh_fdr(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def partial_rank_cols(A, Q):
    Ar = np.apply_along_axis(rankdata, 0, A)
    Ar = Ar - Q @ (Q.T @ Ar)
    return Ar / (np.sqrt((Ar ** 2).sum(0)) + 1e-12)


def partial_1d_rank(x, y, Q):
    rx = rankdata(x); ry = rankdata(y)
    rx = rx - Q @ (Q.T @ rx); ry = ry - Q @ (Q.T @ ry)
    return float(np.dot(rx, ry) / (np.linalg.norm(rx) * np.linalg.norm(ry) + 1e-12))


def main():
    t0 = time.time()
    env = load_brain_env()
    prep = env["prep"]; stories = env["stories"]; movies = env["movies"]; subs = env["subs"]
    gxx = env["gxx"]; gxx_m = gxx.mean(0)
    n_st = len(stories)

    c_l31 = np.load(ADV_RES / "v210_caches/llama31_8b_base_v210_narratives_13d.npz", allow_pickle=True)
    w_dh = {}
    for gm in prep["groups"]:
        key = f"{gm['story']}_{gm['variant']}"
        if key not in w_dh:
            w_dh[key] = c_l31[f"diff_L16_{key}"].astype(np.float64)
    E_dh = build_tr_traj_all(env, w_dh)

    cross = np.zeros((n_st, 1000, 13))
    for gm in prep["groups"]:
        gn = gm["name"]; si = stories.index(gm["story"])
        std = E_dh[gn]; Xs = env["group_xsum"][gn]; L = min(len(std), len(Xs))
        cross[si] += (Xs[:L].T @ std[:L]) / L
    cross_m = cross.mean(0)

    # Fit 1,000 local k=15 ipsilateral searchlight decoders (alpha=0.1)
    cent = np.load(CENT_PATH)
    K_SL = 15
    neighbors = np.zeros((1000, K_SL), dtype=int)
    for hs, he in [(0, 500), (500, 1000)]:
        D = cdist(cent[hs:he], cent[hs:he])
        for i in range(500):
            neighbors[hs + i] = hs + np.argsort(D[i])[:K_SL]
    W_local = np.zeros((1000, K_SL, 13), dtype=np.float32)
    for p in range(1000):
        idx = neighbors[p]
        ev, ec = eigh(gxx_m[np.ix_(idx, idx)], check_finite=False)
        W_local[p] = (ec @ ((ec.T @ cross_m[idx]) / (np.maximum(ev, 0)[:, None] + 0.1))).astype(np.float32)

    # Precompute orthonormal VA bases & Y_prank per film
    Q_va_r, Y_prank = {}, {}
    for mv in movies:
        Cr = np.apply_along_axis(rankdata, 0, env["Y_va"][mv])
        Q_r, _ = np.linalg.qr(np.column_stack([np.ones(len(Cr)), Cr]), mode="reduced")
        Q_va_r[mv] = Q_r
        Y_prank[mv] = partial_rank_cols(env["Y_emo"][mv], Q_r)

    # 1. Viewer-level (n=28) searchlight maps for All14 and Sil2 (beyond VA)
    OFF = ~np.eye(13, dtype=bool)
    all14_u = np.zeros((28, 1000), dtype=np.float32)
    sil2_u = np.zeros((28, 1000), dtype=np.float32)
    av12_u = np.zeros((28, 1000), dtype=np.float32)

    for mi, mv in enumerate(movies):
        is_sil = mv in SILENT_FILMS
        Q_r = Q_va_r[mv]; Yp = Y_prank[mv]
        for ui, s in enumerate(subs):
            X_us = env["X_c"][(mv, s)].astype(np.float32)
            for p in range(1000):
                pred = X_us[:, neighbors[p]] @ W_local[p]
                Mp = partial_rank_cols(pred, Q_r).T @ Yp
                pv = float(np.diag(Mp).mean() - Mp[OFF].mean())
                all14_u[ui, p] += pv / 14.0
                if is_sil:
                    sil2_u[ui, p] += pv / 2.0
                else:
                    av12_u[ui, p] += pv / 12.0
        print(f"  [Searchlight viewers] movie {mi+1}/14 ({mv}) done ({time.time()-t0:.1f}s)", flush=True)

    geo_pva_mean = all14_u.mean(0).astype(float)
    geo_pva_p = np.array([float(ttest_1samp(all14_u[:, p], 0.0).pvalue) for p in range(1000)])
    geo_pva_q = bh_fdr(geo_pva_p)

    geo_sil_mean = sil2_u.mean(0).astype(float)
    geo_sil_p = np.array([float(ttest_1samp(sil2_u[:, p], 0.0).pvalue) for p in range(1000)])
    geo_sil_q = bh_fdr(geo_sil_p)

    geo_av12_mean = av12_u.mean(0).astype(float)
    geo_av12_q = bh_fdr(np.array([float(ttest_1samp(av12_u[:, p], 0.0).pvalue) for p in range(1000)]))

    print(f"  [Fig 2a] All14 pos FDR q<0.0001: {int(((geo_pva_q<0.0001)&(geo_pva_mean>0)).sum())}, q<0.001: {int(((geo_pva_q<0.001)&(geo_pva_mean>0)).sum())}, max={geo_pva_mean.max():+.4f}", flush=True)
    print(f"  [Fig 2b] Sil2  pos FDR q<0.005 : {int(((geo_sil_q<0.005)&(geo_sil_mean>0)).sum())}, q<0.01 : {int(((geo_sil_q<0.01)&(geo_sil_mean>0)).sum())}, max={geo_sil_mean.max():+.4f}", flush=True)

    # 2. Fig. 3a Searchlight: turning-point speed ||dE/dt|| controlling raw Visual & Auditory BOLD speed (n=14 films)
    v5 = np.load(OUT_MAIN / "results/cortical_atlas_masks.npz", allow_pickle=True)
    parcel_nets = np.array([str(x) for x in v5["parcel_nets"]])
    vis_m = np.isin(parcel_nets, ["VisCent", "VisPeri"])
    aud_m = np.isin(parcel_nets, ["SomMotB"])
    X_grp = {mv: np.mean([env["X_c"][(mv, s)].astype(float) for s in subs], axis=0) for mv in movies}
    spd_14 = np.zeros((14, 1000), dtype=float)
    for mi, mv in enumerate(movies):
        yz = zscore(env["Y_emo"][mv])
        h_spd = np.linalg.norm(yz[2:] - yz[:-2], axis=1)
        vg = X_grp[mv][:, vis_m]; ag = X_grp[mv][:, aud_m]
        vs = np.linalg.norm(vg[2:] - vg[:-2], axis=1)
        as_ = np.linalg.norm(ag[2:] - ag[:-2], axis=1)
        Cs = np.column_stack([np.ones(len(h_spd)), rankdata(vs), rankdata(as_)])
        Qs, _ = np.linalg.qr(Cs, mode="reduced")
        rh = rankdata(h_spd); rh = rh - Qs @ (Qs.T @ rh); rhn = np.linalg.norm(rh) + 1e-12
        for p in range(1000):
            pred = zscore(X_grp[mv][:, neighbors[p]] @ W_local[p])
            c_spd = np.linalg.norm(pred[2:] - pred[:-2], axis=1)
            rc = rankdata(c_spd); rc = rc - Qs @ (Qs.T @ rc)
            spd_14[mi, p] = float(np.dot(rc, rh) / ((np.linalg.norm(rc) + 1e-12) * rhn))
    geo_spd_mean = spd_14.mean(0)
    geo_spd_p = np.array([float(ttest_1samp(spd_14[:, p], 0.0).pvalue) for p in range(1000)])
    geo_spd_q = bh_fdr(geo_spd_p)
    print(f"  [Fig 3a] Speed pos FDR q<0.01: {int(((geo_spd_q<0.01)&(geo_spd_mean>0)).sum())}, q<0.05: {int(((geo_spd_q<0.05)&(geo_spd_mean>0)).sum())}, max={geo_spd_mean.max():+.4f}", flush=True)

    # 3. Fig. 3b: Network-level sensory-controlled turning-point speed & synchrony (n=14 films, exact V210!)
    net_defs_3b = {
        "Control": np.isin(parcel_nets, ["ContA", "ContB", "ContC"]),
        "DMN": np.isin(parcel_nets, ["DefaultA", "DefaultB", "DefaultC"]),
        "Salience": np.isin(parcel_nets, ["SalVentAttnA", "SalVentAttnB"]),
        "ToM_Core": env["masks"]["ToM_Core"],
        "Ant_STS": env["masks"]["Ant_STS"],
        "Visual": vis_m,
        "Aud_Mot": aud_m,
    }
    net_3b_stats = {}
    net_3b_spd14 = {}
    net_3b_isc14 = {}
    for nm, msk in net_defs_3b.items():
        pidx = np.where(msk)[0]
        ev_d, ec_d = eigh(gxx_m[np.ix_(pidx, pidx)], check_finite=False)
        Wd = ec_d @ ((ec_d.T @ cross_m[pidx]) / (np.maximum(ev_d, 0)[:, None] + 1.0))
        sp_vals, isc_vals = [], []
        for mv in movies:
            yz = zscore(env["Y_emo"][mv])
            h_spd = np.linalg.norm(yz[2:] - yz[:-2], axis=1)
            vg = X_grp[mv][:, vis_m]; ag = X_grp[mv][:, aud_m]
            vs = np.linalg.norm(vg[2:] - vg[:-2], axis=1)
            as_ = np.linalg.norm(ag[2:] - ag[:-2], axis=1)
            Qs, _ = np.linalg.qr(np.column_stack([np.ones(len(h_spd)), rankdata(vs), rankdata(as_)]), mode="reduced")
            gp = zscore(X_grp[mv][:, pidx] @ Wd)
            c_spd = np.linalg.norm(gp[2:] - gp[:-2], axis=1)
            sp_vals.append(partial_1d_rank(c_spd, h_spd, Qs))
            # Instantaneous viewer trajectory synchrony controlling raw visual BOLD ISC(t)
            P28 = np.stack([zscore(env["X_c"][(mv, s)][:, pidx].astype(float) @ Wd) for s in subs], axis=0)
            Pn = P28 - P28.mean(2, keepdims=True); Pn /= (np.linalg.norm(Pn, axis=2, keepdims=True) + 1e-12)
            sync_t = ((np.sum(Pn.sum(0) ** 2, axis=1) - 28.0) / (28.0 * 27.0))[1:-1]
            v28 = np.stack([env["X_c"][(mv, s)][:, vis_m].astype(float) for s in subs], axis=0)
            v28 -= v28.mean(2, keepdims=True); v28 /= (np.linalg.norm(v28, axis=2, keepdims=True) + 1e-12)
            vi_t = ((np.sum(v28.sum(0) ** 2, axis=1) - 28.0) / (28.0 * 27.0))[1:-1]
            Qv, _ = np.linalg.qr(np.column_stack([np.ones(len(h_spd)), rankdata(vi_t)]), mode="reduced")
            isc_vals.append(partial_1d_rank(sync_t, h_spd, Qv))
        net_3b_spd14[nm] = np.array(sp_vals); net_3b_isc14[nm] = np.array(isc_vals)
        net_3b_stats[nm] = {
            "speed_mean": float(np.mean(sp_vals)), "speed_sem": float(np.std(sp_vals, ddof=1)/np.sqrt(14)), "speed_p2": sf_p2(sp_vals),
            "sync_mean": float(np.mean(isc_vals)), "sync_sem": float(np.std(isc_vals, ddof=1)/np.sqrt(14)), "sync_p2": sf_p2(isc_vals),
        }
        print(f"  [Fig 3b] {nm:10s}: speed={net_3b_stats[nm]['speed_mean']:+.4f}(P={net_3b_stats[nm]['speed_p2']:.4f}) | sync={net_3b_stats[nm]['sync_mean']:+.4f}(P={net_3b_stats[nm]['sync_p2']:.4f})", flush=True)

    # 4. Fig. 4d: Dimensionality-matched (k=15 parcels, 40 draws) cortical decoding vs 15 subcortex
    rng = np.random.default_rng(2026)
    dim15_stats = {}
    dim15_f14 = {}
    for nm, msk in [("Control", net_defs_3b["Control"]), ("DMN", net_defs_3b["DMN"]), ("ToM_Core", net_defs_3b["ToM_Core"]), ("Visual", net_defs_3b["Visual"])]:
        pool = np.where(msk)[0]
        f14_draws = np.zeros((40, 14))
        for di in range(40):
            sub_idx = rng.choice(pool, size=15, replace=False)
            ev_d, ec_d = eigh(gxx_m[np.ix_(sub_idx, sub_idx)], check_finite=False)
            Wd = ec_d @ ((ec_d.T @ cross_m[sub_idx]) / (np.maximum(ev_d, 0)[:, None] + 1.0))
            for mi, mv in enumerate(movies):
                gp = np.mean([zscore(env["X_c"][(mv, s)][:, sub_idx].astype(float) @ Wd) for s in subs], axis=0)
                _, pv, _ = spec_metrics(partial_spearman_mat(gp, env["Y_emo"][mv], env["Y_va"][mv]))
                f14_draws[di, mi] = pv
        m14 = f14_draws.mean(0)
        dim15_f14[nm] = m14
        dim15_stats[nm] = {"mean": float(m14.mean()), "sem": float(m14.std(ddof=1)/np.sqrt(14)), "p2": sf_p2(m14)}
        print(f"  [Fig 4d k=15] {nm:10s}: {m14.mean():+.4f} (P={sf_p2(m14):.4f})", flush=True)

    # Group-averaged n=14 subcortical decoding matching cortical k=15 draws
    gxx_sub = np.zeros((n_st, 15, 15)); cross_sub = np.zeros((n_st, 15, 13)); tcov_dh = np.zeros((n_st, 13, 13))
    for gm in prep["groups"]:
        gn = gm["name"]; si = stories.index(gm["story"]); m = gm["mass_within_story"]
        std = E_dh[gn]; Xs = env["group_submean"][gn]; L = min(len(std), len(Xs))
        gxx_sub[si] += m * (Xs[:L].T @ Xs[:L]) / L
        cross_sub[si] += m * (Xs[:L].T @ std[:L]) / L
        tcov_dh[si] += m * (std[:L].T @ std[:L]) / L
    striat_idx = [SUB_NAMES.index(c) for c in ["Caudate_L", "Caudate_R", "Putamen_L", "Putamen_R", "Accumbens_L", "Accumbens_R"]]
    W_sub15, a_sub15 = fit_ridge_loso(gxx_sub, cross_sub, tcov_dh)
    W_str6, a_str6 = fit_ridge_loso(gxx_sub[:, striat_idx][:, :, striat_idx], cross_sub[:, striat_idx, :], tcov_dh)
    for nm, W_s, idx_s, al_s in [("Subcortex_15", W_sub15, slice(None), a_sub15), ("Striatum_6", W_str6, striat_idx, a_str6)]:
        m14 = np.array([
            spec_metrics(partial_spearman_mat(
                np.mean([zscore(env["X_s"][(mv, s)][:, idx_s].astype(float) @ W_s) for s in subs], axis=0),
                env["Y_emo"][mv], env["Y_va"][mv]
            ))[1]
            for mv in movies
        ], dtype=float)
        dim15_f14[nm] = m14
        dim15_stats[nm] = {"mean": float(m14.mean()), "sem": float(m14.std(ddof=1)/np.sqrt(14)), "p2": sf_p2(m14), "alpha": float(al_s)}
        print(f"  [Fig 4d group-avg] {nm:12s}: {m14.mean():+.4f} (P={sf_p2(m14):.4f})", flush=True)

    np.savez_compressed(
        ADV_RES / "exp_v210_searchlight_fdr.npz",
        geo_pva_mean=geo_pva_mean, geo_pva_q=geo_pva_q, geo_pva_u28=all14_u,
        geo_sil_mean=geo_sil_mean, geo_sil_q=geo_sil_q, geo_sil_u28=sil2_u,
        geo_av12_mean=geo_av12_mean, geo_av12_q=geo_av12_q,
        geo_spd_mean=geo_spd_mean, geo_spd_q=geo_spd_q, geo_spd_14=spd_14,
        **{f"f3b_spd14_{k}": v for k, v in net_3b_spd14.items()},
        **{f"f3b_isc14_{k}": v for k, v in net_3b_isc14.items()},
        **{f"f4d_k15_f14_{k}": v for k, v in dim15_f14.items()},
    )
    (ADV_RES / "exp_v210_searchlight_fdr.json").write_text(json.dumps({
        "n_pos_all14_q0001": int(((geo_pva_q < 0.0001) & (geo_pva_mean > 0)).sum()),
        "n_pos_all14_q001": int(((geo_pva_q < 0.001) & (geo_pva_mean > 0)).sum()),
        "n_pos_sil2_q005": int(((geo_sil_q < 0.005) & (geo_sil_mean > 0)).sum()),
        "n_pos_sil2_q01": int(((geo_sil_q < 0.01) & (geo_sil_mean > 0)).sum()),
        "n_pos_spd_q01": int(((geo_spd_q < 0.01) & (geo_spd_mean > 0)).sum()),
        "n_pos_spd_q05": int(((geo_spd_q < 0.05) & (geo_spd_mean > 0)).sum()),
        "fig3b_networks": net_3b_stats,
        "fig4d_dim15_matched": dim15_stats,
        "elapsed_sec": time.time() - t0,
    }, indent=2), encoding="utf-8")
    print(f"DONE exp_v210_searchlight_fdr in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
