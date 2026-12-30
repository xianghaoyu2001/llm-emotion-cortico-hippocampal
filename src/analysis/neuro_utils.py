"""Shared neuroimaging and statistical utilities for the V210 cross-modal pipeline."""
import csv
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.signal import fftconvolve
from scipy.stats import gamma, rankdata

ROOT = Path(os.environ.get("DATA_ROOT", "./data_raw"))
SRC = ROOT / "preprocessed/emofilm_construct"
OUT_MAIN = Path(os.environ.get("OUTPUT_ROOT", "./outputs"))
RES_MAIN = OUT_MAIN / "results"
SUB_CACHE = OUT_MAIN / "emofilm_subcortex15"
RATINGS_CSV = Path(
    os.environ.get("RATINGS_CSV", str(ROOT / "emofilm_ratings/consensus_ratings_wide.csv"))
)
TRAIN210_DIR = Path(
    os.environ.get("TRAIN210_DIR", str(ROOT / "train210_states/concepts_first_batch_v1"))
)

EMOTIONS_13 = [
    "Anger", "Anxiety", "Fear", "Surprise", "Guilt", "Disgust", "Sad",
    "Regard", "Satisfaction", "WarmHeartedness", "Happiness", "Pride", "Love",
]
NEG_IDX = [EMOTIONS_13.index(e) for e in ["Anger", "Anxiety", "Fear", "Guilt", "Disgust", "Sad"]]
CTRL_VA = ["Good", "Bad", "IntenseEmotion", "Alert", "Suddenly"]
SILENT_FILMS = ["AfterTheRain", "BigBuckBunny"]
SUB_NAMES = [
    "Thalamus_L", "Caudate_L", "Putamen_L", "Pallidum_L", "BrainStem",
    "Hippocampus_L", "Amygdala_L", "Accumbens_L",
    "Thalamus_R", "Caudate_R", "Putamen_R", "Pallidum_R",
    "Hippocampus_R", "Amygdala_R", "Accumbens_R",
]
BILAT_PAIRS = [
    ("Hippocampus", ["Hippocampus_L", "Hippocampus_R"]),
    ("Amygdala", ["Amygdala_L", "Amygdala_R"]),
    ("Thalamus", ["Thalamus_L", "Thalamus_R"]),
    ("Pallidum", ["Pallidum_L", "Pallidum_R"]),
    ("Putamen", ["Putamen_L", "Putamen_R"]),
    ("Caudate", ["Caudate_L", "Caudate_R"]),
    ("Accumbens", ["Accumbens_L", "Accumbens_R"]),
    ("Brainstem", ["BrainStem"]),
]
AUDIO_START = {
    "black": 12.0, "bronx": 12.0, "pieman": 0.0, "sherlock": 4.5,
    "tunnel": 3.0, "merlin": 4.5, "notthefallintact": 4.5, "milkyway": 0.0, "lucy": 3.0,
}
TR_NARR = 1.5
TR_EMO = 1.3
OFF_MASK = ~np.eye(13, dtype=bool)
NEG_OFF = ~np.eye(len(NEG_IDX), dtype=bool)
ALPHAS = np.asarray([0.001, 0.01, 0.1, 1.0, 10.0, 100.0])
SIGNS_14 = np.array(list(itertools.product([-1, 1], repeat=14)))


def sf_p2(v):
    """Exact two-sided 2^14 sign-flip permutation P-value."""
    v = np.asarray(v, float)
    return float(np.mean(np.abs((SIGNS_14 * v[None, :]).mean(1)) >= abs(float(v.mean())) - 1e-15))


def sf_p1(v):
    """Exact one-sided 2^14 sign-flip permutation P-value."""
    v = np.asarray(v, float)
    return float(np.mean((SIGNS_14 * v[None, :]).mean(1) >= float(v.mean()) - 1e-15))


def zscore(m):
    m = np.asarray(m, float)
    if m.ndim == 1:
        return (m - m.mean()) / (m.std() + 1e-12)
    sd = m.std(0)
    ok = sd > 1e-8
    r = np.zeros_like(m)
    r[:, ok] = (m[:, ok] - m[:, ok].mean(0)) / sd[ok]
    return r


def filt001_fft(m, tr=TR_EMO):
    n = len(m)
    t = np.linspace(-1, 1, n)
    X = np.column_stack([np.ones(n), t, t * t])
    res = m - X @ np.linalg.lstsq(X, m, rcond=None)[0]
    freqs = np.fft.rfftfreq(n, tr)
    ft = np.fft.rfft(res, axis=0)
    ft[freqs < 0.01] = 0
    return np.fft.irfft(ft, n=n, axis=0)


def spearman_mat(A, B):
    Ar = np.apply_along_axis(rankdata, 0, A)
    Br = np.apply_along_axis(rankdata, 0, B)
    Ar -= Ar.mean(0)
    Br -= Br.mean(0)
    An = Ar / (np.sqrt((Ar ** 2).sum(0)) + 1e-12)
    Bn = Br / (np.sqrt((Br ** 2).sum(0)) + 1e-12)
    return An.T @ Bn


def partial_spearman_mat(A, B, C):
    Ar = np.apply_along_axis(rankdata, 0, A)
    Br = np.apply_along_axis(rankdata, 0, B)
    Cr = np.apply_along_axis(rankdata, 0, C)
    X = np.column_stack([np.ones(len(C)), Cr])
    A_res = Ar - X @ np.linalg.lstsq(X, Ar, rcond=None)[0]
    B_res = Br - X @ np.linalg.lstsq(X, Br, rcond=None)[0]
    An = A_res / (np.sqrt((A_res ** 2).sum(0)) + 1e-12)
    Bn = B_res / (np.sqrt((B_res ** 2).sum(0)) + 1e-12)
    return An.T @ Bn


def spec_metrics(M):
    d = float(np.mean(np.diag(M)))
    o = float(np.mean(M[OFF_MASK]))
    ns = M[np.ix_(NEG_IDX, NEG_IDX)]
    wn = float(np.mean(np.diag(ns)) - np.mean(ns[NEG_OFF]))
    return d, d - o, wn


def effective_rank(mat):
    s = np.linalg.svd(mat, compute_uv=False)
    p = (s ** 2) / (np.sum(s ** 2) + 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def fit_ridge_loso(gxx_st, cross_st, tcov_st):
    n_st, P, _ = cross_st.shape
    losses = np.zeros((n_st, len(ALPHAS)))
    for i in range(n_st):
        ev, ec = eigh(np.mean(np.delete(gxx_st, i, axis=0), axis=0), check_finite=False)
        ev = np.maximum(ev, 0.0)
        pt_tr = ec.T @ np.mean(np.delete(cross_st, i, axis=0), axis=0)
        pt_te = ec.T @ cross_st[i]
        w = pt_tr[:, None, :] / (ev[:, None, None] + ALPHAS[None, :, None])
        cp = (gxx_st[i] @ w.reshape(P, -1)).reshape(w.shape)
        losses[i] = (
            np.trace(tcov_st[i])
            - 2 * np.sum(w * pt_te[:, None, :], axis=(0, 2))
            + np.sum(w * cp, axis=(0, 2))
        ) / 13.0
    alpha = float(ALPHAS[int(np.argmin(losses.mean(0)))])
    ev_f, ec_f = eigh(gxx_st.mean(0), check_finite=False)
    ev_f = np.maximum(ev_f, 0.0)
    W = ec_f @ ((ec_f.T @ cross_st.mean(0)) / (ev_f[:, None] + alpha))
    return W, alpha


def build_tr_traj_all(env, word_13d_by_variant):
    """Build HRF-convolved, z-scored Narratives TR trajectories per story variant."""
    prep = env["prep"]
    t_hrf_n = np.arange(0.0, 32.0, TR_NARR)
    hrf_n = gamma.pdf(t_hrf_n, 6) - gamma.pdf(t_hrf_n, 16) / 6.0
    hrf_n /= hrf_n.sum()
    E_grp = {}
    for gmeta in prep["groups"]:
        gname = gmeta["name"]
        st, var, first, end, f0, f1, starts, n_full = env["group_meta"][gname]
        w_vals = word_13d_by_variant[f"{st}_{var}"].astype(float)
        vw = (starts >= first) & (starts < end)
        bins = np.clip((starts[vw] / TR_NARR).astype(int), 0, n_full - 1)
        tr_m = np.zeros((n_full, w_vals.shape[1]))
        cnt = np.zeros(n_full, dtype=int)
        np.add.at(tr_m, bins, w_vals[vw])
        np.add.at(cnt, bins, 1)
        ne = cnt > 0
        tr_m[ne] /= cnt[ne, None]
        Y_tr = fftconvolve(tr_m, hrf_n[:, None], mode="full", axes=0)[:n_full][f0:f1]
        E_grp[gname] = zscore(Y_tr)
    return E_grp


def fit_sub_Wenc_narr(env, E_grp, alpha=1.0):
    prep = env["prep"]
    stories = env["stories"]
    n_st = len(stories)
    d = next(iter(E_grp.values())).shape[1]
    ge_sub = np.zeros((n_st, d, 15))
    gee = np.zeros((n_st, d, d))
    for gmeta in prep["groups"]:
        gname = gmeta["name"]
        si = stories.index(gmeta["story"])
        m = gmeta["mass_within_story"]
        std = E_grp[gname]
        Xsub = env["group_submean"][gname]
        L = min(len(std), len(Xsub))
        ge_sub[si] += m * (std[:L].T @ Xsub[:L]) / L
        gee[si] += m * (std[:L].T @ std[:L]) / L
    ev, ec = eigh(gee.mean(0), check_finite=False)
    ev = np.maximum(ev, 0.0)
    W_enc = ec @ ((ec.T @ ge_sub.mean(0)) / (ev[:, None] + alpha))
    return W_enc, gee.mean(0), ge_sub.mean(0)


def eval_sub_matrix(env, W_enc, use_va_ctrl=True):
    """Evaluate subcortical encoding model across all 28 viewers and 14 films."""
    movies = env["movies"]
    subs = env["subs"]
    R = np.zeros((len(subs), len(movies), 15))
    for mi, mv in enumerate(movies):
        Ps = zscore(env["Y_emo"][mv]) @ W_enc
        Q = env["Q_lin"][mv]
        Pp = (Ps - Q @ (Q.T @ Ps)) if use_va_ctrl else (Ps - Ps.mean(0, keepdims=True))
        Ppn = np.linalg.norm(Pp, axis=0) + 1e-12
        for ui, s in enumerate(subs):
            Xs_m = env["X_s"][(mv, s)].astype(float)
            Xp = (Xs_m - Q @ (Q.T @ Xs_m)) if use_va_ctrl else (Xs_m - Xs_m.mean(0, keepdims=True))
            R[ui, mi] = (Pp * Xp).sum(0) / (Ppn * (np.linalg.norm(Xp, axis=0) + 1e-12))
    return R


def fit_wc_W(env, word_13d_by_variant):
    prep = env["prep"]
    stories = env["stories"]
    gxx = env["gxx"]
    E_grp = build_tr_traj_all(env, word_13d_by_variant)
    n_st = len(stories)
    cross = np.zeros((n_st, 1000, 13))
    tcov = np.zeros((n_st, 13, 13))
    for gmeta in prep["groups"]:
        gname = gmeta["name"]
        si = stories.index(gmeta["story"])
        m = gmeta["mass_within_story"]
        std = E_grp[gname]
        Xs = env["group_xsum"][gname]
        L = min(len(std), len(Xs))
        cross[si] += (Xs[:L].T @ std[:L]) / L
        tcov[si] += m * (std[:L].T @ std[:L]) / L
    W_wc, _ = fit_ridge_loso(gxx, cross, tcov)
    return W_wc


def load_brain_env():
    prep = json.loads((SRC / "preparation.json").read_text())
    stories = prep["stories"]
    inv = prep["movie_inventory"]
    movies = sorted({r["movie"] for r in inv})
    subs = sorted({r["sub"] for r in inv})
    gxx = np.load(SRC / "cache/narratives_brain_covariance.npz")["gxx"]

    v5 = np.load(RES_MAIN / "cortical_atlas_masks.npz", allow_pickle=True)
    masks = {
        "ToM_Core": v5["is_tom_core"].astype(bool),
        "Bilat_TPJ": v5["is_tpj_bilat"].astype(bool),
        "Ant_STS": v5["is_tp_ant"].astype(bool),
        "Post_TPJ": v5["is_tp_post"].astype(bool),
        "Visual": np.array([str(n).startswith("Vis") for n in v5["parcel_nets"]], dtype=bool),
        "Control": np.array([str(n).startswith("Cont") for n in v5["parcel_nets"]], dtype=bool),
        "DMN": np.array([str(n).startswith("Default") for n in v5["parcel_nets"]], dtype=bool),
        "Salience": np.array([str(n).startswith("SalVentAttn") for n in v5["parcel_nets"]], dtype=bool),
    }

    story_variants = {}
    for g in prep["groups"]:
        st, var = g["story"], g["variant"]
        key = f"{st}_{var}"
        if key in story_variants:
            continue
        sp = (
            (ROOT / "v3/states" / f"{st}.npz")
            if var in ("intact", "original")
            else (ROOT / f"preprocessed/narratives_variants/states/milkyway{var}.npz")
        )
        with np.load(sp, allow_pickle=False) as z:
            story_variants[key] = {"words": z["words"].astype(str), "starts": z["starts"].astype(float)}

    source_dir = ROOT / "preprocessed/narratives_metadata"
    expected = json.loads((source_dir / "analysis_manifest.json").read_text())["expected_subjects"]
    onsets = json.loads((ROOT / "v3/onsets.json").read_text())
    conditions = {}
    with (source_dir / "participants.tsv").open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            for task, cond in zip(row["task"].split(","), row["condition"].split(",")):
                conditions[(row["participant_id"], task)] = cond

    sub_cache_narr = {st: np.load(ROOT / f"v3/subcortex/{st}_bold.npz", allow_pickle=True) for st in stories}
    narr_sub_names = sub_cache_narr["black"]["names"].astype(str).tolist()
    perm_narr_sub = [narr_sub_names.index(nm) for nm in SUB_NAMES]

    group_xsum, group_xmean, group_submean, group_meta = {}, {}, {}, {}
    for gmeta in prep["groups"]:
        gname = gmeta["name"]
        story, variant = gmeta["story"], gmeta["variant"]
        f0, stp = gmeta["first_audio_tr"], gmeta["stop_audio_tr"]
        scanner_off = int(round(AUDIO_START[story] / TR_NARR))
        n_story_subs = len(expected[story])
        starts = story_variants[f"{story}_{variant}"]["starts"]
        n_full = int(np.floor((starts.max() + 2) / TR_NARR)) + 1
        xsum = None
        first_s = None
        end_s = None
        n_var_subs = 0
        for sub in expected[story]:
            sub_var = conditions[(sub, story)] if story == "milkyway" else "intact"
            if sub_var != variant:
                continue
            paths = sorted((ROOT / "v3/parcels" / story).glob(sub + "*.npz"))
            if first_s is None:
                ev0 = onsets[
                    f"{sub}|{story}|"
                    + (("_run-" + paths[0].stem.split("_run-")[1]) if "_run-" in paths[0].stem else "")
                ]
                first_s = float(ev0["onset"]) - AUDIO_START[story]
                end_s = first_s + float(ev0["duration"])
            bolds = [np.load(p, allow_pickle=False)["bold"].astype(float) for p in paths]
            min_len = min(len(b) for b in bolds)
            b = np.mean([x[:min_len] for x in bolds], axis=0)
            sl = b[f0 + scanner_off:stp + scanner_off]
            xz = zscore(sl)
            xsum = xz.copy() if xsum is None else (xsum[:min(len(xsum), len(xz))] + xz[:min(len(xsum), len(xz))])
            n_var_subs += 1
        group_xsum[gname] = xsum / n_story_subs
        group_xmean[gname] = zscore(xsum / max(n_var_subs, 1))
        zs_sub = sub_cache_narr[story]
        arr_s = zs_sub["bold"][:, f0:stp, :][:, :, perm_narr_sub]
        group_submean[gname] = zscore(arr_s.mean(0).astype(float))
        group_meta[gname] = (story, variant, first_s, end_s, f0, stp, starts, n_full)

    t_hrf_e = np.arange(0.0, 32.0, 1.0)
    hrf_e = gamma.pdf(t_hrf_e, 6) - gamma.pdf(t_hrf_e, 16) / 6.0
    hrf_e /= hrf_e.sum()
    ALL_COLS = EMOTIONS_13 + CTRL_VA
    df_r = pd.read_csv(RATINGS_CSV)
    Y_emo, Y_va, Q_lin = {}, {}, {}
    for mv in movies:
        sub_df = df_r[df_r["movie"] == mv].sort_values("time")
        raw = sub_df[ALL_COLS].to_numpy(float)
        t_1hz = sub_df["time"].to_numpy(float)
        conv = fftconvolve(raw, hrf_e[:, None], mode="full", axes=0)[:len(raw)]
        n_tr = next(r["n_samples"] for r in inv if r["movie"] == mv)
        cf = filt001_fft(
            np.column_stack([np.interp(np.arange(n_tr) * TR_EMO, t_1hz, conv[:, k]) for k in range(len(ALL_COLS))])
        )
        Y_emo[mv] = cf[:, :13]
        Y_va[mv] = cf[:, 13:]
        Xva = np.column_stack([np.ones(len(Y_va[mv])), zscore(Y_va[mv])])
        Q_lin[mv], _ = np.linalg.qr(Xva)

    X_c, X_s = {}, {}
    for row in inv:
        mv, sub, n = row["movie"], row["sub"], row["n_samples"]
        with np.load(row["source"], allow_pickle=False) as d:
            key = "bold" if "bold" in d.files else [k for k in d.files if d[k].ndim == 2][0]
            X_c[(mv, sub)] = filt001_fft(zscore(d[key][:n].astype(float))).astype(np.float32)
        sp = SUB_CACHE / f"{sub}_{mv}.npz"
        with np.load(sp, allow_pickle=False) as d:
            X_s[(mv, sub)] = filt001_fft(zscore(d["bold"][:n].astype(float))).astype(np.float32)

    return {
        "prep": prep, "stories": stories, "movies": movies, "subs": subs,
        "gxx": gxx, "masks": masks, "story_variants": story_variants,
        "group_xsum": group_xsum, "group_xmean": group_xmean,
        "group_submean": group_submean, "group_meta": group_meta,
        "Y_emo": Y_emo, "Y_va": Y_va, "Q_lin": Q_lin, "X_c": X_c, "X_s": X_s,
    }


def evaluate_narratives_13d_on_emofilm(env, word_13d_by_variant):
    """Zero-shot cross-modal evaluation from Narratives 13D word trajectories to Emo-FilM."""
    prep = env["prep"]
    stories = env["stories"]
    movies = env["movies"]
    subs = env["subs"]
    gxx = env["gxx"]
    masks = env["masks"]
    t_hrf_n = np.arange(0.0, 32.0, TR_NARR)
    hrf_n = gamma.pdf(t_hrf_n, 6) - gamma.pdf(t_hrf_n, 16) / 6.0
    hrf_n /= hrf_n.sum()

    n_st = len(stories)
    cross = np.zeros((n_st, 1000, 13))
    tcov = np.zeros((n_st, 13, 13))
    ge_sub = np.zeros((n_st, 13, 15))
    gee = np.zeros((n_st, 13, 13))

    for gmeta in prep["groups"]:
        gname = gmeta["name"]
        si = stories.index(gmeta["story"])
        m = gmeta["mass_within_story"]
        st, var, first, end, f0, f1, starts, n_full = env["group_meta"][gname]
        w_vals = word_13d_by_variant[f"{st}_{var}"].astype(float)
        vw = (starts >= first) & (starts < end)
        bins = np.clip((starts[vw] / TR_NARR).astype(int), 0, n_full - 1)
        tr_m = np.zeros((n_full, 13))
        cnt = np.zeros(n_full, dtype=int)
        np.add.at(tr_m, bins, w_vals[vw])
        np.add.at(cnt, bins, 1)
        ne = cnt > 0
        tr_m[ne] /= cnt[ne, None]
        Y_tr = fftconvolve(tr_m, hrf_n[:, None], mode="full", axes=0)[:n_full][f0:f1]
        Xs = env["group_xsum"][gname]
        L = min(len(Y_tr), len(Xs))
        Y_tr = Y_tr[:L]
        Xs = Xs[:L]
        c = Y_tr - Y_tr.mean(0)
        std = c / np.maximum(c.std(0), 1e-8)
        cross[si] += (Xs.T @ std) / L
        tcov[si] += m * (std.T @ std) / L
        Xsub = env["group_submean"][gname][:L]
        L2 = min(len(std), len(Xsub))
        ge_sub[si] += m * (std[:L2].T @ Xsub[:L2]) / L2
        gee[si] += m * (std[:L2].T @ std[:L2]) / L2

    W_wc, _ = fit_ridge_loso(gxx, cross, tcov)
    sp14, pva14, neg14, neg_pva14, sil_pva = [], [], [], [], []
    for mv in movies:
        gp = np.mean([zscore(env["X_c"][(mv, s)] @ W_wc) for s in subs], axis=0)
        _, sp, wn = spec_metrics(spearman_mat(gp, env["Y_emo"][mv]))
        _, pv, wnp = spec_metrics(partial_spearman_mat(gp, env["Y_emo"][mv], env["Y_va"][mv]))
        sp14.append(sp)
        pva14.append(pv)
        neg14.append(wn)
        neg_pva14.append(wnp)
        if mv in SILENT_FILMS:
            sil_pva.append(pv)

    roi_res = {}
    for rname in ["ToM_Core", "Bilat_TPJ", "Ant_STS", "Visual"]:
        rm = masks[rname]
        W_r, _ = fit_ridge_loso(gxx[:, rm][:, :, rm], cross[:, rm, :], tcov)
        sub_all14 = np.zeros(len(subs))
        sub_av12 = np.zeros(len(subs))
        sub_sil2 = np.zeros(len(subs))
        for si_s, s in enumerate(subs):
            vals_av, vals_sil = [], []
            for mv in movies:
                pred = zscore(env["X_c"][(mv, s)][:, rm] @ W_r)
                _, pv, _ = spec_metrics(partial_spearman_mat(pred, env["Y_emo"][mv], env["Y_va"][mv]))
                if mv in SILENT_FILMS:
                    vals_sil.append(pv)
                else:
                    vals_av.append(pv)
            sub_av12[si_s] = np.mean(vals_av)
            sub_sil2[si_s] = np.mean(vals_sil)
            sub_all14[si_s] = (12 * sub_av12[si_s] + 2 * sub_sil2[si_s]) / 14.0
        roi_res[rname] = {
            "all14_mean": float(sub_all14.mean()),
            "av12_mean": float(sub_av12.mean()),
            "sil2_mean": float(sub_sil2.mean()),
            "sil2_sub28": sub_sil2.tolist(),
            "av12_sub28": sub_av12.tolist(),
        }

    ev_e, ec_e = eigh(gee.mean(0), check_finite=False)
    ev_e = np.maximum(ev_e, 0.0)
    W_enc_s = ec_e @ ((ec_e.T @ ge_sub.mean(0)) / (ev_e[:, None] + 1.0))
    enc_sub28 = np.zeros((len(subs), 15))
    for mv in movies:
        Ps = zscore(env["Y_emo"][mv]) @ W_enc_s
        Q = env["Q_lin"][mv]
        Pp = Ps - Q @ (Q.T @ Ps)
        Ppn = np.linalg.norm(Pp, axis=0) + 1e-12
        for si_s, s in enumerate(subs):
            Xs_m = env["X_s"][(mv, s)].astype(float)
            Xp = Xs_m - Q @ (Q.T @ Xs_m)
            enc_sub28[si_s] += (Pp * Xp).sum(0) / (Ppn * (np.linalg.norm(Xp, axis=0) + 1e-12)) / 14.0
    hipp_28 = enc_sub28[:, [SUB_NAMES.index("Hippocampus_L"), SUB_NAMES.index("Hippocampus_R")]].mean(1)
    amyg_28 = enc_sub28[:, [SUB_NAMES.index("Amygdala_L"), SUB_NAMES.index("Amygdala_R")]].mean(1)

    return {
        "wc_spec": float(np.mean(sp14)), "wc_spec_p": sf_p1(sp14), "wc_spec_14": sp14,
        "wc_pva": float(np.mean(pva14)), "wc_pva_p": sf_p1(pva14), "wc_pva_14": pva14,
        "wc_wneg": float(np.mean(neg14)), "wc_wneg_p": sf_p1(neg14), "wc_wneg_14": neg14,
        "wc_wneg_pva": float(np.mean(neg_pva14)),
        "wc_sil2_pva": float(np.mean(sil_pva)),
        "rois": roi_res,
        "hipp_mean": float(hipp_28.mean()), "hipp_sub28": hipp_28.tolist(),
        "amyg_mean": float(amyg_28.mean()), "amyg_sub28": amyg_28.tolist(),
    }
