#!/usr/bin/env python3
"""
V210 Master Multi-Model Pipeline (GPU pipeline):
Extracts uniform 210-scene (2,730-passage) V210 emotion subspaces + Narratives word-level
13D trajectories (BOTH ctx and diff = ctx - iso) across ALL 8 open-weight checkpoints
spanning 4 architectures and 3 same-backbone Base/Instruct(+Abliterated) families:
  1. Llama-3.1-8B-Base        (32L, L4..32 step 4; primary L16)
  2. Llama-3.1-8B-Instruct    (32L, L4..32 step 4; matched L16)
  3. Llama-3.2-3B-Instruct    (28L, L4..28 step 4)
  4. Qwen2.5-3B-Base          (36L, L4..36 step 4; matched L24)
  5. Qwen2.5-3B-Instruct      (36L, L4..36 step 4; matched L24)
  6. Qwen3-4B-Base            (36L, L4..36 step 4; matched L24 & L36)
  7. Qwen3-4B                 (36L, L4..36 step 4; matched L24 & L36)
  8. Qwen3-4B-Abliterated     (36L, L4..36 step 4; matched L24 & L36)

Then evaluates ALL 8 models (both diff and ctx modes) on Narratives -> Emo-FilM:
  - Full layer-depth curves (Overall, Beyond VA, Within-6-Neg, Within-6-Neg Beyond VA,
    Dialogue-Free 2 films, Bilat Hippocampus [alpha=1 & alpha=30, raw & ctrl VA], Amygdala)
  - 14-film per-film arrays for exact 2^14 two-sided sign-flip tests & error bars
  - Cross-model convergence:
      (a) 13,000-element cortical ridge decoder weight-matrix Pearson r
      (b) Direct inter-model Narratives 13D emotion trajectory correlation corr(E_A, E_B)
          (addressing shared-brain-Gram-matrix concern!)
      (c) Parcel-wise 13->1 Emo-FilM encoding r across all 1,000 Schaefer parcels (Fig. 5c)
  - Same-backbone Base vs Instruct vs Abliterated paired tests (14-film exact P_sf + 28-viewer paired t)
"""
import os
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[v] = "1"

import json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import eigh
from scipy.signal import fftconvolve
from scipy.stats import gamma, pearsonr, ttest_1samp, ttest_rel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(os.environ.get("DATA_ROOT", "./data_raw"))
OUT_MAIN = Path(os.environ.get("OUTPUT_ROOT", "./outputs"))
ADV = OUT_MAIN / "v210"
ADV_RES = ADV / "results"
CACHE_DIR = ADV_RES / "v210_caches"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neuro_utils import (
    EMOTIONS_13, SILENT_FILMS, SUB_NAMES, TR_NARR,
    load_brain_env, partial_spearman_mat, sf_p2, spearman_mat, spec_metrics, zscore,
)
from neuro_utils import ALPHAS, effective_rank, fit_ridge_loso

RECORDS_210 = Path(os.environ.get("SCENARIO_JSONL", "./data/records_210.jsonl"))
EMO_LOWER = [e.lower() for e in EMOTIONS_13]

MODEL_SPECS = [
    ("Llama-3.1-8B-Base",     "llama31_8b_base",     os.path.join(os.environ.get("MODEL_ROOT", "./models"), "model"), [3, 7, 11, 15, 19, 23, 27, 31], 16),
    ("Llama-3.1-8B-Instruct", "llama31_8b_instruct", str(ADV / "models/Llama-3.1-8B-Instruct"),                                                           [3, 7, 11, 15, 19, 23, 27, 31], 16),
    ("Llama-3.2-3B-Instruct", "llama32_3b_instruct", os.path.join(os.environ.get("MODEL_ROOT", "./models"), "Llama-3.2-3B-Instruct"),                         [3, 7, 11, 15, 19, 23, 27],     16),
    ("Qwen2.5-3B-Base",       "qwen25_3b_base",      str(ADV / "models/Qwen2.5-3B-Base"),                                                                 [3, 7, 11, 15, 19, 23, 27, 31, 35], 24),
    ("Qwen2.5-3B-Instruct",   "qwen25_3b_instruct",  os.path.join(os.environ.get("MODEL_ROOT", "./models"), "Qwen2.5-3B-Instruct"),                           [3, 7, 11, 15, 19, 23, 27, 31, 35], 24),
    ("Qwen3-4B-Base",         "qwen3_4b_base",       str(ADV / "models/Qwen3-4B-Base"),                                                                   [3, 7, 11, 15, 19, 23, 27, 31, 35], 24),
    ("Qwen3-4B",              "qwen3_4b",            os.path.join(os.environ.get("MODEL_ROOT", "./models"), "Qwen3-4B"),                                      [3, 7, 11, 15, 19, 23, 27, 31, 35], 24),
    ("Qwen3-4B-Abliterated",  "qwen3_4b_abliterated",os.path.join(os.environ.get("MODEL_ROOT", "./models"), "Huihui-Qwen3-4B-abliterated"),                   [3, 7, 11, 15, 19, 23, 27, 31, 35], 24),
]


@torch.no_grad()
def extract_model_v210(model_name, slug, model_path, layers_sel, story_variants, recs):
    cache_path = CACHE_DIR / f"{slug}_v210_narratives_13d.npz"
    if cache_path.exists():
        print(f"[{model_name}] Loading existing V210 cache {cache_path}", flush=True)
        return np.load(cache_path, allow_pickle=True)

    t0 = time.time()
    print(f"\n[{model_name}] Extracting V210 (2,730 passages + Narratives) from {model_path}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.eval()
    device = torch.device("cuda:0")

    # Sort 2,730 scenario passages by token length for minimal padding waste (BS=64 -> ~43 batches!)
    raw_tok_lens = [len(tok(r["text"], add_special_tokens=False)["input_ids"]) for r in recs]
    order_sc = np.argsort(raw_tok_lens).tolist()
    inv_order_sc = np.empty(len(recs), dtype=np.int64)
    for pos_i, orig_i in enumerate(order_sc):
        inv_order_sc[orig_i] = pos_i

    sc_ids, sc_masks = [], []
    BS_SC = 48
    for i in range(0, len(order_sc), BS_SC):
        batch_texts = [recs[idx]["text"] for idx in order_sc[i:i+BS_SC]]
        enc = tok(batch_texts, return_tensors="pt", padding=True, add_special_tokens=False)
        sc_ids.append(enc["input_ids"]); sc_masks.append(enc["attention_mask"])

    PUNCT = '.,!?;:"\'()[]'
    MAX_LEN, STRIDE = 2048, 1024
    chunk_ids, chunk_meta = [], []
    all_uniq = set()
    for key, info in story_variants.items():
        words = info["words"]
        for w in words:
            all_uniq.add(w.strip(PUNCT).lower())
        spans, parts, pos = [], [], 0
        for wi, w in enumerate(words):
            if wi > 0:
                parts.append(" "); pos += 1
            parts.append(w); spans.append((pos, pos + len(w))); pos += len(w)
        enc = tok("".join(parts), return_offsets_mapping=True, add_special_tokens=False)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        w_ends = np.array([s[1] for s in spans])
        tok2w = np.array([min(max(int(np.searchsorted(w_ends, 0.5*(a+b), side="right")), 0), len(words)-1) for a, b in offs], dtype=np.int64)
        L, st_p = len(ids), 0
        while st_p < L:
            en_p = min(st_p + MAX_LEN, L)
            kf = 0 if st_p == 0 else (MAX_LEN - STRIDE)
            chunk_ids.append(torch.tensor([ids[st_p:en_p]], dtype=torch.long))
            chunk_meta.append((key, tok2w[st_p + kf:en_p], kf))
            if en_p == L:
                break
            st_p += STRIDE

    uniq_list = sorted(all_uniq)
    uniq_idx = {w: i for i, w in enumerate(uniq_list)}
    w_ids, w_masks, w_word_masks = [], [], []
    prefix_len = len(tok("Word:", add_special_tokens=False)["input_ids"])
    for i in range(0, len(uniq_list), 64):
        texts = ["Word: " + (w if w else "a") for w in uniq_list[i:i+64]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        w_ids.append(enc["input_ids"]); w_masks.append(enc["attention_mask"])
        wm = enc["attention_mask"].clone(); wm[:, :prefix_len] = 0
        w_word_masks.append(wm)

    embed = model.model.embed_tokens.to(device)
    rotary = model.model.rotary_emb.to(device)
    H_sc = [embed(c.to(device)).cpu() for c in sc_ids]
    P_sc = [torch.arange(c.shape[1], dtype=torch.long).unsqueeze(0) for c in sc_ids]
    H_ch = [embed(c.to(device)).cpu() for c in chunk_ids]
    P_ch = [torch.arange(c.shape[1], dtype=torch.long).unsqueeze(0) for c in chunk_ids]
    H_w  = [embed(c.to(device)).cpu() for c in w_ids]
    P_w  = [torch.arange(c.shape[1], dtype=torch.long).unsqueeze(0) for c in w_ids]
    embed.to("cpu"); torch.cuda.empty_cache()

    groups_by_id = defaultdict(list)
    for idx, r in enumerate(recs):
        groups_by_id[r["group_id"]].append((idx, EMO_LOWER.index(r["emotion"].lower())))

    n_layers = len(model.model.layers)
    save_dict = {"layers": np.array(layers_sel), "n_total_layers": np.array(n_layers)}

    for l_idx in range(n_layers):
        layer = model.model.layers[l_idx].to(device)
        sc_means_sorted = []
        for bi in range(len(H_sc)):
            h = H_sc[bi].to(device); p = P_sc[bi].to(device); pe = rotary(h, p)
            am = sc_masks[bi]; B, L = am.shape
            causal = torch.triu(torch.full((L, L), float("-inf"), device=device, dtype=h.dtype), diagonal=1)
            pad_m = torch.where(am.to(device) == 1, torch.tensor(0.0, device=device, dtype=h.dtype), torch.tensor(float("-inf"), device=device, dtype=h.dtype))
            out = layer(h, attention_mask=causal[None, None] + pad_m[:, None, None, :], position_ids=p, position_embeddings=pe)
            hn = out[0] if isinstance(out, tuple) else out
            H_sc[bi] = hn.cpu()
            if l_idx in layers_sel:
                m = am.to(device).float().unsqueeze(-1)
                sc_means_sorted.append(((hn.float() * m).sum(1) / m.sum(1).clamp(min=1.0)).cpu().numpy())

        V_l = None
        if l_idx in layers_sel:
            X_sc_sorted = np.concatenate(sc_means_sorted, axis=0)
            X_sc = X_sc_sorted[inv_order_sc]  # restore original recs order!
            rel = np.zeros((13, X_sc.shape[1]), dtype=np.float64); cnt = np.zeros(13)
            for gid, pairs in groups_by_id.items():
                gm = X_sc[[p[0] for p in pairs]].mean(0)
                for idx, ei in pairs:
                    rel[ei] += (X_sc[idx] - gm); cnt[ei] += 1
            rel /= cnt[:, None]
            # Row-unit normalize (uniform scale-free geometry across layers & architectures)
            rel_u = rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-12)
            save_dict[f"V13_L{l_idx+1}"] = rel_u.astype(np.float32)
            V_l = torch.tensor(rel_u, device=device, dtype=torch.float32)
            sp_ctx = {k: np.zeros((len(story_variants[k]["words"]), 13), dtype=np.float64) for k in story_variants}
            sp_cnt = {k: np.zeros(len(story_variants[k]["words"]), dtype=np.int64) for k in story_variants}
            wp_iso = []

        for ci in range(len(H_ch)):
            h = H_ch[ci].to(device); p = P_ch[ci].to(device); pe = rotary(h, p)
            out = layer(h, attention_mask=None, position_ids=p, position_embeddings=pe)
            hn = out[0] if isinstance(out, tuple) else out
            H_ch[ci] = hn.cpu()
            if V_l is not None:
                key, t2w, kf = chunk_meta[ci]
                proj = (hn[0, kf:].float() @ V_l.T).cpu().numpy()
                np.add.at(sp_ctx[key], t2w, proj); np.add.at(sp_cnt[key], t2w, 1)

        for wi in range(len(H_w)):
            h = H_w[wi].to(device); p = P_w[wi].to(device); pe = rotary(h, p)
            am = w_masks[wi]; B, L = am.shape
            causal = torch.triu(torch.full((L, L), float("-inf"), device=device, dtype=h.dtype), diagonal=1)
            pad_m = torch.where(am.to(device) == 1, torch.tensor(0.0, device=device, dtype=h.dtype), torch.tensor(float("-inf"), device=device, dtype=h.dtype))
            out = layer(h, attention_mask=causal[None, None] + pad_m[:, None, None, :], position_ids=p, position_embeddings=pe)
            hn = out[0] if isinstance(out, tuple) else out
            H_w[wi] = hn.cpu()
            if V_l is not None:
                m = w_word_masks[wi].to(device).float().unsqueeze(-1)
                mh = (hn.float() * m).sum(1) / m.sum(1).clamp(min=1.0)
                wp_iso.append((mh @ V_l.T).cpu().numpy())

        if V_l is not None:
            iso_mat = np.concatenate(wp_iso, axis=0)
            for key, info in story_variants.items():
                w_ctx = (sp_ctx[key] / np.maximum(sp_cnt[key], 1)[:, None]).astype(np.float32)
                w_iso = np.stack([iso_mat[uniq_idx[w.strip(PUNCT).lower()]] for w in info["words"]], axis=0).astype(np.float32)
                save_dict[f"ctx_L{l_idx+1}_{key}"] = w_ctx
                save_dict[f"iso_L{l_idx+1}_{key}"] = w_iso
                save_dict[f"diff_L{l_idx+1}_{key}"] = (w_ctx - w_iso).astype(np.float32)
            print(f"  [{model_name}] L{l_idx+1}/{n_layers} extracted ({time.time()-t0:.1f}s)", flush=True)

        layer.to("cpu"); del layer; torch.cuda.empty_cache()

    rotary.to("cpu"); del model, H_sc, H_ch, H_w; torch.cuda.empty_cache()
    np.savez_compressed(cache_path, **save_dict)
    print(f"[{model_name}] Saved V210 cache -> {cache_path} ({time.time()-t0:.1f}s)", flush=True)
    return np.load(cache_path, allow_pickle=True)


def fit_ridge_loso_fast(gxx_st, cross_st, tcov_st, full_ev, full_ec, folds):
    n_st, P, _ = cross_st.shape
    losses = np.zeros((n_st, len(ALPHAS)))
    for i in range(n_st):
        ev, ec = folds[i]
        pt_tr = ec.T @ np.mean(np.delete(cross_st, i, axis=0), axis=0)
        pt_te = ec.T @ cross_st[i]
        w = pt_tr[:, None, :] / (ev[:, None, None] + ALPHAS[None, :, None])
        cp = (gxx_st[i] @ w.reshape(P, -1)).reshape(w.shape)
        losses[i] = (np.trace(tcov_st[i]) - 2 * np.sum(w * pt_te[:, None, :], axis=(0, 2)) + np.sum(w * cp, axis=(0, 2))) / 13.0
    alpha = float(ALPHAS[int(np.argmin(losses.mean(0)))])
    W = full_ec @ ((full_ec.T @ cross_st.mean(0)) / (full_ev[:, None] + alpha))
    return W, alpha


def eval_layer_full(mdata, l_num, mode, env, hrf_n, full_ev, full_ec, folds, do_rois=False):
    prep = env["prep"]; stories = env["stories"]; movies = env["movies"]; subs = env["subs"]
    gxx = env["gxx"]; masks = env["masks"]
    n_st = len(stories)
    cross = np.zeros((n_st, 1000, 13))
    tcov = np.zeros((n_st, 13, 13))
    ge_sub = np.zeros((n_st, 13, 15))
    gee = np.zeros((n_st, 13, 13))
    E_grp = {}

    for gmeta in prep["groups"]:
        gname = gmeta["name"]; si = stories.index(gmeta["story"]); m = gmeta["mass_within_story"]
        st, var, first, end, f0, f1, starts, n_full = env["group_meta"][gname]
        w_vals = mdata[f"{mode}_L{l_num}_{st}_{var}"].astype(float)
        vw = (starts >= first) & (starts < end)
        bins = np.clip((starts[vw] / TR_NARR).astype(int), 0, n_full - 1)
        tr_m = np.zeros((n_full, 13)); cnt = np.zeros(n_full, dtype=int)
        np.add.at(tr_m, bins, w_vals[vw]); np.add.at(cnt, bins, 1)
        ne = cnt > 0; tr_m[ne] /= cnt[ne, None]
        Y_tr = fftconvolve(tr_m, hrf_n[:, None], mode="full", axes=0)[:n_full][f0:f1]
        Xs = env["group_xsum"][gname]
        L = min(len(Y_tr), len(Xs))
        std = zscore(Y_tr[:L])
        E_grp[gname] = std
        cross[si] += (Xs[:L].T @ std) / L
        tcov[si] += m * (std.T @ std) / L
        Xsub = env["group_submean"][gname][:L]
        L2 = min(len(std), len(Xsub))
        ge_sub[si] += m * (std[:L2].T @ Xsub[:L2]) / L2
        gee[si] += m * (std[:L2].T @ std[:L2]) / L2

    # Whole-cortex ridge decoder (LOSO alpha)
    W_wc, alpha_wc = fit_ridge_loso_fast(gxx, cross, tcov, full_ev, full_ec, folds)
    sp14, pva14, wn14, wnp14, sil_pva = [], [], [], [], []
    gp_by_mv = {}
    for mv in movies:
        gp = np.mean([zscore(env["X_c"][(mv, s)] @ W_wc) for s in subs], axis=0)
        gp_by_mv[mv] = gp
        _, sp, wn = spec_metrics(spearman_mat(gp, env["Y_emo"][mv]))
        _, pv, wnp = spec_metrics(partial_spearman_mat(gp, env["Y_emo"][mv], env["Y_va"][mv]))
        sp14.append(sp); pva14.append(pv); wn14.append(wn); wnp14.append(wnp)
        if mv in SILENT_FILMS:
            sil_pva.append(pv)

    # Parcel-wise 13->1 cortical encoding model (Fig. 5c: film encoding r ctrl VA across 1,000 parcels!)
    ev_e, ec_e = eigh(gee.mean(0), check_finite=False); ev_e = np.maximum(ev_e, 0.0)
    ge_cort = np.zeros((13, 1000))
    for gmeta in prep["groups"]:
        gname = gmeta["name"]; m = gmeta["mass_within_story"] / float(n_st)
        std = E_grp[gname]; Xm = env["group_xmean"][gname]
        L = min(len(std), len(Xm))
        ge_cort += m * (std[:L].T @ Xm[:L]) / L
    W_cort_enc = ec_e @ ((ec_e.T @ ge_cort) / (ev_e[:, None] + 30.0))  # (13, 1000)

    # Subcortical encoding (BOTH alpha=1 and alpha=30, BOTH raw and ctrl VA + Hipp > Amyg paired!)
    hi = [SUB_NAMES.index("Hippocampus_L"), SUB_NAMES.index("Hippocampus_R")]
    ai = [SUB_NAMES.index("Amygdala_L"), SUB_NAMES.index("Amygdala_R")]
    sub_out = {}
    for al_tag, al in [("a1", 1.0), ("a30", 30.0)]:
        W_sub = ec_e @ ((ec_e.T @ ge_sub.mean(0)) / (ev_e[:, None] + al))
        hc_m = np.zeros((len(subs), 14)); hr_m = np.zeros((len(subs), 14))
        ac_m = np.zeros((len(subs), 14)); ar_m = np.zeros((len(subs), 14))
        for mi, mv in enumerate(movies):
            Ps = zscore(env["Y_emo"][mv]) @ W_sub
            Q = env["Q_lin"][mv]
            Pp = Ps - Q @ (Q.T @ Ps); Ppn = np.linalg.norm(Pp, axis=0) + 1e-12
            Pr = Ps - Ps.mean(0, keepdims=True); Prn = np.linalg.norm(Pr, axis=0) + 1e-12
            for ui, s in enumerate(subs):
                Xs_m = env["X_s"][(mv, s)].astype(float)
                Xp = Xs_m - Q @ (Q.T @ Xs_m)
                Xr = Xs_m - Xs_m.mean(0, keepdims=True)
                rc = (Pp * Xp).sum(0) / (Ppn * (np.linalg.norm(Xp, axis=0) + 1e-12))
                rr = (Pr * Xr).sum(0) / (Prn * (np.linalg.norm(Xr, axis=0) + 1e-12))
                hc_m[ui, mi] = np.mean(rc[hi]); hr_m[ui, mi] = np.mean(rr[hi])
                ac_m[ui, mi] = np.mean(rc[ai]); ar_m[ui, mi] = np.mean(rr[ai])
        t_ha_c, p_ha_c = ttest_rel(hc_m.mean(1), ac_m.mean(1))
        t_ha_r, p_ha_r = ttest_rel(hr_m.mean(1), ar_m.mean(1))
        sub_out[al_tag] = {
            "hipp_ctrl": float(hc_m.mean()), "hipp_ctrl_sem": float(hc_m.mean(1).std(ddof=1) / np.sqrt(len(subs))),
            "hipp_ctrl_p_u28": float(ttest_1samp(hc_m.mean(1), 0).pvalue), "hipp_ctrl_p_f14": float(sf_p2(hc_m.mean(0))),
            "hipp_raw": float(hr_m.mean()), "hipp_raw_sem": float(hr_m.mean(1).std(ddof=1) / np.sqrt(len(subs))),
            "hipp_raw_p_u28": float(ttest_1samp(hr_m.mean(1), 0).pvalue), "hipp_raw_p_f14": float(sf_p2(hr_m.mean(0))),
            "amyg_ctrl": float(ac_m.mean()), "amyg_ctrl_sem": float(ac_m.mean(1).std(ddof=1) / np.sqrt(len(subs))),
            "amyg_raw": float(ar_m.mean()), "amyg_raw_sem": float(ar_m.mean(1).std(ddof=1) / np.sqrt(len(subs))),
            "hipp_vs_amyg_ctrl_t": float(t_ha_c), "hipp_vs_amyg_ctrl_p": float(p_ha_c),
            "hipp_vs_amyg_raw_t": float(t_ha_r), "hipp_vs_amyg_raw_p": float(p_ha_r),
            "hipp_ctrl_sub28": hc_m.mean(1).tolist(), "hipp_raw_sub28": hr_m.mean(1).tolist(),
            "amyg_ctrl_sub28": ac_m.mean(1).tolist(), "amyg_raw_sub28": ar_m.mean(1).tolist(),
        }

    # Dialogue-free ToM Core & Bilat TPJ & Ant STS (28 viewers) — only on matched/final layers!
    roi_out = {}
    if do_rois:
        for rname in ["ToM_Core", "Bilat_TPJ", "Ant_STS"]:
            rm = masks[rname]
            W_r, _ = fit_ridge_loso(gxx[:, rm][:, :, rm], cross[:, rm, :], tcov)
            s_sil = np.zeros(len(subs)); s_av = np.zeros(len(subs))
            for ui, s in enumerate(subs):
                va, vs = [], []
                for mv in movies:
                    pred = zscore(env["X_c"][(mv, s)][:, rm] @ W_r)
                    _, pv, _ = spec_metrics(partial_spearman_mat(pred, env["Y_emo"][mv], env["Y_va"][mv]))
                    (vs if mv in SILENT_FILMS else va).append(pv)
                s_av[ui] = np.mean(va); s_sil[ui] = np.mean(vs)
            roi_out[rname] = {"av12": float(s_av.mean()), "sil2": float(s_sil.mean()), "sil2_sub28": s_sil.tolist(), "sil2_p": float(ttest_1samp(s_sil, 0).pvalue)}

    V_l = mdata[f"V13_L{l_num}"].astype(float)
    E_cat = np.vstack([E_grp[gm["name"]] for gm in prep["groups"]])  # (T_total, 13) for direct inter-model traj corr!

    return {
        "layer": int(l_num), "alpha_wc": float(alpha_wc), "v13_eff_rank": float(effective_rank(V_l)),
        "wc_spec": float(np.mean(sp14)), "wc_spec_p2": float(sf_p2(sp14)), "wc_spec_14": [float(x) for x in sp14],
        "wc_pva": float(np.mean(pva14)), "wc_pva_p2": float(sf_p2(pva14)), "wc_pva_14": [float(x) for x in pva14],
        "wc_wneg": float(np.mean(wn14)), "wc_wneg_p2": float(sf_p2(wn14)), "wc_wneg_14": [float(x) for x in wn14],
        "wc_wneg_pva": float(np.mean(wnp14)), "wc_wneg_pva_p2": float(sf_p2(wnp14)),
        "wc_sil2_pva": float(np.mean(sil_pva)),
        "sub": sub_out, "rois": roi_out,
    }, W_wc, W_cort_enc, E_cat, gp_by_mv


def main():
    t0 = time.time()
    env = load_brain_env()
    recs = [json.loads(l) for l in RECORDS_210.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(recs) == 2730, f"Expected 2730 records, got {len(recs)}"

    # Step 1: Extract V210 caches for all 8 models
    caches = {}
    for mname, slug, mpath, l_sel, matched_l in MODEL_SPECS:
        caches[mname] = extract_model_v210(mname, slug, mpath, l_sel, env["story_variants"], recs)

    # Sanity check: Llama-3.1-8B-Base V13_L16 vs main_train210_v1 concept_metrics.npz!
    cm210 = np.load(RECORDS_210.parent.parent.parent / "concepts_first_batch_v1/concept_metrics.npz", allow_pickle=True)
    emos210 = [str(e).lower() for e in cm210["emotions"]]
    perm210 = [emos210.index(e) for e in EMO_LOWER]
    V_ref210 = cm210["relative_vectors"][15, perm210, :].astype(float)
    V_ref210 /= np.maximum(np.linalg.norm(V_ref210, axis=1, keepdims=True), 1e-12)
    V_new = caches["Llama-3.1-8B-Base"]["V13_L16"].astype(float)
    print(f"\n[SANITY] Llama-3.1-8B-Base V210_L16 vs main_train210_v1 cos = {float(np.mean(np.sum(V_new * V_ref210, 1))):.4f}", flush=True)

    # Precompute brain eigendecomposition ONCE for blazing fast evaluation across all 8 models x layers x 2 modes!
    gxx = env["gxx"]
    n_st = len(env["stories"])
    full_ev, full_ec = eigh(gxx.mean(0), check_finite=False); full_ev = np.maximum(full_ev, 0.0)
    folds = []
    for si in range(n_st):
        tr = [j for j in range(n_st) if j != si]
        ev, ec = eigh(gxx[tr].mean(0), check_finite=False); ev = np.maximum(ev, 0.0)
        folds.append((ev, ec))
    t_hrf_n = np.arange(0., 32., TR_NARR)
    hrf_n = gamma.pdf(t_hrf_n, 6) - gamma.pdf(t_hrf_n, 16) / 6.0; hrf_n /= hrf_n.sum()

    # Precompute Emo-FilM group-mean cortical BOLD residualized against VA for parcel-wise 13->1 encoding (Fig. 5c)!
    movies = env["movies"]; subs = env["subs"]
    Xc_grp_res = {}
    for mv in movies:
        Xm = np.mean([env["X_c"][(mv, s)].astype(float) for s in subs], axis=0)
        Q = env["Q_lin"][mv]
        Xp = Xm - Q @ (Q.T @ Xm)
        Xc_grp_res[mv] = (Xp, np.linalg.norm(Xp, axis=0) + 1e-12)

    def eval_parcel_enc_1000(W_ce):
        rs = np.zeros(1000)
        for mv in movies:
            Ps = zscore(env["Y_emo"][mv]) @ W_ce
            Q = env["Q_lin"][mv]
            Pp = Ps - Q @ (Q.T @ Ps); Ppn = np.linalg.norm(Pp, axis=0) + 1e-12
            Xp, Xpn = Xc_grp_res[mv]
            rs += (Pp * Xp).sum(0) / (Ppn * Xpn) / len(movies)
        return rs

    # Step 2: Evaluate ALL 8 models across ALL layers (diff and ctx)
    results = {"models": {}, "matched_layer_summary": {}, "convergence": {}, "same_backbone_paired": {}, "ensemble4": {}, "spin_tests": {}, "gram_null": {}}
    matched_W = {"diff": {}, "ctx": {}}
    final_W = {"diff": {}, "ctx": {}}
    matched_E = {"diff": {}, "ctx": {}}
    matched_P1000 = {"diff": {}, "ctx": {}}
    matched_gp = {"diff": {}, "ctx": {}}

    for mname, slug, mpath, l_sel, matched_l in MODEL_SPECS:
        mdata = caches[mname]
        n_tot = int(mdata["n_total_layers"])
        results["models"][mname] = {"n_total_layers": n_tot, "matched_layer": matched_l, "diff": {}, "ctx": {}}
        print(f"\n--- Evaluating {mname} ({n_tot}L, matched L{matched_l}) ---", flush=True)
        for mode in ["diff", "ctx"]:
            for l0 in l_sel:
                l_num = l0 + 1
                do_rois = (l_num in (matched_l, n_tot))
                res_l, W_wc, W_ce, E_cat, gp_mv = eval_layer_full(mdata, l_num, mode, env, hrf_n, full_ev, full_ec, folds, do_rois=do_rois)
                results["models"][mname][mode][f"L{l_num}"] = res_l
                if l_num == matched_l:
                    matched_W[mode][mname] = W_wc
                    matched_E[mode][mname] = E_cat
                    matched_P1000[mode][mname] = eval_parcel_enc_1000(W_ce)
                    matched_gp[mode][mname] = gp_mv
                if l_num == n_tot:
                    final_W[mode][mname] = W_wc
                if l_num in (matched_l, n_tot):
                    print(f"  [{mode:4s} L{l_num:2d}] spec={res_l['wc_spec']:+.4f} pva={res_l['wc_pva']:+.4f}(P={res_l['wc_pva_p2']:.4f}) wneg={res_l['wc_wneg']:+.4f}(P={res_l['wc_wneg_p2']:.4f}) sil2_ToM={res_l['rois']['ToM_Core']['sil2']:+.4f} | hipp_a1 raw={res_l['sub']['a1']['hipp_raw']:+.4f} ctrl={res_l['sub']['a1']['hipp_ctrl']:+.4f} amyg_raw={res_l['sub']['a1']['amyg_raw']:+.4f}", flush=True)

    # 4-model matched-layer ensemble (Llama-3.1-8B-Base, Llama-3.2-3B-Instruct, Qwen2.5-3B-Instruct, Qwen3-4B)
    four_main = ["Llama-3.1-8B-Base", "Llama-3.2-3B-Instruct", "Qwen2.5-3B-Instruct", "Qwen3-4B"]
    for mode in ["diff", "ctx"]:
        sp14, pva14, wn14 = [], [], []
        for mv in movies:
            gp_ens = np.mean([zscore(matched_gp[mode][m][mv]) for m in four_main], axis=0)
            _, sp, wn = spec_metrics(spearman_mat(gp_ens, env["Y_emo"][mv]))
            _, pv, _ = spec_metrics(partial_spearman_mat(gp_ens, env["Y_emo"][mv], env["Y_va"][mv]))
            sp14.append(sp); pva14.append(pv); wn14.append(wn)
        results["ensemble4"][mode] = {
            "spec": float(np.mean(sp14)), "spec_p2": float(sf_p2(sp14)),
            "pva": float(np.mean(pva14)), "pva_p2": float(sf_p2(pva14)),
            "wneg": float(np.mean(wn14)), "wneg_p2": float(sf_p2(wn14)),
        }
        print(f"  [ENSEMBLE4 {mode}] spec={np.mean(sp14):+.4f} pva={np.mean(pva14):+.4f}(P={sf_p2(pva14):.4f}) wneg={np.mean(wn14):+.4f}(P={sf_p2(wn14):.4f})", flush=True)

    # Shared-brain-Gram-matrix null baseline (40 independent random 13D Gaussian trajectories convolved & fit through identical Narratives ridge!)
    rng_null = np.random.default_rng(2026)
    W_rand_list = []
    for ri in range(40):
        cross_r = np.zeros((1000, 13))
        for gmeta in env["prep"]["groups"]:
            gname = gmeta["name"]; Xs = env["group_xsum"][gname]
            L = len(Xs)
            raw_z = rng_null.standard_normal((L + len(hrf_n), 13))
            Y_r = fftconvolve(raw_z, hrf_n[:, None], mode="full", axes=0)[len(hrf_n):len(hrf_n) + L]
            std_r = zscore(Y_r)
            cross_r += (Xs.T @ std_r) / (L * float(n_st))
        W_r = full_ec @ ((full_ec.T @ cross_r) / (full_ev[:, None] + 1.0))
        W_rand_list.append(W_r.ravel())
    null_pair_rs = []
    for i in range(len(W_rand_list)):
        for j in range(i + 1, len(W_rand_list)):
            null_pair_rs.append(float(np.corrcoef(W_rand_list[i], W_rand_list[j])[0, 1]))
    results["gram_null"] = {
        "n_pairs": len(null_pair_rs), "mean_abs_r": float(np.mean(np.abs(null_pair_rs))),
        "mean_r": float(np.mean(null_pair_rs)), "sd_r": float(np.std(null_pair_rs)),
        "max_abs_r": float(np.max(np.abs(null_pair_rs))),
    }
    print(f"  [GRAM NULL] 780 random-trajectory W_ridge pairs: mean={results['gram_null']['mean_r']:+.4f}, sd={results['gram_null']['sd_r']:.4f}, max|r|={results['gram_null']['max_abs_r']:.4f}", flush=True)

    # Step 3: Cross-model convergence (W_wc 13,000-dim r, DIRECT trajectory corr(E_A, E_B), AND 1,000-parcel encoding r!)
    mnames_all = [x[0] for x in MODEL_SPECS]
    for mode in ["diff", "ctx"]:
        w_mat = np.zeros((len(mnames_all), len(mnames_all)))
        e_mat = np.zeros((len(mnames_all), len(mnames_all)))
        p_mat = np.zeros((len(mnames_all), len(mnames_all)))
        for i, ma in enumerate(mnames_all):
            for j, mb in enumerate(mnames_all):
                w_mat[i, j] = float(np.corrcoef(matched_W[mode][ma].ravel(), matched_W[mode][mb].ravel())[0, 1])
                Ea, Eb = matched_E[mode][ma], matched_E[mode][mb]
                e_mat[i, j] = float(np.mean([np.corrcoef(Ea[:, k], Eb[:, k])[0, 1] for k in range(13)]))
                p_mat[i, j] = float(np.corrcoef(matched_P1000[mode][ma], matched_P1000[mode][mb])[0, 1])
        results["convergence"][mode] = {
            "models": mnames_all,
            "W_ridge_r": w_mat.tolist(),
            "E_traj_direct_r": e_mat.tolist(),
            "parcel_enc_1000_r": p_mat.tolist(),
        }
        print(f"\n=== CONVERGENCE ({mode}, 4 Main Families: L3.1-8B, L3.2-3B, Q2.5-3B-I, Q3-4B) ===", flush=True)
        idx4 = [mnames_all.index(m) for m in four_main]
        print("  W_ridge_r (4x4):\n", np.round(w_mat[np.ix_(idx4, idx4)], 3), flush=True)
        print("  DIRECT E_traj_r (4x4, zero brain sharing!):\n", np.round(e_mat[np.ix_(idx4, idx4)], 3), flush=True)
        print("  Parcel_1000_enc_r (4x4):\n", np.round(p_mat[np.ix_(idx4, idx4)], 3), flush=True)

    # Spherical spin permutation test (1,000 fsaverage SO(3) rotations on Schaefer-1000 parcel centroids!)
    try:
        import nibabel as nib
        from nilearn import datasets, surface
        from scipy.spatial import cKDTree
        fs = datasets.fetch_surf_fsaverage(mesh="fsaverage")
        centroids = {}
        trees = {}
        for hemi, short in [("left", "lh"), ("right", "rh")]:
            sph_c, _ = surface.load_surf_mesh(fs["sphere_" + hemi])
            annot_lab, _, _ = nib.freesurfer.read_annot(str(OUT_MAIN / f"{short}.Schaefer2018_1000Parcels_17Networks_order.annot"))
            cent = np.zeros((500, 3))
            for pid in range(1, 501):
                pts = sph_c[annot_lab == pid]
                v = pts.mean(0)
                cent[pid - 1] = v / (np.linalg.norm(v) + 1e-12)
            centroids[hemi] = cent
            trees[hemi] = cKDTree(cent)
        rng_sp = np.random.default_rng(42)
        N_SPIN = 1000
        perms_l = np.empty((N_SPIN, 500), dtype=np.int64)
        perms_r = np.empty((N_SPIN, 500), dtype=np.int64)
        for s_i in range(N_SPIN):
            A = rng_sp.standard_normal((3, 3))
            Q, R = np.linalg.qr(A)
            Q = Q * np.sign(np.diag(R))
            if np.linalg.det(Q) < 0:
                Q[:, 0] *= -1
            # Mirror right hemisphere rotation around x-axis (Alexander-Bloch 2018)
            Qr = Q.copy(); Qr[0, 1:] *= -1; Qr[1:, 0] *= -1
            _, perms_l[s_i] = trees["left"].query(centroids["left"] @ Q.T)
            _, perms_r[s_i] = trees["right"].query(centroids["right"] @ Qr.T)
        for mode in ["diff", "ctx"]:
            results["spin_tests"][mode] = {}
            for ma, mb in [("Llama-3.1-8B-Base", "Qwen2.5-3B-Instruct"), ("Llama-3.1-8B-Base", "Qwen3-4B"), ("Llama-3.1-8B-Base", "Llama-3.2-3B-Instruct")]:
                xa = matched_P1000[mode][ma]; xb = matched_P1000[mode][mb]
                r_obs = float(np.corrcoef(xa, xb)[0, 1])
                null_rs = np.empty(N_SPIN)
                for s_i in range(N_SPIN):
                    x_rot = np.concatenate([xa[:500][perms_l[s_i]], xa[500:][perms_r[s_i]]])
                    null_rs[s_i] = np.corrcoef(x_rot, xb)[0, 1]
                p_spin = float((1 + np.sum(np.abs(null_rs) >= abs(r_obs))) / (N_SPIN + 1))
                results["spin_tests"][mode][f"{ma}__vs__{mb}"] = {
                    "r": r_obs, "p_spin": p_spin, "null_mean": float(null_rs.mean()), "null_sd": float(null_rs.std()),
                }
                print(f"  [SPIN {mode}] {ma} vs {mb}: r={r_obs:.4f}, P_spin={p_spin:.4f} (null {null_rs.mean():+.3f}±{null_rs.std():.3f})", flush=True)
    except Exception as e:
        print(f"  [SPIN WARN] {e}", flush=True)

    # Step 4: Same-backbone Base vs Instruct vs Abliterated paired tests (including final-layer L36 refusal check!)
    pairs_bb = [
        ("Llama-3.1-8B", "Llama-3.1-8B-Base", "Llama-3.1-8B-Instruct", 16),
        ("Qwen2.5-3B",   "Qwen2.5-3B-Base",   "Qwen2.5-3B-Instruct",   24),
        ("Qwen3-4B_BvI", "Qwen3-4B-Base",     "Qwen3-4B",              24),
        ("Qwen3-4B_IvA", "Qwen3-4B",          "Qwen3-4B-Abliterated",  24),
        ("Qwen3-4B_BvA", "Qwen3-4B-Base",     "Qwen3-4B-Abliterated",  24),
    ]
    print("\n=== SAME-BACKBONE BASE vs POST-TRAINED PAIRED TESTS (V210) ===", flush=True)
    for mode in ["diff", "ctx"]:
        results["same_backbone_paired"][mode] = {}
        for pname, ma, mb, lnum in pairs_bb:
            ra = results["models"][ma][mode][f"L{lnum}"]
            rb = results["models"][mb][mode][f"L{lnum}"]
            dpva = float(rb["wc_pva"] - ra["wc_pva"])
            ppva = float(sf_p2(np.array(rb["wc_pva_14"]) - np.array(ra["wc_pva_14"])))
            dwneg = float(rb["wc_wneg"] - ra["wc_wneg"])
            pwneg = float(sf_p2(np.array(rb["wc_wneg_14"]) - np.array(ra["wc_wneg_14"])))
            t_h1, p_h1 = ttest_rel(rb["sub"]["a1"]["hipp_raw_sub28"], ra["sub"]["a1"]["hipp_raw_sub28"])
            t_h1c, p_h1c = ttest_rel(rb["sub"]["a1"]["hipp_ctrl_sub28"], ra["sub"]["a1"]["hipp_ctrl_sub28"])
            t_h30, p_h30 = ttest_rel(rb["sub"]["a30"]["hipp_raw_sub28"], ra["sub"]["a30"]["hipp_raw_sub28"])
            wr = float(np.corrcoef(matched_W[mode][ma].ravel(), matched_W[mode][mb].ravel())[0, 1])
            wr_final = float(np.corrcoef(final_W[mode][ma].ravel(), final_W[mode][mb].ravel())[0, 1])
            er = float(np.mean([np.corrcoef(matched_E[mode][ma][:, k], matched_E[mode][mb][:, k])[0, 1] for k in range(13)]))
            results["same_backbone_paired"][mode][pname] = {
                "a": ma, "b": mb, "layer": lnum,
                "a_pva": ra["wc_pva"], "b_pva": rb["wc_pva"], "diff_pva": dpva, "p2_pva": ppva,
                "a_wneg": ra["wc_wneg"], "b_wneg": rb["wc_wneg"], "diff_wneg": dwneg, "p2_wneg": pwneg,
                "a_hipp_a1_raw": ra["sub"]["a1"]["hipp_raw"], "b_hipp_a1_raw": rb["sub"]["a1"]["hipp_raw"], "p_hipp_a1_raw": float(p_h1),
                "a_hipp_a1_ctrl": ra["sub"]["a1"]["hipp_ctrl"], "b_hipp_a1_ctrl": rb["sub"]["a1"]["hipp_ctrl"], "p_hipp_a1_ctrl": float(p_h1c),
                "a_hipp_a30_raw": ra["sub"]["a30"]["hipp_raw"], "b_hipp_a30_raw": rb["sub"]["a30"]["hipp_raw"], "p_hipp_a30_raw": float(p_h30),
                "W_r": wr, "W_r_final_layer": wr_final, "E_direct_r": er,
            }
            print(f"  [{mode:4s}] {pname:13s} L{lnum}: pVA {ra['wc_pva']:+.4f}->{rb['wc_pva']:+.4f} (P={ppva:.3f}) | wNEG {ra['wc_wneg']:+.4f}->{rb['wc_wneg']:+.4f} (P={pwneg:.3f}) | W_r={wr:.3f} (L_end={wr_final:.3f}) E_r={er:.3f}", flush=True)

    # Save parcel encoding arrays & matched W for plotting Fig. 5c!
    np.savez_compressed(
        ADV_RES / "exp_v210_fig5_arrays.npz",
        **{f"P1000_diff_{slug}": matched_P1000["diff"][mname] for mname, slug, *_ in MODEL_SPECS},
        **{f"P1000_ctx_{slug}": matched_P1000["ctx"][mname] for mname, slug, *_ in MODEL_SPECS},
    )
    out_p = ADV_RES / "exp_v210_fig5_8models.json"
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDONE exp_v210_all8models in {time.time()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
