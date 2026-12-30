#!/usr/bin/env python3
"""
Render ALL V210 Publication-Grade 3D Brain Panels (high-key silver-white cortex +
frosted-glass 3D subcortex) using 100% genuine V210 data:
  - Fig 2a: V210 All-14 films beyond VA searchlight (positive FDR q < 0.0001, scale 0.0045-0.0250)
  - Fig 2b: V210 Dialogue-free 2 films beyond VA searchlight (positive FDR q < 0.005, scale 0.0045-0.0250)
  - Fig 2c: Anatomical ROI key mini-brain (LH lateral + medial)
  - Fig 3a: V210 Sensory-controlled turning-point speed searchlight (positive FDR q < 0.01, scale 0.037-0.095)
  - Fig 4a: 1D emotional intensity in frosted-glass 3D subcortex (positive FDR q < 0.05 warm, negative Accumbens steel blue)
  - Fig 4b: V210 zero-shot LLM encoding in frosted-glass 3D subcortex (bilateral Hippocampus luminous teal inside frosted glass!)
  - Fig 5c: V210 parcel-wise 13->1 encoding maps (Llama-3.1-8B-Base vs Qwen2.5-3B-Instruct, unified scale)
"""
import os
os.environ['PYVISTA_OFF_SCREEN'] = 'true'

import csv, json, time
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib.colors import LinearSegmentedColormap
import nibabel as nib
from nilearn import datasets, surface
from neuromaps.datasets import fetch_regfusion
import numpy as np
from PIL import Image
import pyvista as pv

ROOT = Path(os.environ.get('DATA_ROOT', './data_raw'))
WHOLEGM = ROOT / 'preprocessed/narratives_metadata'
OUT_MAIN = Path(os.environ.get('OUTPUT_ROOT', './outputs'))
RES_MAIN = OUT_MAIN / 'results'
ADV_RES = OUT_MAIN / 'results'
P_OUT = OUT_MAIN / 'figures/panels_3d'
P_OUT.mkdir(parents=True, exist_ok=True)

CMAP_FIRE = LinearSegmentedColormap.from_list(
    'nature_fire_v210',
    [(0.00, '#FEE38C'), (0.28, '#F9A03F'), (0.62, '#DC3220'), (1.00, '#6E0418')],
    N=256,
)
CMAP_TEAL = LinearSegmentedColormap.from_list(
    'nature_teal_v210',
    [(0.00, '#A7E3DC'), (0.45, '#1D9A8C'), (1.00, '#074F57')],
    N=256,
)


def bh_fdr(pvals):
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, float); out[order] = np.clip(q, 0.0, 1.0)
    return out


def autocrop_png(path, pad=20):
    im = np.asarray(Image.open(path).convert('RGB'))
    mask = np.any(im < 252, axis=2)
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return
    crop = im[max(0, ys.min() - pad):min(im.shape[0], ys.max() + pad),
              max(0, xs.min() - pad):min(im.shape[1], xs.max() + pad)]
    Image.fromarray(crop).save(path)


def render_cortical_suite():
    t0 = time.time()
    sl = np.load(ADV_RES / 'exp_v210_searchlight_fdr.npz', allow_pickle=True)
    v5 = np.load(RES_MAIN / 'cortical_atlas_masks.npz', allow_pickle=True)
    f5_path = ADV_RES / 'exp_v210_fig5_arrays.npz'
    f5 = np.load(f5_path, allow_pickle=True) if f5_path.exists() else None

    fs = datasets.fetch_surf_fsaverage(mesh='fsaverage')
    geoms = {}
    for hemi, short, offset in [('left', 'lh', 0), ('right', 'rh', 500)]:
        pial_c, faces = surface.load_surf_mesh(fs['pial_' + hemi])
        infl_c, _ = surface.load_surf_mesh(fs['infl_' + hemi])
        sulc = surface.load_surf_data(fs['sulc_' + hemi]).astype(np.float64)
        curv = surface.load_surf_data(fs['curv_' + hemi]).astype(np.float64)
        annot_lab, _, _ = nib.freesurfer.read_annot(str(OUT_MAIN / f'{short}.Schaefer2018_1000Parcels_17Networks_order.annot'))
        vp = np.where(annot_lab > 0, annot_lab - 1 + offset, -1)

        p_mid = 0.5 * (pial_c.min(0) + pial_c.max(0))
        i_mid = 0.5 * (infl_c.min(0) + infl_c.max(0))
        sc = np.linalg.norm(pial_c.max(0) - pial_c.min(0)) / (np.linalg.norm(infl_c.max(0) - infl_c.min(0)) + 1e-8)
        coords = 0.55 * pial_c + 0.45 * (p_mid + (infl_c - i_mid) * sc)

        s_z = np.clip((sulc - np.median(sulc)) / (np.std(sulc) + 1e-8), -2.4, 2.4)
        c_z = np.clip((curv - np.median(curv)) / (np.std(curv) + 1e-8), -2.4, 2.4)
        gyr = 1.0 / (1.0 + np.exp(1.0 * (0.74 * s_z + 0.26 * c_z)))
        c_sulc = np.array([0.755, 0.772, 0.796])
        c_gyr  = np.array([0.945, 0.952, 0.962])
        base_rgb = c_sulc[None, :] + gyr[:, None] * (c_gyr - c_sulc)[None, :]
        base_rgb[vp < 0] = np.array([0.845, 0.855, 0.868])
        faces_pv = np.c_[np.full(len(faces), 3), faces].ravel()
        geoms[hemi] = {'coords': coords, 'faces_pv': faces_pv, 'vp': vp, 'gyr': gyr, 'base_rgb': base_rgb}

    def render_scalar(prefix, vals, mask_pos, vmin_d, vmax_d, cmap=CMAP_FIRE, views=('lateral', 'medial')):
        for hemi in ['left', 'right']:
            g = geoms[hemi]
            vp = g['vp']; valid = vp >= 0
            v_val = np.zeros(len(vp)); v_ok = np.zeros(len(vp), dtype=bool)
            v_val[valid] = vals[vp[valid]]; v_ok[valid] = mask_pos[vp[valid]]
            rgb = g['base_rgb'].copy()
            shade = 0.90 + 0.10 * g['gyr']
            pos = valid & v_ok
            if pos.any():
                t = np.clip((v_val[pos] - vmin_d) / max(vmax_d - vmin_d, 1e-8), 0.0, 1.0)
                rgb[pos] = np.clip(cmap(t)[:, :3] * shade[pos, None], 0.0, 1.0)
            rgba = np.empty((len(vp), 4), dtype=np.uint8)
            rgba[:, :3] = np.rint(rgb * 255).astype(np.uint8); rgba[:, 3] = 255
            pts = g['coords']; lo, hi = pts.min(0), pts.max(0); center, span = (lo + hi) / 2.0, hi - lo
            for view in views:
                sign = (-1 if hemi == 'left' else 1) * (1 if view == 'lateral' else -1)
                mesh = pv.PolyData(pts.copy(), g['faces_pv']); mesh['rgba'] = rgba
                w, h = 1800, 1300
                pl = pv.Plotter(off_screen=True, window_size=(w, h))
                pl.set_background('white')
                try: pl.enable_anti_aliasing('ssaa')
                except Exception: pass
                pl.add_mesh(mesh, scalars='rgba', rgba=True, smooth_shading=True,
                            ambient=0.56, diffuse=0.44, specular=0.05, specular_power=24, show_scalar_bar=False)
                pl.camera_position = (center + [sign * span.max() * 3.8, 0, 0], center, (0, 0, 1))
                pl.enable_parallel_projection()
                pl.camera.parallel_scale = float(max(span[2] / 2.0, span[1] / (2.0 * w / h)) * 1.04)
                pl.reset_camera_clipping_range()
                out_p = P_OUT / f'{prefix}_{hemi}_{view}.png'
                pl.show(screenshot=str(out_p), auto_close=True)
                autocrop_png(out_p, pad=16)

    # Fig 2a & 2b (V210 unified scale 0.0045 - 0.0250)
    render_scalar('fig2_a', sl['geo_pva_mean'], (sl['geo_pva_q'] < 0.0001) & (sl['geo_pva_mean'] > 0), 0.0045, 0.0250)
    render_scalar('fig2_b', sl['geo_sil_mean'], (sl['geo_sil_q'] < 0.0050) & (sl['geo_sil_mean'] > 0), 0.0045, 0.0250)

    # Fig 3a (V210 turning-point speed, FDR q < 0.01)
    render_scalar('fig3_a', sl['geo_spd_mean'], (sl['geo_spd_q'] < 0.01) & (sl['geo_spd_mean'] > 0), 0.037, 0.095)

    # Fig 5c mini-brains if available
    if f5 is not None and 'P1000_diff_llama31_8b_base' in f5.files:
        m_l31 = f5['P1000_diff_llama31_8b_base'].astype(float)
        m_q25 = f5['P1000_diff_qwen25_3b_instruct'].astype(float)
        vmax5 = float(max(np.percentile(m_l31, 99), np.percentile(m_q25, 99), 0.06))
        vmin5 = float(max(0.015, vmax5 * 0.20))
        render_scalar('fig5_l31', m_l31, m_l31 > vmin5, vmin5, vmax5, views=('lateral',))
        render_scalar('fig5_q25', m_q25, m_q25 > vmin5, vmin5, vmax5, views=('lateral',))

    # Fig 2c anatomical key mini-brain (LH lateral + medial)
    parcel_nets = np.array([str(x) for x in v5['parcel_nets']])
    is_tom = v5['is_tom_core'].astype(bool)
    is_ant = v5['is_tp_ant'].astype(bool)
    roi_rgb_1000 = np.full((1000, 3), -1.0)
    palette_map = [
        (np.isin(parcel_nets, ['VisCent', 'VisPeri']),             [0.58, 0.62, 0.67]),
        (np.isin(parcel_nets, ['SomMotB']),                        [0.39, 0.58, 0.68]),
        (np.isin(parcel_nets, ['SalVentAttnA', 'SalVentAttnB']),   [0.90, 0.61, 0.14]),
        (np.isin(parcel_nets, ['DefaultA', 'DefaultB', 'DefaultC']), [0.85, 0.42, 0.36]),
        (np.isin(parcel_nets, ['ContA', 'ContB', 'ContC']),        [0.16, 0.41, 0.61]),
        (is_ant,                                                   [0.10, 0.56, 0.50]),
        (is_tom,                                                   [0.75, 0.19, 0.15]),
    ]
    for msk, col in palette_map:
        roi_rgb_1000[msk] = col
    g = geoms['left']; vp = g['vp']; valid = vp >= 0
    rgb = g['base_rgb'].copy(); shade = 0.90 + 0.10 * g['gyr']
    col_v = np.full((len(vp), 3), -1.0)
    col_v[valid] = roi_rgb_1000[vp[valid]]
    has_c = valid & (col_v[:, 0] >= 0)
    rgb[has_c] = np.clip(col_v[has_c] * shade[has_c, None], 0.0, 1.0)
    rgba = np.empty((len(vp), 4), dtype=np.uint8)
    rgba[:, :3] = np.rint(rgb * 255).astype(np.uint8); rgba[:, 3] = 255
    pts = g['coords']; lo, hi = pts.min(0), pts.max(0); center, span = (lo + hi) / 2.0, hi - lo
    for view in ('lateral', 'medial'):
        sign = -1 if view == 'lateral' else 1
        mesh = pv.PolyData(pts.copy(), g['faces_pv']); mesh['rgba'] = rgba
        pl = pv.Plotter(off_screen=True, window_size=(1200, 900))
        pl.set_background('white')
        try: pl.enable_anti_aliasing('ssaa')
        except Exception: pass
        pl.add_mesh(mesh, scalars='rgba', rgba=True, smooth_shading=True, ambient=0.58, diffuse=0.42, specular=0.04, show_scalar_bar=False)
        pl.camera_position = (center + [sign * span.max() * 3.8, 0, 0], center, (0, 0, 1))
        pl.enable_parallel_projection()
        pl.camera.parallel_scale = float(max(span[2] / 2.0, span[1] / (2.0 * 1200 / 900)) * 1.04)
        pl.reset_camera_clipping_range()
        out_p = P_OUT / f'key_brain_lh_{view}.png'
        pl.show(screenshot=str(out_p), auto_close=True)
        autocrop_png(out_p, pad=12)
    print(f'[Rendered] V210 cortical 3D suite complete ({time.time()-t0:.1f}s)', flush=True)


def render_frosted_subcortex():
    t0 = time.time()
    atlas_img = nib.as_closest_canonical(nib.load(WHOLEGM / 'materials/whole_gray_matter_labels.nii.gz'))
    lab_vol = np.rint(atlas_img.get_fdata()).astype(np.int32)
    defs = json.loads((WHOLEGM / 'materials/roi_definitions.json').read_text())['labels']
    m14 = json.loads((ADV_RES / 'exp_v210_master_figs1to4.json').read_text())
    b8 = m14['fig4']['encoding']['a1']['bilateral']

    # Compute exact BH FDR across the 8 bilateral structures for 1D intensity, RAW cross-modal, and ctrl cross-modal
    bnames = list(b8.keys())
    q_int = dict(zip(bnames, bh_fdr([b8[k]['int1d_p_u'] for k in bnames])))
    q_raw = dict(zip(bnames, bh_fdr([b8[k]['raw_p_u'] for k in bnames])))
    q_ctr = dict(zip(bnames, bh_fdr([b8[k]['ctrl_p_u'] for k in bnames])))

    fs = datasets.fetch_surf_fsaverage(mesh='fsaverage')
    ras_paths = fetch_regfusion('fsaverage')['164k']
    cort_meshes = []
    for hemi, ras_p in [('left', ras_paths[0]), ('right', ras_paths[1])]:
        ras = np.loadtxt(ras_p)
        faces = surface.load_surf_mesh(fs['pial_' + hemi]).faces
        m_c = pv.PolyData(ras, np.c_[np.full(len(faces), 3), faces].ravel()).decimate(0.82)
        cort_meshes.append(m_c)

    grid = pv.ImageData(dimensions=atlas_img.shape, spacing=atlas_img.header.get_zooms()[:3], origin=atlas_img.affine[:3, 3])
    sub_meshes = {}
    all_pts = []
    for idx in range(15):
        code = 1001 + idx
        raw_nm = defs[code - 1]
        grid['roi'] = (lab_vol == code).astype(np.float32).ravel(order='F')
        mesh = grid.contour([0.5], scalars='roi').smooth(n_iter=35, relaxation_factor=0.12, feature_smoothing=False, boundary_smoothing=True)
        if 'Brain' in raw_nm or 'Stem' in raw_nm:
            canon = 'Brainstem'
        elif raw_nm.startswith('Left_'):
            canon = raw_nm[5:] + '_L'
        elif raw_nm.startswith('Right_'):
            canon = raw_nm[6:] + '_R'
        else:
            canon = raw_nm
        sub_meshes[canon] = mesh
        all_pts.append(mesh.points)
    all_pts = np.vstack(all_pts)
    center = 0.5 * (all_pts.min(0) + all_pts.max(0))
    span = all_pts.max(0) - all_pts.min(0)

    def canon_to_bilat(nm):
        if nm in ('Brainstem', 'BrainStem'):
            return 'Brainstem'
        return nm.rsplit('_', 1)[0]

    views = [
        ('lat',  center + np.array([-span.max() * 2.55, -span.max() * 0.45, span.max() * 0.42])),
        ('post', center + np.array([0.0,                -span.max() * 2.75, span.max() * 0.35])),
    ]

    for mode in ['int', 'enc_raw', 'enc_ctrl']:
        for vtag, cam_pos in views:
            pl = pv.Plotter(off_screen=True, window_size=(1600, 1400))
            pl.set_background('white')
            try: pl.enable_anti_aliasing('ssaa')
            except Exception: pass
            try: pl.enable_depth_peeling(10)
            except Exception: pass
            for mc in cort_meshes:
                pl.add_mesh(mc, color='#CBD5E1', opacity=0.055, smooth_shading=True, specular=0.0, show_scalar_bar=False)
            for nm, mesh in sub_meshes.items():
                bn = canon_to_bilat(nm)
                rec = b8[bn]
                if mode == 'int':
                    val = rec['int1d_u28']; q = q_int[bn]
                    if q < 0.05 and val > 0:
                        col = tuple(CMAP_FIRE(float(np.clip(val / 0.080, 0.0, 1.0)))[:3]); op = 0.96
                    elif q < 0.05 and val < 0:
                        col = (0.22, 0.47, 0.72); op = 0.94
                    else:
                        col = (0.76, 0.79, 0.83); op = 0.22
                elif mode == 'enc_raw':
                    val = rec['raw_u28']; q = q_raw[bn]
                    if q < 0.05 and val > 0:
                        col = tuple(CMAP_TEAL(float(np.clip(val / 0.032, 0.0, 1.0)))[:3]); op = 0.98
                    else:
                        col = (0.76, 0.79, 0.83); op = 0.22
                else:
                    val = rec['ctrl_u28']; p_u = rec['ctrl_p_u']
                    if p_u < 0.05 and val > 0:
                        col = tuple(CMAP_TEAL(float(np.clip(val / 0.020, 0.0, 1.0)))[:3]); op = 0.98
                    else:
                        col = (0.76, 0.79, 0.83); op = 0.22
                pl.add_mesh(mesh, color=col, opacity=op, smooth_shading=True,
                            ambient=0.42, diffuse=0.58, specular=0.18, specular_power=28, show_scalar_bar=False)
            pl.camera_position = (cam_pos, center, (0, 0, 1))
            pl.enable_parallel_projection()
            pl.camera.parallel_scale = float(span.max() * 0.78)
            pl.reset_camera_clipping_range()
            out_p = P_OUT / f'fig4_{mode}_{vtag}.png'
            pl.show(screenshot=str(out_p), auto_close=True)
            autocrop_png(out_p, pad=18)
    print(f'[Rendered] V210 frosted-glass 3D subcortex complete ({time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    render_cortical_suite()
    render_frosted_subcortex()
