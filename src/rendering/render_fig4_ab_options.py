#!/usr/bin/env python3
"""
Render BOTH visual styling options for Fig. 4a, b:
  - Option 1 (opt1_*): FULL intact uncut frosted-glass cortical dome enclosing the subcortical
    structures, framed cleanly around the full cortex+brainstem bounding box (zero flat-cut
    top edge, zero awkward whitespace).
  - Option 2 (opt2_*): Pure enlarged 3D subcortical specimen (~1.8x larger nuclei, NO outer
    cortex shell, translucent cool-slate scaffold for non-significant nuclei so highlighted
    structures pop out razor-sharp).
"""
import os
os.environ['PYVISTA_OFF_SCREEN'] = 'true'

import json
import time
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
from scipy.ndimage import gaussian_filter, zoom

ROOT = Path(os.environ.get('DATA_ROOT', './data_raw'))
WHOLEGM = ROOT / 'preprocessed/narratives_metadata'
OUT_MAIN = Path(os.environ.get('OUTPUT_ROOT', './outputs'))
ADV_RES = OUT_MAIN / 'results'
P_OUT = OUT_MAIN / 'figures/panels_3d/fig4_subcortex'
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
    out = np.empty(n, float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def autocrop_png(path, pad=14):
    im = np.asarray(Image.open(path).convert('RGB'))
    mask = np.any(im < 252, axis=2)
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return
    crop = im[max(0, ys.min() - pad):min(im.shape[0], ys.max() + pad),
              max(0, xs.min() - pad):min(im.shape[1], xs.max() + pad)]
    Image.fromarray(crop).save(path)


def main():
    t0 = time.time()
    atlas_img = nib.as_closest_canonical(nib.load(WHOLEGM / 'materials/whole_gray_matter_labels.nii.gz'))
    lab_vol = np.rint(atlas_img.get_fdata()).astype(np.int32)
    defs = json.loads((WHOLEGM / 'materials/roi_definitions.json').read_text())['labels']
    m14 = json.loads((ADV_RES / 'exp_v210_master_figs1to4.json').read_text())
    b8 = m14['fig4']['encoding']['a1']['bilateral']

    bnames = list(b8.keys())
    q_int = dict(zip(bnames, bh_fdr([b8[k]['int1d_p_u'] for k in bnames])))

    fs = datasets.fetch_surf_fsaverage(mesh='fsaverage')
    ras_paths = fetch_regfusion('fsaverage')['164k']
    cort_meshes = []
    cort_pts = []
    for hemi, ras_p in [('left', ras_paths[0]), ('right', ras_paths[1])]:
        ras = np.loadtxt(ras_p)
        faces = surface.load_surf_mesh(fs['pial_' + hemi]).faces
        m_c = pv.PolyData(ras, np.c_[np.full(len(faces), 3), faces].ravel()).decimate(0.80)
        cort_meshes.append(m_c)
        cort_pts.append(m_c.points)

    # 2x upsampled + Gaussian volumetric pre-smoothed iso-surface -> 100% ripple-free porcelain smoothness!
    sub_meshes = {}
    sub_pts = []
    sp_orig = np.array(atlas_img.header.get_zooms()[:3], dtype=np.float64)
    orig_pt = np.array(atlas_img.affine[:3, 3], dtype=np.float64)
    UP = 2
    for idx in range(15):
        code = 1001 + idx
        raw_nm = defs[code - 1]
        mask_raw = (lab_vol == code).astype(np.float32)
        # Tight bounding box around ROI with 4-voxel margin so 2x upsampling is instant (<0.2s/ROI)
        nz = np.argwhere(mask_raw > 0)
        lo = np.maximum(nz.min(0) - 4, 0)
        hi = np.minimum(nz.max(0) + 5, mask_raw.shape)
        sub_vol = mask_raw[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        # Upsample 2x linearly then smooth volumetrically before marching cubes (kills 100% of voxel stair-stepping!)
        vol_up = zoom(sub_vol, UP, order=1)
        vol_sm = gaussian_filter(vol_up, sigma=1.65)
        sp_up = sp_orig / UP
        ori_up = orig_pt + lo * sp_orig
        g_loc = pv.ImageData(dimensions=vol_sm.shape, spacing=tuple(sp_up), origin=tuple(ori_up))
        g_loc['roi'] = vol_sm.ravel(order='F')
        mesh = g_loc.contour([0.42], scalars='roi')
        # Volume-preserving Taubin smoothing removes any residual micro-facets without shrinking Amygdala/Accumbens
        mesh = mesh.smooth_taubin(n_iter=60, pass_band=0.05, normalize_coordinates=True)
        mesh = mesh.compute_normals(point_normals=True, cell_normals=False, auto_orient_normals=True, split_vertices=False)
        if 'Brain' in raw_nm or 'Stem' in raw_nm:
            canon = 'Brainstem'
        elif raw_nm.startswith('Left_'):
            canon = raw_nm[5:] + '_L'
        elif raw_nm.startswith('Right_'):
            canon = raw_nm[6:] + '_R'
        else:
            canon = raw_nm
        sub_meshes[canon] = mesh
        sub_pts.append(mesh.points)

    sub_all = np.vstack(sub_pts)
    sub_center = 0.5 * (sub_all.min(0) + sub_all.max(0))
    sub_span = sub_all.max(0) - sub_all.min(0)

    full_all = np.vstack(cort_pts + sub_pts)
    full_center = 0.5 * (full_all.min(0) + full_all.max(0))
    full_span = full_all.max(0) - full_all.min(0)

    def canon_to_bilat(nm):
        return 'Brainstem' if nm in ('Brainstem', 'BrainStem') else nm.rsplit('_', 1)[0]

    W, H = 1600, 1300
    aspect = W / H

    def render_set(opt_tag, include_cortex):
        if include_cortex:
            ctr, sp = full_center, full_span
            views = [
                ('lat',  ctr + np.array([-sp.max() * 3.0, -sp.max() * 0.14, sp.max() * 0.10]),
                 float(max(sp[2] * 0.56, sp[1] * 0.56 / aspect))),
                ('post', ctr + np.array([0.0,             -sp.max() * 3.1, sp.max() * 0.12]),
                 float(max(sp[2] * 0.56, sp[0] * 0.56 / aspect))),
            ]
        else:
            ctr, sp = sub_center, sub_span
            views = [
                ('lat',  ctr + np.array([-sp.max() * 2.8, -sp.max() * 0.32, sp.max() * 0.28]),
                 float(max(sp[2] * 0.58, sp[1] * 0.58 / aspect))),
                ('post', ctr + np.array([0.0,             -sp.max() * 2.9, sp.max() * 0.24]),
                 float(max(sp[2] * 0.58, sp[0] * 0.58 / aspect))),
            ]

        for mode in ('int', 'enc_ctrl'):
            for vtag, cam_pos, pscale in views:
                pl = pv.Plotter(off_screen=True, window_size=(W, H))
                pl.set_background('white')
                try:
                    pl.enable_anti_aliasing('ssaa')
                except Exception:
                    pass
                try:
                    pl.enable_depth_peeling(12)
                except Exception:
                    pass

                if include_cortex:
                    for mc in cort_meshes:
                        pl.add_mesh(
                            mc, color='#B8C4D4', opacity=0.075, smooth_shading=True,
                            ambient=0.36, diffuse=0.64, specular=0.10, show_scalar_bar=False,
                        )

                for nm, mesh in sub_meshes.items():
                    bn = canon_to_bilat(nm)
                    rec = b8[bn]
                    if mode == 'int':
                        val = rec['int1d_u28']
                        q = q_int[bn]
                        if q < 0.05 and val > 0:
                            col = tuple(CMAP_FIRE(float(np.clip(val / 0.080, 0.0, 1.0)))[:3])
                            op = 1.0
                        elif q < 0.05 and val < 0:
                            col = (0.22, 0.47, 0.72)
                            op = 1.0
                        else:
                            col = (0.76, 0.80, 0.85)
                            op = 0.22 if include_cortex else 0.26
                    else:
                        val = rec['ctrl_u28']
                        p_u = rec['ctrl_p_u']
                        if p_u < 0.05 and val > 0:
                            col = tuple(CMAP_TEAL(float(np.clip(val / 0.020, 0.0, 1.0)))[:3])
                            op = 1.0
                        else:
                            col = (0.76, 0.80, 0.85)
                            op = 0.22 if include_cortex else 0.26

                    pl.add_mesh(
                        mesh, color=col, opacity=op, smooth_shading=True,
                        ambient=0.44, diffuse=0.56, specular=0.18, specular_power=26,
                        show_scalar_bar=False,
                    )

                pl.camera_position = (cam_pos, ctr, (0, 0, 1))
                pl.enable_parallel_projection()
                pl.camera.parallel_scale = pscale
                pl.reset_camera_clipping_range()
                out_p = P_OUT / f'{opt_tag}_fig4_{mode}_{vtag}.png'
                pl.show(screenshot=str(out_p), auto_close=True)
                autocrop_png(out_p, pad=14)
        print(f'[Rendered] {opt_tag} complete ({time.time()-t0:.1f}s)', flush=True)

    render_set('opt1', include_cortex=True)
    render_set('opt2', include_cortex=False)


if __name__ == '__main__':
    main()
