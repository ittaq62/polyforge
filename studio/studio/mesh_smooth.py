"""Feature-preserving smoothing of the final mesh (bilateral normal filtering).

TRELLIS.2 surfaces carry small ripples: invisible on matte or busy materials, but on a glossy paint they
mirror the environment as wavy, crumpled-looking streaks. Bilateral normal filtering (Zheng et al. 2011)
removes them while keeping the creases and sharp edges: face normals are averaged only with neighbours
that face nearly the same way, then the vertices are moved to fit the filtered normals.
Only vertex positions change: the topology, the UVs and therefore the baked textures stay valid.
"""
from __future__ import annotations

import numpy as np
import torch

# strength -> (normal filtering passes, vertex update passes, angular tolerance)
PRESETS = {
    "light": (6, 10, 0.30),
    "medium": (12, 20, 0.35),
    "strong": (20, 30, 0.40),
}


def _face_data(v: torch.Tensor, f: torch.Tensor):
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cr = torch.cross(p1 - p0, p2 - p0, dim=1)
    area2 = cr.norm(dim=1)
    n = cr / area2.clamp_min(1e-20)[:, None]
    c = (p0 + p1 + p2) / 3.0
    return n, c, area2 * 0.5


def _face_pairs(f: torch.Tensor, n_vert: int, max_deg: int = 24):
    """Pairs (i, j) of faces sharing at least one vertex (each face is paired with itself too)."""
    nf = f.shape[0]
    inc_v = f.reshape(-1)
    inc_f = torch.arange(nf, device=f.device).repeat_interleave(3)
    order = torch.argsort(inc_v)
    inc_v, inc_f = inc_v[order], inc_f[order]
    deg = torch.bincount(inc_v, minlength=n_vert)
    start = torch.cumsum(deg, 0) - deg
    pos_in_group = torch.arange(inc_v.shape[0], device=f.device) - start[inc_v]
    del pos_in_group
    gs, gd = start[inc_v], deg[inc_v]
    pairs = []
    for k in range(min(int(deg.max()), max_deg)):
        ok = gd > k
        pairs.append(torch.stack([inc_f[ok], inc_f[gs[ok] + k]], dim=1))
    p = torch.cat(pairs)
    key = torch.unique(p[:, 0] * nf + p[:, 1])
    return key // nf, key % nf


@torch.no_grad()
def smooth_surface(vertices: np.ndarray, faces: np.ndarray, strength: str = "light"):
    """Return (new_vertices, vertex_normals) for a mesh whose vertices may be split at UV seams.

    Split copies of a vertex (same position) are welded for the computation and moved together.
    """
    if strength not in PRESETS or len(faces) == 0:
        return vertices, None
    n_iter, v_iter, sigma_r = PRESETS[strength]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    uniq, inverse = np.unique(vertices, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    v = torch.from_numpy(uniq.astype(np.float64)).to(dev)
    f = torch.from_numpy(inverse[faces].astype(np.int64)).to(dev)
    # drop faces that became degenerate after welding
    good = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f = f[good]
    nv = v.shape[0]

    n, c, area = _face_data(v, f)
    pi, pj = _face_pairs(f, nv)
    sigma_s = (c[pi] - c[pj]).norm(dim=1).mean().clamp_min(1e-12)
    inv_s = 1.0 / (2.0 * sigma_s * sigma_s)
    inv_r = 1.0 / (2.0 * sigma_r * sigma_r)
    w_s = area[pj] * torch.exp(-(c[pi] - c[pj]).square().sum(1) * inv_s)

    for _ in range(n_iter):
        w = w_s * torch.exp(-(n[pi] - n[pj]).square().sum(1) * inv_r)
        acc = torch.zeros_like(n).index_add_(0, pi, n[pj] * w[:, None])
        n = acc / acc.norm(dim=1, keepdim=True).clamp_min(1e-20)

    deg = torch.bincount(f.reshape(-1), minlength=nv).clamp_min(1).to(v.dtype)
    for _ in range(v_iter):
        c = (v[f[:, 0]] + v[f[:, 1]] + v[f[:, 2]]) / 3.0
        delta = torch.zeros_like(v)
        for k in range(3):
            d = n * ((c - v[f[:, k]]) * n).sum(1, keepdim=True)
            delta.index_add_(0, f[:, k], d)
        v = v + delta / deg[:, None]

    # area-weighted vertex normals on the welded mesh (no seams in the shading)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = torch.cross(p1 - p0, p2 - p0, dim=1)
    vn = torch.zeros_like(v)
    for k in range(3):
        vn.index_add_(0, f[:, k], fn)
    vn = vn / vn.norm(dim=1, keepdim=True).clamp_min(1e-20)

    new_v = v.cpu().numpy().astype(vertices.dtype)[inverse]
    new_n = vn.cpu().numpy().astype(np.float32)[inverse]
    del v, f, n, c, area, pi, pj, w_s
    if dev == "cuda":
        torch.cuda.empty_cache()
    return new_v, new_n
