"""Sulcal pits: the deepest points of the sulcal basins.

The surface is segmented into sulcal basins by a watershed of a sulcal depth map,
and each basin is represented by its deepest point, the pit. This follows Auzias et
al. (2015), which refines the definition of Im et al. (2010):

1. **Depth.** The depth potential function (DPF; Boucher et al., 2009) of the
   white surface, the solution ``d`` of
   ``(alpha M + K / 2) d = 2 M (C - mean(C))``
   with ``M`` the finite-element mass matrix, ``K`` the cotangent stiffness matrix,
   ``C`` the mean curvature (outliers beyond 3 s.d. clipped) and ``mean(C)`` its
   area-weighted mean; ``alpha`` = 0.03. With the FreeSurfer sign convention
   (curvature positive in sulci), the DPF is large in deep regions.
2. **Watershed by flooding.** Cortex vertices are visited from the deepest to the
   shallowest. A vertex without labelled neighbours starts a new basin, whose pit it
   is; a vertex next to one basin joins it; a vertex next to several basins joins the
   basin of its deepest neighbour and is a ridge point. When two basins meet for the
   first time, the shallower one is merged into the deeper one if the ridge height
   (depth of the shallower pit minus depth of the ridge point) is below ``ridge``
   *and* the geodesic distance between the two pits is below ``distance``.
3. **Small basins.** After flooding, each basin smaller than ``area`` is merged,
   from the smallest up, into the adjacent basin with which it shares the longest
   border; its pit is removed.

The distance and area thresholds are scaled to the size of each surface: the area
threshold by the ratio of the surface area to a group-average area, the distance
threshold by the square root of that ratio. The group-average white-surface areas
(HCP) are those of the slam library of the method's authors.

Pits are searched on the same 0.89 mm remeshed surface, with the same curvature and
cortex mask, as the 3HGs and gyral peaks, then mapped to the nearest vertex of the
prepared surface.

References
----------
Auzias, G., Brun, L., Deruelle, C. & Coulon, O. Deep sulcal landmarks: algorithmic and
conceptual improvements in the definition and extraction of sulcal pits. NeuroImage
111, 12-25 (2015). https://doi.org/10.1016/j.neuroimage.2015.02.008

Im, K. et al. Spatial distribution of deep sulcal landmarks and hemispherical asymmetry
on the cortical surface. Cereb. Cortex 20, 602-611 (2010).

Boucher, M., Whitesides, S. & Evans, A. Depth potential function for folding pattern
representation, registration and analysis. Med. Image Anal. 13, 203-214 (2009).
https://doi.org/10.1016/j.media.2008.09.001
"""

from __future__ import annotations

import heapq

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .base import Extractor, register

__all__ = ["fem_matrices", "depth_potential", "watershed", "sulcal_pits", "SulcalPits", "REFERENCE_AREA"]

#: Group-average white-surface area (mm^2) used to scale the thresholds (HCP; slam, Auzias et al.).
REFERENCE_AREA = {"lh": 91530.63, "rh": 92161.30}


# ----------------------------------------------------------------------------
# Depth potential function
# ----------------------------------------------------------------------------
def fem_matrices(vertices: np.ndarray, faces: np.ndarray) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Linear finite-element stiffness (cotangent) and consistent mass matrices of a triangle mesh.

    Returns
    -------
    stiffness : csr_matrix
        ``K``, with ``K_ij = -(cot a_ij + cot b_ij) / 2`` for an edge and rows summing to zero.
    mass : csr_matrix
        ``M``, with ``M_ij`` = area / 12 per triangle shared by an edge and ``M_ii`` = area / 6 per triangle.
    """
    v, f = np.asarray(vertices, float), np.asarray(faces, np.int64)
    n = len(v)
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    double_area = np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    double_area = np.where(double_area > 0, double_area, np.finfo(float).tiny)
    cot0 = np.einsum("ij,ij->i", p1 - p0, p2 - p0) / double_area  # angle at vertex 0, opposite edge (1, 2)
    cot1 = np.einsum("ij,ij->i", p2 - p1, p0 - p1) / double_area
    cot2 = np.einsum("ij,ij->i", p0 - p2, p1 - p2) / double_area
    rows = np.r_[f[:, 1], f[:, 2], f[:, 2], f[:, 0], f[:, 0], f[:, 1]]
    cols = np.r_[f[:, 2], f[:, 1], f[:, 0], f[:, 2], f[:, 1], f[:, 0]]
    w = 0.5 * np.r_[cot0, cot0, cot1, cot1, cot2, cot2]
    W = sparse.coo_matrix((w, (rows, cols)), shape=(n, n)).tocsr()
    stiffness = (sparse.diags(np.asarray(W.sum(axis=1)).ravel()) - W).tocsr()
    a12 = np.tile(double_area / 24.0, 6)  # area / 12
    off = sparse.coo_matrix((a12, (rows, cols)), shape=(n, n)).tocsr()
    mass = (sparse.diags(np.asarray(off.sum(axis=1)).ravel()) + off).tocsr()
    return stiffness, mass


def depth_potential(vertices: np.ndarray, faces: np.ndarray, curvature: np.ndarray, alpha: float = 0.03, clip_sd: float = 3.0) -> np.ndarray:
    """Depth potential function (Boucher et al., 2009) of a surface.

    Parameters
    ----------
    vertices, faces : ndarray
        Triangle mesh (mm).
    curvature : ndarray
        Mean curvature per vertex (1/mm), FreeSurfer sign convention (positive in sulci).
    alpha : float, default 0.03
        Regularization weight; smaller values give a smoother, more global depth.
    clip_sd : float or None, default 3.0
        Curvature values beyond this many standard deviations from the mean are
        replaced by the most extreme value within that range.

    Returns
    -------
    ndarray
        DPF per vertex (mm); large in deep (sulcal) regions.
    """
    c = np.asarray(curvature, float).copy()
    if clip_sd is not None:
        z = (c - c.mean()) / c.std()
        inside = np.abs(z) <= clip_sd
        c[z > clip_sd] = c[inside].max()
        c[z < -clip_sd] = c[inside].min()
    stiffness, mass = fem_matrices(vertices, faces)
    lumped = mass.diagonal()
    rhs = 2.0 * (mass @ (c - np.sum(c * lumped) / np.sum(lumped)))
    return spsolve((alpha * mass + stiffness / 2.0).tocsc(), rhs)


# ----------------------------------------------------------------------------
# Watershed
# ----------------------------------------------------------------------------
def _vertex_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """One third of the area of the triangles around each vertex."""
    v = np.asarray(vertices, float)
    area = 0.5 * np.linalg.norm(np.cross(v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]]), axis=1)
    return np.bincount(faces.ravel(), weights=np.repeat(area / 3.0, 3), minlength=len(v))


def _neighbours(faces: np.ndarray, n: int) -> sparse.csr_matrix:
    """Vertex adjacency (sorted column indices per row)."""
    e = np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]
    A = sparse.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A.sum_duplicates()
    A.sort_indices()
    return A


def watershed(
    vertices: np.ndarray,
    faces: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray | None = None,
    ridge: float = 1.5,
    distance: float = 20.0,
    area: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sulcal basins and pits by watershed of a depth map (Auzias et al., 2015).

    Parameters
    ----------
    vertices, faces : ndarray
        Triangle mesh (mm).
    depth : ndarray
        Depth per vertex, large in deep regions.
    mask : ndarray of bool, optional
        Vertices taking part (e.g. the cortex); others are never labelled.
    ridge : float, default 1.5
        Two basins are merged only if the ridge height between them is below this value (depth units).
    distance : float, default 20.0
        ... and the geodesic distance between their pits is below this value (mm).
    area : float, default 50.0
        Basins smaller than this (mm^2) are merged into a neighbour after flooding.

    Returns
    -------
    pits : ndarray of int
        Pit vertex of each basin, in order of basin label.
    labels : ndarray of int
        Basin label per vertex (0, 1, ...; -1 outside the mask).
    """
    import potpourri3d as pp3d

    v, f = np.asarray(vertices, float), np.asarray(faces, np.int64)
    depth = np.asarray(depth, float)
    n = len(v)
    mask = np.ones(n, bool) if mask is None else np.asarray(mask, bool)
    A = _neighbours(f, n)
    indptr, indices = A.indptr, A.indices
    solver = pp3d.MeshHeatMethodDistanceSolver(v, f)
    distances: dict = {}

    def geodesic(a: int, b: int) -> float:
        if a not in distances:
            distances[a] = solver.compute_distance(a)
        return float(distances[a][b])

    parent, pit, adjacent = [], [], []

    def find(b: int) -> int:
        root = b
        while parent[root] != root:
            root = parent[root]
        while parent[b] != root:
            parent[b], b = root, parent[b]
        return root

    label = np.full(n, -1, np.int64)
    order = np.where(mask)[0]
    order = order[np.argsort(-depth[order], kind="stable")]
    for x in order:
        nb = indices[indptr[x] : indptr[x + 1]]
        nb = nb[label[nb] >= 0]
        if not len(nb):  # a new basin; x is its pit
            b = len(parent)
            parent.append(b)
            pit.append(int(x))
            adjacent.append(set())
            label[x] = b
            continue
        roots = np.array([find(b) for b in label[nb]])
        distinct = np.unique(roots)
        lab = int(roots[np.argmax(depth[nb])])  # basin of the deepest labelled neighbour
        label[x] = lab
        for other in distinct:
            other, lab = find(int(other)), find(lab)
            if other == lab:
                continue
            i, j = min(lab, other), max(lab, other)  # i was created first, so its pit is the deeper one
            if j in adjacent[i]:
                continue  # the two basins have met before
            if abs(depth[pit[j]] - depth[x]) < ridge and geodesic(pit[i], pit[j]) < distance:
                parent[j] = i
                for k in adjacent[j]:
                    adjacent[k].discard(j)
                    if k != i:
                        adjacent[k].add(i)
                        adjacent[i].add(k)
                adjacent[j] = set()
            else:
                adjacent[i].add(j)
                adjacent[j].add(i)

    # resolve labels, then merge small basins into the neighbour sharing the longest border
    live = sorted({find(b) for b in range(len(parent))})
    label[label >= 0] = [find(b) for b in label[label >= 0]]
    vertex_area = _vertex_areas(v, f)
    members = {b: np.where(label == b)[0] for b in live}
    basin_area = {b: float(vertex_area[members[b]].sum()) for b in live}
    candidates = {b for b in live if basin_area[b] <= area}
    heap = [(basin_area[b], b) for b in candidates]
    heapq.heapify(heap)
    while heap:
        a, b = heapq.heappop(heap)
        if b not in candidates or a != basin_area[b]:
            continue  # merged away, or a stale entry
        candidates.discard(b)
        if not adjacent[b]:
            continue
        rows = members[b]
        touching = label[np.concatenate([indices[indptr[r] : indptr[r + 1]] for r in rows])]
        neighbours = sorted(adjacent[b])
        border = [int(np.sum(touching == k)) for k in neighbours]
        target = neighbours[int(np.argmax(border))]
        label[rows] = target
        members[target] = np.concatenate([members[target], rows])
        basin_area[target] += basin_area.pop(b)
        del members[b]
        for k in adjacent[b]:
            adjacent[k].discard(b)
            if k != target:
                adjacent[k].add(target)
                adjacent[target].add(k)
        adjacent[b] = set()
        if target in candidates:
            if basin_area[target] > area:
                candidates.discard(target)
            else:
                heapq.heappush(heap, (basin_area[target], target))

    kept = sorted(members)
    relabel = np.full(len(parent), -1, np.int64)
    relabel[kept] = np.arange(len(kept))
    label[label >= 0] = relabel[label[label >= 0]]
    return np.array([pit[b] for b in kept], np.int64), label


def sulcal_pits(
    vertices: np.ndarray,
    faces: np.ndarray,
    curvature: np.ndarray,
    cortex: np.ndarray | None = None,
    hemi: str | None = None,
    alpha: float = 0.03,
    ridge: float = 1.5,
    distance: float = 20.0,
    area: float = 50.0,
    normalize: bool = True,
) -> dict:
    """Sulcal pits of one hemisphere.

    Parameters
    ----------
    vertices, faces : ndarray
        White surface (mm).
    curvature : ndarray
        Mean curvature, FreeSurfer sign convention (positive in sulci).
    cortex : ndarray of bool, optional
        Cortex mask; pits are searched only inside it.
    hemi : {"lh", "rh"}, optional
        Hemisphere, for the reference area of the threshold scaling.
    alpha, ridge, distance, area : float
        DPF weight and the watershed thresholds (see :func:`watershed`).
    normalize : bool, default True
        Scale ``area`` by surface area / reference area and ``distance`` by its square root.

    Returns
    -------
    dict
        ``pits`` (vertices), ``depth`` (DPF per vertex), ``labels`` (basin per vertex),
        ``basin_area`` (mm^2 per pit), ``thresholds`` (as applied).
    """
    depth = depth_potential(vertices, faces, curvature, alpha=alpha)
    if normalize:
        ratio = float(_vertex_areas(vertices, faces).sum()) / REFERENCE_AREA.get(hemi, np.mean(list(REFERENCE_AREA.values())))
        distance, area = distance * np.sqrt(ratio), area * ratio
    pits, labels = watershed(vertices, faces, depth, cortex, ridge=ridge, distance=distance, area=area)
    vertex_area = _vertex_areas(vertices, faces)
    basin_area = np.bincount(labels[labels >= 0], weights=vertex_area[labels >= 0], minlength=len(pits))
    return {
        "pits": pits,
        "depth": depth,
        "labels": labels,
        "basin_area": basin_area,
        "thresholds": {"ridge": ridge, "distance_mm": float(distance), "area_mm2": float(area)},
    }


# ----------------------------------------------------------------------------
# Extractor
# ----------------------------------------------------------------------------
@register
class SulcalPits(Extractor):
    """Sulcal pits on the 0.89 mm remeshed surface of the GyralNet run, mapped to the nearest surface vertex."""

    type = "pit"
    description = "sulcal pits: deepest point of each sulcal basin of a watershed of the depth potential function"
    reference = (
        "Auzias G, Brun L, Deruelle C, Coulon O. Deep sulcal landmarks: algorithmic and conceptual improvements in the definition "
        "and extraction of sulcal pits. NeuroImage 111:12-25 (2015). doi:10.1016/j.neuroimage.2015.02.008"
    )
    defaults = {"alpha": 0.03, "ridge": 1.5, "distance": 20.0, "area": 50.0, "normalize": True}

    def extract(self, context, **params):
        """Sulcal pits of ``context`` with their DPF depth and basin area as attributes."""
        from scipy.spatial import cKDTree

        p = self.parameters(**params)
        r = context.remeshed()
        result = sulcal_pits(r["vertices"], r["faces"], r["curv"], r["cortex"], hemi=context.hemi, **p)
        nearest = cKDTree(context.vertices).query(r["vertices"][result["pits"]])[1]
        vertices, first = np.unique(nearest, return_index=True)
        attributes = {"dpf": result["depth"][result["pits"]][first], "basin_area_mm2": result["basin_area"][first]}
        context.log(f"sulcal pits: thresholds {result['thresholds']}")
        return vertices, attributes
