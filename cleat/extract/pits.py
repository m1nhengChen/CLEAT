"""Sulcal pits: the deepest points of the sulcal basins.

The surface is segmented into sulcal basins by a watershed of a sulcal depth map,
and each basin is represented by its deepest point, the pit (Im et al., 2010;
Auzias et al., 2015). This module follows the BrainVISA implementation of Auzias et
al. (``cortical_surface`` toolbox, process ``SulcalPitsExtraction``) step by step:

1. **Curvature.** Finite-element mean curvature (BrainVISA ``AimsMeshCurvature -m
   fem``): ``sum_j (cot a_ij + cot b_ij) n_i . (x_i - x_j) / (4 A_i)``, with ``n_i`` the
   area-weighted vertex normal and ``A_i`` the total area of the triangles around
   vertex ``i`` (so the values are one third of the mean curvature; the thresholds of
   the method refer to this scale); values beyond the 5 % most extreme distinct values
   at either end are clipped. Positive on gyri.
2. **Depth.** The depth potential function (DPF; Boucher et al., 2009), the solution
   ``d`` of ``(alpha B + L / 2) d = -B (k - mean(k))``, with ``L`` the cotangent
   stiffness matrix, ``B`` the finite-element mass matrix and ``alpha`` = 0.03. Large in
   deep regions.
3. **Watershed by flooding.** Vertices inside the mask are visited from the deepest. A
   vertex without labelled neighbours starts a new basin (and is its pit); a vertex next
   to one basin joins it; a vertex next to several basins joins the basin of its deepest
   neighbour and is a ridge point. When two basins meet for the first time, the
   shallower one is merged into the deeper one if the ridge height (depth of the
   shallower pit minus depth of the ridge point) is below ``ridge`` and the geodesic
   distance between the two pits is below ``distance``.
4. **Small basins.** Basins of area at most ``area`` are then merged, from the
   smallest, into the touching basin with which they share the longest border; their
   pits are removed.

The distance threshold is scaled by the ratio of the surface's Fiedler length (the
geodesic distance between the extremities of the first non-trivial Laplacian
eigenvector) to a group average, and the area threshold by the ratio of the surface
area (vertex Voronoi areas) to a group average; the group averages (OASIS, 137
participants) are those of the BrainVISA process.

Pits are searched on the same 0.89 mm remeshed surface and cortex mask as the 3HGs
and gyral peaks, then mapped to the nearest vertex of the prepared surface.

References
----------
Auzias, G., Brun, L., Deruelle, C. & Coulon, O. Deep sulcal landmarks: algorithmic and
conceptual improvements in the definition and extraction of sulcal pits. NeuroImage
111, 12-25 (2015). https://doi.org/10.1016/j.neuroimage.2015.02.008

Im, K. et al. Spatial distribution of deep sulcal landmarks and hemispherical asymmetry
on the cortical surface. Cereb. Cortex 20, 602-611 (2010). https://doi.org/10.1093/cercor/bhp127

Boucher, M., Whitesides, S. & Evans, A. Depth potential function for folding pattern
representation, registration and analysis. Med. Image Anal. 13, 203-214 (2009).
https://doi.org/10.1016/j.media.2008.09.001
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from .base import Extractor, register

__all__ = [
    "fem_matrices",
    "fem_curvature",
    "vertex_voronoi",
    "depth_potential",
    "fiedler_length",
    "watershed",
    "sulcal_pits",
    "SulcalPits",
    "GROUP_AVERAGE",
]

#: Group averages of the BrainVISA process (OASIS, 137 participants): surface area (mm^2) and Fiedler length (mm).
GROUP_AVERAGE = {"lh": {"area": 91369.33, "fiedler": 235.95}, "rh": {"area": 91433.68, "fiedler": 238.25}}


# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------
def _cotangents(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cotangent of the angle at each corner of each triangle (columns: corners 0, 1, 2), cross products and their norms."""
    v, f = vertices, faces
    p0, p1, p2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    norm = np.linalg.norm(cross, axis=1)
    safe = np.where(norm > 0, norm, np.finfo(float).tiny)
    cot = np.column_stack(
        [
            np.einsum("ij,ij->i", p1 - p0, p2 - p0) / safe,
            np.einsum("ij,ij->i", p2 - p1, p0 - p1) / safe,
            np.einsum("ij,ij->i", p0 - p2, p1 - p2) / safe,
        ]
    )
    return cot, cross, norm


def _edge_matrix(faces: np.ndarray, n: int, per_corner: np.ndarray) -> sparse.csr_matrix:
    """Symmetric matrix with, for each triangle, the value of corner k on the opposite edge."""
    f = faces
    rows = np.r_[f[:, 1], f[:, 2], f[:, 2], f[:, 0], f[:, 0], f[:, 1]]
    cols = np.r_[f[:, 2], f[:, 1], f[:, 0], f[:, 2], f[:, 1], f[:, 0]]
    vals = np.r_[per_corner[:, 0], per_corner[:, 0], per_corner[:, 1], per_corner[:, 1], per_corner[:, 2], per_corner[:, 2]]
    return sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()


def fem_matrices(vertices: np.ndarray, faces: np.ndarray) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Linear finite-element stiffness (cotangent) and consistent mass matrices of a triangle mesh.

    Returns
    -------
    stiffness : csr_matrix
        ``L``, with ``L_ij = -(cot a_ij + cot b_ij) / 2`` for an edge and rows summing to zero.
    mass : csr_matrix
        ``B``, with ``B_ij`` = area / 12 per triangle sharing the edge and ``B_ii`` = area / 6 per triangle.
    """
    v, f = np.asarray(vertices, float), np.asarray(faces, np.int64)
    n = len(v)
    cot, _, norm = _cotangents(v, f)
    W = _edge_matrix(f, n, 0.5 * cot)
    stiffness = (sparse.diags(np.asarray(W.sum(axis=1)).ravel()) - W).tocsr()
    off = _edge_matrix(f, n, np.repeat((norm / 24.0)[:, None], 3, axis=1))  # area / 12
    mass = (sparse.diags(np.asarray(off.sum(axis=1)).ravel()) + off).tocsr()
    return stiffness, mass


def fem_curvature(vertices: np.ndarray, faces: np.ndarray, ratio: float = 0.95) -> np.ndarray:
    """Finite-element mean curvature, as BrainVISA ``AimsMeshCurvature -m fem`` (positive on gyri).

    Parameters
    ----------
    ratio : float, default 0.95
        Values beyond the ``(1 - ratio)`` most extreme distinct values at either end are clipped.
    """
    v, f = np.asarray(vertices, float), np.asarray(faces, np.int64)
    n = len(v)
    cot, cross, norm = _cotangents(v, f)
    W = _edge_matrix(f, n, cot)  # cot a + cot b per edge
    laplace = np.asarray(W.sum(axis=1)).ravel()[:, None] * v - W @ v  # sum_j (cot a + cot b)(x_i - x_j)
    normal = np.zeros_like(v)
    for k in range(3):
        np.add.at(normal, f[:, k], cross)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    area = np.bincount(f.ravel(), weights=np.repeat(norm / 2.0, 3), minlength=n)
    k = np.einsum("ij,ij->i", laplace, normal) / (4.0 * area)
    values = np.unique(k.astype(np.float32))
    cut = int(np.rint((1 - ratio) * len(values)))
    return np.clip(k, values[cut], values[len(values) - 1 - cut])


def vertex_voronoi(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Mixed Voronoi area of each vertex (Meyer et al., 2002), as in BrainVISA."""
    v, f = np.asarray(vertices, float), np.asarray(faces, np.int64)
    cot, _, norm = _cotangents(v, f)
    area = norm / 2.0
    ang_obtuse = cot < 0
    obtuse = ang_obtuse.any(axis=1)
    d = np.column_stack([np.sum((v[f[:, (k + 1) % 3]] - v[f[:, (k + 2) % 3]]) ** 2, axis=1) for k in range(3)])  # squared opposite edge
    out = np.zeros(len(v))
    acute = ~obtuse
    for k in range(3):
        k1, k2 = (k + 1) % 3, (k + 2) % 3
        np.add.at(out, f[acute, k], (d[acute, k1] * cot[acute, k1] + d[acute, k2] * cot[acute, k2]) / 8.0)
        np.add.at(out, f[obtuse, k], np.where(ang_obtuse[obtuse, k], area[obtuse] / 2.0, area[obtuse] / 4.0))
    return out


def depth_potential(vertices: np.ndarray, faces: np.ndarray, curvature: np.ndarray, alpha: float = 0.03) -> np.ndarray:
    """Depth potential function (Boucher et al., 2009), as in BrainVISA; large in deep regions.

    Parameters
    ----------
    curvature : ndarray
        Mean curvature, positive on gyri (see :func:`fem_curvature`).
    alpha : float, default 0.03
        Regularization weight.
    """
    from scipy.sparse.linalg import spsolve

    stiffness, mass = fem_matrices(vertices, faces)
    weight = mass.diagonal()
    rhs = -(mass @ (curvature - np.sum(curvature * weight) / np.sum(weight)))
    return spsolve((alpha * mass + stiffness / 2.0).tocsc(), rhs)  # direct solve: exact and the same on every run


class _Geodesic:
    """Exact geodesic distances between vertices (Mitchell-Mount-Papadimitriou algorithm, as in BrainVISA's ``GeodesicPath``)."""

    def __init__(self, vertices, faces):
        try:
            import pygeodesic.geodesic as geodesic
        except ImportError as error:  # pragma: no cover
            raise ImportError("sulcal pits need the pygeodesic package (pip install pygeodesic)") from error
        self._exact = geodesic.PyGeodesicAlgorithmExact
        self.vertices, self.faces = np.asarray(vertices, np.float64), np.asarray(faces, np.int32)
        self.edge = float(np.linalg.norm(self.vertices[self.faces[:, [1, 2, 0]]] - self.vertices[self.faces], axis=2).max())
        self._full = None

    def __call__(self, a: int, b: int) -> float:
        """Geodesic distance between vertices ``a`` and ``b``."""
        if a == b:
            return 0.0
        if self._full is None:
            self._full = self._exact(self.vertices, self.faces)
        return float(self._full.geodesicDistance(int(a), int(b))[0])

    def below(self, a: int, b: int, limit: float) -> bool:
        """Whether the geodesic distance between ``a`` and ``b`` is below ``limit``.

        A path shorter than ``limit`` stays within a ball of radius ``limit`` around ``a``,
        so the distance is computed exactly on the triangles that reach into that ball.
        """
        if a == b:
            return True
        near = np.linalg.norm(self.vertices - self.vertices[a], axis=1) < limit + self.edge
        if not near[b]:
            return False
        tri = self.faces[near[self.faces].any(axis=1)]
        keep = np.unique(tri)
        index = np.full(len(self.vertices), -1, np.int64)
        index[keep] = np.arange(len(keep))
        local = self._exact(self.vertices[keep], index[tri].astype(np.int32))
        d = float(local.geodesicDistance(int(index[a]), int(index[b]))[0])
        return bool(0 < d < limit)  # pygeodesic returns 0 when b cannot be reached within the patch


def fiedler_length(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Geodesic distance between the minimum and maximum of the first non-trivial Laplace-Beltrami eigenvector."""
    from scipy.sparse.linalg import eigsh

    stiffness, mass = fem_matrices(vertices, faces)
    _, vectors = eigsh(stiffness, 2, M=mass, sigma=0)
    fiedler = vectors[:, 1]
    return _Geodesic(vertices, faces)(int(fiedler.argmin()), int(fiedler.argmax()))


# ----------------------------------------------------------------------------
# Watershed
# ----------------------------------------------------------------------------
def _neighbours(faces: np.ndarray, n: int) -> sparse.csr_matrix:
    e = np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]
    A = sparse.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n)).tocsr()
    A.sum_duplicates()
    A.sort_indices()
    return A


def watershed(
    vertices: np.ndarray,
    faces: np.ndarray,
    depth: np.ndarray,
    vertex_area: np.ndarray,
    mask: np.ndarray | None = None,
    ridge: float = 1.5,
    distance: float = 20.0,
    area: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sulcal basins and pits by watershed of a depth map, as in BrainVISA (Auzias et al., 2015).

    Parameters
    ----------
    depth : ndarray
        Depth per vertex, large in deep regions.
    vertex_area : ndarray
        Area of each vertex (see :func:`vertex_voronoi`).
    mask : ndarray of bool, optional
        Vertices taking part; others are never labelled.
    ridge, distance, area : float
        Merging thresholds: ridge height, geodesic distance between pits (mm), basin area (mm^2).

    Returns
    -------
    pits : ndarray of int
        Pit vertices, deepest first.
    labels : ndarray of int
        Basin of each vertex (index into ``pits``; -1 outside the mask).
    """
    v, f = np.asarray(vertices, float), np.asarray(faces, np.int64)
    depth = np.asarray(depth, float)
    n = len(v)
    mask = np.ones(n, bool) if mask is None else np.asarray(mask, bool)
    A = _neighbours(f, n)
    indptr, indices = A.indptr, A.indices
    geodesic = _Geodesic(v, f)

    # flooding with merging on ridge height and pit distance
    labels = np.full(n, -1, np.int64)
    pit_vertex, pit_depth = [], []
    merged, met = set(), set()
    nodes = np.where(mask)[0]
    nodes = nodes[np.argsort(-depth[nodes], kind="stable")]
    for x in nodes:
        nb = indices[indptr[x] : indptr[x + 1]]
        nb = nb[labels[nb] != -1]
        if not len(nb):
            labels[x] = len(pit_vertex)
            pit_vertex.append(int(x))
            pit_depth.append(depth[x])
            continue
        distinct = sorted(set(labels[nb].tolist()))
        if len(distinct) == 1:
            labels[x] = distinct[0]
            continue
        lab = int(labels[nb[np.argmax(depth[nb])]])  # basin of the deepest labelled neighbour
        labels[x] = lab
        for a, i in enumerate(distinct[:-1]):
            if i in merged:
                continue
            for j in distinct[a + 1 :]:
                if (i, j) in met:
                    continue
                met.add((i, j))  # pit(i) is deeper than pit(j): labels follow the order of the pits
                if abs(pit_depth[j] - depth[x]) < ridge and geodesic.below(pit_vertex[i], pit_vertex[j], distance):
                    merged.add(j)
                    labels[labels == j] = i
                    if lab not in (i, j):
                        labels[x] = i

    # merging of small basins into the touching basin sharing the longest border
    kept = [b for b in range(len(pit_vertex)) if b not in merged]
    pit_of = {}
    for b in kept:  # the basin of each remaining pit (the first such pit, in pit order)
        pit_of.setdefault(int(labels[pit_vertex[b]]), b)
    basins = np.unique(labels[labels != -1])
    table = [[int(b), int(np.sum(vertex_area[labels == b])), pit_of[int(b)]] for b in basins]  # area truncated as in BrainVISA
    table.sort(key=lambda row: row[1])
    queue = [row for row in table if row[1] <= area]
    removed = set()
    k = 0
    while k != len(queue):
        b = queue[k][0]
        members = np.where(labels == b)[0]
        touching = np.concatenate([indices[indptr[r] : indptr[r + 1]] for r in members])
        other = labels[touching]
        keep = (other != -1) & (other != b)
        touching, other = touching[keep], other[keep]
        if len(other):
            candidates = np.unique(other)
            border = [len(set(touching[other == c].tolist())) for c in candidates]
            parent = int(candidates[int(np.argmax(border))])
            removed.add(queue[k][2])
            labels[members] = parent
            queue[k][1] = 0
            for m, row in enumerate(queue):
                if row[0] == parent:
                    new_area = np.sum(vertex_area[labels == parent])
                    if new_area > area:
                        del queue[m]
                    else:
                        row[1] = int(new_area)
                        queue.sort(key=lambda r: r[1])
                    break
        k += 1

    final = [b for b in kept if b not in removed]
    index = {int(labels[pit_vertex[b]]): m for m, b in enumerate(final)}
    out = np.full(n, -1, np.int64)
    inside = labels != -1
    out[inside] = [index[int(b)] for b in labels[inside]]
    return np.array([pit_vertex[b] for b in final], np.int64), out


def sulcal_pits(
    vertices: np.ndarray,
    faces: np.ndarray,
    cortex: np.ndarray | None = None,
    hemi: str = "lh",
    alpha: float = 0.03,
    ridge: float = 1.5,
    distance: float = 20.0,
    area: float = 50.0,
    normalize: bool = True,
) -> dict:
    """Sulcal pits of one hemisphere (BrainVISA ``SulcalPitsExtraction``).

    Parameters
    ----------
    vertices, faces : ndarray
        White surface (mm).
    cortex : ndarray of bool, optional
        Pits are searched only inside this mask.
    hemi : {"lh", "rh"}
        Hemisphere, for the group averages of the threshold scaling.
    alpha, ridge, distance, area : float
        DPF weight and watershed thresholds (see :func:`watershed`).
    normalize : bool, default True
        Scale ``distance`` by Fiedler length and ``area`` by surface area, relative to :data:`GROUP_AVERAGE`.

    Returns
    -------
    dict
        ``pits``, ``labels`` (basin per vertex), ``depth`` (DPF), ``curvature``, ``basin_area`` (mm^2 per pit)
        and ``thresholds`` (as applied, with the Fiedler length and surface area).
    """
    v, f = np.asarray(vertices, float), np.asarray(faces, np.int64)
    curvature = fem_curvature(v, f)
    depth = depth_potential(v, f, curvature, alpha=alpha)
    voronoi = vertex_voronoi(v, f)
    applied = {"ridge": ridge, "distance_mm": distance, "area_mm2": area}
    if normalize:
        ref = GROUP_AVERAGE[hemi]
        surface_area, length = float(voronoi.sum()), fiedler_length(v, f)
        distance, area = distance * length / ref["fiedler"], area * surface_area / ref["area"]
        applied = {"ridge": ridge, "distance_mm": distance, "area_mm2": area, "fiedler_length_mm": length, "surface_area_mm2": surface_area}
    pits, labels = watershed(v, f, depth, voronoi, cortex, ridge=ridge, distance=distance, area=area)
    basin_area = np.bincount(labels[labels >= 0], weights=voronoi[labels >= 0], minlength=len(pits))
    return {"pits": pits, "labels": labels, "depth": depth, "curvature": curvature, "basin_area": basin_area, "thresholds": applied}


# ----------------------------------------------------------------------------
# Extractor
# ----------------------------------------------------------------------------
@register
class SulcalPits(Extractor):
    """Sulcal pits on the 0.89 mm remeshed surface of the GyralNet run, mapped to the nearest surface vertex."""

    type = "pit"
    description = "sulcal pits: deepest point of each sulcal basin of a watershed of the depth potential function (BrainVISA method)"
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
        result = sulcal_pits(r["vertices"], r["faces"], r["cortex"], hemi=context.hemi, **p)
        nearest = cKDTree(context.vertices).query(r["vertices"][result["pits"]])[1]
        vertices, first = np.unique(nearest, return_index=True)
        attributes = {"dpf": result["depth"][result["pits"]][first], "basin_area_mm2": result["basin_area"][first]}
        context.log(f"sulcal pits: thresholds {result['thresholds']}")
        return vertices, attributes
