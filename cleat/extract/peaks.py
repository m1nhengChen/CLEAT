"""Gyral peaks: the locally highest points of the gyri.

A vertex is a gyral peak if it lies on convex cortex and its gyral height
(-sulcal depth) is the largest of all vertices within a geodesic radius
(default 8 mm) around it. This follows the definition of Zhang et al. (2023),
whose reference implementation searches a 4-ring neighbourhood on the HCP
32k_fs_LR mesh (about 2 mm vertex spacing). CLEAT uses a radius in millimetres
instead, so that the result does not depend on the mesh resolution.

Sign convention
---------------
Inputs use the FreeSurfer convention: sulcal depth is negative on gyri and
positive in sulci, and mean curvature is negative on convex (gyral) cortex. The
reference implementation used HCP fs_LR data, where both are multiplied by -1.

References
----------
Zhang, S. et al. Gyral peaks and patterns in human brains. Cereb. Cortex 33,
6708-6722 (2023). https://doi.org/10.1093/cercor/bhac537
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from .base import Extractor, register

__all__ = ["gyral_peaks", "GyralPeaks", "PEAK_RADIUS"]

#: Default neighbourhood radius (mm); about the 4-ring of the HCP 32k_fs_LR mesh.
PEAK_RADIUS = 8.0


def _edge_graph(vertices: np.ndarray, faces: np.ndarray) -> csr_matrix:
    """Symmetric mesh-edge graph weighted by Euclidean edge length."""
    edges = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    length = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    n = len(vertices)
    rows, cols = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    return coo_matrix((np.r_[length, length], (rows, cols)), shape=(n, n)).tocsr()


def gyral_peaks(
    vertices: np.ndarray,
    faces: np.ndarray,
    sulc: np.ndarray,
    curv: np.ndarray,
    cortex: np.ndarray | None = None,
    radius: float = PEAK_RADIUS,
    chunk: int = 200,
) -> np.ndarray:
    """Find the gyral peaks of one hemisphere.

    Parameters
    ----------
    vertices : ndarray of shape (n_vertices, 3)
        Vertex coordinates (mm).
    faces : ndarray of shape (n_faces, 3)
        Triangles.
    sulc : ndarray of shape (n_vertices,)
        Sulcal depth, FreeSurfer convention (negative on gyri).
    curv : ndarray of shape (n_vertices,)
        Mean curvature, FreeSurfer convention (negative on convex cortex).
    cortex : ndarray of bool, optional
        Cortex mask; peaks are only searched in cortex (default: all vertices).
    radius : float, default 8.0
        Geodesic neighbourhood radius in mm (shortest path along mesh edges).
    chunk : int, default 200
        Number of candidates per Dijkstra call.

    Returns
    -------
    ndarray of int
        Vertex indices of the gyral peaks, sorted.

    Notes
    -----
    A candidate must be cortical and convex (``curv <= 0``) and the height
    ``-sulc`` at the candidate must be at least that of every vertex within
    ``radius``; the neighbourhood includes non-cortical vertices, as in the
    reference implementation. Adjacent peaks of exactly equal height (a plateau)
    are reported once; the reference implementation reported every vertex of
    a plateau. Being a maximum over the 1-ring is necessary, so only 1-ring
    maxima are passed to the geodesic search.
    """
    vertices = np.asarray(vertices, float)
    faces = np.asarray(faces, np.int64)
    height = -np.asarray(sulc, float)
    graph = _edge_graph(vertices, faces)
    candidate = np.asarray(curv, float) <= 0
    if cortex is not None:
        candidate &= np.asarray(cortex, bool)

    # necessary condition: maximum over the 1-ring
    indptr, indices = graph.indptr, graph.indices
    ring_max = np.maximum.reduceat(height[indices], indptr[:-1]) if len(indices) else height
    candidate &= height >= ring_max
    candidate = np.where(candidate)[0]

    peaks = []
    for start in range(0, len(candidate), chunk):
        ids = candidate[start : start + chunk]
        distance = dijkstra(graph, indices=ids, limit=radius)
        within = np.isfinite(distance)
        local_max = np.where(within, height[None, :], -np.inf).max(axis=1)
        peaks.append(ids[height[ids] >= local_max])
    peaks = np.sort(np.concatenate(peaks)) if peaks else np.zeros(0, int)
    return _one_per_plateau(graph, peaks, height)


def _one_per_plateau(graph: csr_matrix, peaks: np.ndarray, height: np.ndarray) -> np.ndarray:
    """Keep one peak (the lowest index) per set of adjacent peaks of exactly equal height."""
    if len(peaks) < 2:
        return peaks
    sub = graph[peaks][:, peaks].tocoo()
    tied = height[peaks][sub.row] == height[peaks][sub.col]
    adjacency = coo_matrix((np.ones(tied.sum()), (sub.row[tied], sub.col[tied])), shape=(len(peaks),) * 2)
    _, label = connected_components(adjacency, directed=False)
    _, first = np.unique(label, return_index=True)
    return np.sort(peaks[first])


# ----------------------------------------------------------------------------
# Extractor
# ----------------------------------------------------------------------------


@register
class GyralPeaks(Extractor):
    """Gyral peaks, searched on the 0.89 mm remeshed surface of the GyralNet run and mapped to the nearest surface vertex."""

    type = "peak"
    description = "gyral peaks: convex cortex vertices with the largest gyral height within a geodesic radius"
    reference = "Zhang S et al. Gyral peaks and patterns in human brains. Cereb Cortex 33:6708-6722 (2023). doi:10.1093/cercor/bhac537"
    defaults = {"radius": PEAK_RADIUS}

    def extract(self, context, **params):
        """Gyral peaks on the remeshed surface (same curvature and sulcal depth as the 3HGs), mapped to ``context.vertices``."""
        from scipy.spatial import cKDTree

        p = self.parameters(**params)
        r = context.remeshed()
        peak_r = gyral_peaks(r["vertices"], r["faces"], r["sulc"], r["curv"], r["cortex"], radius=p["radius"])
        return np.unique(cKDTree(context.vertices).query(r["vertices"][peak_r])[1]), {}
