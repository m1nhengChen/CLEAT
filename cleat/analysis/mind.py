r"""Gyral folding-based cortical similarity networks.

Morphometric INverse Divergence (MIND; Sebenius et al., 2023) with 3HGs as
nodes. Each 3HG is represented by the vertices of its surface neighbourhood
(``ring`` mesh edges or ``radius`` mm of geodesic distance), each vertex by a
vector of morphometric features (for example curvature, sulcal depth,
thickness, surface area and grey-matter volume). The similarity of two nodes is

.. math:: \mathrm{MIND}(a, b) = \frac{1}{1 + D_{KL}(a \| b) + D_{KL}(b \| a)}

where :math:`D_{KL}` is estimated from the two vertex samples with the
k-nearest-neighbour estimator of Wang, Kulkarni and Verdu (2009). Values lie in
(0, 1]; the diagonal is 1.

Procedure
---------
1. Features are z-scored over the valid vertices of both hemispheres together
   (valid: all features finite and, by default, non-zero).
2. Each 3HG collects the valid vertices of its neighbourhood (seed included);
   nodes with fewer than ``min_vertices`` valid vertices are dropped.
3. Optionally, each node's feature distribution is smoothed by a Gaussian kernel
   density estimate and resampled to ``kde_n`` points (seeded, reproducible).
4. Symmetric KL divergence between every pair of nodes; MIND = 1 / (1 + KL).

Nodes are ordered left hemisphere first, then right, each in the order of the
input 3HG list, and named ``lh_0000``, ``lh_0001``, ... by their position in that
list (dropped nodes leave gaps in the numbering).

References
----------
Chen, M. et al. Fine-scale individualized gyral folding-based cortical similarity
networks reveal distinct organizational patterns in Alzheimer's disease and
Lewy body dementia. Imaging Neuroscience 4, IMAG.a.1322 (2026).
https://doi.org/10.1162/IMAG.a.1322

Sebenius, I. et al. Robust estimation of cortical similarity networks from brain
MRI. Nat. Neurosci. 26, 1461-1471 (2023).

Wang, Q., Kulkarni, S. R. & Verdu, S. Divergence estimation for multidimensional
densities via k-nearest-neighbor distances. IEEE Trans. Inf. Theory 55,
2392-2405 (2009).
"""

from __future__ import annotations

import os

import numpy as np
from scipy import stats
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

__all__ = [
    "kl_divergence",
    "mind_network",
    "node_vertices",
    "read_vertex_map",
    "read_landmarks",
    "hemisphere_mind",
]


# ----------------------------------------------------------------------------
# Divergence and similarity
# ----------------------------------------------------------------------------
def kl_divergence(x: np.ndarray, y: np.ndarray, x_tree: cKDTree, y_tree: cKDTree, eps: float = 1e-12) -> float:
    r"""k-nearest-neighbour estimate of the KL divergence :math:`D(x \| y)`.

    Parameters
    ----------
    x, y : ndarray of shape (n, d) and (m, d)
        Samples of the two distributions.
    x_tree, y_tree : scipy.spatial.cKDTree
        Trees built on ``x`` and ``y``.
    eps : float, default 1e-12
        Added to the cross-sample distances to avoid division by zero.

    Returns
    -------
    float
        Non-negative divergence estimate; ``inf`` if it cannot be estimated.

    Notes
    -----
    Implements the estimator used by the reference MIND code: with :math:`r_i`
    the distance from :math:`x_i` to its nearest neighbour in ``x`` (itself
    excluded) and :math:`s_i` the distance to its nearest neighbour in ``y``,
    :math:`D = \frac{d}{n} \sum_i \log(s_i / r_i) + \log\frac{m}{n - 1}`,
    clipped at 0. Ratios that are not finite and positive (duplicate points) are
    left out of the sum. Neighbour searches are approximate (``eps=0.01``), as in
    the reference implementation.
    """
    x, y = np.atleast_2d(x), np.atleast_2d(y)
    n, d = x.shape
    m = y.shape[0]
    if n < 2 or m < 1:
        return np.inf
    r = x_tree.query(x, k=2, eps=0.01, p=2)[0][:, 1]
    s = y_tree.query(x, k=1, eps=0.01, p=2)[0]
    ratio = r / (s + eps)
    ratio = ratio[np.isfinite(ratio) & (ratio > 0)]
    if ratio.size == 0:
        return np.inf
    return float(max(-np.log(ratio).sum() * d / n + np.log(m / (n - 1.0)), 0.0))


def mind_network(samples: list[np.ndarray], kde: bool = False, kde_n: int = 500, kde_bw="scott", seed: int = 0) -> np.ndarray:
    """MIND similarity matrix of a list of multivariate samples.

    Parameters
    ----------
    samples : list of ndarray of shape (n_i, d)
        Feature vectors of the vertices of each node.
    kde : bool, default False
        Replace each sample by ``kde_n`` draws from its Gaussian kernel density
        estimate (nodes with fewer than ``max(5, d + 2)`` vertices, or whose
        estimate fails, keep their raw sample).
    kde_n : int, default 500
        Number of draws per node.
    kde_bw : {"scott", "silverman"} or float, default "scott"
        Bandwidth rule passed to :class:`scipy.stats.gaussian_kde`.
    seed : int, default 0
        Seed of the draws; node ``i`` uses ``seed + i``.

    Returns
    -------
    ndarray of shape (n_nodes, n_nodes)
        Symmetric MIND matrix with unit diagonal.
    """
    if kde:
        drawn = []
        for i, x in enumerate(samples):
            if len(x) < max(5, x.shape[1] + 2):
                drawn.append(x)
                continue
            try:
                drawn.append(stats.gaussian_kde(x.T, bw_method=kde_bw).resample(kde_n, seed=np.random.default_rng(seed + i)).T)
            except (np.linalg.LinAlgError, ValueError):  # singular covariance, e.g. a constant feature
                drawn.append(x)
        samples = drawn
    trees = [cKDTree(x) for x in samples]
    n = len(samples)
    out = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            kl = kl_divergence(samples[i], samples[j], trees[i], trees[j]) + kl_divergence(samples[j], samples[i], trees[j], trees[i])
            out[i, j] = out[j, i] = 1.0 / (1.0 + kl)
    return out


# ----------------------------------------------------------------------------
# Node neighbourhoods
# ----------------------------------------------------------------------------
def _edge_graph(vertices: np.ndarray, faces: np.ndarray) -> csr_matrix:
    """Symmetric mesh-edge graph weighted by Euclidean edge length."""
    edges = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    length = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    n = len(vertices)
    rows, cols = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
    return coo_matrix((np.r_[length, length], (rows, cols)), shape=(n, n)).tocsr()


def node_vertices(
    vertices: np.ndarray, faces: np.ndarray, seeds: np.ndarray, ring: int | None = None, radius: float | None = None
) -> list[np.ndarray]:
    """Surface neighbourhood of each seed vertex (seed included).

    Parameters
    ----------
    vertices : ndarray of shape (n_vertices, 3)
        Vertex coordinates (mm).
    faces : ndarray of shape (n_faces, 3)
        Triangles.
    seeds : array_like of int
        Seed vertex of each node.
    ring : int, optional
        Neighbourhood of all vertices within ``ring`` mesh edges.
    radius : float, optional
        Neighbourhood of all vertices within ``radius`` mm of geodesic
        (shortest-path along mesh edges) distance. Exactly one of ``ring`` and
        ``radius`` must be given.

    Returns
    -------
    list of ndarray of int
        Sorted vertex indices of each neighbourhood.
    """
    if (ring is None) == (radius is None):
        raise ValueError("give exactly one of ring and radius")
    graph = _edge_graph(np.asarray(vertices, float), np.asarray(faces, np.int64))
    out = []
    if radius is not None:
        for seed in seeds:
            distance = dijkstra(graph, indices=int(seed), limit=radius)
            out.append(np.where(distance <= radius)[0])
        return out
    indptr, indices = graph.indptr, graph.indices
    for seed in seeds:
        visited = {int(seed)}
        frontier = [int(seed)]
        for _ in range(ring):
            nxt = []
            for v in frontier:
                for nb in indices[indptr[v] : indptr[v + 1]]:
                    if nb not in visited:
                        visited.add(int(nb))
                        nxt.append(int(nb))
            frontier = nxt
        out.append(np.array(sorted(visited), dtype=np.int64))
    return out


# ----------------------------------------------------------------------------
# Input helpers
# ----------------------------------------------------------------------------
def read_vertex_map(path: str) -> np.ndarray:
    """Read a per-vertex map: GIFTI (``.gii``), MGH (``.mgh``/``.mgz``), NumPy (``.npy``), text (``.txt``) or FreeSurfer curv format."""
    import nibabel as nib

    if path.endswith(".gii"):
        return np.asarray(nib.load(path).darrays[0].data, float).ravel()
    if path.endswith((".mgh", ".mgz")):
        return np.asarray(nib.load(path).get_fdata(), float).ravel()
    if path.endswith(".npy"):
        return np.load(path).astype(float).ravel()
    if path.endswith(".txt"):
        return np.loadtxt(path, dtype=float).ravel()
    return np.asarray(nib.freesurfer.read_morph_data(path), float)


def read_landmarks(path: str, vertices: np.ndarray) -> np.ndarray:
    """Read 3HG seed vertices of a surface.

    ``*.tsv`` landmark files written by ``cleat extract`` (``<hemi>.3hg.tsv``) are
    matched to the nearest vertex of ``vertices`` by their coordinates, so the
    network can be computed on the original input surface; any other file is a
    list of vertex indices of ``vertices`` (one per line, ``#`` comments allowed).
    """
    if path.endswith(".tsv"):
        xyz = np.loadtxt(path, skiprows=1, usecols=(1, 2, 3), ndmin=2)
        return cKDTree(vertices).query(xyz)[1].astype(np.int64)
    return np.loadtxt(path, dtype=np.int64, comments="#", ndmin=1)


# ----------------------------------------------------------------------------
# Network of both hemispheres
# ----------------------------------------------------------------------------
def hemisphere_mind(
    surfaces: dict,
    seeds: dict,
    features: dict,
    ring: int | None = 5,
    radius: float | None = None,
    min_vertices: int = 10,
    drop_zero: bool = True,
    kde: bool = False,
    kde_n: int = 500,
    kde_bw="scott",
    seed: int = 0,
) -> tuple[np.ndarray, list[dict]]:
    """Gyral folding-based cortical similarity network of one or both hemispheres.

    Parameters
    ----------
    surfaces : dict
        ``{"lh": (vertices, faces), "rh": (vertices, faces)}``; either key may be
        omitted.
    seeds : dict
        ``{"lh": seed vertices, ...}`` with the 3HG vertex indices per hemisphere.
    features : dict
        ``{"lh": ndarray (n_vertices, n_features), ...}`` per-vertex features, in
        the same column order for both hemispheres.
    ring, radius : optional
        Node neighbourhood (see :func:`node_vertices`); ``radius`` overrides the
        default ``ring=5``.
    min_vertices : int, default 10
        Nodes with fewer valid vertices are dropped.
    drop_zero : bool, default True
        Treat vertices with any feature exactly 0 as invalid (e.g. the medial
        wall, where FreeSurfer sets thickness to 0).
    kde, kde_n, kde_bw, seed
        Kernel density resampling (see :func:`mind_network`).

    Returns
    -------
    mind : ndarray of shape (n_nodes, n_nodes)
        MIND matrix.
    nodes : list of dict
        Per node: ``name``, ``hemi``, ``index`` (position in the 3HG list),
        ``vertex`` and ``n_vertices`` (valid vertices in the neighbourhood).
    """
    if radius is not None:
        ring = None
    hemis = [h for h in ("lh", "rh") if h in surfaces]
    valid = {}
    for h in hemis:
        x = features[h]
        ok = np.isfinite(x).all(axis=1)
        if drop_zero:
            ok &= ~(x == 0).any(axis=1)
        valid[h] = ok
    pooled = np.vstack([features[h][valid[h]] for h in hemis])
    mu, sd = pooled.mean(axis=0), pooled.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)

    samples, nodes = [], []
    for h in hemis:
        z = (features[h] - mu) / sd
        vertices, faces = surfaces[h]
        hg = np.asarray(seeds[h], np.int64)
        if hg.size and (hg.min() < 0 or hg.max() >= len(vertices)):
            raise ValueError(f"{h}: 3HG vertex index outside 0..{len(vertices) - 1}")
        for i, (v, region) in enumerate(zip(hg, node_vertices(vertices, faces, hg, ring=ring, radius=radius))):
            region = region[valid[h][region]]
            if region.size < min_vertices:
                continue
            samples.append(z[region])
            nodes.append({"name": f"{h}_{i:04d}", "hemi": h, "index": i, "vertex": int(v), "n_vertices": int(region.size)})
    if not nodes:
        raise RuntimeError("no 3HG node has enough valid vertices")
    return mind_network(samples, kde=kde, kde_n=kde_n, kde_bw=kde_bw, seed=seed), nodes


def save(prefix: str, mind: np.ndarray, nodes: list[dict]) -> None:
    """Write ``<prefix>_mind.txt`` (tab-separated matrix) and ``<prefix>_mind_nodes.tsv`` (node table)."""
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    np.savetxt(f"{prefix}_mind.txt", mind, fmt="%.6f", delimiter="\t")
    with open(f"{prefix}_mind_nodes.tsv", "w") as fh:
        fh.write("row\tname\themi\tindex\tvertex\tn_vertices\n")
        for k, n in enumerate(nodes):
            fh.write(f"{k}\t{n['name']}\t{n['hemi']}\t{n['index']}\t{n['vertex']}\t{n['n_vertices']}\n")
