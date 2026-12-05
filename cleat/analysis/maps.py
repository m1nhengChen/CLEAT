r"""3HG maps on fsaverage.

Two kinds of maps are provided:

*Individual 3HG map* (:func:`individual_map`)
    .. math:: D(v) = \sum_h \exp\left(-\frac{g(v, h)^2}{2\sigma^2}\right)

    over the 3HGs :math:`h` of one hemisphere, with :math:`g` the geodesic
    distance on the fsaverage white surface (shortest path along mesh edges) and
    :math:`\sigma = 2` mm; the kernel is truncated at :math:`4\sigma` and
    non-cortical vertices are NaN. :math:`D \approx 1` at an isolated 3HG.
    Two maps are compared by their Pearson correlation (:func:`similarity`).

*Geodesic 3HG map* (:func:`geodesic_map`; Chen et al., ISBI 2026)
    .. math:: M(v) = \frac{1}{H} \sum_h g(v, h)

    the mean geodesic distance from each vertex to the :math:`H` 3HGs, with
    :math:`g` computed by the heat method. Unlike :math:`D`, every vertex
    depends on every 3HG. It is computed on fsaverage (non-cortical vertices NaN)
    or on any surface whose vertex indices the landmarks refer to.

*Population 3HG density* (:func:`population_density`)
    .. math:: G(v) = \frac{1}{N} \sum_i \frac{D_i(v)}{2\pi\sigma^2}

    the expected number of 3HGs per mm\ :sup:`2` per participant.

Maps are written with :func:`save_map` as GIFTI, MGH, NumPy or FreeSurfer curv
files depending on the file extension.

References
----------
Chen, M. et al. Folding-fiducial geodesic representation for morphometric
similarity networks in neurodegenerative disease characterization. 2026 IEEE
23rd International Symposium on Biomedical Imaging (ISBI), 1-4 (2026).
https://doi.org/10.1109/ISBI61048.2026.11515351
"""

from __future__ import annotations

import os

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra

__all__ = [
    "individual_map",
    "geodesic_map",
    "population_density",
    "similarity",
    "kernel_sum",
    "graph",
    "cortex",
    "save_map",
    "read_ids",
]

_GRAPH_CACHE: dict[str, csr_matrix] = {}
_CORTEX_CACHE: dict[str, np.ndarray] = {}


def fsaverage_dir() -> str:
    """Directory of the fsaverage subject (``FSAVERAGE_DIR`` or ``$FREESURFER_HOME/subjects/fsaverage``)."""
    default = os.path.join(os.environ.get("FREESURFER_HOME", "/opt/freesurfer"), "subjects", "fsaverage")
    return os.environ.get("FSAVERAGE_DIR", default)


def graph(hemi: str) -> csr_matrix:
    """Edge-length weighted adjacency matrix of the fsaverage white surface.

    Parameters
    ----------
    hemi : {"lh", "rh"}
        Hemisphere.

    Returns
    -------
    scipy.sparse.csr_matrix of shape (163842, 163842)
        Symmetric matrix with the Euclidean length of every mesh edge.
    """
    if hemi not in _GRAPH_CACHE:
        from nibabel.freesurfer import read_geometry

        v, f = read_geometry(os.path.join(fsaverage_dir(), "surf", f"{hemi}.white"))
        v, f = v.astype(np.float64), f.astype(np.int64)
        edges = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [0, 2]]]), axis=1), axis=0)
        lengths = np.linalg.norm(v[edges[:, 0]] - v[edges[:, 1]], axis=1)
        rows, cols = np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]]
        _GRAPH_CACHE[hemi] = coo_matrix((np.r_[lengths, lengths], (rows, cols)), shape=(len(v),) * 2).tocsr()
    return _GRAPH_CACHE[hemi]


def cortex(hemi: str) -> np.ndarray:
    """Cortex mask of fsaverage (Destrieux atlas without ``Unknown`` and ``Medial_wall``).

    Parameters
    ----------
    hemi : {"lh", "rh"}
        Hemisphere.

    Returns
    -------
    ndarray of bool, shape (163842,)
    """
    if hemi not in _CORTEX_CACHE:
        from nibabel.freesurfer import read_annot

        labels, _, names = read_annot(os.path.join(fsaverage_dir(), "label", f"{hemi}.aparc.a2009s.annot"))
        names = [x.decode() for x in names]
        non_cortex = [i for i, name in enumerate(names) if name in ("Unknown", "Medial_wall")]
        _CORTEX_CACHE[hemi] = ~np.isin(np.maximum(labels, 0), non_cortex)
    return _CORTEX_CACHE[hemi]


def kernel_sum(
    ids: np.ndarray,
    hemi: str,
    sigma: float = 2.0,
    trunc: float = 4.0,
    weights: np.ndarray | None = None,
    chunk: int = 300,
) -> np.ndarray:
    """Sum of truncated geodesic Gaussian kernels centred on fsaverage vertices.

    Parameters
    ----------
    ids : array_like of int
        fsaverage vertex indices of the kernel centres.
    hemi : {"lh", "rh"}
        Hemisphere.
    sigma : float, default 2.0
        Kernel width in millimetres.
    trunc : float, default 4.0
        Truncation radius in units of ``sigma``.
    weights : array_like of float, optional
        Weight of each kernel (default 1).
    chunk : int, default 300
        Number of sources per Dijkstra call (memory/speed trade-off).

    Returns
    -------
    ndarray of shape (163842,)
        Kernel sum at every fsaverage vertex.
    """
    adjacency = graph(hemi)
    ids = np.asarray(ids, int)
    weights = np.ones(len(ids)) if weights is None else np.asarray(weights, float)
    radius = trunc * sigma
    out = np.zeros(adjacency.shape[0])
    for start in range(0, len(ids), chunk):
        distance = dijkstra(adjacency, indices=ids[start : start + chunk], limit=radius)
        kernel = np.where(distance <= radius, np.exp(-(distance**2) / (2 * sigma * sigma)), 0)
        out += weights[start : start + chunk] @ kernel
    return out


def individual_map(ids: np.ndarray, hemi: str, sigma: float = 2.0) -> np.ndarray:
    """Individual 3HG map :math:`D(v)` of one hemisphere.

    Parameters
    ----------
    ids : array_like of int
        fsaverage vertex indices of the participant's 3HGs.
    hemi : {"lh", "rh"}
        Hemisphere.
    sigma : float, default 2.0
        Kernel width in millimetres (truncated at 4 sigma).

    Returns
    -------
    ndarray of shape (163842,)
        3HG map; NaN outside cortex.
    """
    values = kernel_sum(np.unique(ids), hemi, sigma, 4.0)
    values[~cortex(hemi)] = np.nan
    return values


def geodesic_map(ids: np.ndarray, hemi: str | None = None, vertices: np.ndarray | None = None, faces: np.ndarray | None = None) -> np.ndarray:
    """Geodesic 3HG map: mean geodesic distance from each vertex to the landmarks.

    This is the folding-fiducial geodesic representation of Chen et al. (ISBI
    2026). Geodesic distances are computed with the heat method (potpourri3d).

    Parameters
    ----------
    ids : array_like of int
        Landmark vertex indices (duplicates are ignored).
    hemi : {"lh", "rh"}, optional
        With ``hemi`` and no surface, the map is computed on the fsaverage white
        surface and set to NaN outside cortex.
    vertices, faces : ndarray, optional
        Any other triangle surface the landmark indices refer to, for example the
        participant's own surface. The map is then returned for all vertices.

    Returns
    -------
    ndarray of shape (n_vertices,)
        Mean geodesic distance in millimetres.
    """
    import potpourri3d as pp3d

    on_fsaverage = vertices is None
    if on_fsaverage:
        from nibabel.freesurfer import read_geometry

        vertices, faces = read_geometry(os.path.join(fsaverage_dir(), "surf", f"{hemi}.white"))
    solver = pp3d.MeshHeatMethodDistanceSolver(np.asarray(vertices, float), np.asarray(faces, np.int64))
    ids = np.unique(np.asarray(ids, int))
    total = np.zeros(len(vertices))
    for v in ids:
        total += solver.compute_distance(int(v))
    values = total / len(ids)
    if on_fsaverage:
        values[~cortex(hemi)] = np.nan
    return values


def population_density(lists: list, hemi: str, sigma: float = 2.0, trunc: float = 4.0) -> np.ndarray:
    r"""Population 3HG density :math:`G(v)` in 3HGs per mm\ :sup:`2` per participant.

    Parameters
    ----------
    lists : list of array_like of int
        fsaverage 3HG vertex indices, one array per participant (one hemisphere,
        one acquisition per participant).
    hemi : {"lh", "rh"}
        Hemisphere.
    sigma : float, default 2.0
        Kernel width in millimetres.
    trunc : float, default 4.0
        Truncation radius in units of ``sigma``.

    Returns
    -------
    ndarray of shape (163842,)
        Population density; NaN outside cortex.
    """
    n_vertices = graph(hemi).shape[0]
    counts = np.bincount(np.concatenate([np.unique(ids) for ids in lists]), minlength=n_vertices).astype(float)
    sources = np.where(counts > 0)[0]
    density = kernel_sum(sources, hemi, sigma, trunc, weights=counts[sources]) / len(lists) / (2 * np.pi * sigma**2)
    density[~cortex(hemi)] = np.nan
    return density


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two maps over the vertices finite in both.

    Parameters
    ----------
    a, b : ndarray of shape (n_vertices,)
        Maps on the same mesh.

    Returns
    -------
    float
        Spatial similarity (Pearson r).
    """
    finite = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[finite], b[finite])[0, 1])


def save_map(path: str, values: np.ndarray) -> None:
    """Write a vertex map; the format is chosen from the extension.

    ``.gii`` (GIFTI shape), ``.mgh``/``.mgz`` (MGH), ``.npy`` (NumPy); any other
    extension writes a FreeSurfer curv file (NaN written as 0).

    Parameters
    ----------
    path : str
        Output file.
    values : ndarray of shape (n_vertices,)
        Map values.
    """
    values = np.asarray(values, np.float32)
    if path.endswith(".gii"):
        import nibabel as nib

        nib.save(nib.GiftiImage(darrays=[nib.gifti.GiftiDataArray(values, intent="NIFTI_INTENT_SHAPE")]), path)
    elif path.endswith((".mgh", ".mgz")):
        import nibabel as nib

        nib.save(nib.MGHImage(values.reshape(-1, 1, 1), np.eye(4)), path)
    elif path.endswith(".npy"):
        np.save(path, values)
    else:
        from nibabel.freesurfer import write_morph_data

        write_morph_data(path, np.nan_to_num(values))


def read_ids(path: str) -> np.ndarray:
    """Distinct fsaverage vertices of a landmark file, sorted.

    ``path`` is a ``<hemi>.<type>.tsv`` of ``cleat extract`` or a text file of fsaverage
    vertex indices (one per line); see :func:`cleat.io.landmarks.read`.
    """
    from ..io.landmarks import fsaverage_ids

    return fsaverage_ids(path)
