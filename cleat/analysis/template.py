r"""3HG population template ("zones") on fsaverage: build, load and assign.

Construction (per hemisphere, from the fsaverage 3HGs of N participants, one
acquisition each):

1. **Density** -- :math:`G(v) = \frac{1}{N} \sum_i \sum_h K(g(v, h)) / (2\pi\sigma^2)`
   with a geodesic Gaussian kernel :math:`K` (:math:`\sigma = 2` mm, truncated
   at :math:`3\sigma`).
2. **Domain** -- the gyral crown: cortical vertices with fsaverage sulcal depth
   < 0, dilated geodesically by 2 mm.
3. **Seeds** -- local density maxima in the domain with :math:`G \geq 5\%` of
   :math:`\max G`, taken in decreasing order of :math:`G` and accepted if at
   least 10 mm (geodesic) from every seed accepted before.
4. **Zones** -- geodesic Voronoi tessellation of the domain, then 5 Lloyd
   iterations: each seed moves to the count-weighted geodesic medoid of the
   training 3HGs in its zone (vertices carrying at least one 3HG; distances
   truncated at 12 mm; zones with fewer than 3 such vertices keep their seed).
   ``labels_reach`` extends the zones to the vertices within 4 mm of the domain.
5. **Attributes** -- presence (fraction of participants with at least one 3HG in
   the zone) and mean 3HG count per participant.

Assignment: an individual's 3HG takes the zone of its fsaverage vertex in
``labels_reach`` (-1 if farther than 4 mm from every zone). A zone can receive
none, one or several 3HGs of an individual.

The released template ``"hcpya"`` was built from 1027 HCP Young Adult
participants (HCP Retest participants excluded).
"""

from __future__ import annotations

import json
import os

import numpy as np
from scipy.sparse.csgraph import dijkstra

from . import maps

__all__ = ["build", "save", "load", "assign", "info"]

#: Directory with the released templates.
RESOURCES = os.environ.get(
    "CLEAT_RESOURCES", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resources")
)

SIGMA = 2.0  #: density kernel width (mm)
DMIN = 10.0  #: minimum geodesic distance between seeds (mm)
LLOYD = 5  #: number of Lloyd iterations
REACH = 4.0  #: assignment reach beyond the crown domain (mm)
CROWN_DILATE = 2.0  #: geodesic dilation of the crown domain (mm)
SEED_FRAC = 0.05  #: minimum seed density as a fraction of the maximum density
RMAX = 12.0  #: distance truncation of the medoid computation (mm)


# ----------------------------------------------------------------------------
# Construction helpers
# ----------------------------------------------------------------------------
def _neighbours(faces: np.ndarray, n: int) -> list[list[int]]:
    """Vertex adjacency lists of a triangle mesh."""
    edges = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]]), 1), axis=0)
    neighbours = [[] for _ in range(n)]
    for u, v in edges:
        neighbours[u].append(v)
        neighbours[v].append(u)
    return neighbours


def _voronoi(domain_graph, keep: np.ndarray, local: np.ndarray, seeds: np.ndarray, n: int) -> np.ndarray:
    """Geodesic Voronoi labels of the domain (-1 outside or unreachable).

    ``domain_graph`` is the edge graph restricted to the domain vertices
    ``keep``; ``local`` maps a vertex to its index in ``keep``.
    """
    distance, _, source = dijkstra(domain_graph, indices=local[seeds], min_only=True, return_predecessors=True)
    seed_index = {local[s]: i for i, s in enumerate(seeds)}
    labels = np.full(n, -1)
    reached = np.isfinite(distance)
    labels[keep[reached]] = [seed_index[x] for x in source[reached]]
    return labels


def _medoids(graph, labels: np.ndarray, seeds: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Move each seed to the count-weighted geodesic medoid of the 3HG vertices of its zone."""
    new = seeds.copy()
    for zone in range(len(seeds)):
        vertices = np.where((labels == zone) & (counts > 0))[0]
        if len(vertices) < 3:
            continue
        distance = dijkstra(graph, indices=vertices, limit=RMAX)[:, vertices]
        distance[~np.isfinite(distance)] = RMAX
        new[zone] = vertices[np.argmin(distance @ counts[vertices])]
    return new


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------
def build(
    lists: list,
    hemi: str,
    sigma: float = SIGMA,
    dmin: float = DMIN,
    lloyd: int = LLOYD,
    reach: float = REACH,
    verbose: bool = True,
) -> dict:
    """Build a 3HG zone template from a population.

    Parameters
    ----------
    lists : list of array_like of int
        fsaverage 3HG vertex indices, one array per participant.
    hemi : {"lh", "rh"}
        Hemisphere.
    sigma : float, default 2.0
        Density kernel width (mm).
    dmin : float, default 10.0
        Minimum geodesic distance between seeds (mm).
    lloyd : int, default 5
        Number of Lloyd iterations.
    reach : float, default 4.0
        Assignment reach beyond the crown domain (mm).
    verbose : bool, default True
        Print progress.

    Returns
    -------
    dict
        ``labels`` (zone of each fsaverage vertex in the domain, -1 elsewhere),
        ``labels_reach`` (zones extended by ``reach``), ``seeds`` (fsaverage
        vertex of each zone's seed), ``dens`` (population density), ``mask``
        (crown domain), ``presence`` and ``mean_count`` per zone, and the
        parameters.
    """
    from nibabel.freesurfer import read_geometry, read_morph_data

    _, faces = read_geometry(os.path.join(maps.fsaverage_dir(), "surf", f"{hemi}.white"))
    graph = maps.graph(hemi)
    n = graph.shape[0]
    lists = [np.asarray(x, int) for x in lists]
    counts = np.bincount(np.concatenate(lists), minlength=n).astype(float)

    # 1. density
    sources = np.where(counts > 0)[0]
    density = maps.kernel_sum(sources, hemi, sigma, 3.0, weights=counts[sources]) / len(lists) / (2 * np.pi * sigma**2)

    # 2. gyral-crown domain
    cortex = maps.cortex(hemi)
    sulc = read_morph_data(os.path.join(maps.fsaverage_dir(), "surf", f"{hemi}.sulc"))
    crown = np.where((sulc < 0) & cortex)[0]
    mask = np.isfinite(dijkstra(graph, indices=crown, limit=CROWN_DILATE, min_only=True)) & cortex
    keep = np.where(mask)[0]
    local = np.full(n, -1)
    local[keep] = np.arange(len(keep))
    domain_graph = graph[keep][:, keep]

    # 3. seeds: density maxima, greedily thinned to dmin
    neighbours = _neighbours(faces, n)
    is_max = np.array(
        [density[i] >= SEED_FRAC * density.max() and mask[i] and all(density[i] >= density[j] for j in neighbours[i]) for i in range(n)]
    )
    candidates = np.where(is_max)[0]
    candidates = candidates[np.argsort(-density[candidates])]
    seeds = []
    for v in candidates:
        if seeds and (dijkstra(graph, indices=v, limit=dmin)[seeds] < dmin).any():
            continue
        seeds.append(v)
    seeds = np.array(seeds)

    # 4. zones: Voronoi + Lloyd iterations, then extension by `reach`
    labels = _voronoi(domain_graph, keep, local, seeds, n)
    for it in range(lloyd):
        seeds = _medoids(graph, labels, seeds, counts)
        labels = _voronoi(domain_graph, keep, local, seeds, n)
        if verbose:
            print(f"[template {hemi}] Lloyd iteration {it + 1}/{lloyd}", flush=True)
    distance, _, source = dijkstra(graph, indices=np.where(labels >= 0)[0], limit=reach, min_only=True, return_predecessors=True)
    labels_reach = labels.copy()
    outside = (labels < 0) & np.isfinite(distance)
    labels_reach[outside] = labels[source[outside]]

    # 5. zone attributes
    n_zones = len(seeds)
    presence, mean_count = np.zeros(n_zones), np.zeros(n_zones)
    for ids in lists:
        zones = labels_reach[ids]
        zones = zones[zones >= 0]
        presence[np.unique(zones)] += 1
        mean_count += np.bincount(zones, minlength=n_zones)
    if verbose:
        print(f"[template {hemi}] {n_zones} zones from {len(lists)} participants", flush=True)
    return dict(
        labels=labels, labels_reach=labels_reach, seeds=seeds, dens=density, mask=mask,
        presence=presence / len(lists), mean_count=mean_count / len(lists), n_subjects=len(lists),
        sigma=sigma, dmin=dmin, lloyd=lloyd, reach=reach, hemi=hemi,
    )  # fmt: skip


def save(path: str, template: dict) -> None:
    """Write a template to a compressed ``.npz`` file."""
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in template.items()})


def load(name_or_path: str, hemi: str) -> dict:
    """Load a template.

    Parameters
    ----------
    name_or_path : str
        Path of a template ``.npz`` file, or the name of a released template
        (``"hcpya"``).
    hemi : {"lh", "rh"}
        Hemisphere (used for released templates).

    Returns
    -------
    dict
        Template arrays (see :func:`build`).
    """
    path = name_or_path if os.path.exists(name_or_path) else os.path.join(RESOURCES, f"template_{name_or_path}_{hemi}.npz")
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def assign(template: dict, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign an individual's 3HGs to the zones of a template.

    Parameters
    ----------
    template : dict
        Template (see :func:`load`).
    ids : array_like of int
        fsaverage vertex indices of the individual's 3HGs.

    Returns
    -------
    ids : ndarray of int
        Unique, sorted 3HG vertices.
    zones : ndarray of int
        Zone of each 3HG (-1: farther than the reach from every zone).
    counts : ndarray of int, shape (n_zones,)
        Number of 3HGs in each zone.
    """
    ids = np.unique(np.asarray(ids, int))
    zones = template["labels_reach"][ids]
    return ids, zones, np.bincount(zones[zones >= 0], minlength=len(template["seeds"]))


def info(name: str = "hcpya") -> dict:
    """Metadata of a released template (empty if not available)."""
    path = os.path.join(RESOURCES, f"template_{name}.json")
    return json.load(open(path)) if os.path.exists(path) else {}
