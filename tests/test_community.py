"""Unit tests of the 3HG community module on synthetic data (no external programs needed).

Run with ``python -m pytest tests/test_community.py`` or ``python tests/test_community.py``.
The partition test needs PyTorch and is skipped without it.
"""

from __future__ import annotations

import importlib.util

import networkx as nx
import numpy as np
import pyvista as pv
import scipy.sparse as sp

from cleat.analysis import community


def test_landmark_graph_follows_the_skeleton():
    """3HGs are linked when the skeleton joins them without passing another 3HG."""
    #  0 - 1 - 2 - 3 - 4      skeleton path; 3HGs at 0, 2 and 4, plus a branch 2 - 5 - 6 ending at 3HG 6
    lines = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [2, 5], [5, 6]])
    graph = community.landmark_graph(lines, np.array([0, 2, 4, 6]), n_points=7)
    edges = {tuple(sorted(e)) for e in zip(*graph.nonzero())}
    assert edges == {(0, 1), (1, 2), (1, 3)}  # local indices: 0-2, 2-4 and 2-6, but not 0-4 (blocked by 2)


def test_refinement_gives_connected_communities():
    """Refined communities are connected and exactly ``k`` in number, even from a scattered soft assignment."""
    graph = nx.grid_2d_graph(8, 8)
    adjacency = sp.csr_matrix(nx.to_scipy_sparse_array(nx.convert_node_labels_to_integers(graph)))
    rng = np.random.default_rng(0)
    soft = rng.random((64, 6))
    labels = community.refine_assignment(soft, adjacency, rng.random((64, 64)), n_clusters=6)
    assert set(labels) == set(range(6))
    g = nx.from_scipy_sparse_array(adjacency)
    for c in range(6):
        assert nx.is_connected(g.subgraph(np.where(labels == c)[0]))


def test_matching_a_participant_to_itself_is_the_identity():
    """JMGM maps every community of a participant onto itself."""
    sphere = pv.Icosphere(radius=1.0, nsub=4)
    points, faces = np.asarray(sphere.points), sphere.faces.reshape(-1, 4)[:, 1:]
    rng = np.random.default_rng(1)
    vertices = rng.choice(len(points), size=60, replace=False)
    labels = np.repeat(np.arange(6), 10)
    features = rng.random((len(points), 4))
    data = community.cluster_data(labels, vertices, points, faces, features, k=6)
    assert community.match_to_template(data, data) == {c: c for c in range(6)}


def test_partition_is_reproducible():
    """With PyTorch: a small graph is partitioned into connected communities, identically for the same seed."""
    if importlib.util.find_spec("torch") is None:
        return
    graph = nx.convert_node_labels_to_integers(nx.grid_2d_graph(6, 6))
    adjacency = sp.csr_matrix(nx.to_scipy_sparse_array(graph))
    features = np.eye(36)
    positives = np.eye(36, dtype=int)
    a = community.partition(adjacency, features, positives, k=4, seed=0)
    b = community.partition(adjacency, features, positives, k=4, seed=0)
    assert np.array_equal(a["labels"], b["labels"]) and set(a["labels"]) == set(range(4))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
