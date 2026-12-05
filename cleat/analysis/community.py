"""Community-level modelling of gyral folding patterns.

Each hemisphere's 3HGs form a graph whose edges follow the gyral skeleton. A
two-layer graph convolutional network with a deep modularity readout partitions
the graph into ``k`` spatially contiguous communities (default 48), which are
then made connected by a refinement step. Communities of different participants
are put in correspondence with a template participant by joint
morphological-geometric matching.

Node features are the one-hot atlas region of each 3HG (topological profile),
optionally preceded by a fibre trace-map descriptor (structural connectivity
profile) supplied by the user.

Typical use
-----------
>>> result = partition_run("sub-01/cleat", "lh")          # after ``cleat extract``
>>> write_partition("sub-01/cleat/lh.community.tsv", result)
>>> mappings = match_group(entries, template="sub-01", hemi="lh")

References
----------
Chen, M. et al. Community-level modeling of gyral folding patterns for robust and
anatomically informed individualized brain mapping. NeuroImage, 122037 (2026).
"""

from __future__ import annotations

from collections import deque

import numpy as np
import scipy.sparse as sp

__all__ = [
    "ATLAS_FILES",
    "partition_run",
    "write_partition",
    "read_partition",
    "match_group",
    "skeleton_edges",
    "landmark_graph",
    "atlas_columns",
    "one_hot",
    "roi_similarity",
    "partition",
    "refine_assignment",
    "cluster_data",
    "match_to_template",
]

#: Annotation file of each supported atlas in a FreeSurfer ``label`` directory.
ATLAS_FILES = {"a2009s": "aparc.a2009s.annot", "DK": "aparc.annot", "DKT": "aparc.DKTatlas.annot"}

# Column order of the DK / DKT one-hot vectors (annotation colour-table rows; -1 = unknown / medial wall).
_ARR_DK = [-1, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35]
_ARR_DKT = [-1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 34, 35]

# Model and training settings.
ARCHITECTURE = (128, 64)
COLLAPSE_REGULARIZATION = 1.0
DROPOUT_RATE = 0.5
N_EPOCHS = 1500
LEARNING_RATE = 1e-3
PATIENCE = 150
W_DET = 1e-3  # log-determinant connectivity loss
W_PATH = 1e-2  # shortest-path compactness loss
TEMPERATURE = 0.2  # contrastive loss
ROI_THRESHOLD = 0.6


# ----------------------------------------------------------------------------
# Graph
# ----------------------------------------------------------------------------
def landmark_graph(lines: np.ndarray, landmarks: np.ndarray, n_points: int) -> sp.csr_matrix:
    """3HG graph: two 3HGs are adjacent if the skeleton joins them without passing another 3HG.

    Parameters
    ----------
    lines : ndarray of int, shape (n_edges, 2)
        Skeleton edges (vertex index pairs).
    landmarks : array_like of int
        3HG vertex indices (sorted, unique); node ``i`` is ``landmarks[i]``.
    n_points : int
        Number of vertices of the mesh the indices refer to.

    Returns
    -------
    scipy.sparse.csr_matrix of shape (n, n)
        Binary symmetric adjacency without self-loops.
    """
    neighbours = [[] for _ in range(n_points)]
    for u, v in sorted({(min(a, b), max(a, b)) for a, b in np.asarray(lines, int) if a != b}):
        neighbours[u].append(v)
        neighbours[v].append(u)
    landmarks = np.asarray(landmarks, int)
    is_landmark = np.zeros(n_points, bool)
    is_landmark[landmarks] = True
    local = {int(g): i for i, g in enumerate(landmarks)}
    edges = set()
    for src in landmarks:
        # breadth-first search through non-3HG skeleton vertices; stop at the first 3HG reached
        visited = np.zeros(n_points, bool)
        visited[src] = True
        queue = deque()
        for v in neighbours[src]:
            if not visited[v]:
                visited[v] = True
                queue.append(v)
        while queue:
            u = queue.popleft()
            if is_landmark[u]:
                if u != src:
                    a, b = sorted((local[int(src)], local[u]))
                    edges.add((a, b))
                continue
            for w in neighbours[u]:
                if not visited[w]:
                    visited[w] = True
                    queue.append(w)
    n = len(landmarks)
    rows = [a for a, b in edges] + [b for a, b in edges]
    cols = [b for a, b in edges] + [a for a, b in edges]
    return sp.csr_matrix((np.ones(len(rows), np.int8), (rows, cols)), shape=(n, n))


# ----------------------------------------------------------------------------
# Atlas features
# ----------------------------------------------------------------------------
def atlas_columns(annot_path: str, atlas: str) -> tuple[np.ndarray, list[int]]:
    """Vertex labels of an annotation and the column order of the one-hot vectors.

    Parameters
    ----------
    annot_path : str
        FreeSurfer annotation on the mesh the 3HG indices refer to.
    atlas : {"a2009s", "DK", "DKT"}
        Destrieux (75 columns, ``Unknown`` kept, ``Medial_wall`` dropped),
        Desikan-Killiany (35) or DKT (32).

    Returns
    -------
    labels : ndarray of int, shape (n_vertices,)
        Label of every vertex in the identifier space of ``columns``.
    columns : list of int
        Label identifier of each one-hot column.
    """
    from nibabel.freesurfer import read_annot

    raw, ctab, names = read_annot(annot_path)
    names = [x.decode() for x in names]
    raw = raw.astype(np.int64)
    ids = ctab[:, 4].astype(np.int64)
    if atlas == "a2009s":
        values = np.unique(raw[raw > 0])
        labels = raw.copy()
        if values.size and values.max() < len(ids):  # labels are colour-table rows: convert to colour identifiers
            inside = (labels >= 0) & (labels < len(ids))
            labels[inside] = ids[labels[inside]]
        labels[labels == -1] = 0
        columns = [int(i) for i, name in zip(ids, names) if name != "Medial_wall"]
        if len(columns) != 75:
            raise ValueError(f"a2009s: expected 75 columns after dropping Medial_wall, got {len(columns)}")
        return labels, columns
    if atlas in ("DK", "DKT"):
        order = np.argsort(ids)
        pos = np.searchsorted(ids[order], raw)
        found = (pos < len(ids)) & (ids[order][np.minimum(pos, len(ids) - 1)] == raw)
        labels = np.full(raw.shape, -1, np.int64)
        labels[found] = order[pos[found]]
        for row, name in enumerate(names):
            if name.lower() in ("unknown", "medial_wall", "medial wall"):
                labels[labels == row] = -1
        return labels, list(_ARR_DK if atlas == "DK" else _ARR_DKT)
    raise ValueError(f"unknown atlas {atlas!r}")


def one_hot(labels: np.ndarray, columns: list[int]) -> np.ndarray:
    """One-hot matrix (n, len(columns)) of node labels."""
    index = {value: i for i, value in enumerate(columns)}
    out = np.zeros((len(labels), len(columns)), np.int8)
    out[np.arange(len(labels)), [index[int(v)] for v in labels]] = 1
    return out


def roi_similarity(onehot: np.ndarray, vertex_labels: np.ndarray, faces: np.ndarray, columns: list[int]) -> np.ndarray:
    """Positive pairs of the contrastive loss.

    Two 3HGs form a positive pair if the cosine similarity of their region
    profiles (own region plus regions adjacent to it on the mesh) is at least 0.6.

    Parameters
    ----------
    onehot : ndarray of shape (n, n_columns)
        One-hot atlas region of each 3HG.
    vertex_labels, faces : ndarray
        Labels of all mesh vertices (see :func:`atlas_columns`) and the mesh
        triangles, used to find adjacent regions.
    columns : list of int
        Column order of ``onehot``.

    Returns
    -------
    ndarray of int, shape (n, n)
    """
    index = {value: i for i, value in enumerate(columns)}
    faces = np.asarray(faces, np.int64)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    a, b = vertex_labels[edges[:, 0]], vertex_labels[edges[:, 1]]
    adjacency = np.zeros((len(columns), len(columns)), int)
    for u, v in set(zip(a[a != b].tolist(), b[a != b].tolist())):
        if u in index and v in index:
            adjacency[index[u], index[v]] = adjacency[index[v], index[u]] = 1
    profile = adjacency[np.argmax(onehot, axis=1), :] + onehot
    profile = profile / (np.linalg.norm(profile, axis=1, keepdims=True) + 1e-8)
    similarity = np.clip(profile @ profile.T, 0, 1)
    return (similarity >= ROI_THRESHOLD).astype(int)


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def _normalize_graph(adjacency: sp.spmatrix) -> sp.spmatrix:
    """Symmetrically normalised adjacency with self-loops, D^-1/2 (A + I) D^-1/2."""
    graph = adjacency + sp.identity(adjacency.shape[0])
    degree = np.squeeze(np.asarray(graph.sum(axis=1)))
    with np.errstate(divide="ignore"):
        inv_sqrt = 1.0 / np.sqrt(degree)
    inv_sqrt[inv_sqrt == np.inf] = 0
    inv_sqrt = sp.diags(inv_sqrt)
    return inv_sqrt @ graph @ inv_sqrt


def _build_model(input_dim: int, k: int):
    """Two GCN layers with skip connections and a deep-modularity readout."""
    import torch
    from torch import nn

    class GCN(nn.Module):
        def __init__(self, input_dim, n_channels):
            super().__init__()
            self.kernel = nn.Parameter(torch.empty(input_dim, n_channels))
            self.bias = nn.Parameter(torch.empty(n_channels))
            nn.init.xavier_uniform_(self.kernel)
            nn.init.zeros_(self.bias)
            self.skip_weight = nn.Parameter(torch.ones(n_channels))
            self.activation = nn.SELU()

        def forward(self, x, graph):
            h = torch.matmul(x, self.kernel)
            return self.activation(h * self.skip_weight + torch.sparse.mm(graph, h) + self.bias)

    class Readout(nn.Module):
        def __init__(self, in_features, k):
            super().__init__()
            self.k = k
            self.transform = nn.Sequential(nn.Linear(in_features, k, bias=True), nn.Dropout(p=DROPOUT_RATE))

        def forward(self, x, adjacency):
            s = torch.softmax(self.transform(x), dim=1)
            sizes = torch.sum(s, dim=0)
            degrees = torch.sparse.sum(adjacency, dim=1).to_dense().view(-1, 1)
            n = adjacency.shape[1]
            m2 = torch.sum(degrees)
            # the order of these operations is kept from the reference implementation: it fixes the
            # order in which gradients are accumulated and therefore the exact result
            pooled = torch.sparse.mm(adjacency, s)
            pooled = torch.mm(s.T, pooled)
            left = torch.mm(s.T, degrees)
            right = torch.mm(degrees.T, s)
            normalizer = torch.mm(left, right) / (2 * m2)
            self.spectral_loss = -torch.trace(pooled - normalizer) / (2 * m2)
            self.collapse_loss = COLLAPSE_REGULARIZATION * (torch.norm(sizes) / n * torch.sqrt(torch.tensor(float(self.k))) - 1)
            dense = adjacency.to_dense()
            laplacian = torch.diag(torch.sum(dense, dim=1)) - dense
            j = torch.ones((self.k, self.k), dtype=torch.float32, device=s.device) / self.k
            self.det_loss = -torch.linalg.slogdet(s.T @ laplacian @ s + j)[1]
            return s

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.gcn_layers = nn.ModuleList()
            self.dropout = nn.Dropout(DROPOUT_RATE)
            previous = input_dim
            for n_channels in ARCHITECTURE:
                self.gcn_layers.append(GCN(previous, n_channels))
                previous = n_channels
            self.readout = Readout(previous, k)

        def forward(self, x, graph, adjacency):
            for layer in self.gcn_layers:
                x = self.dropout(layer(x, graph))
            return self.readout(x, adjacency), x

    return Model()


def _to_torch_sparse(matrix: sp.spmatrix):
    import torch

    matrix = matrix.tocoo()
    indices = torch.from_numpy(np.array([matrix.row, matrix.col])).long()
    return torch.sparse_coo_tensor(indices, torch.from_numpy(matrix.data).float(), matrix.shape)


def partition(
    adjacency: sp.spmatrix, features: np.ndarray, positives: np.ndarray, k: int = 48, seed: int = 42, device: str = "cpu", refine: bool = True
) -> dict:
    """Partition one hemisphere's 3HG graph into ``k`` communities.

    Parameters
    ----------
    adjacency : scipy.sparse matrix of shape (n, n)
        Binary 3HG graph (see :func:`landmark_graph`).
    features : ndarray of shape (n, d)
        Node features: one-hot atlas region, optionally preceded by a trace-map.
    positives : ndarray of int, shape (n, n)
        Positive pairs of the contrastive loss (see :func:`roi_similarity`).
    k : int, default 48
        Number of communities.
    seed : int, default 42
        Random seed (Python, NumPy and PyTorch).
    device : str, default "cpu"
        PyTorch device.
    refine : bool, default True
        Apply the connectivity refinement (:func:`refine_assignment`).

    Returns
    -------
    dict
        ``assignment`` (n, k) soft assignments, ``embedding`` (n, 64), ``argmax``
        labels, ``labels`` (refined; -1 for nodes outside the largest graph
        component) and ``epochs``.
    """
    import random

    import torch
    from scipy.sparse.csgraph import shortest_path

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    adjacency = sp.csr_matrix(adjacency)
    graph = _to_torch_sparse(adjacency).to(device)  # raw adjacency for the GCN layers
    norm = _to_torch_sparse(_normalize_graph(adjacency)).to(device)  # normalised adjacency for the readout
    x = torch.tensor(np.asarray(features), dtype=torch.float32).to(device)
    positives = torch.tensor(positives, dtype=torch.float32, device=device)
    distance = shortest_path(sp.csr_matrix(norm.to_dense().cpu().numpy()), method="BF", directed=False)
    distance[np.isinf(distance)] = distance.shape[0]
    distance = torch.tensor(distance, dtype=torch.float32, device=device)

    model = _build_model(x.shape[1], k).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best, stall, epoch = float("inf"), 0, 0
    for epoch in range(N_EPOCHS):  # noqa: B007 (epoch is reported after the loop)
        model.train()
        optimizer.zero_grad()
        s, z = model(x, graph, norm)
        readout = model.readout
        path_loss = 0.0
        for c in range(k):
            weight = torch.ger(s[:, c], s[:, c])
            path_loss += torch.sum(weight * distance) / (torch.sum(weight) + 1e-6)
        path_loss = path_loss / k
        zn = torch.nn.functional.normalize(z, p=2, dim=1)
        logits = torch.matmul(zn, zn.T) / TEMPERATURE
        logits = logits - torch.max(logits, dim=1, keepdim=True)[0].detach()
        e = torch.exp(logits)
        per_node = -torch.log(((e * positives).sum(dim=1) + 1e-8) / (e.sum(dim=1) + 1e-8))
        valid = (positives.sum(dim=1) > 0).float()
        contrastive = (per_node * valid).sum() / (valid.sum() + 1e-8)
        zero = torch.tensor(0.0, device=device)
        loss = readout.spectral_loss + readout.collapse_loss + W_DET * readout.det_loss + 0.01 * zero + W_PATH * path_loss + contrastive
        loss.backward()
        optimizer.step()
        if loss.item() < best:
            best, stall = loss.item(), 0
        else:
            stall += 1
        if stall >= PATIENCE:
            break
    model.eval()  # the model of the last epoch is used
    with torch.no_grad():
        s, z = model(x, graph, norm)
    s, z = s.cpu().numpy(), z.cpu().numpy()
    labels = refine_assignment(s, adjacency, z, k) if refine else None
    return {"assignment": s, "embedding": z, "argmax": s.argmax(axis=1), "labels": labels, "epochs": epoch + 1}


# ----------------------------------------------------------------------------
# Connectivity refinement
# ----------------------------------------------------------------------------
def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return np.dot(a, b) / (na * nb + 1e-8)


def refine_assignment(assignment: np.ndarray, adjacency: sp.spmatrix, features: np.ndarray, n_clusters: int) -> np.ndarray:
    """Make every community a connected subgraph and enforce ``n_clusters`` communities.

    1. Hard labels by argmax; nodes outside the largest graph component get -1.
    2. While there are fewer than ``n_clusters`` labels, give the largest
       component of the largest disconnected community a new label, or, if all
       are connected, split the largest community by a normalised cut on edge
       weights ``1 - cos(z_u, z_v)`` of the embeddings.
    3. Until nothing changes: a node with a single neighbour joins that
       neighbour's community; every non-largest component of a community joins
       the adjacent community with most connecting edges (ties: highest mean
       embedding cosine similarity).
    4. Labels are renumbered 0..n_clusters-1.

    Parameters
    ----------
    assignment : ndarray of shape (n, k)
        Soft assignments.
    adjacency : scipy.sparse matrix of shape (n, n)
        Graph adjacency.
    features : ndarray of shape (n, d)
        Node embeddings (the first 64 dimensions are used).
    n_clusters : int
        Number of communities.

    Returns
    -------
    ndarray of int, shape (n,)
    """
    import networkx as nx
    from scipy.sparse.linalg import eigsh

    graph = nx.from_scipy_sparse_array(adjacency) if not isinstance(adjacency, np.ndarray) else nx.from_numpy_array(adjacency)
    n, _ = assignment.shape
    largest = max(nx.connected_components(graph), key=len) if graph.number_of_nodes() > 0 else set()
    isolated = [i for i in range(n) if graph.degree(i) == 0 or i not in largest]
    clusters = np.argmax(assignment, axis=1)
    clusters[isolated] = -1

    def components(label):
        return list(nx.connected_components(graph.subgraph(np.where(clusters == label)[0])))

    present = np.unique(clusters[clusters != -1])
    while len(present) < n_clusters:
        candidates = []
        for c in present:
            comps = components(c)
            if len(comps) > 1:
                candidates.append((c, np.sum(clusters == c), comps))
        if not candidates:
            # split the largest community by a normalised cut on embedding dissimilarity
            biggest = max(present, key=lambda c: np.sum(clusters == c))
            sub = graph.subgraph(np.where(clusters == biggest)[0])
            weighted = nx.Graph()
            weighted.add_nodes_from(sub.nodes())
            for u, v in sub.edges():
                weighted.add_edge(u, v, weight=1 - _cosine(np.array(features[u, :64]).flatten(), np.array(features[v, :64]).flatten()))
            a = nx.to_numpy_array(weighted, weight="weight")
            if np.allclose(a, 0, atol=1e-12):
                a = a + 1e-6
            d = np.maximum(np.sum(a, axis=1), 0)
            d[d == 0] = 1e-10
            d_inv_sqrt = np.diag(1.0 / np.sqrt(d))
            lap = np.eye(a.shape[0]) - d_inv_sqrt @ a @ d_inv_sqrt
            lap = (lap + lap.T) / 2
            try:
                _, vectors = np.linalg.eigh(lap)
            except np.linalg.LinAlgError:
                try:
                    _, vectors = eigsh(lap, k=2, which="SM")
                    vectors = np.array(vectors)
                except Exception:
                    _, vectors = np.linalg.eigh(lap + 1e-6 * np.eye(lap.shape[0]))
            fiedler = vectors[:, 1]
            nodes = list(weighted.nodes())
            threshold = 0
            part1 = {nodes[i] for i, val in enumerate(fiedler) if val < threshold}
            part2 = {nodes[i] for i, val in enumerate(fiedler) if val >= threshold}
            if not part1 or not part2:
                threshold = np.median(fiedler)
                part1 = {nodes[i] for i, val in enumerate(fiedler) if val < threshold}
                part2 = {nodes[i] for i, val in enumerate(fiedler) if val >= threshold}
                if not part1 or not part2:
                    raise ValueError("normalised-cut split failed: one side is empty")
            new_label = max(present) + 1
            for node in part1 if len(part1) < len(part2) else part2:
                clusters[node] = new_label
            present = np.unique(clusters[clusters != -1])
            continue
        candidates.sort(key=lambda x: x[1], reverse=True)
        target, _, comps = candidates[0]
        comps = sorted(comps, key=len, reverse=True)
        if len(comps[0]) == np.sum(clusters == target):
            raise ValueError("community splitting failed")
        new_label = max(present) + 1
        for node in comps[0]:
            clusters[node] = new_label
        present = np.unique(clusters[clusters != -1])

    while True:
        previous = clusters.copy()
        for i in range(n):
            if clusters[i] == -1 or graph.degree(i) != 1:
                continue
            neighbour = list(graph.neighbors(i))[0]
            if clusters[neighbour] == -1:
                continue
            if clusters[i] != clusters[neighbour] and np.sum(clusters == clusters[i]) > 1:
                clusters[i] = clusters[neighbour]
        detached = []
        for c in np.unique(clusters):
            if c == -1:
                continue
            comps = list(nx.connected_components(graph.subgraph(np.where(clusters == c)[0])))
            if len(comps) <= 1:
                continue
            for comp in sorted(comps, key=len, reverse=True)[1:]:
                detached.append((c, comp))
        for own, comp in detached:
            scores = {}
            for node in comp:
                for neighbour in graph.neighbors(node):
                    label = clusters[neighbour]
                    if label == own or label == -1:
                        continue
                    entry = scores.setdefault(label, {"edges": 0, "similarities": []})
                    entry["edges"] += 1
                    entry["similarities"].append(_cosine(np.array(features[node, :64]).flatten(), np.array(features[neighbour, :64]).flatten()))
            if not scores:
                continue
            most = max(v["edges"] for v in scores.values())
            tied = [label for label, v in scores.items() if v["edges"] == most]
            chosen = tied[0]
            if len(tied) > 1:
                best = -1
                for label in tied:
                    mean = np.mean(scores[label]["similarities"])
                    if mean > best:
                        best, chosen = mean, label
            for node in comp:
                clusters[node] = chosen
        if np.array_equal(clusters, previous):
            break

    final = np.unique(clusters[clusters != -1])
    if len(final) != n_clusters:
        raise ValueError(f"refinement produced {len(final)} communities instead of {n_clusters}")
    mapping = {old: new for new, old in enumerate(final)}
    out = np.array([-1 if c == -1 else mapping[c] for c in clusters], dtype=clusters.dtype)
    for c in np.unique(out):
        if c != -1 and not nx.is_connected(graph.subgraph(np.where(out == c)[0])):
            raise ValueError(f"community {c} is not connected")
    return out


# ----------------------------------------------------------------------------
# Partition of a cleat extract output
# ----------------------------------------------------------------------------
def skeleton_edges(path: str) -> np.ndarray:
    """Vertex pairs joined along the polylines of a skeleton VTK file (``<hemi>.skeleton.vtk``)."""
    import pyvista as pv

    cells, edges, i = pv.read(path).lines, [], 0
    while i < len(cells):
        segment = cells[i + 1 : i + 1 + cells[i]]
        edges += list(zip(segment[:-1], segment[1:]))
        i += cells[i] + 1
    return np.array(edges, dtype=np.int64).reshape(-1, 2)


def partition_run(
    run: str,
    hemi: str,
    k: int = 48,
    atlas: str = "a2009s",
    annot: str | None = None,
    tracemap: np.ndarray | None = None,
    seed: int = 42,
    device: str = "cpu",
) -> dict:
    """Partition the 3HGs of a ``cleat extract`` output into communities.

    Parameters
    ----------
    run : str
        Output directory of ``cleat extract`` (made with registration).
    hemi : {"lh", "rh"}
        Hemisphere.
    k : int, default 48
        Number of communities.
    atlas : {"a2009s", "DK", "DKT"}, default "a2009s"
        Atlas of the node features.
    annot : str, optional
        Annotation on the fsaverage mesh; default: the fsaverage atlas.
    tracemap : ndarray of shape (n_3hg, 144), optional
        Fibre trace-map descriptor of each 3HG, in the order of
        ``<hemi>.3hg.tsv``; prepended to the atlas features.
    seed : int, default 42
        Random seed.
    device : str, default "cpu"
        PyTorch device.

    Returns
    -------
    dict
        The output of :func:`partition`, plus ``vertex`` (native 3HG vertices)
        and ``fsaverage_vertex``.
    """
    import os

    import pyvista as pv
    from nibabel.freesurfer import read_geometry

    from ..io.landmarks import read
    from .maps import fsaverage_dir

    hg_file = os.path.join(run, f"{hemi}.3hg.tsv")
    if not os.path.exists(hg_file):
        hg_file = os.path.join(run, f"{hemi}.3hg.native.tsv")  # output of an older version
    hg = np.unique(read(hg_file).vertex)
    prepared = pv.read(os.path.join(run, f"{hemi}.white.prepared.vtk"))
    if "fsaverage_vertex" not in prepared.point_data:
        raise ValueError(f"{run}: no fsaverage registration (the run was made with --no-register)")
    fsaverage_vertex = np.asarray(prepared["fsaverage_vertex"])[hg]

    # graph along the gyral skeleton of the participant's surface
    graph = landmark_graph(skeleton_edges(os.path.join(run, f"{hemi}.skeleton.vtk")), hg, prepared.n_points)

    # atlas features, read at each 3HG's fsaverage vertex; region adjacency on the fsaverage mesh
    annot = annot or os.path.join(fsaverage_dir(), "label", f"{hemi}.{ATLAS_FILES[atlas]}")
    if not os.path.exists(annot):
        raise FileNotFoundError(f"{annot} not found; fsaverage has no {atlas} atlas, give an annotation")
    _, faces = read_geometry(os.path.join(fsaverage_dir(), "surf", f"{hemi}.white"))
    labels, columns = atlas_columns(annot, atlas)
    onehot = one_hot(labels[fsaverage_vertex], columns)
    positives = roi_similarity(onehot, labels, faces, columns)
    features = onehot.astype(float)
    if tracemap is not None:
        tracemap = np.asarray(tracemap, float)
        if tracemap.shape != (len(hg), 144):
            raise ValueError(f"the trace-map must be {len(hg)} x 144, got {tracemap.shape}")
        features = np.hstack([tracemap, features])

    result = partition(graph, features, positives, k=k, seed=seed, device=device)
    result.update(vertex=hg, fsaverage_vertex=fsaverage_vertex)
    return result


def write_partition(path: str, result: dict) -> None:
    """Write the community of each 3HG (output of :func:`partition_run`) as a tab-separated table."""
    with open(path, "w") as fh:
        fh.write("node\tvertex\tfsaverage_vertex\tcommunity\tcommunity_argmax\n")
        rows = zip(result["vertex"], result["fsaverage_vertex"], result["labels"], result["argmax"])
        fh.write("".join(f"{n}\t{v}\t{f}\t{c}\t{a}\n" for n, (v, f, c, a) in enumerate(rows)))


def read_partition(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read a table of :func:`write_partition`: fsaverage vertex and community of each 3HG."""
    table = np.loadtxt(path, skiprows=1, usecols=(2, 3), dtype=int, ndmin=2)
    return table[:, 0], table[:, 1]


def match_group(entries: dict, template: str, hemi: str) -> dict:
    """Match the communities of a group to those of a template participant.

    Parameters
    ----------
    entries : dict
        ``{subject: {"community": path, "curv": path, "sulc": path, "area": path,
        "thickness": path}}``: each participant's community table and its
        feature maps on fsaverage.
    template : str
        Key of the template participant in ``entries``.
    hemi : {"lh", "rh"}
        Hemisphere.

    Returns
    -------
    dict
        ``{subject: {community: template community}}`` for every other participant.
    """
    import os

    from nibabel.freesurfer import read_geometry

    from .maps import fsaverage_dir
    from .mind import read_vertex_map

    sphere, faces = read_geometry(os.path.join(fsaverage_dir(), "surf", f"{hemi}.sphere"))

    def load(entry):
        vertex, labels = read_partition(entry["community"])
        maps = np.column_stack([read_vertex_map(entry[f]) for f in ("curv", "sulc", "area", "thickness")])
        k = int(labels.max()) + 1
        return cluster_data(labels, vertex, sphere, faces, maps, k), k

    reference, k = load(entries[template])
    out = {}
    for subject, entry in entries.items():
        if subject == template:
            continue
        data, k_subject = load(entry)
        if k_subject != k:
            raise ValueError(f"{subject} has {k_subject} communities, the template {k}")
        out[subject] = match_to_template(reference, data)
    return out


# ----------------------------------------------------------------------------
# Cross-subject correspondence (joint morphological-geometric matching)
# ----------------------------------------------------------------------------
_EPS = 1e-12


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + _EPS)


def _arc(u, v):
    return np.arccos(np.clip(np.sum(u * v, axis=-1), -1.0, 1.0))


def cluster_data(
    labels: np.ndarray,
    vertices: np.ndarray,
    sphere: np.ndarray,
    faces: np.ndarray,
    features: np.ndarray,
    k: int,
    ring: int = 3,
    sample: int = 150,
    seed: int = 2025,
) -> dict:
    """Per-community point sets used for matching.

    Parameters
    ----------
    labels : ndarray of int, shape (n,)
        Community of each 3HG (-1 ignored).
    vertices : ndarray of int, shape (n,)
        Vertex of each 3HG on the matching mesh (fsaverage).
    sphere, faces : ndarray
        Spherical coordinates and triangles of the matching mesh.
    features : ndarray of shape (n_vertices, n_features)
        Morphological features on the matching mesh (curvature, sulcal depth,
        surface area, thickness).
    k : int
        Number of communities.
    ring, sample, seed
        Each community's neighbourhood is the ``ring``-ring around its 3HGs,
        subsampled to at most ``sample`` vertices with a generator seeded by
        ``seed``.

    Returns
    -------
    dict
        ``seeds`` (unit vectors of each community's 3HGs) and ``features``
        (z-scored neighbourhood feature samples), one entry per community.
    """
    sphere = _unit(np.asarray(sphere, float))
    n = len(sphere)
    neighbours = [set() for _ in range(n)]
    for a, b, c in np.asarray(faces, int):
        neighbours[a].update((b, c))
        neighbours[b].update((a, c))
        neighbours[c].update((a, b))
    neighbours = [list(x) for x in neighbours]
    rng = np.random.default_rng(seed)
    members = [[] for _ in range(k)]
    for i, c in enumerate(labels):
        if 0 <= c < k:
            members[int(c)].append(int(vertices[i]))
    seeds, samples = [], []
    for c in range(k):
        start = members[c] if members[c] else [n // 2]
        visited, depth, queue = set(start), {s: 0 for s in start}, deque(start)
        while queue:
            u = queue.popleft()
            if depth[u] == ring:
                continue
            for w in neighbours[u]:
                if w not in visited:
                    visited.add(w)
                    depth[w] = depth[u] + 1
                    queue.append(w)
        region = np.array(sorted(visited), dtype=int)
        if len(region) > sample:
            region = rng.choice(region, size=sample, replace=False)
        z = np.asarray(features, float)[region]
        samples.append((z - z.mean(axis=0, keepdims=True)) / (z.std(axis=0, keepdims=True) + _EPS))
        seeds.append(_unit(sphere[start]))
    return {"seeds": seeds, "features": samples}


def _feature_distance(z1: np.ndarray, z2: np.ndarray, reg: float = 0.01, iterations: int = 200) -> float:
    """Entropic optimal-transport distance between two feature samples."""
    import ot

    a, b = np.ones(len(z1)) / len(z1), np.ones(len(z2)) / len(z2)
    cost = np.maximum((z1**2).sum(1, keepdims=True) + (z2**2).sum(1)[None, :] - 2 * z1 @ z2.T, 0.0)
    median = np.median(cost[cost > 0])
    if not np.isfinite(median) or median <= 0:
        median = 1.0
    cost = np.minimum(cost / median, 40.0) + 1e-9
    try:
        value = np.sum(ot.sinkhorn_stabilized(a, b, cost, reg, numItermax=iterations, stopThr=1e-7, verbose=False) * cost)
    except Exception:
        value = ot.sinkhorn2(a, b, cost, max(10.0, reg * 2.0), numItermax=iterations * 2, stopThr=1e-6, method="sinkhorn_stabilized", verbose=False)
    return float(np.sqrt(max(value, 0.0)))


def match_to_template(template: dict, subject: dict, w_geometry: float = 0.3, w_features: float = 0.7) -> dict:
    """Match a participant's communities to those of a template participant.

    The cost of pairing template community ``i`` with subject community ``j`` is
    ``w_geometry`` times the spherical Chamfer distance between their 3HGs plus
    ``w_features`` times the optimal-transport distance between their
    neighbourhood features; the Hungarian algorithm gives a one-to-one mapping.

    Parameters
    ----------
    template, subject : dict
        Outputs of :func:`cluster_data`.
    w_geometry, w_features : float, default 0.3 and 0.7
        Weights of the two cost terms.

    Returns
    -------
    dict
        Subject community -> template community.
    """
    from scipy.optimize import linear_sum_assignment

    k = len(template["seeds"])
    cost = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            d = _arc(template["seeds"][i][:, None, :], subject["seeds"][j][None, :, :])
            cost[i, j] += w_geometry * (d.min(axis=1).mean() + d.min(axis=0).mean())
    for i in range(k):
        for j in range(k):
            cost[i, j] += w_features * _feature_distance(template["features"][i], subject["features"][j])
    rows, cols = linear_sum_assignment(cost)
    return {int(c): int(r) for r, c in zip(rows, cols)}
