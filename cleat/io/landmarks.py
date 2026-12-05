"""Landmark sets: the common output of every extractor and the input of every analysis.

A landmark set holds the landmarks of one type (e.g. ``"3hg"``, ``"peak"``) on one
hemisphere of one participant: their vertices and coordinates on the participant's
surface, their vertices on fsaverage (after registration), optional per-landmark
attributes, and the provenance of the extraction.

Files
-----
``<hemi>.<type>.tsv``
    One row per landmark. Columns ``vertex`` (index on the prepared surface,
    ``<hemi>.white.prepared.vtk``), ``x``, ``y``, ``z`` (mm), ``fsaverage_vertex``
    (when registered), then one column per attribute.
``<hemi>.<type>.json``
    Sidecar: type, geometry, hemisphere, number of landmarks, column
    descriptions and provenance (input surface, extractor and parameters,
    registration, CLEAT version).
``<hemi>.<type>.edges.tsv``
    Line landmarks only: the edges between landmark points, as pairs of row
    indices (0-based) of ``<hemi>.<type>.tsv``.

Older outputs are also read: ``<hemi>.<type>.native.tsv`` (vertex, x, y, z) and
``<hemi>.<type>.fsaverage.txt`` (fsaverage vertices, one per line).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

__all__ = ["LandmarkSet", "write", "read", "fsaverage_ids", "paths"]

_BASE_COLUMNS = ("vertex", "x", "y", "z", "fsaverage_vertex")


@dataclass
class LandmarkSet:
    """Landmarks of one type on one hemisphere.

    Attributes
    ----------
    type : str
        Landmark type, e.g. ``"3hg"`` or ``"peak"``.
    hemi : {"lh", "rh"}
        Hemisphere.
    vertex : ndarray of int, shape (n,)
        Vertex of each landmark on the participant's (prepared) surface; -1 if unknown.
    xyz : ndarray, shape (n, 3)
        Coordinates in mm; NaN if unknown.
    fsaverage_vertex : ndarray of int, shape (n,), optional
        fsaverage (ico7) vertex of each landmark, or None without registration.
    attributes : dict of str to ndarray
        Per-landmark values, one array of length n each.
    provenance : dict
        Free-form description of how the set was made (written to the sidecar).
    geometry : str, default "point"
        ``"point"`` for point landmarks, ``"line"`` for curves (points joined by ``edges``).
    edges : ndarray of int, shape (m, 2), optional
        Line landmarks: pairs of landmark indices joined by an edge.
    """

    type: str
    hemi: str
    vertex: np.ndarray
    xyz: np.ndarray
    fsaverage_vertex: np.ndarray | None = None
    attributes: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    geometry: str = "point"
    edges: np.ndarray | None = None

    def __post_init__(self):
        self.vertex = np.asarray(self.vertex, dtype=np.int64).reshape(-1)
        self.xyz = np.asarray(self.xyz, dtype=float).reshape(-1, 3)
        if self.fsaverage_vertex is not None:
            self.fsaverage_vertex = np.asarray(self.fsaverage_vertex, dtype=np.int64).reshape(-1)
        n = len(self.vertex)
        if len(self.xyz) != n or (self.fsaverage_vertex is not None and len(self.fsaverage_vertex) != n):
            raise ValueError("vertex, xyz and fsaverage_vertex must have one entry per landmark")
        if self.edges is not None:
            self.edges = np.asarray(self.edges, dtype=np.int64).reshape(-1, 2)
            if len(self.edges) and (self.edges.min() < 0 or self.edges.max() >= n):
                raise ValueError("edges must index the landmarks")
        for name, values in self.attributes.items():
            if name in _BASE_COLUMNS:
                raise ValueError(f"attribute name {name!r} is reserved")
            if len(values) != n:
                raise ValueError(f"attribute {name!r} has {len(values)} values for {n} landmarks")

    def __len__(self) -> int:
        return len(self.vertex)

    def fsaverage_ids(self) -> np.ndarray:
        """Distinct fsaverage vertices of the landmarks, sorted."""
        if self.fsaverage_vertex is None:
            raise ValueError(f"{self.hemi}.{self.type}: the landmarks have no fsaverage vertices (no registration)")
        return np.unique(self.fsaverage_vertex)


def paths(directory: str, hemi: str, type: str) -> tuple[str, str]:
    """TSV and JSON paths of a landmark set in an output directory."""
    stem = os.path.join(directory, f"{hemi}.{type}")
    return stem + ".tsv", stem + ".json"


def write(landmarks: LandmarkSet, directory: str) -> tuple[str, str]:
    """Write a landmark set as ``<hemi>.<type>.tsv`` and ``<hemi>.<type>.json``.

    Returns
    -------
    tuple of str
        Paths of the TSV and JSON files.
    """
    tsv, sidecar = paths(directory, landmarks.hemi, landmarks.type)
    columns = ["vertex", "x", "y", "z"] + (["fsaverage_vertex"] if landmarks.fsaverage_vertex is not None else []) + list(landmarks.attributes)
    with open(tsv, "w") as fh:
        fh.write("\t".join(columns) + "\n")
        for i in range(len(landmarks)):
            row = [str(landmarks.vertex[i])] + [f"{c:.3f}" for c in landmarks.xyz[i]]
            if landmarks.fsaverage_vertex is not None:
                row.append(str(landmarks.fsaverage_vertex[i]))
            row += [_format(landmarks.attributes[a][i]) for a in landmarks.attributes]
            fh.write("\t".join(row) + "\n")
    meta = {
        "type": landmarks.type,
        "geometry": landmarks.geometry,
        "hemi": landmarks.hemi,
        "n_landmarks": len(landmarks),
        "n_fsaverage_vertices": int(len(np.unique(landmarks.fsaverage_vertex))) if landmarks.fsaverage_vertex is not None else None,
        "columns": columns,
        "provenance": landmarks.provenance,
    }
    if landmarks.edges is not None:
        edges_file = tsv[: -len(".tsv")] + ".edges.tsv"
        with open(edges_file, "w") as fh:
            fh.write("a\tb\n" + "".join(f"{a}\t{b}\n" for a, b in landmarks.edges))
        meta["n_edges"] = int(len(landmarks.edges))
        meta["edges"] = os.path.basename(edges_file)
    with open(sidecar, "w") as fh:
        json.dump(meta, fh, indent=1)
    return tsv, sidecar


def _format(value) -> str:
    if isinstance(value, (float, np.floating)):
        return f"{value:.6g}"
    return str(value)


def _type_hemi(path: str) -> tuple[str | None, str | None]:
    """Hemisphere and type from a file name ``<hemi>.<type>[.native].tsv`` or ``<hemi>.<type>.fsaverage.txt``."""
    parts = os.path.basename(path).split(".")
    if len(parts) >= 3 and parts[0] in ("lh", "rh"):
        return parts[1], parts[0]
    return None, None


def read(path: str) -> LandmarkSet:
    """Read a landmark set.

    Parameters
    ----------
    path : str
        ``<hemi>.<type>.tsv`` (with its ``.json`` sidecar when present), an older
        ``<hemi>.<type>.native.tsv``, or a text file of fsaverage vertices (one per
        line, e.g. ``<hemi>.<type>.fsaverage.txt``).

    Returns
    -------
    LandmarkSet
    """
    type_, hemi = _type_hemi(path)
    if not path.endswith(".tsv"):
        ids = np.loadtxt(path, dtype=np.int64, ndmin=1, comments="#")
        n = len(ids)
        source = {"source": os.path.abspath(path)}
        return LandmarkSet(type_ or "landmark", hemi or "", np.full(n, -1), np.full((n, 3), np.nan), ids, provenance=source)
    with open(path) as fh:
        header = fh.readline().rstrip("\n").split("\t")
    with open(path) as fh:
        rows = [line.rstrip("\n").split("\t") for line in fh.readlines()[1:] if line.strip()]
    data = np.array(rows, dtype=str).reshape(len(rows), len(header))
    col = {name: data[:, i] for i, name in enumerate(header)}
    if not {"vertex", "x", "y", "z"} <= col.keys():
        raise ValueError(f"{path}: expected columns vertex, x, y, z")
    fsavg = col["fsaverage_vertex"].astype(np.int64) if "fsaverage_vertex" in col else None
    attributes = {k: _parse(v) for k, v in col.items() if k not in _BASE_COLUMNS}
    meta = {}
    sidecar = path[: -len(".tsv")] + ".json"
    if os.path.exists(sidecar):
        meta = json.load(open(sidecar))
    edges = None
    edges_file = path[: -len(".tsv")] + ".edges.tsv"
    if os.path.exists(edges_file):
        edges = np.loadtxt(edges_file, skiprows=1, dtype=np.int64, ndmin=2).reshape(-1, 2)
    return LandmarkSet(
        meta.get("type", type_ or "landmark"),
        meta.get("hemi", hemi or ""),
        col["vertex"].astype(np.int64),
        np.column_stack([col["x"], col["y"], col["z"]]).astype(float),
        fsavg,
        attributes,
        meta.get("provenance", {"source": os.path.abspath(path)}),
        meta.get("geometry", "point"),
        edges,
    )


def _parse(values: np.ndarray) -> np.ndarray:
    for dtype in (np.int64, float):
        try:
            return values.astype(dtype)
        except ValueError:
            pass
    return values


def fsaverage_ids(path: str) -> np.ndarray:
    """Distinct fsaverage vertices of a landmark file (any format read by :func:`read`), sorted."""
    return read(path).fsaverage_ids()
