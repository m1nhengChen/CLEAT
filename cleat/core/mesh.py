"""Preparation of a white surface for landmark extraction.

Steps of :func:`prepare`
------------------------
1. Keep the largest connected component.
2. Close boundary loops, e.g. BrainSuite hemispheres that are open along the
   midline. Added vertices are flagged so that they are never treated as cortex.
3. Make the triangle winding consistent and the normals point outwards.
"""

from __future__ import annotations

import numpy as np

__all__ = ["prepare"]


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------
def _largest_component(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the largest connected component with unused and duplicate points removed."""
    import pyvista as pv

    mesh = pv.PolyData(np.asarray(vertices, float), np.c_[np.full(len(faces), 3), faces].ravel())
    mesh = mesh.connectivity("largest").clean()
    return np.asarray(mesh.points, float), mesh.faces.reshape(-1, 4)[:, 1:].astype(np.int64)


def _cap_holes(vertices: np.ndarray, faces: np.ndarray, step: float = 0.6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Close every boundary loop of the mesh.

    Each loop is filled by concentric rings that shrink towards the loop
    centroid (spacing about ``step`` mm), joined by triangle strips and closed by
    a small fan. Unlike a single central fan, this keeps the vertex valence low,
    which FreeSurfer's spherical mapping requires.

    Parameters
    ----------
    vertices : ndarray of shape (n_vertices, 3)
        Vertex coordinates.
    faces : ndarray of shape (n_faces, 3)
        Triangle vertex indices.
    step : float, default 0.6
        Approximate spacing of the concentric rings in millimetres.

    Returns
    -------
    vertices : ndarray of shape (n_vertices + n_added, 3)
        Vertex coordinates including the added vertices.
    faces : ndarray of shape (n_faces + n_added_faces, 3)
        Triangle vertex indices including the cap triangles.
    added : ndarray of shape (n_added,)
        Indices of the added vertices.
    """
    directed = np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]
    _, inverse, counts = np.unique(np.sort(directed, 1), axis=0, return_inverse=True, return_counts=True)
    boundary = directed[counts[inverse.ravel()] == 1]  # edges used by a single triangle
    if not len(boundary):
        return vertices, faces, np.zeros(0, int)

    next_vertex = dict(zip(boundary[:, 0], boundary[:, 1]))
    remaining = set(next_vertex)
    vertex_blocks, face_blocks, added = [vertices], [faces], []
    n = len(vertices)
    while remaining:
        # Walk one boundary loop in the winding order of the surrounding triangles.
        start = remaining.pop()
        loop = [start]
        while next_vertex[loop[-1]] != start:
            loop.append(next_vertex[loop[-1]])
            remaining.discard(loop[-1])
        ring = np.array(loop)
        centre = vertices[ring].mean(0)
        radius = np.linalg.norm(vertices[ring] - centre, axis=1).mean()
        n_rings = max(2, int(radius / step))

        for k in range(1, n_rings + 1):
            t = k / (n_rings + 1)
            m = len(ring)
            # Fewer vertices on inner rings; the innermost ring has 3-6 vertices.
            mk = max(6, int(round(len(loop) * (1 - t)))) if k < n_rings else max(3, min(6, m))
            idx = np.round(np.linspace(0, len(loop), mk, endpoint=False)).astype(int)
            inner = centre + (vertices[np.array(loop)[idx]] - centre) * (1 - t)
            new = np.arange(n, n + mk)
            n += mk
            vertex_blocks.append(inner)
            added += list(new)

            # Triangle strip between the outer ring (m vertices) and the new ring (mk vertices),
            # advancing on whichever ring lags behind; the winding is opposite to the loop edges.
            i_out = i_in = 0
            strip = []
            while i_out < m or i_in < mk:
                o0, o1 = ring[i_out % m], ring[(i_out + 1) % m]
                n0, n1 = new[i_in % mk], new[(i_in + 1) % mk]
                if i_out < m and (i_in >= mk or (i_out + 1) / m <= (i_in + 1) / mk):
                    strip.append([o1, o0, n0])
                    i_out += 1
                else:
                    strip.append([o0, n1, n0])
                    i_in += 1
            face_blocks.append(np.array(strip))
            ring = new

        # Close the innermost ring with a fan around the centroid.
        centre_index = n
        n += 1
        vertex_blocks.append(centre[None])
        added.append(centre_index)
        face_blocks.append(np.c_[ring[(np.arange(len(ring)) + 1) % len(ring)], ring, np.full(len(ring), centre_index)])

    return np.vstack(vertex_blocks), np.vstack(face_blocks).astype(np.int64), np.array(added)


def _make_consistent(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return faces with a consistent winding over the whole surface."""
    import pyvista as pv

    mesh = pv.PolyData(vertices, np.c_[np.full(len(faces), 3), faces].ravel())
    mesh = mesh.compute_normals(
        consistent_normals=True,
        auto_orient_normals=True,
        split_vertices=False,
        cell_normals=False,
        non_manifold_traversal=False,
    )
    return mesh.faces.reshape(-1, 4)[:, 1:].astype(np.int64)


def _orient_outwards(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, float]:
    """Flip all triangles if the enclosed (signed) volume is negative.

    Returns
    -------
    faces : ndarray of shape (n_faces, 3)
        Triangles with outward normals.
    volume : float
        Enclosed volume in cubic millimetres.
    """
    signed = np.einsum("ij,ij->i", vertices[faces[:, 0]], np.cross(vertices[faces[:, 1]], vertices[faces[:, 2]]))
    volume = signed.sum() / 6
    return (faces[:, [0, 2, 1]] if volume < 0 else faces), abs(volume)


def prepare(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Prepare a white surface for landmark extraction.

    Parameters
    ----------
    vertices : ndarray of shape (n_vertices, 3)
        Vertex coordinates in millimetres.
    faces : ndarray of shape (n_faces, 3)
        Triangle vertex indices.

    Returns
    -------
    vertices : ndarray
        Vertex coordinates of the prepared mesh.
    faces : ndarray
        Triangles of the prepared mesh, consistently oriented outwards.
    cap : ndarray of bool
        True for vertices added to close holes (never cortex).
    info : dict
        Number of vertices and faces, Euler characteristic (2 for a closed
        sphere-like surface), number of added vertices, enclosed volume (ml)
        and median edge length (mm).
    """
    vertices, faces = _largest_component(vertices, faces)
    vertices, faces, added = _cap_holes(vertices, faces)
    if len(added):
        faces = _make_consistent(vertices, faces)
    faces, volume = _orient_outwards(vertices, faces)

    edge_lengths = np.linalg.norm(vertices[faces[:, [1, 2, 0]]] - vertices[faces], axis=2).ravel()
    n_edges = len(np.unique(np.sort(np.r_[faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], 1), axis=0))
    cap = np.zeros(len(vertices), bool)
    cap[added] = True
    info = {
        "n_vertices": int(len(vertices)),
        "n_faces": int(len(faces)),
        "euler": int(len(vertices) - n_edges + len(faces)),
        "holes_closed_vertices": int(cap.sum()),
        "volume_ml": float(volume / 1000),
        "edge_median_mm": float(np.median(edge_lengths)),
    }
    return vertices, faces, cap, info
