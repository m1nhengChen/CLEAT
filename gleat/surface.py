"""Reading and preparing white-matter surfaces from any reconstruction package.

GLEAT works on the grey/white-matter boundary ("white") surface of one hemisphere.
This module reads such surfaces from the common file formats of cortical
reconstruction software and prepares them for landmark extraction.

Supported formats
-----------------
=====================  ==========================================  ========================
Format                 Typical producer                            ``fmt`` value
=====================  ==========================================  ========================
FreeSurfer geometry    FreeSurfer, FastSurfer (``surf/lh.white``)  ``"freesurfer"``
GIFTI surface          HCP Pipelines, fMRIPrep, Workbench          ``"gifti"``
BrainSuite DFS         BrainSuite (``*.left.inner.cortex.dfs``)    ``"dfs"``
MNI OBJ                CIVET (``*_white_surface_left_*.obj``)      ``"mni_obj"``
Generic mesh           VTK, VTP, PLY, STL, Wavefront OBJ           ``"mesh"``
=====================  ==========================================  ========================

Requirements on the input
-------------------------
* a triangle mesh of one hemisphere;
* coordinates in millimetres, in a right-handed (non-mirrored) frame;
* any resolution and vertex order (the mesh is remeshed before extraction).

Preparation (:func:`prepare`)
-----------------------------
1. Keep the largest connected component.
2. Close boundary loops, e.g. BrainSuite hemispheres that are open along the
   midline. Added vertices are flagged so that they are never treated as cortex.
3. Make the triangle winding consistent and the normals point outwards.
"""

from __future__ import annotations

import os
import struct

import numpy as np

__all__ = [
    "read_surface",
    "read_freesurfer",
    "read_gifti",
    "read_dfs",
    "read_mni_obj",
    "read_mni_xfm",
    "read_civet",
    "read_mesh",
    "prepare",
]

#: Magic number at the start of a FreeSurfer triangle-surface file.
_FREESURFER_MAGIC = b"\xff\xff\xfe"
#: File extensions read through PyVista.
_MESH_EXTENSIONS = (".vtk", ".vtp", ".ply", ".stl", ".obj")


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------
def read_freesurfer(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read a FreeSurfer triangle surface (e.g. ``lh.white``).

    Parameters
    ----------
    path : str
        Path to the surface file.

    Returns
    -------
    vertices : ndarray of shape (n_vertices, 3)
        Vertex coordinates in millimetres.
    faces : ndarray of shape (n_faces, 3)
        Triangle vertex indices.
    """
    from nibabel.freesurfer import read_geometry

    vertices, faces = read_geometry(path)
    return vertices.astype(float), faces.astype(np.int64)


def read_gifti(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read a GIFTI surface (``*.surf.gii``).

    Parameters
    ----------
    path : str
        Path to the GIFTI file. It must contain a ``NIFTI_INTENT_POINTSET`` and a
        ``NIFTI_INTENT_TRIANGLE`` data array.

    Returns
    -------
    vertices : ndarray of shape (n_vertices, 3)
        Vertex coordinates in millimetres.
    faces : ndarray of shape (n_faces, 3)
        Triangle vertex indices.
    """
    import nibabel as nib

    gii = nib.load(path)
    vertices = gii.agg_data("NIFTI_INTENT_POINTSET")
    faces = gii.agg_data("NIFTI_INTENT_TRIANGLE")
    return np.asarray(vertices, float), np.asarray(faces, np.int64)


def read_dfs(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read a BrainSuite surface (``*.dfs``).

    The DFS format starts with a 12-byte magic string followed by an int32
    header (header size, metadata offset, patient-data offset, number of
    triangles, number of vertices, ...). Triangles are stored first, then
    vertices.

    Parameters
    ----------
    path : str
        Path to the DFS file.

    Returns
    -------
    vertices : ndarray of shape (n_vertices, 3)
        Vertex coordinates in millimetres.
    faces : ndarray of shape (n_faces, 3)
        Triangle vertex indices.

    Notes
    -----
    BrainSuite stores coordinates as (voxel index with the first axis reversed)
    times the voxel size, i.e. a translated copy of scanner space. This
    translation is irrelevant for landmark extraction and registration.
    """
    with open(path, "rb") as fh:
        buffer = fh.read()
    header_size, _, _, n_faces, n_vertices = struct.unpack_from("<5i", buffer, 12)
    faces = np.frombuffer(buffer, "<i4", n_faces * 3, header_size)
    vertices = np.frombuffer(buffer, "<f4", n_vertices * 3, header_size + n_faces * 12)
    return vertices.reshape(n_vertices, 3).astype(float), faces.reshape(n_faces, 3).astype(np.int64)


def read_mni_obj(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read an ASCII MNI ``.obj`` polygon file (as written by CIVET).

    The file contains a header, the points, the normals, the number of
    polygons, a colour block, the polygon end indices and the vertex indices.

    Parameters
    ----------
    path : str
        Path to the OBJ file. Only the ASCII ``P`` (polygon) variant is supported.

    Returns
    -------
    vertices : ndarray of shape (n_vertices, 3)
        Vertex coordinates.
    faces : ndarray of shape (n_faces, 3)
        Triangle vertex indices.
    """
    tokens = open(path).read().split()
    if tokens[0] != "P":
        raise ValueError(f"{path} is not an ASCII MNI .obj polygon file")
    n_vertices = int(tokens[6])
    i = 7
    vertices = np.array(tokens[i : i + 3 * n_vertices], float).reshape(n_vertices, 3)
    i += 6 * n_vertices  # skip points and normals
    n_faces = int(tokens[i])
    i += 1
    colour_flag = int(tokens[i])
    i += 1
    i += 4 if colour_flag in (0, 1) else 4 * n_vertices  # one colour or one per vertex
    i += n_faces  # skip polygon end indices
    faces = np.array(tokens[i : i + 3 * n_faces], int).reshape(n_faces, 3)
    return vertices, faces.astype(np.int64)


def read_mni_xfm(path: str) -> np.ndarray:
    """Read the linear part of an MNI ``.xfm`` transform.

    Parameters
    ----------
    path : str
        Path to the transform file (``Linear_Transform`` entry).

    Returns
    -------
    ndarray of shape (3, 4)
        Affine matrix mapping native to stereotaxic coordinates.
    """
    text = open(path).read()
    values = text[text.index("Linear_Transform") :].split("=")[1].replace(";", " ").split()
    return np.array(values[:12], float).reshape(3, 4)


def read_civet(obj_path: str, xfm_path: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Read a CIVET white surface, optionally mapped back to native space.

    CIVET surfaces are linearly registered to the MNI template and therefore
    scaled. With the subject's ``t1_tal.xfm`` the inverse transform restores the
    true physical size, which matters because GLEAT works at a fixed physical
    scale.

    Parameters
    ----------
    obj_path : str
        CIVET white surface (``surfaces/*_white_surface_{left,right}_*.obj``).
    xfm_path : str, optional
        CIVET linear transform (``transforms/linear/*_t1_tal.xfm``).

    Returns
    -------
    vertices : ndarray of shape (n_vertices, 3)
        Vertex coordinates (native space if ``xfm_path`` is given).
    faces : ndarray of shape (n_faces, 3)
        Triangle vertex indices.
    """
    vertices, faces = read_mni_obj(obj_path)
    if xfm_path:
        affine = read_mni_xfm(xfm_path)
        vertices = (np.linalg.inv(affine[:, :3]) @ (vertices - affine[:, 3]).T).T
    return vertices, faces


def read_mesh(path: str, clean: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Read a generic mesh (VTK, VTP, PLY, STL, Wavefront OBJ) with PyVista.

    Polygons are triangulated and, by default, duplicate and unused points are
    merged (which can reorder the vertices).

    Parameters
    ----------
    path : str
        Path to the mesh file.
    clean : bool, default True
        Merge duplicate and remove unused points. Use ``False`` to keep the
        vertices of the file in their original order, e.g. when per-vertex data
        or vertex indices refer to the file.

    Returns
    -------
    vertices : ndarray of shape (n_vertices, 3)
        Vertex coordinates.
    faces : ndarray of shape (n_faces, 3)
        Triangle vertex indices.
    """
    import pyvista as pv

    mesh = pv.read(path).triangulate()
    if clean:
        mesh = mesh.clean()
    return np.asarray(mesh.points, float), mesh.faces.reshape(-1, 4)[:, 1:].astype(np.int64)


def _detect_format(path: str) -> str:
    """Guess the surface format from the file extension or content."""
    lower = path.lower()
    extension = os.path.splitext(lower)[1]
    if lower.endswith(".gii"):
        return "gifti"
    if extension == ".dfs":
        return "dfs"
    if extension == ".obj" and open(path, "rb").read(1) == b"P":
        return "mni_obj"
    if extension in _MESH_EXTENSIONS:
        return "mesh"
    with open(path, "rb") as fh:
        if fh.read(3) == _FREESURFER_MAGIC:
            return "freesurfer"
    raise ValueError(f"cannot detect the surface format of {path}; pass fmt explicitly")


def read_surface(path: str, fmt: str = "auto", xfm: str | None = None, keep_order: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Read a white surface in any supported format.

    Parameters
    ----------
    path : str
        Path to the surface file.
    fmt : {"auto", "freesurfer", "gifti", "dfs", "mni_obj", "mesh"}, default "auto"
        File format. ``"auto"`` detects it from the extension and file content.
    xfm : str, optional
        CIVET only: linear transform used to map the surface back to native space.
    keep_order : bool, default False
        Keep the vertices of generic meshes (VTK, PLY, ...) in file order instead
        of merging duplicate points; the other formats always keep file order.

    Returns
    -------
    vertices : ndarray of shape (n_vertices, 3)
        Vertex coordinates in millimetres.
    faces : ndarray of shape (n_faces, 3)
        Triangle vertex indices.
    """
    if fmt == "auto":
        fmt = _detect_format(path)
    readers = {
        "freesurfer": read_freesurfer,
        "gifti": read_gifti,
        "dfs": read_dfs,
        "mni_obj": lambda p: read_civet(p, xfm),
        "mesh": lambda p: read_mesh(p, clean=not keep_order),
    }
    if fmt not in readers:
        raise ValueError(f"unknown surface format {fmt!r}")
    return readers[fmt](path)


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
