"""Reading white-matter surfaces from any reconstruction package.

CLEAT works on the grey/white-matter boundary ("white") surface of one hemisphere.
This module reads such surfaces from the common file formats of cortical
reconstruction software; :mod:`cleat.core.mesh` prepares them for landmark
extraction.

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
    true physical size, which matters because CLEAT works at a fixed physical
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
