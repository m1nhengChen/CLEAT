"""Sulcal fundi: the skeleton of the sulcal regions (Sulcal Net).

Sulcal Net is GyralNet applied to sign-flipped curvature and sulcal depth (Cao et
al., 2026): the sulcal regions are thinned by iterative erosion, guided by
curvature, into a one-vertex-wide skeleton that runs along the sulcal fundi, and
junctions closer than 3 edges are resolved. CLEAT runs the published code
(:mod:`cleat.extract.sulcalnet`, unchanged) with its default parameters on the same
0.89 mm remeshed surface, curvature, sulcal depth and cortex mask as the 3HGs and
gyral peaks; the code flips the signs of curvature and sulcal depth itself. The
skeleton is mapped to the prepared surface by nearest vertex.

The landmark set holds the skeleton vertices (attribute ``degree``: number of
skeleton edges at the vertex; 3 or more at sulcal junctions) and its edges
(``<hemi>.fundus.edges.tsv``).

References
----------
Cao, C. et al. Gyral-Sulcal-Net: an integrated network representation of brain
folding patterns. IEEE 23rd International Symposium on Biomedical Imaging (ISBI),
1-5 (2026). https://doi.org/10.1109/ISBI61048.2026.11515619
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import textwrap

import numpy as np

from .base import Extractor, register

__all__ = ["sulcalnet_module", "sulcalnet_defaults", "read_line_edges", "sulcal_skeleton", "SulcalFundi"]

#: Path of the Sulcal Net implementation.
SN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sulcalnet.py")


def sulcalnet_module():
    """Import :mod:`cleat.extract.sulcalnet` as a fresh module (its globals are per-run state)."""
    spec = importlib.util.spec_from_file_location("cleat_sulcalnet", SN_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sulcalnet_defaults():
    """Published Sulcal Net default parameters, read from its own ``argparse`` block (without running its ``main``)."""
    src = open(SN_PATH, encoding="utf-8").read()
    start = src.rfind("\n", 0, src.index("parser = argparse.ArgumentParser")) + 1
    namespace = {}
    exec("import argparse\n" + textwrap.dedent(src[start : src.index("args = parser.parse_args()")]), namespace)
    return namespace["parser"].parse_args([])


def read_line_edges(path: str) -> np.ndarray:
    """Edges (point-id pairs) of the line cells of a VTK file whose points are the mesh vertices."""
    import pyvista as pv

    lines, out, i = np.asarray(pv.read(path).lines), [], 0
    while i < len(lines):
        k = int(lines[i])
        cell = lines[i + 1 : i + 1 + k]
        out.append(np.column_stack([cell[:-1], cell[1:]]))
        i += k + 1
    return np.vstack(out).astype(np.int64) if out else np.zeros((0, 2), np.int64)


def sulcal_skeleton(
    vertices: np.ndarray, faces: np.ndarray, curv: np.ndarray, sulc: np.ndarray, cortex: np.ndarray, work: str, hemi: str
) -> tuple[np.ndarray, bool]:
    """Sulcal Net skeleton of one hemisphere.

    Parameters
    ----------
    vertices, faces : ndarray
        Surface (the 0.89 mm remeshed white surface in CLEAT).
    curv, sulc : ndarray
        Curvature and sulcal depth, FreeSurfer sign convention (Sulcal Net flips them).
    cortex : ndarray of bool
        Cortex mask (passed to Sulcal Net as ``thickness``, as for GyralNet).
    work : str
        Working directory for the Sulcal Net files.
    hemi : {"lh", "rh"}
        Hemisphere (file prefix).

    Returns
    -------
    edges : ndarray of int, shape (m, 2)
        Skeleton edges on ``vertices``.
    refined : bool
        False if Sulcal Net could not resolve all close junction pairs (it then writes
        ``*_final_refine_failed.vtk``, which is used).
    """
    from .gyralnet import surface_polydata_with_features  # same surface + feature layout as the GyralNet run

    sn, args = sulcalnet_module(), sulcalnet_defaults()
    os.makedirs(work, exist_ok=True)
    prefix = os.path.join(work, hemi)
    surf = surface_polydata_with_features(np.asarray(vertices, float), np.asarray(faces, np.int64), curv, sulc, np.asarray(cortex, float))
    with contextlib.redirect_stdout(io.StringIO()):
        # the steps of sulcalnet.process_subject, on the surface itself (surface-only mode, as CLEAT runs GyralNet)
        sn.write_featured_sphere_from_surface(surf, surf, prefix + "_sphere_features.vtk")
        sn.write_featured_sphere_from_surface(surf, surf, prefix + "_surf_features.vtk")
        neighbours = sn.get_connect_points(surf)
        updated_sulc, original_sulc, curv_kept = sn.initialize_sulc_data(
            surf, surf, neighbours, args.inner_sulci_curv_thres, args.inner_sulci_round_thres, args.outer_gyri_curv_thres,
            args.inner_sulci_neighbor_curv_thres, prefix,
        )  # fmt: skip
        patch = sn.find_the_patchSize_of_gyri_point(updated_sulc, neighbours)
        sn.draw_patchSize_colorful_file(surf, surf, patch, prefix, "updated")
        thin = sn.write_thin_gyri_on_sphere_point_marginal_sulc_curv(
            surf, surf, neighbours, updated_sulc, curv_kept, args.expend_curv_step_size, prefix
        )
        thin_neighbours = sn.get_connect_points_gyri_part(surf, thin)
        lines, father = sn.create_tree(surf, surf, patch, thin_neighbours, thin, prefix)
        sn.find_skelenton(
            surf, surf, patch, curv_kept, original_sulc, thin, neighbours, thin_neighbours, lines, father,
            args.length_thres_of_long_gyri, args.neighbor_missing_path_smallest_step, args.flat_threshold_for_convex_gyri,
            args.nearest_skeleton_num, args.island_gyri_length_thres, prefix,
        )  # fmt: skip
        skeleton = sn.read_vtk_file(prefix + "_sphere_skelenton_connect_break_allpoints.vtk")
        sn.find_skelenton_missing(
            surf, surf, skeleton, curv_kept, original_sulc, args.length_thres_of_long_gyri, args.neighbor_missing_path_smallest_step,
            args.flat_threshold_for_convex_gyri, args.nearest_skeleton_num, args.island_gyri_length_thres, prefix,
        )  # fmt: skip
    final = prefix + "_surf_skelenton_allpoints_final_refine.vtk"
    refined = os.path.exists(final)
    if not refined:
        final = prefix + "_surf_skelenton_allpoints_final_refine_failed.vtk"
    return read_line_edges(final), refined


@register
class SulcalFundi(Extractor):
    """Sulcal fundi as the Sulcal Net skeleton on the 0.89 mm remeshed surface, mapped to the nearest surface vertex."""

    type = "fundus"
    geometry = "line"
    description = "sulcal fundi: skeleton of the sulcal regions (Sulcal Net: GyralNet on sign-flipped curvature and sulcal depth)"
    reference = (
        "Cao C, Chen T, Zhao N, Chen M, Qu M, Zhang Z, Shi X, Li X, Liu T, Zhang L. Gyral-Sulcal-Net: an integrated network "
        "representation of brain folding patterns. IEEE ISBI 2026. doi:10.1109/ISBI61048.2026.11515619"
    )
    defaults: dict = {}

    def extract(self, context, **params):
        """Skeleton vertices (with their degree) and edges on ``context.vertices``."""
        from scipy.spatial import cKDTree

        self.parameters(**params)
        r = context.remeshed()
        context.log("extracting the sulcal skeleton (Sulcal Net) ...")
        work = os.path.join(context.work, "sulcalnet")
        edges_r, refined = sulcal_skeleton(r["vertices"], r["faces"], r["curv"], r["sulc"], r["cortex"], work, context.hemi)
        if not refined:
            context.log("WARNING: Sulcal Net left close junction pairs unresolved; its unrefined final skeleton is used")
        nearest = cKDTree(context.vertices).query(r["vertices"])[1]
        e = nearest[edges_r] if len(edges_r) else np.zeros((0, 2), np.int64)
        e = e[e[:, 0] != e[:, 1]]
        e = np.unique(np.sort(e, axis=1), axis=0) if len(e) else e
        vertices = np.unique(e)
        index = np.searchsorted(vertices, e)
        degree = np.bincount(index.ravel(), minlength=len(vertices))
        return vertices, {"degree": degree}, index
