"""End-to-end processing of one hemisphere (``cleat run``).

Read -> prepare -> register to fsaverage (optional) -> GyralNet -> outputs.

Outputs
-------
Written to ``<out>/`` with ``<hemi>`` = ``lh`` or ``rh``:

============================  ==================================================================
``<hemi>.3hg.native.tsv``     3HGs on the prepared native mesh: vertex, x, y, z (input mm)
``<hemi>.3hg.fsaverage.txt``  3HGs as unique fsaverage (ico7) vertices (with registration)
``<hemi>.white.prepared.vtk`` mesh used for extraction with point data ``cortex``, ``sulc``,
                              ``curv`` and, with registration, ``fsaverage_vertex``
``<hemi>.skeleton.vtk``       gyral skeleton (lines) on the prepared mesh
``<hemi>.3hg_map.shape.gii``  individual 3HG map on fsaverage (with registration)
``<hemi>.zones.tsv``          zone of each fsaverage 3HG in the template (with registration)
``<hemi>.zone_counts.tsv``    3HGs per template zone, with seed and population presence
``<hemi>.peak.native.tsv``    gyral peaks on the prepared native mesh (with ``peaks=True``)
``<hemi>.peak.fsaverage.txt`` gyral peaks as unique fsaverage vertices (``peaks=True``, registration)
``<hemi>.report.json``        preparation, registration QC, counts, parameters, version
============================  ==================================================================
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import textwrap
import time

import numpy as np

from .. import __version__
from ..core.mesh import prepare
from ..io.surface import read_surface

__all__ = ["run", "gyralnet_module", "gyralnet_defaults"]

#: Path of the GyralNet implementation.
GN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gyralnet.py")


# ----------------------------------------------------------------------------
# GyralNet access
# ----------------------------------------------------------------------------
def gyralnet_module():
    """Import :mod:`cleat.extract.gyralnet` as a fresh module (its globals are per-run state)."""
    spec = importlib.util.spec_from_file_location("cleat_gyralnet", GN_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def gyralnet_defaults():
    """Published GyralNet default parameters.

    The defaults are read from GyralNet's own ``argparse`` block (without running
    its ``main``), with the whole pipeline on the remeshed surface
    (``remesh_pipeline=1``) and intermediate files removed (``slim=1``).

    Returns
    -------
    argparse.Namespace
    """
    src = open(GN_PATH).read()
    start = src.rfind("\n", 0, src.index("parser = argparse.ArgumentParser")) + 1
    namespace = {}
    exec("import argparse\nEDGE_LEN_MM = 0.89\n" + textwrap.dedent(src[start : src.index("args = parser.parse_args()")]), namespace)
    args = namespace["parser"].parse_args([])
    args.remesh_pipeline = 1
    args.slim = 1
    return args


# ----------------------------------------------------------------------------
# Cortex definition
# ----------------------------------------------------------------------------
def write_label(path: str, mask: np.ndarray, vertices: np.ndarray) -> None:
    """Write a cortex mask as a FreeSurfer ASCII label."""
    idx = np.where(mask)[0]
    with open(path, "w") as fh:
        fh.write(f"#!ascii label (cleat cortex)\n{len(idx)}\n")
        fh.write("".join(f"{v} {vertices[v, 0]:.3f} {vertices[v, 1]:.3f} {vertices[v, 2]:.3f} 0\n" for v in idx))


def read_cortex(path: str, n: int) -> np.ndarray:
    """Read a user cortex definition on the input vertices.

    Parameters
    ----------
    path : str
        FreeSurfer ``.label``; ``.annot`` (labels unknown, medial_wall, ??? and
        corpuscallosum excluded); or a 0/1 mask as ``.npy`` or text.
    n : int
        Number of vertices.

    Returns
    -------
    ndarray of bool, shape (n,)
    """
    from nibabel.freesurfer import read_annot, read_label

    if path.endswith(".label"):
        mask = np.zeros(n, bool)
        mask[read_label(path)] = True
        return mask
    if path.endswith(".annot"):
        labels, _, names = read_annot(path)
        names = [x.decode() for x in names]
        excluded = [i for i, x in enumerate(names) if x.lower() in ("unknown", "medial_wall", "???", "corpuscallosum")]
        return ~np.isin(np.maximum(labels, 0), excluded)
    return (np.load(path) if path.endswith(".npy") else np.loadtxt(path)).astype(bool)


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def run(
    surf: str,
    hemi: str,
    out: str,
    fmt: str = "auto",
    xfm: str | None = None,
    cortex: str | None = None,
    register: bool = True,
    keep: bool = False,
    verbose: bool = True,
    maps_and_zones: bool = True,
    template: str = "hcpya",
    peaks: bool = False,
    peak_radius: float = 8.0,
) -> dict:
    """Extract the 3HGs of one hemisphere.

    Parameters
    ----------
    surf : str
        White (grey/white boundary) surface, coordinates in mm.
    hemi : {"lh", "rh"}
        Hemisphere.
    out : str
        Output directory.
    fmt : str, default "auto"
        Surface format (see :func:`cleat.io.surface.read_surface`).
    xfm : str, optional
        CIVET only: ``t1_tal.xfm`` mapping the surface back to native space.
    cortex : str, optional
        Cortex definition on the input vertices (see :func:`read_cortex`);
        default: fsaverage Destrieux cortex carried through the registration.
    register : bool, default True
        Register to fsaverage (needed for fsaverage 3HGs, maps and zones).
    keep : bool, default False
        Keep the working directory ``<out>/<hemi>.work``.
    verbose : bool, default True
        Print progress.
    maps_and_zones : bool, default True
        Write the individual 3HG map and the template zones.
    template : str, default "hcpya"
        Template for the zone assignment (released name or ``.npz`` path).
    peaks : bool, default False
        Also extract gyral peaks (see :mod:`cleat.extract.peaks`). They are found on the
        same 0.89 mm remeshed surface and with the same curvature and sulcal
        depth as the 3HGs, then mapped to the nearest input vertex.
    peak_radius : float, default 8.0
        Geodesic neighbourhood radius of the gyral-peak search (mm).

    Returns
    -------
    dict
        The run report (also written to ``<hemi>.report.json``).
    """
    import pyvista as pv

    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    work = os.path.join(out, f"{hemi}.work")
    os.makedirs(work, exist_ok=True)
    log = (lambda *a: print(f"[cleat {hemi}]", *a, flush=True)) if verbose else (lambda *a: None)

    # 1. read and prepare
    V0, F0 = read_surface(surf, fmt, xfm)
    V, F, cap, prep = prepare(V0, F0)
    log(f"read {len(V0)} vertices; prepared mesh {prep['n_vertices']} vertices, Euler {prep['euler']}, "
        f"{prep['holes_closed_vertices']} vertices added to close holes")  # fmt: skip
    if prep["euler"] != 2:
        log(f"WARNING: surface is not of spherical topology (Euler {prep['euler']}); registration and extraction are attempted anyway")
    mesh_path = os.path.join(work, f"{hemi}.white.vtk")
    pv.PolyData(V, np.c_[np.full(len(F), 3), F].ravel()).save(mesh_path)
    report = dict(cleat_version=__version__, input=os.path.abspath(surf), format=fmt, hemi=hemi, preparation=prep)

    # 2. registration (cortex mask from fsaverage) or a user cortex definition
    to_fsaverage = None
    if register:
        from ..core.register import register as register_to_fsaverage

        log("registering to fsaverage (FreeSurfer spherical initialisation + MSMSulc) ...")
        reg = register_to_fsaverage(V, F, hemi, work, cap=cap, keep=keep)
        to_fsaverage, ctx = reg["to_fsavg"], reg["cortex"]
        report["registration"] = reg["qc"]
        log(f"registration QC: {reg['qc']}")
        if reg["qc"].get("sulc_r_vs_fsaverage", 1) < 0.5:
            log("WARNING: low agreement with the fsaverage sulcal pattern - check hemisphere label, units (mm) and that the surface is not mirrored")
    if cortex is not None:
        if len(V) != len(V0):
            raise ValueError(
                "a user cortex definition refers to the input vertices, but the mesh was modified during preparation (components or holes)"
            )
        ctx = read_cortex(cortex, len(V))
        report["cortex_source"] = os.path.abspath(cortex)
    elif not register:
        ctx = ~cap
        report["cortex_source"] = "whole surface (no registration, no cortex definition given)"
        log("WARNING: no cortex definition - the whole surface is treated as cortex, so the medial wall will produce spurious branches")
    else:
        report["cortex_source"] = "fsaverage Destrieux atlas through the registration"
    label = os.path.join(work, f"{hemi}.cortex.label")
    write_label(label, ctx, V)

    # 3. GyralNet: remeshed to 0.89 mm, curvature and sulcal depth recomputed, published default parameters
    log("extracting the gyral skeleton and 3HGs (GyralNet) ...")
    gyralnet, args = gyralnet_module(), gyralnet_defaults()
    gdir = os.path.join(work, "gyralnet")
    with contextlib.redirect_stdout(io.StringIO()):
        gyralnet.run_surface(mesh_path, gdir, args, hemi, label_file=label)
    hg = np.unique(np.loadtxt(os.path.join(gdir, f"{hemi}_3hinge_ids.txt"), dtype=int, ndmin=1))

    # 4. native outputs
    features = pv.read(os.path.join(gdir, f"{hemi}_surf_features.vtk"))
    mesh = pv.PolyData(V, np.c_[np.full(len(F), 3), F].ravel())
    mesh.point_data["cortex"] = ctx.astype(np.uint8)
    mesh.point_data["sulc"] = np.asarray(features["sulc"])
    mesh.point_data["curv"] = np.asarray(features["curv"])
    if to_fsaverage is not None:
        mesh.point_data["fsaverage_vertex"] = to_fsaverage
    mesh.save(os.path.join(out, f"{hemi}.white.prepared.vtk"))
    shutil.copy(os.path.join(gdir, f"{hemi}_surf_skelenton_allpoints_final_refine.vtk"), os.path.join(out, f"{hemi}.skeleton.vtk"))
    with open(os.path.join(out, f"{hemi}.3hg.native.tsv"), "w") as fh:
        fh.write("vertex\tx\ty\tz\n" + "".join(f"{v}\t{V[v, 0]:.3f}\t{V[v, 1]:.3f}\t{V[v, 2]:.3f}\n" for v in hg))
    report["n_3hg_native"] = int(len(hg))
    if peaks:
        from scipy.spatial import cKDTree

        from .peaks import gyral_peaks

        remeshed = pv.read(os.path.join(gdir, "remesh", f"{hemi}_surf_features.vtk"))
        v_r, f_r = np.asarray(remeshed.points, float), remeshed.faces.reshape(-1, 4)[:, 1:]
        cortex_r = np.asarray(remeshed["thickness"]) > 0  # GyralNet stores the cortex mask as "thickness"
        peak_r = gyral_peaks(v_r, f_r, np.asarray(remeshed["sulc"]), np.asarray(remeshed["curv"]), cortex_r, radius=peak_radius)
        peak = np.unique(cKDTree(V).query(v_r[peak_r])[1])
        with open(os.path.join(out, f"{hemi}.peak.native.tsv"), "w") as fh:
            fh.write("vertex\tx\ty\tz\n" + "".join(f"{v}\t{V[v, 0]:.3f}\t{V[v, 1]:.3f}\t{V[v, 2]:.3f}\n" for v in peak))
        report["n_peak_native"] = int(len(peak))
        report["peak_radius_mm"] = peak_radius

    # 5. fsaverage outputs: 3HG list, individual map, template zones
    if to_fsaverage is not None:
        hg_fsaverage = np.unique(to_fsaverage[hg])
        np.savetxt(os.path.join(out, f"{hemi}.3hg.fsaverage.txt"), hg_fsaverage, fmt="%d")
        report["n_3hg_fsaverage"] = int(len(hg_fsaverage))
        if peaks:
            peak_fsaverage = np.unique(to_fsaverage[peak])
            np.savetxt(os.path.join(out, f"{hemi}.peak.fsaverage.txt"), peak_fsaverage, fmt="%d")
            report["n_peak_fsaverage"] = int(len(peak_fsaverage))
        if maps_and_zones:
            from ..analysis import maps
            from ..analysis import template as templates

            maps.save_map(os.path.join(out, f"{hemi}.3hg_map.shape.gii"), maps.individual_map(hg_fsaverage, hemi))
            T = templates.load(template, hemi)
            ids, zones, counts = templates.assign(T, hg_fsaverage)
            with open(os.path.join(out, f"{hemi}.zones.tsv"), "w") as fh:
                fh.write("fsaverage_vertex\tzone\n" + "".join(f"{v}\t{z}\n" for v, z in zip(ids, zones)))
            with open(os.path.join(out, f"{hemi}.zone_counts.tsv"), "w") as fh:
                fh.write("zone\tseed_vertex\tcount\tpopulation_presence\n")
                fh.write("".join(f"{k}\t{T['seeds'][k]}\t{c}\t{T['presence'][k]:.3f}\n" for k, c in enumerate(counts)))
            report["template"] = dict(name=template, zones=int(len(counts)), assigned=int((zones >= 0).sum()), unassigned=int((zones < 0).sum()))

    # 6. report
    report["gyralnet_parameters"] = {
        k: v for k, v in vars(args).items() if not k.endswith(("_dir", "_file", "_list", "_id")) and k not in ("surf", "out", "hemi", "force")
    }
    report["runtime_s"] = round(time.time() - t0, 1)
    json.dump(report, open(os.path.join(out, f"{hemi}.report.json"), "w"), indent=1)
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    log(f"{len(hg)} 3HGs" + (f", {len(peak)} gyral peaks" if peaks else "") + f"; done in {report['runtime_s']:.0f} s")
    return report
