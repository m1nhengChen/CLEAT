"""End-to-end processing of one hemisphere (``cleat extract``).

Read -> prepare -> register to fsaverage (optional) -> one extractor per landmark type -> outputs.

Outputs
-------
Written to ``<out>/`` with ``<hemi>`` = ``lh`` or ``rh`` and ``<type>`` a landmark type
(``3hg``, ``peak``):

============================  ==================================================================
``<hemi>.<type>.tsv``         landmarks: vertex on the prepared mesh, x, y, z (input mm) and,
                              with registration, fsaverage (ico7) vertex (see :mod:`cleat.io.landmarks`)
``<hemi>.<type>.json``        sidecar: type, counts, columns, extractor, parameters, provenance
``<hemi>.white.prepared.vtk`` mesh used for extraction with point data ``cortex``, ``sulc``,
                              ``curv`` and, with registration, ``fsaverage_vertex``
``<hemi>.skeleton.vtk``       gyral skeleton (lines) on the prepared mesh
``<hemi>.3hg_map.shape.gii``  individual 3HG map on fsaverage (3HGs, with registration)
``<hemi>.zones.tsv``          zone of each fsaverage 3HG in the template (3HGs, with registration)
``<hemi>.zone_counts.tsv``    3HGs per template zone, with seed and population presence
``<hemi>.report.json``        preparation, registration QC, counts, parameters, version
============================  ==================================================================
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import textwrap
import time

import numpy as np

from .. import __version__
from ..core.mesh import prepare
from ..io import landmarks as L
from ..io.surface import read_surface
from .base import SurfaceContext, get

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
    src = open(GN_PATH, encoding="utf-8").read()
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
    types: tuple = ("3hg",),
    params: dict | None = None,
    fmt: str = "auto",
    xfm: str | None = None,
    cortex: str | None = None,
    register: bool = True,
    keep: bool = False,
    verbose: bool = True,
    maps_and_zones: bool = True,
    template: str = "hcpya",
) -> dict:
    """Extract the landmarks of one hemisphere.

    Parameters
    ----------
    surf : str
        White (grey/white boundary) surface, coordinates in mm.
    hemi : {"lh", "rh"}
        Hemisphere.
    out : str
        Output directory.
    types : sequence of str, default ("3hg",)
        Landmark types (see :func:`cleat.extract.available`).
    params : dict, optional
        Parameters per type, e.g. ``{"peak": {"radius": 8.0}}``.
    fmt : str, default "auto"
        Surface format (see :func:`cleat.io.surface.read_surface`).
    xfm : str, optional
        CIVET only: ``t1_tal.xfm`` mapping the surface back to native space.
    cortex : str, optional
        Cortex definition on the input vertices (see :func:`read_cortex`);
        default: fsaverage Destrieux cortex carried through the registration.
    register : bool, default True
        Register to fsaverage (needed for fsaverage landmarks, maps and zones).
    keep : bool, default False
        Keep the working directory ``<out>/<hemi>.work``.
    verbose : bool, default True
        Print progress.
    maps_and_zones : bool, default True
        Write the individual 3HG map and the template zones (when 3HGs are extracted).
    template : str, default "hcpya"
        3HG template for the zone assignment (released name or ``.npz`` path).

    Returns
    -------
    dict
        The run report (also written to ``<hemi>.report.json``).
    """
    import pyvista as pv

    params = params or {}
    extractors = {t: get(t) for t in dict.fromkeys(types)}
    settings = {t: e.parameters(**params.get(t, {})) for t, e in extractors.items()}
    unused = set(params) - set(extractors)
    if unused:
        raise ValueError(f"parameters given for landmark types that are not extracted: {sorted(unused)}")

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

    # 3. landmarks: one extractor per type, all on the same prepared surface; GyralNet (remeshed to 0.89 mm,
    #    curvature and sulcal depth recomputed, published default parameters) runs once and is shared
    context = SurfaceContext(V, F, ctx, hemi, work, mesh_path, label, log)
    found = {}
    for t, extractor in extractors.items():
        found[t] = extractor.extract(context, **settings[t])
    gdir = context.gyralnet()["dir"]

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

    # 5. landmark sets (native and fsaverage vertices)
    report["landmarks"] = {}
    for t, result in found.items():
        vertices, attributes = result[0], result[1]
        edges = result[2] if len(result) > 2 else None
        extractor = extractors[t]
        provenance = {
            "input": os.path.abspath(surf),
            "extractor": {"type": t, "description": extractor.description, "reference": extractor.reference, "parameters": settings[t]},
            "registration": "FreeSurfer spherical initialisation + MSMSulc to fsaverage" if to_fsaverage is not None else None,
            "cleat_version": __version__,
        }
        fsavg = to_fsaverage[vertices] if to_fsaverage is not None else None
        L.write(L.LandmarkSet(t, hemi, vertices, V[vertices], fsavg, attributes, provenance, extractor.geometry, edges), out)
        report["landmarks"][t] = {
            "n_native": int(len(vertices)),
            "n_fsaverage": int(len(np.unique(fsavg))) if fsavg is not None else None,
            "parameters": settings[t],
        }

    # 6. 3HG map and template zones on fsaverage
    if to_fsaverage is not None and maps_and_zones and "3hg" in found:
        from ..analysis import maps
        from ..analysis import template as templates

        hg_fsaverage = np.unique(to_fsaverage[found["3hg"][0]])
        maps.save_map(os.path.join(out, f"{hemi}.3hg_map.shape.gii"), maps.individual_map(hg_fsaverage, hemi))
        T = templates.load(template, hemi)
        ids, zones, counts = templates.assign(T, hg_fsaverage)
        with open(os.path.join(out, f"{hemi}.zones.tsv"), "w") as fh:
            fh.write("fsaverage_vertex\tzone\n" + "".join(f"{v}\t{z}\n" for v, z in zip(ids, zones)))
        with open(os.path.join(out, f"{hemi}.zone_counts.tsv"), "w") as fh:
            fh.write("zone\tseed_vertex\tcount\tpopulation_presence\n")
            fh.write("".join(f"{k}\t{T['seeds'][k]}\t{c}\t{T['presence'][k]:.3f}\n" for k, c in enumerate(counts)))
        report["template"] = dict(name=template, zones=int(len(counts)), assigned=int((zones >= 0).sum()), unassigned=int((zones < 0).sum()))

    # 7. report
    args = context.gyralnet()["args"]
    report["gyralnet_parameters"] = {
        k: v for k, v in vars(args).items() if not k.endswith(("_dir", "_file", "_list", "_id")) and k not in ("surf", "out", "hemi", "force")
    }
    report["runtime_s"] = round(time.time() - t0, 1)
    json.dump(report, open(os.path.join(out, f"{hemi}.report.json"), "w"), indent=1)
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    log(", ".join(f"{len(r[0])} {t}" for t, r in found.items()) + f"; done in {report['runtime_s']:.0f} s")
    return report
