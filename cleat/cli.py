r"""Command-line interface of CLEAT.

Usage
-----
::

    cleat extract --surf lh.white --hemi lh --out results/sub-01 --type 3hg peak pit fundus
    cleat map --ids lh.3hg.tsv --hemi lh --out lh.map.shape.gii
    cleat density --ids-list subjects_lh.txt --hemi lh --out lh.density.shape.gii
    cleat similarity --ids a/lh.3hg.tsv b/lh.3hg.tsv --hemi lh
    cleat template build --ids-list subjects_lh.txt --hemi lh --out my_template_lh.npz
    cleat template assign --ids lh.3hg.tsv --hemi lh --out lh.zones.tsv
    cleat mind --surf lh.white rh.white --3hg lh.3hg.tsv rh.3hg.tsv \
               --feature curv sulc thickness volume area --out sub-01
    cleat check

Landmark files are the ``<hemi>.<type>.tsv`` written by ``cleat extract``; text files of
fsaverage vertices (one per line) are also accepted. An ``--ids-list`` file holds one such
path per line, one acquisition per participant.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

HEMIS = ["lh", "rh"]


# ----------------------------------------------------------------------------
# Parser
# ----------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """Build the ``cleat`` argument parser."""
    ap = argparse.ArgumentParser(
        prog="cleat",
        description="CLEAT - Cortical Landmark Extraction and Analysis Toolbox: cortical landmarks (three-hinge gyri, gyral peaks, "
        "sulcal pits, sulcal fundi) from the white surface of any reconstruction package.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # extract: landmarks of one hemisphere, registration, 3HG map and zones
    from .extract import available

    r = sub.add_parser("extract", help="extract landmarks (3HGs, gyral peaks, sulcal pits, sulcal fundi) from one hemisphere")
    r.add_argument("--surf", required=True, help="white (grey/white boundary) surface of one hemisphere, coordinates in mm")
    r.add_argument("--hemi", required=True, choices=HEMIS)
    r.add_argument("--out", required=True, help="output directory")
    r.add_argument("--type", nargs="+", default=["3hg"], choices=available(), help="landmark types (default: 3hg)")
    r.add_argument("--param", nargs="+", default=[], metavar="TYPE.NAME=VALUE", help="extractor parameter, e.g. peak.radius=8")
    r.add_argument(
        "--format", default="auto", choices=["auto", "freesurfer", "gifti", "dfs", "mni_obj", "mesh"], help="input format (default: detect)"
    )
    r.add_argument("--xfm", default=None, help="CIVET only: the subject's t1_tal.xfm, to map the surface from stereotaxic back to native space")
    r.add_argument(
        "--cortex",
        default=None,
        help="cortex on the input vertices (.label, .annot, or a 0/1 text/.npy mask); default: from fsaverage through the registration",
    )
    r.add_argument("--no-register", action="store_true", help="skip the fsaverage registration (native landmarks only)")
    r.add_argument("--keep", action="store_true", help="keep intermediate files")
    r.add_argument("--no-maps", action="store_true", help="do not write the 3HG map and the template zones")
    r.add_argument("--template", default="hcpya", help="3HG template for zone assignment: hcpya (released) or a template .npz")

    # map / density / similarity on fsaverage
    m = sub.add_parser("map", help="individual landmark map on fsaverage")
    m.add_argument("--ids", required=True, help="landmark file, e.g. <hemi>.3hg.tsv or <hemi>.peak.tsv")
    m.add_argument("--hemi", required=True, choices=HEMIS)
    m.add_argument("--out", required=True, help=".shape.gii, .func.gii, .mgh/.mgz, .npy or FreeSurfer curv")
    m.add_argument("--sigma", type=float, default=2.0, help="gaussian method: kernel width (mm; default 2)")
    m.add_argument(
        "--method",
        choices=["gaussian", "geodesic"],
        default="gaussian",
        help="gaussian: sum of local geodesic Gaussian kernels; geodesic: mean geodesic distance to all landmarks (ISBI 2026)",
    )
    m.add_argument("--surf", default=None,
                   help="geodesic method only: compute on this surface instead of fsaverage; --ids are then vertex indices of it or a "
                   "<hemi>.<type>.tsv (matched by coordinates)")  # fmt: skip

    d = sub.add_parser("density", help="population landmark density (landmarks per mm2 per participant)")
    d.add_argument("--ids-list", required=True)
    d.add_argument("--hemi", required=True, choices=HEMIS)
    d.add_argument("--out", required=True)
    d.add_argument("--sigma", type=float, default=2.0, help="kernel width (mm; default 2)")

    s = sub.add_parser("similarity", help="Pearson correlation of the maps of two landmark sets")
    s.add_argument("--ids", nargs=2, required=True)
    s.add_argument("--hemi", required=True, choices=HEMIS)
    s.add_argument("--sigma", type=float, default=2.0, help="gaussian method: kernel width (mm; default 2)")
    s.add_argument("--method", choices=["gaussian", "geodesic"], default="gaussian", help="map type (default gaussian)")

    # template build / assign
    t = sub.add_parser("template", help="build a landmark zone template or assign landmarks to one")
    tsub = t.add_subparsers(dest="tcmd", required=True)
    tb = tsub.add_parser("build", help="build a template from a population")
    tb.add_argument("--ids-list", required=True)
    tb.add_argument("--hemi", required=True, choices=HEMIS)
    tb.add_argument("--out", required=True, help="template .npz")
    tb.add_argument("--dmin", type=float, default=10.0, help="minimum seed spacing (mm; default 10)")
    tb.add_argument("--sigma", type=float, default=2.0, help="density kernel width (mm; default 2)")
    ta = tsub.add_parser("assign", help="zone of each 3HG of one participant")
    ta.add_argument("--ids", required=True)
    ta.add_argument("--hemi", required=True, choices=HEMIS)
    ta.add_argument("--template", default="hcpya", help="hcpya (released) or a template .npz")
    ta.add_argument("--out", required=True, help="output .tsv")

    # mind: gyral folding-based cortical similarity network
    n = sub.add_parser("mind", help="gyral folding-based cortical similarity network")
    n.add_argument("--hemi", nargs="+", default=HEMIS, choices=HEMIS, help="hemispheres, in output order (default: lh rh)")
    n.add_argument(
        "--surf",
        nargs="+",
        required=True,
        help="surface of each hemisphere (any format read by cleat extract, or the <hemi>.white.prepared.vtk of cleat extract)",
    )
    n.add_argument(
        "--3hg",
        dest="hg",
        nargs="+",
        required=True,
        help="3HGs of each hemisphere: <hemi>.3hg.tsv of cleat extract (matched by coordinates), or a text list of vertex indices of --surf",
    )
    n.add_argument(
        "--feature",
        nargs="+",
        required=True,
        metavar="NAME[=LH,RH]",
        help="per-vertex features: NAME alone reads point-data array NAME of a VTK surface or the FreeSurfer file <hemi>.NAME next to the "
        "surface; NAME=LH_FILE,RH_FILE reads the files (.gii, .mgh, .npy, .txt or FreeSurfer curv), one per hemisphere in --hemi order",
    )
    g = n.add_mutually_exclusive_group()
    g.add_argument("--ring", type=int, default=5, help="node neighbourhood in mesh edges (default 5)")
    g.add_argument("--radius", type=float, default=None, help="node neighbourhood as geodesic radius in mm (replaces --ring)")
    n.add_argument("--min-vertices", type=int, default=10, help="drop nodes with fewer valid vertices (default 10)")
    n.add_argument("--keep-zero", action="store_true", help="keep vertices where a feature is exactly 0 (default: dropped)")
    n.add_argument("--kde", action="store_true", help="resample each node from a Gaussian kernel density estimate before the KL divergence")
    n.add_argument("--kde-n", type=int, default=500, help="draws per node with --kde (default 500)")
    n.add_argument("--seed", type=int, default=0, help="random seed of the --kde draws (default 0)")
    n.add_argument("--out", required=True, help="output prefix: <out>_mind.txt and <out>_mind_nodes.tsv")

    # community: 3HG communities and their cross-subject correspondence
    c = sub.add_parser("community", help="3HG communities (partition) and their correspondence across participants (match)")
    csub = c.add_subparsers(dest="ccmd", required=True)
    cp = csub.add_parser("partition", help="partition one hemisphere's 3HGs into communities")
    cp.add_argument("--run", required=True, help="output directory of cleat extract (with registration)")
    cp.add_argument("--hemi", required=True, choices=HEMIS)
    cp.add_argument("--k", type=int, default=48, help="number of communities (default 48)")
    cp.add_argument("--atlas", default="a2009s", choices=["a2009s", "DK", "DKT"], help="atlas of the node features (default a2009s, Destrieux)")
    cp.add_argument("--annot", default=None, help="annotation on the fsaverage mesh to use instead of the fsaverage atlas")
    cp.add_argument("--tracemap", default=None, help="optional n x 144 fibre trace-map descriptor of the 3HGs (text or .npy, rows in 3HG order)")
    cp.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    cp.add_argument("--device", default="cpu", help="PyTorch device (default cpu)")
    cp.add_argument("--out", default=None, help="output file (default <run>/<hemi>.community.tsv)")
    cm_ = csub.add_parser("match", help="match communities of several participants to a template participant")
    cm_.add_argument("--hemi", required=True, choices=HEMIS)
    cm_.add_argument("--list", required=True,
                     help="tab-separated table with columns subject, community (a <hemi>.community.tsv), curv, sulc, area, thickness "
                     "(feature maps on fsaverage: .mgh, .gii, .npy or FreeSurfer curv)")  # fmt: skip
    cm_.add_argument("--template", required=True, help="subject id of the template participant (a row of --list)")
    cm_.add_argument("--out", required=True, help="output table: subject, community, template_community")

    sub.add_parser("check", help="check that FreeSurfer, wb_command, msm and the FreeSurfer license are usable")
    return ap


# ----------------------------------------------------------------------------
# Commands
# ----------------------------------------------------------------------------
def _parse_params(items: list) -> dict:
    """``TYPE.NAME=VALUE`` items as ``{type: {name: value}}`` (numbers converted)."""
    params = {}
    for item in items:
        key, sep, value = item.partition("=")
        t, dot, name = key.partition(".")
        if not (sep and dot and t and name):
            raise ValueError(f"--param {item!r}: expected TYPE.NAME=VALUE")
        for convert in (int, float):
            try:
                value = convert(value)
                break
            except ValueError:
                pass
        params.setdefault(t, {})[name] = value
    return params


def _read_id_list(path: str) -> list:
    """Read an ``--ids-list`` file (one landmark file per line)."""
    from .analysis.maps import read_ids

    return [read_ids(line.strip()) for line in open(path) if line.strip()]


def _landmark_map(maps, ids: np.ndarray, a: argparse.Namespace) -> np.ndarray:
    """Individual landmark map on fsaverage with the method chosen on the command line."""
    if a.method == "geodesic":
        return maps.geodesic_map(ids, a.hemi)
    return maps.individual_map(ids, a.hemi, a.sigma)


def _cmd_fsaverage(a: argparse.Namespace) -> None:
    """Run the fsaverage commands: map, density, similarity and template."""
    from .analysis import maps, template

    if a.cmd == "map":
        if a.surf is not None:
            if a.method != "geodesic":
                sys.exit("cleat map: --surf is only used with --method geodesic")
            from .analysis.mind import read_landmarks
            from .io.surface import read_surface

            vertices, faces = read_surface(a.surf, keep_order=True)
            values = maps.geodesic_map(read_landmarks(a.ids, vertices), vertices=vertices, faces=faces)
        else:
            values = _landmark_map(maps, maps.read_ids(a.ids), a)
        maps.save_map(a.out, values)
    elif a.cmd == "density":
        maps.save_map(a.out, maps.population_density(_read_id_list(a.ids_list), a.hemi, a.sigma))
    elif a.cmd == "similarity":
        x, y = (_landmark_map(maps, maps.read_ids(f), a) for f in a.ids)
        print(f"{maps.similarity(x, y):.4f}")
    elif a.tcmd == "build":
        template.save(a.out, template.build(_read_id_list(a.ids_list), a.hemi, sigma=a.sigma, dmin=a.dmin))
    else:
        ids, zones, _ = template.assign(template.load(a.template, a.hemi), maps.read_ids(a.ids))
        with open(a.out, "w") as fh:
            fh.write("fsaverage_vertex\tzone\n" + "".join(f"{v}\t{z}\n" for v, z in zip(ids, zones)))


def _surface_feature(surf_path: str, hemi: str, name: str) -> np.ndarray:
    """Feature ``name`` of a surface: VTK point-data array, or FreeSurfer ``<hemi>.<name>`` beside the surface."""
    if surf_path.endswith((".vtk", ".vtp")):
        import pyvista as pv

        data = pv.read(surf_path).point_data
        if name in data:
            return np.asarray(data[name], float).ravel()
    from .analysis.mind import read_vertex_map

    path = os.path.join(os.path.dirname(os.path.abspath(surf_path)), f"{hemi}.{name}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"feature '{name}' not found as point data of {surf_path} nor as {path}")
    return read_vertex_map(path)


def _cmd_mind(a: argparse.Namespace) -> None:
    """Run ``cleat mind``."""
    from .analysis import mind
    from .io.surface import read_surface

    if not len(a.hemi) == len(a.surf) == len(a.hg):
        sys.exit("cleat mind: give one --surf and one --3hg per --hemi")
    surfaces, seeds, features = {}, {}, {}
    for k, (hemi, surf_path, hg_path) in enumerate(zip(a.hemi, a.surf, a.hg)):
        vertices, faces = read_surface(surf_path, keep_order=True)  # 3HG indices and features refer to the file's vertices
        surfaces[hemi] = (vertices, faces)
        seeds[hemi] = mind.read_landmarks(hg_path, vertices)
        columns = []
        for spec in a.feature:
            name, _, files = spec.partition("=")
            x = mind.read_vertex_map(files.split(",")[k]) if files else _surface_feature(surf_path, hemi, name)
            if len(x) != len(vertices):
                sys.exit(f"cleat mind: feature '{name}' has {len(x)} values, {hemi} surface has {len(vertices)} vertices")
            columns.append(x)
        features[hemi] = np.column_stack(columns)
    matrix, nodes = mind.hemisphere_mind(
        surfaces, seeds, features, ring=a.ring, radius=a.radius, min_vertices=a.min_vertices,
        drop_zero=not a.keep_zero, kde=a.kde, kde_n=a.kde_n, seed=a.seed,
    )  # fmt: skip
    mind.save(a.out, matrix, nodes)
    print(f"[cleat mind] {len(nodes)} nodes -> {a.out}_mind.txt, {a.out}_mind_nodes.tsv")


def _cmd_community(a: argparse.Namespace) -> None:
    """Run ``cleat community partition`` or ``cleat community match``."""
    from .analysis import community

    if a.ccmd == "partition":
        tracemap = None
        if a.tracemap:
            tracemap = np.load(a.tracemap) if a.tracemap.endswith(".npy") else np.loadtxt(a.tracemap)
        try:
            result = community.partition_run(a.run, a.hemi, k=a.k, atlas=a.atlas, annot=a.annot, tracemap=tracemap, seed=a.seed, device=a.device)
        except (ValueError, FileNotFoundError) as error:
            sys.exit(f"cleat community: {error}")
        out = a.out or os.path.join(a.run, f"{a.hemi}.community.tsv")
        community.write_partition(out, result)
        print(f"[cleat community] {len(result['vertex'])} 3HGs, {a.k} communities ({result['epochs']} epochs) -> {out}")
        return

    import csv

    entries = {row["subject"]: row for row in csv.DictReader(open(a.list), delimiter="\t")}
    if a.template not in entries:
        sys.exit(f"cleat community match: template {a.template} is not in --list")
    try:
        mappings = community.match_group(entries, a.template, a.hemi)
    except ValueError as error:
        sys.exit(f"cleat community match: {error}")
    with open(a.out, "w") as fh:
        fh.write("subject\tcommunity\ttemplate_community\n")
        for subject, mapping in mappings.items():
            fh.write("".join(f"{subject}\t{c}\t{t}\n" for c, t in sorted(mapping.items())))
    print(f"[cleat community match] {len(mappings)} participants matched to {a.template} -> {a.out}")


def _cmd_check() -> None:
    """Run ``cleat check``: each external program must start (all shared libraries found)."""
    from .core.register import tools

    def starts(command: list) -> bool:
        try:
            r = subprocess.run(command, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return False
        return "error while loading shared libraries" not in r.stdout + r.stderr

    t = tools()
    programs = (
        ("FreeSurfer (FREESURFER_HOME)", os.path.join(t["fsh"], "bin", "mris_register"), [os.path.join(t["fsh"], "bin", "mris_remesh"), "--help"]),
        ("wb_command", shutil.which(t["wb"]) or t["wb"], [t["wb"], "-version"]),
        ("msm", shutil.which(t["msm"]) or t["msm"], [t["msm"], "--version"]),
    )
    ok = True
    for name, path, command in programs:
        found = os.path.exists(path) and starts(command)
        ok &= found
        print(f"{name:30s} {'ok' if found else 'MISSING / does not start'}  {path}")
    license_path = os.environ.get("FS_LICENSE", os.path.join(t["fsh"], "license.txt"))
    has_license = os.path.exists(license_path)
    print(f"{'FreeSurfer license':30s} {'ok' if has_license else 'MISSING'}  {license_path}")
    sys.exit(0 if ok and has_license else 1)


def main(argv: list | None = None) -> None:
    """Entry point of the ``cleat`` command."""
    a = build_parser().parse_args(argv)
    if a.cmd in ("map", "density", "similarity", "template"):
        _cmd_fsaverage(a)
    elif a.cmd == "community":
        _cmd_community(a)
    elif a.cmd == "mind":
        _cmd_mind(a)
    elif a.cmd == "check":
        _cmd_check()
    else:
        from .extract import get
        from .extract.pipeline import run

        try:
            params = _parse_params(a.param)
            for t, p in params.items():
                if t not in a.type:
                    raise ValueError(f"--param for {t!r}, which is not in --type")
                get(t).parameters(**p)
        except ValueError as error:
            sys.exit(f"cleat extract: {error}")
        run(a.surf, a.hemi, a.out, types=a.type, params=params, fmt=a.format, xfm=a.xfm, cortex=a.cortex, register=not a.no_register,
            keep=a.keep, maps_and_zones=not a.no_maps, template=a.template)  # fmt: skip


if __name__ == "__main__":
    main()
