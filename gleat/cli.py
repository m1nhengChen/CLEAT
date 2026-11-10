r"""Command-line interface of GLEAT.

Usage
-----
::

    gleat run --surf lh.white --hemi lh --out results/sub-01
    gleat map --ids lh.3hg.fsaverage.txt --hemi lh --out lh.map.shape.gii
    gleat density --ids-list subjects_lh.txt --hemi lh --out lh.density.shape.gii
    gleat similarity --ids a/lh.3hg.fsaverage.txt b/lh.3hg.fsaverage.txt --hemi lh
    gleat template build --ids-list subjects_lh.txt --hemi lh --out my_template_lh.npz
    gleat template assign --ids lh.3hg.fsaverage.txt --hemi lh --out lh.zones.tsv
    gleat mind --surf lh.white rh.white --3hg lh.3hg.native.tsv rh.3hg.native.tsv \
               --feature curv sulc thickness volume area --out sub-01
    gleat check

An ``--ids-list`` file holds one path per line, each to a participant's
``<hemi>.3hg.fsaverage.txt`` (one acquisition per participant).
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
    """Build the ``gleat`` argument parser."""
    ap = argparse.ArgumentParser(
        prog="gleat",
        description="GLEAT - Gyral Landmark Extraction and Analysis Toolbox: three-hinge gyral (3HG) landmarks "
        "from the white surface of any reconstruction package.",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # run: extraction, registration, map and zones of one hemisphere
    r = sub.add_parser("run", help="extract 3HGs (and gyral peaks with --peaks) from one hemisphere")
    r.add_argument("--surf", required=True, help="white (grey/white boundary) surface of one hemisphere, coordinates in mm")
    r.add_argument("--hemi", required=True, choices=HEMIS)
    r.add_argument("--out", required=True, help="output directory")
    r.add_argument(
        "--format", default="auto", choices=["auto", "freesurfer", "gifti", "dfs", "mni_obj", "mesh"], help="input format (default: detect)"
    )
    r.add_argument("--xfm", default=None, help="CIVET only: the subject's t1_tal.xfm, to map the surface from stereotaxic back to native space")
    r.add_argument(
        "--cortex",
        default=None,
        help="cortex on the input vertices (.label, .annot, or a 0/1 text/.npy mask); default: from fsaverage through the registration",
    )
    r.add_argument("--no-register", action="store_true", help="skip the fsaverage registration (native 3HGs only)")
    r.add_argument("--keep", action="store_true", help="keep intermediate files")
    r.add_argument("--no-maps", action="store_true", help="do not write the 3HG map and the template zones")
    r.add_argument("--template", default="hcpya", help="template for zone assignment: hcpya (released) or a template .npz")
    r.add_argument("--peaks", action="store_true", help="also extract gyral peaks")
    r.add_argument("--peak-radius", type=float, default=8.0, help="gyral-peak neighbourhood radius in mm (default 8)")

    # map / density / similarity on fsaverage
    m = sub.add_parser("map", help="individual landmark map on fsaverage")
    m.add_argument("--ids", required=True, help="<hemi>.3hg.fsaverage.txt or <hemi>.peak.fsaverage.txt")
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
                   "<hemi>.<landmark>.native.tsv")  # fmt: skip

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
        help="surface of each hemisphere (any format read by gleat run, or the <hemi>.white.prepared.vtk of gleat run)",
    )
    n.add_argument(
        "--3hg",
        dest="hg",
        nargs="+",
        required=True,
        help="3HGs of each hemisphere: <hemi>.3hg.native.tsv of gleat run, or a text list of vertex indices of --surf",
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
    cp.add_argument("--run", required=True, help="output directory of gleat run (with registration)")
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
def _read_id_list(path: str) -> list:
    """Read an ``--ids-list`` file (one 3HG file per line)."""
    from .maps import read_ids

    return [read_ids(line.strip()) for line in open(path) if line.strip()]


def _landmark_map(maps, ids: np.ndarray, a: argparse.Namespace) -> np.ndarray:
    """Individual landmark map on fsaverage with the method chosen on the command line."""
    if a.method == "geodesic":
        return maps.geodesic_map(ids, a.hemi)
    return maps.individual_map(ids, a.hemi, a.sigma)


def _cmd_fsaverage(a: argparse.Namespace) -> None:
    """Run the fsaverage commands: map, density, similarity and template."""
    from . import maps, template

    if a.cmd == "map":
        if a.surf is not None:
            if a.method != "geodesic":
                sys.exit("gleat map: --surf is only used with --method geodesic")
            from .mind import read_landmarks
            from .surface import read_surface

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
    from .mind import read_vertex_map

    path = os.path.join(os.path.dirname(os.path.abspath(surf_path)), f"{hemi}.{name}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"feature '{name}' not found as point data of {surf_path} nor as {path}")
    return read_vertex_map(path)


def _cmd_mind(a: argparse.Namespace) -> None:
    """Run ``gleat mind``."""
    from . import mind
    from .surface import read_surface

    if not len(a.hemi) == len(a.surf) == len(a.hg):
        sys.exit("gleat mind: give one --surf and one --3hg per --hemi")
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
                sys.exit(f"gleat mind: feature '{name}' has {len(x)} values, {hemi} surface has {len(vertices)} vertices")
            columns.append(x)
        features[hemi] = np.column_stack(columns)
    matrix, nodes = mind.hemisphere_mind(
        surfaces, seeds, features, ring=a.ring, radius=a.radius, min_vertices=a.min_vertices,
        drop_zero=not a.keep_zero, kde=a.kde, kde_n=a.kde_n, seed=a.seed,
    )  # fmt: skip
    mind.save(a.out, matrix, nodes)
    print(f"[gleat mind] {len(nodes)} nodes -> {a.out}_mind.txt, {a.out}_mind_nodes.tsv")


def _cmd_community(a: argparse.Namespace) -> None:
    """Run ``gleat community partition`` or ``gleat community match``."""
    import pyvista as pv
    from nibabel.freesurfer import read_geometry

    from . import community
    from .maps import fsaverage_dir
    from .mind import read_vertex_map

    sphere, faces = read_geometry(os.path.join(fsaverage_dir(), "surf", f"{a.hemi}.sphere"))
    if a.ccmd == "partition":
        hg = np.unique(np.loadtxt(os.path.join(a.run, f"{a.hemi}.3hg.native.tsv"), skiprows=1, usecols=0, dtype=int, ndmin=1))
        prepared = pv.read(os.path.join(a.run, f"{a.hemi}.white.prepared.vtk"))
        if "fsaverage_vertex" not in prepared.point_data:
            sys.exit("gleat community: the run has no fsaverage registration (it was made with --no-register)")
        fsavg = np.asarray(prepared["fsaverage_vertex"])[hg]
        skeleton = pv.read(os.path.join(a.run, f"{a.hemi}.skeleton.vtk"))
        cells, edges, i = skeleton.lines, [], 0
        while i < len(cells):
            segment = cells[i + 1 : i + 1 + cells[i]]
            edges += list(zip(segment[:-1], segment[1:]))
            i += cells[i] + 1
        graph = community.landmark_graph(np.array(edges), hg, prepared.n_points)
        annot = a.annot or os.path.join(fsaverage_dir(), "label", f"{a.hemi}.{community.ATLAS_FILES[a.atlas]}")
        if not os.path.exists(annot):
            sys.exit(f"gleat community: {annot} not found; fsaverage has no {a.atlas} atlas, pass one with --annot")
        labels, columns = community.atlas_columns(annot, a.atlas)
        onehot = community.one_hot(labels[fsavg], columns)
        positives = community.roi_similarity(onehot, labels, faces, columns)
        features = onehot.astype(float)
        if a.tracemap:
            trace = np.load(a.tracemap) if a.tracemap.endswith(".npy") else np.loadtxt(a.tracemap)
            if trace.shape != (len(hg), 144):
                sys.exit(f"gleat community: --tracemap must be {len(hg)} x 144, got {trace.shape}")
            features = np.hstack([trace, features])
        result = community.partition(graph, features, positives, k=a.k, seed=a.seed, device=a.device)
        out = a.out or os.path.join(a.run, f"{a.hemi}.community.tsv")
        with open(out, "w") as fh:
            fh.write("node\tvertex\tfsaverage_vertex\tcommunity\tcommunity_argmax\n")
            for n, (v, f, c, g) in enumerate(zip(hg, fsavg, result["labels"], result["argmax"])):
                fh.write(f"{n}\t{v}\t{f}\t{c}\t{g}\n")
        print(f"[gleat community] {len(hg)} 3HGs, {a.k} communities ({result['epochs']} epochs) -> {out}")
        return

    import csv

    rows = list(csv.DictReader(open(a.list), delimiter="\t"))
    by_id = {r["subject"]: r for r in rows}
    if a.template not in by_id:
        sys.exit(f"gleat community match: template {a.template} is not in --list")

    def load(row):
        table = np.loadtxt(row["community"], skiprows=1, usecols=(2, 3), dtype=int, ndmin=2)
        maps_ = np.column_stack([read_vertex_map(row[f]) for f in ("curv", "sulc", "area", "thickness")])
        k = int(table[:, 1].max()) + 1
        return community.cluster_data(table[:, 1], table[:, 0], sphere, faces, maps_, k), k

    template, k = load(by_id[a.template])
    with open(a.out, "w") as fh:
        fh.write("subject\tcommunity\ttemplate_community\n")
        for row in rows:
            if row["subject"] == a.template:
                continue
            data, k_s = load(row)
            if k_s != k:
                sys.exit(f"gleat community match: {row['subject']} has {k_s} communities, the template {k}")
            mapping = community.match_to_template(template, data)
            fh.write("".join(f"{row['subject']}\t{c}\t{t}\n" for c, t in sorted(mapping.items())))
    print(f"[gleat community match] {len(rows) - 1} participants matched to {a.template} -> {a.out}")


def _cmd_check() -> None:
    """Run ``gleat check``: each external program must start (all shared libraries found)."""
    from .register import tools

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
    """Entry point of the ``gleat`` command."""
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
        from .pipeline import run

        run(a.surf, a.hemi, a.out, fmt=a.format, xfm=a.xfm, cortex=a.cortex, register=not a.no_register, keep=a.keep,
            maps_and_zones=not a.no_maps, template=a.template, peaks=a.peaks, peak_radius=a.peak_radius)  # fmt: skip


if __name__ == "__main__":
    main()
