"""Render the example figures of the README from the outputs of one ``gleat run``.

Usage::

    python docs/make_figures.py --run OUT_DIR --mind PREFIX --out docs/assets

``OUT_DIR`` is a ``gleat run`` output directory (left hemisphere), ``PREFIX`` the
``--out`` prefix of a left-hemisphere ``gleat mind`` run. fsaverage
is read from ``$FREESURFER_HOME/subjects/fsaverage``. Images are written with a
transparent background so that they suit light and dark page themes.
"""

from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pyvista as pv
from nibabel.freesurfer import read_geometry
from scipy.sparse import coo_matrix, diags

from gleat import maps
from gleat import template as templates

TERRACOTTA = "#C2583D"
PEAK_BLUE = "#3D5A98"
INK = "#8B949E"  # mid grey: legible on light and dark backgrounds
GYRUS, SULCUS = np.array([0.93, 0.90, 0.86]), np.array([0.60, 0.65, 0.71])
SULC = matplotlib.colors.LinearSegmentedColormap.from_list("sulc", ["#F2E3C2", "#C9B28A", "#7F8FA6", "#3E4C63"])
SEQ = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#F4EFE9", "#E9A58C", TERRACOTTA, "#6E2412"])
ZONES = ["#7FA7D9", "#E3A177", "#8CC7A1", "#D98FA6", "#B9A5D6", "#E6CF7A", "#79C2C9", "#C9B08F", "#A3C46F", "#E39B9B"]


def taubin(vertices: np.ndarray, faces: np.ndarray, n: int = 20) -> np.ndarray:
    """Taubin smoothing (shape-preserving) for display."""
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    a = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(vertices),) * 2).tocsr()
    a.data[:] = 1.0
    w = diags(1.0 / np.asarray(a.sum(1)).ravel()) @ a
    v = vertices.copy()
    for _ in range(n):
        v = v + 0.5 * (w @ v - v)
        v = v - 0.53 * (w @ v - v)
    return v


def shade_by_sulc(sulc: np.ndarray) -> np.ndarray:
    """Light gyri, darker sulci."""
    t = np.clip(0.5 + sulc / 2.0, 0, 1)[:, None]
    return GYRUS * (1 - t) + SULCUS * t


def render(vertices, faces, rgb, path, lines=None, points=None, point_color=TERRACOTTA, point_r=1.8, tube_r=0.45, zoom=1.35, extra=()):
    """Lateral view of a left hemisphere with optional skeleton tubes and landmark spheres; transparent PNG."""
    mesh = pv.PolyData(vertices, np.c_[np.full(len(faces), 3), faces].ravel()).compute_normals(cell_normals=False)
    mesh.point_data["rgb"] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    normals = mesh.point_data["Normals"]
    pl = pv.Plotter(off_screen=True, window_size=(1400, 1000), lighting="light kit")
    pl.add_mesh(mesh, scalars="rgb", rgb=True, smooth_shading=True, ambient=0.25, diffuse=0.8, specular=0.1)
    if lines is not None:
        seg = pv.PolyData(mesh.points + 0.6 * normals, lines=np.c_[np.full(len(lines), 2), lines].ravel())
        pl.add_mesh(seg.tube(radius=tube_r, n_sides=10), color="#1A1A1A", ambient=0.3, diffuse=0.7, smooth_shading=True)
    if points is not None:
        pts = pv.PolyData(mesh.points[points] + 0.5 * point_r * normals[points])
        sphere = pv.Sphere(radius=point_r, theta_resolution=24, phi_resolution=24)
        pl.add_mesh(pts.glyph(scale=False, geom=sphere), color=point_color, ambient=0.25, diffuse=0.75, specular=0.35, smooth_shading=True)
    for geom, colour in extra:
        pl.add_mesh(geom, color=colour, ambient=0.25, diffuse=0.75, specular=0.35, smooth_shading=True)
    centre = (vertices.max(0) + vertices.min(0)) / 2
    pl.camera.focal_point = centre
    pl.camera.position = centre + np.array([-600, 0, 0])
    pl.camera.up = (0, 0, 1)
    pl.camera.parallel_projection = True
    pl.reset_camera()
    pl.camera.zoom(zoom)
    pl.enable_anti_aliasing("ssaa")
    img = pl.screenshot(transparent_background=True, return_img=True)
    pl.close()
    alpha = img[..., 3] > 0
    rows, cols = np.where(alpha.any(1))[0], np.where(alpha.any(0))[0]
    img = img[rows[0] - 10 : rows[-1] + 11, cols[0] - 10 : cols[-1] + 11]
    plt.imsave(path, img)


def zone_colours(labels: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Greedy colouring of the zone adjacency graph so that neighbouring zones differ."""
    e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    a, b = labels[e[:, 0]], labels[e[:, 1]]
    keep = (a >= 0) & (b >= 0) & (a != b)
    n = labels.max() + 1
    nbr = [set() for _ in range(n)]
    for u, v in zip(a[keep], b[keep]):
        nbr[u].add(v)
        nbr[v].add(u)
    colour = -np.ones(n, int)
    for z in sorted(range(n), key=lambda z: -len(nbr[z])):
        used = {colour[x] for x in nbr[z]}
        colour[z] = next(c for c in range(len(ZONES)) if c not in used)
    return colour


def pipeline_figure(out: str, run: str, v, f, sulc, skeleton, hg, peaks, infl, infl_faces, infl_sulc) -> None:
    """Five-step processing figure: surface, sulcal depth, skeleton, landmarks, fsaverage."""
    vs = taubin(v, f)
    plain = np.tile([0.82, 0.82, 0.82], (len(v), 1))
    depth = SULC(np.clip(0.5 + sulc / 4.0, 0, 1))[:, :3]
    base = shade_by_sulc(sulc)
    steps = [
        ("White surface", lambda p: render(v, f, plain, p)),
        ("Sulcal depth", lambda p: render(vs, f, depth, p)),
        ("Gyral skeleton", lambda p: render(vs, f, base, p, lines=skeleton)),
        ("Landmarks", lambda p: render_two(vs, f, base, p, skeleton, hg, peaks)),
        ("Landmarks on fsaverage", None),
    ]
    paths = []
    for k, (_, draw) in enumerate(steps[:-1]):
        paths.append(os.path.join(out, f"_step{k}.png"))
        draw(paths[-1])
    paths.append(os.path.join(out, "_step4.png"))
    fs_hg = np.loadtxt(os.path.join(run, "lh.3hg.fsaverage.txt"), dtype=int)
    fs_pk = np.loadtxt(os.path.join(run, "lh.peak.fsaverage.txt"), dtype=int)
    render_two(infl, infl_faces, shade_by_sulc(infl_sulc), paths[-1], None, fs_hg, fs_pk, r_hg=1.6, r_pk=1.6)

    images = [plt.imread(p) for p in paths]
    widths = [im.shape[1] / im.shape[0] for im in images]
    gap = 0.55
    total = sum(widths) * 2.0 + gap * (len(images) - 1) + 0.3
    fig = plt.figure(figsize=(total, 2.45), dpi=200)
    x = 0.15 / total
    for k, (im, w) in enumerate(zip(images, widths)):
        ax = fig.add_axes([x, 0.2, w * 2.0 / total, 0.78])
        ax.imshow(im)
        ax.axis("off")
        cx = x + w * 2.0 / total / 2
        fig.text(cx, 0.13, steps[k][0], ha="center", va="top", color=INK, fontsize=9.5)
        if k >= 3:  # colour key for the landmarks
            for dx, colour, name in ((-0.62, TERRACOTTA, "3HG"), (-0.02, PEAK_BLUE, "gyral peak")):
                fig.text(cx + dx / total, 0.035, "\u25cf", ha="left", va="center", color=colour, fontsize=9)
                fig.text(cx + (dx + 0.15) / total, 0.035, name, ha="left", va="center", color=INK, fontsize=8)
        x += w * 2.0 / total
        if k < len(images) - 1:
            fig.patches.append(
                matplotlib.patches.FancyArrow(x + 0.12 / total, 0.59, (gap - 0.24) / total, 0, width=0.012, head_width=0.06,
                                              head_length=0.1 / total, length_includes_head=True, color=INK, transform=fig.transFigure)
            )  # fmt: skip
        x += gap / total
    fig.savefig(os.path.join(out, "pipeline.png"), transparent=True)
    plt.close(fig)
    for p in paths:
        os.remove(p)


def render_two(vertices, faces, rgb, path, lines, hg, peaks, r_hg=1.8, r_pk=1.8):
    """Surface with skeleton (optional), 3HGs (terracotta) and gyral peaks (blue)."""
    mesh = pv.PolyData(vertices, np.c_[np.full(len(faces), 3), faces].ravel()).compute_normals(cell_normals=False)
    normals = mesh.point_data["Normals"]
    extra = []
    for ids, colour, r in ((hg, TERRACOTTA, r_hg), (peaks, PEAK_BLUE, r_pk)):
        pts = pv.PolyData(mesh.points[ids] + 0.5 * r * normals[ids])
        extra.append((pts.glyph(scale=False, geom=pv.Sphere(radius=r, theta_resolution=24, phi_resolution=24)), colour))
    render(vertices, faces, rgb, path, lines=lines, extra=extra)


def overview(out: str) -> None:
    """Combine the four example figures into one strip of equal height with captions."""
    names = ["example_native", "example_peaks", "example_map", "example_template", "example_mind"]
    captions = ["Gyral skeleton and 3HGs", "Gyral peaks", "Individual 3HG map", "HCP-YA template", "3HG similarity network"]
    images = [plt.imread(os.path.join(out, f"{n}.png")) for n in names]
    widths = [im.shape[1] / im.shape[0] for im in images]
    fig = plt.figure(figsize=(sum(widths) * 2.2 + 1.2, 2.6), dpi=200)
    x = 0.01
    total = sum(widths) * 2.2 + 1.2
    for im, w, cap in zip(images, widths, captions):
        ax = fig.add_axes([x, 0.15, w * 2.2 / total, 0.83])
        ax.imshow(im)
        ax.axis("off")
        fig.text(x + w * 2.2 / total / 2, 0.1, cap, ha="center", va="top", color=INK, fontsize=9, linespacing=1.3)
        x += (w * 2.2 + 0.3) / total
    fig.savefig(os.path.join(out, "overview.png"), transparent=True)
    plt.close(fig)


def main() -> None:
    """Render the four example figures."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--mind", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fsavg = maps.fsaverage_dir()
    infl, infl_faces = read_geometry(os.path.join(fsavg, "surf", "lh.inflated"))
    infl_sulc = nib.freesurfer.read_morph_data(os.path.join(fsavg, "surf", "lh.sulc"))

    # 1. native surface: gyral skeleton and 3HGs
    prepared = pv.read(os.path.join(a.run, "lh.white.prepared.vtk"))
    v, f = np.asarray(prepared.points, float), prepared.faces.reshape(-1, 4)[:, 1:]
    skeleton = pv.read(os.path.join(a.run, "lh.skeleton.vtk")).lines.reshape(-1, 3)[:, 1:]
    hg = np.loadtxt(os.path.join(a.run, "lh.3hg.native.tsv"), skiprows=1, usecols=0, dtype=int)
    render(taubin(v, f), f, shade_by_sulc(np.asarray(prepared["sulc"])), os.path.join(a.out, "example_native.png"), lines=skeleton, points=hg)
    peak_file = os.path.join(a.run, "lh.peak.native.tsv")
    if os.path.exists(peak_file):  # run with --peaks
        peaks = np.loadtxt(peak_file, skiprows=1, usecols=0, dtype=int)
        render(taubin(v, f), f, shade_by_sulc(np.asarray(prepared["sulc"])), os.path.join(a.out, "example_peaks.png"), points=peaks,
               point_color=PEAK_BLUE, point_r=2.0)  # fmt: skip
        sulc = np.asarray(prepared["sulc"])
        pipeline_figure(a.out, a.run, v, f, sulc, skeleton, hg, peaks, infl, infl_faces, infl_sulc)

    # 2. individual 3HG map on fsaverage
    d = nib.load(os.path.join(a.run, "lh.3hg_map.shape.gii")).darrays[0].data.astype(float)
    rgb = shade_by_sulc(infl_sulc) * 0.92 + 0.08
    ok = np.isfinite(d)
    rgb[ok] = SEQ(np.clip(d[ok] / 1.2, 0, 1))[:, :3]
    render(infl, infl_faces, rgb, os.path.join(a.out, "example_map.png"))

    # 3. released template zones and seeds
    t = templates.load("hcpya", "lh")
    labels = t["labels"]
    colours = np.array([matplotlib.colors.to_rgb(c) for c in ZONES])[zone_colours(labels, infl_faces)]
    rgb = shade_by_sulc(infl_sulc) * 0.92 + 0.08
    rgb[labels >= 0] = colours[labels[labels >= 0]]
    render(infl, infl_faces, rgb, os.path.join(a.out, "example_template.png"), points=t["seeds"], point_color="#2B2B2B", point_r=1.3)

    # 4. 3HG MIND matrix, nodes in hierarchical-clustering order
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    w = np.loadtxt(f"{a.mind}_mind.txt")
    order = leaves_list(linkage(squareform(1 - w, checks=False), method="average"))
    w = w[np.ix_(order, order)]
    np.fill_diagonal(w, np.nan)
    fig, ax = plt.subplots(figsize=(4.6, 4.0), dpi=220)
    im = ax.imshow(w, cmap="magma", vmin=np.nanpercentile(w, 2), vmax=np.nanpercentile(w, 98), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("3HGs (clustered)", color=INK, fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK, labelsize=8, length=2)
    cb.set_label("MIND similarity", color=INK, fontsize=10)
    fig.savefig(os.path.join(a.out, "example_mind.png"), transparent=True, bbox_inches="tight")
    plt.close(fig)
    overview(a.out)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
