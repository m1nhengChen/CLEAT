"""Unit tests of sulcal-pit extraction on synthetic surfaces (no external programs needed).

Run with ``python -m pytest tests/test_pits.py`` or ``python tests/test_pits.py``.
"""

from __future__ import annotations

import numpy as np
import pyvista as pv

from cleat.extract.pits import depth_potential, fem_curvature, fem_matrices, vertex_voronoi, watershed

RADIUS = 50.0


def sphere():
    """Icosphere of radius 50 mm with about 1 mm edges."""
    s = pv.Icosphere(radius=RADIUS, nsub=6)
    return np.asarray(s.points, float), s.faces.reshape(-1, 4)[:, 1:]


def on_sphere(directions):
    d = np.asarray(directions, float)
    return RADIUS * d / np.linalg.norm(d, axis=1, keepdims=True)


def nearest(vertices, points):
    return np.array([np.argmin(np.linalg.norm(vertices - p, axis=1)) for p in points])


def dimples(vertices, centres, depths, width=4.0):
    """Depth map: Gaussian dimples at ``centres``; a very small tilt avoids exactly flat regions."""
    d = 1e-4 * vertices[:, 0]
    for c, h in zip(centres, depths):
        d += h * np.exp(-np.sum((vertices - c) ** 2, axis=1) / (2 * width**2))
    return d


def test_fem_matrices():
    """The mass matrix integrates to the surface area and the stiffness matrix annihilates constants."""
    v, f = sphere()
    K, M = fem_matrices(v, f)
    assert np.isclose(M.sum(), vertex_voronoi(v, f).sum())
    assert np.allclose(K @ np.ones(len(v)), 0, atol=1e-9)
    assert abs(M.sum() - 4 * np.pi * RADIUS**2) / (4 * np.pi * RADIUS**2) < 0.01


def test_fem_curvature_of_a_sphere():
    """On a sphere, the BrainVISA finite-element curvature is 1 / (3 radius): one third of the mean curvature, positive on convex surfaces."""
    v, f = sphere()
    assert np.allclose(np.median(fem_curvature(v, f)), 1 / (3 * RADIUS), rtol=0.01)


def test_depth_potential_is_deepest_where_curvature_is_negative():
    """With negative curvature in a patch (a sulcus), the DPF peaks in that patch and is much smaller far from it."""
    v, f = sphere()
    c = on_sphere([[1, 0, 0]])[0]
    curv = -0.2 * np.exp(-np.sum((v - c) ** 2, axis=1) / (2 * 5.0**2))
    d = depth_potential(v, f, curv)
    assert np.argmax(d) in set(np.argsort(np.linalg.norm(v - c, axis=1))[:10])
    assert d[np.argmax(np.linalg.norm(v - c, axis=1))] < d.max() / 10


def test_separate_dimples_give_one_pit_each():
    """Well separated dimples each give one pit, at the dimple centre."""
    v, f = sphere()
    centres = on_sphere([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    pits, labels = watershed(v, f, dimples(v, centres, [5, 4, 6, 3, 5]), vertex_voronoi(v, f), area=0.0)
    found = set(nearest(v, centres))
    assert found <= set(pits)
    big = [p for p in pits if np.sum(labels == labels[p]) > 50]
    assert set(big) == found


def has_pit_near(vertices, pits, point, tol=1.5):
    return bool(np.any(np.linalg.norm(vertices[pits] - point, axis=1) < tol))


def test_close_dimples_merge_only_with_a_low_ridge():
    """Two pits 10 mm apart in a common basin merge (keeping the deeper pit) when the ridge between them is low, and stay apart otherwise."""
    v, f = sphere()
    a, b, mid = on_sphere([[1, -0.1, 0], [1, 0.1, 0], [1, 0, 0]])  # a and b about 10 mm apart
    depth = dimples(v, [mid], [3.0], width=8.0) + dimples(v, [a, b], [2.0, 1.8], width=2.0)  # ridge height about 1.1
    pits, _ = watershed(v, f, depth, vertex_voronoi(v, f), ridge=1.5, distance=20.0, area=0.0)
    assert has_pit_near(v, pits, a) and not has_pit_near(v, pits, b)
    pits, _ = watershed(v, f, depth, vertex_voronoi(v, f), ridge=0.5, distance=20.0, area=0.0)  # ridge threshold below the ridge height
    assert has_pit_near(v, pits, a) and has_pit_near(v, pits, b)
    pits, _ = watershed(v, f, depth, vertex_voronoi(v, f), ridge=1.5, distance=5.0, area=0.0)  # pits farther apart than the distance threshold
    assert has_pit_near(v, pits, a) and has_pit_near(v, pits, b)


def test_small_basins_are_merged_and_mask_is_respected():
    """A basin smaller than the area threshold loses its pit; no pit lies outside the mask."""
    v, f = sphere()
    big, small, outside = on_sphere([[1, 0, 0], [1, 0.45, 0], [-1, 0, 0]])
    depth = dimples(v, [big, small], [5.0, 1.0], width=4.0) + dimples(v, [outside], [5.0], width=4.0)
    mask = v[:, 0] > -20
    voronoi = vertex_voronoi(v, f)
    pits, labels = watershed(v, f, depth, voronoi, mask, ridge=0.0, distance=0.0, area=0.0)
    i_big, i_small, i_out = nearest(v, [big, small, outside])
    assert i_small in pits and i_out not in pits and np.all(labels[~mask] == -1)
    small_area = voronoi[labels == labels[i_small]].sum()
    pits2, labels2 = watershed(v, f, depth, voronoi, mask, ridge=0.0, distance=0.0, area=small_area + 1)
    assert i_big in pits2 and i_small not in pits2
    assert np.all(labels2[mask] >= 0) and labels2.max() == len(pits2) - 1


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed", name)
