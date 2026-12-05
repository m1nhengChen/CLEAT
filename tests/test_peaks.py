"""Unit tests of gyral-peak detection on a synthetic surface (no external programs needed).

Run with ``python -m pytest tests/test_peaks.py`` or ``python tests/test_peaks.py``.
"""

from __future__ import annotations

import numpy as np
import pyvista as pv

from cleat.extract.peaks import gyral_peaks


def bumpy_sphere(centres: np.ndarray, heights: np.ndarray, width: float = 3.0, radius: float = 50.0):
    """Icosphere (about 1 mm edges) whose gyral height is a sum of Gaussian bumps at ``centres``.

    A very small tilt towards +x keeps the background free of exactly flat regions.
    """
    sphere = pv.Icosphere(radius=radius, nsub=6)
    vertices = np.asarray(sphere.points, float)
    faces = sphere.faces.reshape(-1, 4)[:, 1:]
    height = 1e-4 * vertices[:, 0]
    for c, h in zip(centres, heights):
        height += h * np.exp(-np.sum((vertices - c) ** 2, axis=1) / (2 * width**2))
    return vertices, faces, height


def on_sphere(directions, radius=50.0):
    """Points on the sphere surface in the given directions."""
    d = np.asarray(directions, float)
    return radius * d / np.linalg.norm(d, axis=1, keepdims=True)


def nearest(vertices, points):
    """Nearest vertex of each point."""
    return np.array([np.argmin(np.linalg.norm(vertices - p, axis=1)) for p in points])


def test_isolated_bumps_are_found():
    """Each well-separated bump gives exactly one peak, at its top."""
    centres = on_sphere([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0]])
    vertices, faces, height = bumpy_sphere(centres, [3.0, 2.0, 2.5, 1.5])
    peaks = gyral_peaks(vertices, faces, sulc=-height, curv=-np.ones(len(vertices)), radius=8.0)
    assert set(peaks) == set(nearest(vertices, centres))


def test_radius_merges_close_bumps():
    """Two bumps 5 mm apart: within an 8 mm radius only the higher one is a peak; within 2 mm both are."""
    centres = np.array([[50.0, 0.0, 0.0], [49.75, 5.0, 0.0]])
    centres = on_sphere(centres)
    vertices, faces, height = bumpy_sphere(centres, [3.0, 2.0], width=1.5)
    curv = -np.ones(len(vertices))
    top = nearest(vertices, centres)
    assert set(gyral_peaks(vertices, faces, -height, curv, radius=8.0)) == {top[0]}
    assert set(top) <= set(gyral_peaks(vertices, faces, -height, curv, radius=2.0))


def test_concave_and_non_cortical_vertices_are_excluded():
    """A bump on concave cortex (curv > 0) or outside the cortex mask is not a peak."""
    centres = on_sphere([[1, 0, 0], [0, 1, 0]])
    vertices, faces, height = bumpy_sphere(centres, [3.0, 3.0])
    top = nearest(vertices, centres)
    curv = -np.ones(len(vertices))
    curv[top[0]] = 0.5
    cortex = np.ones(len(vertices), bool)
    cortex[top[1]] = False
    assert len(gyral_peaks(vertices, faces, -height, curv, cortex, radius=8.0)) == 0


def test_plateau_is_reported_once():
    """A flat-topped bump (several vertices of equal, maximal height) gives a single peak."""
    centres = on_sphere([[1, 0, 0]])
    vertices, faces, height = bumpy_sphere(centres, [3.0])
    top = np.linalg.norm(vertices - centres[0], axis=1) < 1.5
    height[top] = height.max()
    peaks = gyral_peaks(vertices, faces, -height, -np.ones(len(vertices)), radius=8.0)
    assert len(peaks) == 1 and top[peaks[0]]


def test_sign_convention():
    """Passing sulcal depth with the wrong sign finds the minima of the gyral height instead."""
    centres = on_sphere([[1, 0, 0]])
    vertices, faces, height = bumpy_sphere(centres, [3.0])
    peaks = gyral_peaks(vertices, faces, sulc=height, curv=-np.ones(len(vertices)), radius=8.0)
    assert nearest(vertices, centres)[0] not in peaks


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
