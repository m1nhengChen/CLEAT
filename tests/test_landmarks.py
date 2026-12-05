"""Unit tests of landmark sets and the extractor registry (no external programs needed).

Run with ``python -m pytest tests/test_landmarks.py`` or ``python tests/test_landmarks.py``.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

from cleat.analysis.maps import read_ids
from cleat.extract import available, get
from cleat.io import landmarks as L


def example(fsaverage=True, attributes=True):
    rng = np.random.default_rng(0)
    vertex = np.array([5, 17, 42, 108])
    xyz = rng.normal(scale=40, size=(4, 3))
    fsavg = np.array([1000, 2000, 2000, 30]) if fsaverage else None  # two landmarks on the same fsaverage vertex
    attrs = {"depth": np.array([0.5, -1.25, 2.0, 0.0]), "degree": np.array([3, 3, 4, 3])} if attributes else {}
    return L.LandmarkSet("3hg", "lh", vertex, xyz, fsavg, attrs, {"extractor": {"type": "3hg"}})


def test_write_and_read_give_the_same_set():
    """A written landmark set reads back with the same vertices, coordinates (to 1 um), fsaverage vertices and attributes."""
    lm = example()
    with tempfile.TemporaryDirectory() as d:
        tsv, sidecar = L.write(lm, d)
        assert os.path.basename(tsv) == "lh.3hg.tsv" and os.path.basename(sidecar) == "lh.3hg.json"
        back = L.read(tsv)
    assert back.type == "3hg" and back.hemi == "lh" and back.geometry == "point"
    assert np.array_equal(back.vertex, lm.vertex)
    assert np.allclose(back.xyz, lm.xyz, atol=5e-4)
    assert np.array_equal(back.fsaverage_vertex, lm.fsaverage_vertex)
    assert np.array_equal(back.attributes["degree"], lm.attributes["degree"]) and back.attributes["degree"].dtype.kind == "i"
    assert np.allclose(back.attributes["depth"], lm.attributes["depth"])
    assert back.provenance == lm.provenance


def test_fsaverage_ids_are_distinct_and_sorted():
    """The fsaverage list of a set has each vertex once, in increasing order, from the new TSV and from a plain list alike."""
    lm = example()
    with tempfile.TemporaryDirectory() as d:
        tsv, _ = L.write(lm, d)
        plain = os.path.join(d, "lh.3hg.fsaverage.txt")
        np.savetxt(plain, [2000, 30, 1000, 2000], fmt="%d")
        assert np.array_equal(read_ids(tsv), [30, 1000, 2000])
        assert np.array_equal(read_ids(plain), [30, 1000, 2000])


def test_older_native_tsv_is_read():
    """A ``<hemi>.<type>.native.tsv`` of an older version (vertex, x, y, z) reads as a set without fsaverage vertices."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "rh.peak.native.tsv")
        with open(path, "w") as fh:
            fh.write("vertex\tx\ty\tz\n3\t1.000\t2.000\t3.000\n9\t-4.500\t0.000\t7.250\n")
        lm = L.read(path)
    assert lm.type == "peak" and lm.hemi == "rh" and lm.fsaverage_vertex is None
    assert np.array_equal(lm.vertex, [3, 9]) and np.allclose(lm.xyz[1], [-4.5, 0.0, 7.25])


def test_set_without_registration_or_landmarks():
    """A set without fsaverage vertices, or with no landmarks, is written and read; asking for fsaverage vertices is an error."""
    with tempfile.TemporaryDirectory() as d:
        tsv, _ = L.write(example(fsaverage=False, attributes=False), d)
        lm = L.read(tsv)
        assert lm.fsaverage_vertex is None
        try:
            lm.fsaverage_ids()
            raise AssertionError("expected ValueError")
        except ValueError:
            pass
        empty = L.LandmarkSet("peak", "lh", np.zeros(0, int), np.zeros((0, 3)), np.zeros(0, int))
        tsv, _ = L.write(empty, d)
        assert len(L.read(tsv)) == 0


def test_line_landmarks_keep_their_edges():
    """A line landmark set is written with its edges and reads back with the same edges; edges outside the set are an error."""
    lm = L.LandmarkSet("fundus", "rh", np.array([4, 8, 15, 16]), np.zeros((4, 3)), np.array([1, 2, 3, 4]),
                       {"degree": np.array([1, 3, 1, 1])}, geometry="line", edges=np.array([[0, 1], [1, 2], [1, 3]]))  # fmt: skip
    with tempfile.TemporaryDirectory() as d:
        tsv, sidecar = L.write(lm, d)
        assert os.path.exists(os.path.join(d, "rh.fundus.edges.tsv"))
        back = L.read(tsv)
    assert back.geometry == "line" and np.array_equal(back.edges, lm.edges)
    try:
        L.LandmarkSet("fundus", "rh", np.arange(2), np.zeros((2, 3)), edges=np.array([[0, 2]]))
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_inconsistent_lengths_are_rejected():
    """Arrays of different lengths, or a reserved attribute name, are an error."""
    for kwargs in ({"fsaverage_vertex": np.array([1, 2])}, {"attributes": {"x": np.zeros(4)}}, {"attributes": {"a": np.zeros(3)}}):
        args = dict(type="3hg", hemi="lh", vertex=np.arange(4), xyz=np.zeros((4, 3)))
        args.update(kwargs)
        try:
            L.LandmarkSet(**args)
            raise AssertionError(f"expected ValueError for {kwargs}")
        except ValueError:
            pass


def test_registry_lists_the_extractors():
    """3HGs and gyral peaks are registered; parameters are checked against the defaults."""
    assert {"3hg", "peak", "pit", "fundus"} <= set(available())
    peak = get("peak")
    assert peak.parameters() == {"radius": 8.0} and peak.parameters(radius=6.0) == {"radius": 6.0}
    try:
        peak.parameters(radius_mm=6.0)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    try:
        get("no-such-landmark")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed", name)
