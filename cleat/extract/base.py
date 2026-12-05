"""Extractor interface and registry.

Every landmark type is an :class:`Extractor`. An extractor receives a
:class:`SurfaceContext`, the prepared surface of one hemisphere with its cortex
mask, and returns the landmark vertices on that surface (and optional
per-landmark attributes). Registration to fsaverage and writing the outputs are
done once for all types by :func:`cleat.extract.pipeline.run`.

Adding a landmark type
----------------------
Subclass :class:`Extractor`, set ``type``, ``description``, ``reference`` and
``defaults``, implement :meth:`Extractor.extract`, and decorate the class with
:func:`register`. Import the module in ``cleat/extract/__init__.py``.
"""

from __future__ import annotations

import contextlib
import io
import os

import numpy as np

__all__ = ["SurfaceContext", "Extractor", "register", "get", "available"]

_REGISTRY: dict = {}


class SurfaceContext:
    """The prepared surface of one hemisphere, shared by all extractors of a run.

    Parameters
    ----------
    vertices, faces : ndarray
        Prepared surface (see :func:`cleat.core.mesh.prepare`).
    cortex : ndarray of bool
        Cortex mask on ``vertices``.
    hemi : {"lh", "rh"}
        Hemisphere.
    work : str
        Working directory of the run.
    mesh_path : str
        The prepared surface saved as VTK.
    label_path : str
        The cortex mask saved as a FreeSurfer label.
    log : callable
        Progress messages.
    """

    def __init__(self, vertices, faces, cortex, hemi, work, mesh_path, label_path, log=print):
        self.vertices, self.faces, self.cortex = vertices, faces, cortex
        self.hemi, self.work, self.mesh_path, self.label_path, self.log = hemi, work, mesh_path, label_path, log
        self._gyralnet = None

    def gyralnet(self) -> dict:
        """Run GyralNet once (published defaults, on the surface remeshed to 0.89 mm) and return its outputs.

        Returns
        -------
        dict
            ``dir``: GyralNet output directory; ``args``: the parameters used.
        """
        if self._gyralnet is None:
            from .pipeline import gyralnet_defaults, gyralnet_module

            self.log("extracting the gyral skeleton and 3HGs (GyralNet) ...")
            gyralnet, args = gyralnet_module(), gyralnet_defaults()
            gdir = os.path.join(self.work, "gyralnet")
            with contextlib.redirect_stdout(io.StringIO()):
                gyralnet.run_surface(self.mesh_path, gdir, args, self.hemi, label_file=self.label_path)
            self._gyralnet = {"dir": gdir, "args": args}
        return self._gyralnet

    def remeshed(self) -> dict:
        """The 0.89 mm remeshed surface of the GyralNet run, with its curvature, sulcal depth and cortex mask.

        Returns
        -------
        dict
            ``vertices``, ``faces``, ``sulc``, ``curv``, ``cortex``.
        """
        import pyvista as pv

        g = self.gyralnet()
        m = pv.read(os.path.join(g["dir"], "remesh", f"{self.hemi}_surf_features.vtk"))
        return {
            "vertices": np.asarray(m.points, float),
            "faces": m.faces.reshape(-1, 4)[:, 1:],
            "sulc": np.asarray(m["sulc"]),
            "curv": np.asarray(m["curv"]),
            "cortex": np.asarray(m["thickness"]) > 0,  # GyralNet stores the cortex mask as "thickness"
        }


class Extractor:
    """Base class of a landmark extractor.

    Class attributes
    ----------------
    type : str
        Short name, used in file names (``<hemi>.<type>.tsv``) and on the command line.
    description : str
        One line describing the landmark.
    reference : str
        Method reference.
    defaults : dict
        Parameters and their default values.
    """

    type: str = ""
    geometry: str = "point"
    description: str = ""
    reference: str = ""
    defaults: dict = {}

    def extract(self, context: SurfaceContext, **params) -> tuple[np.ndarray, dict]:
        """Landmarks of one hemisphere.

        Returns
        -------
        vertices : ndarray of int
            Landmark vertices on ``context.vertices``, distinct and sorted.
        attributes : dict of str to ndarray
            Per-landmark values (may be empty).
        edges : ndarray of int, shape (m, 2), optional
            Line landmarks only (third element): pairs of indices into ``vertices``.
        """
        raise NotImplementedError

    def parameters(self, **params) -> dict:
        """Defaults updated with the given parameters (unknown names are an error)."""
        unknown = set(params) - set(self.defaults)
        if unknown:
            raise ValueError(f"{self.type}: unknown parameter(s) {sorted(unknown)}; known: {sorted(self.defaults)}")
        return {**self.defaults, **params}


def register(cls):
    """Class decorator adding an extractor to the registry."""
    if not cls.type:
        raise ValueError(f"{cls.__name__} has no type")
    _REGISTRY[cls.type] = cls
    return cls


def get(type: str) -> Extractor:
    """An instance of the extractor of a landmark type."""
    if type not in _REGISTRY:
        raise ValueError(f"unknown landmark type {type!r}; available: {', '.join(available())}")
    return _REGISTRY[type]()


def available() -> list:
    """Registered landmark types."""
    return sorted(_REGISTRY)
