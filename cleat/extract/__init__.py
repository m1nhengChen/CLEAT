"""Landmark extraction: one extractor per landmark type (see :mod:`cleat.extract.base`)."""

from . import fundi, hinge3, peaks, pits  # noqa: F401  (register the extractors)
from .base import available, get

__all__ = ["available", "get"]
