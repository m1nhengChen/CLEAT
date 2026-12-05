"""Three-hinge gyri (3HGs): junctions where three gyral crests meet.

3HGs are the vertices of the GyralNet gyral skeleton that join three or more
branches. GyralNet runs with its published defaults on the white surface
remeshed to 0.89 mm, with curvature and sulcal depth recomputed from the
surface; the 3HGs are mapped back to the vertices of the prepared surface.

References
----------
Chen, H. et al. Gyral net: a new representation of cortical folding
organization. Med. Image Anal. 42, 14-25 (2017).
https://doi.org/10.1016/j.media.2017.07.001
"""

from __future__ import annotations

import os

import numpy as np

from .base import Extractor, register

__all__ = ["ThreeHingeGyri"]


@register
class ThreeHingeGyri(Extractor):
    """3HGs of the GyralNet gyral skeleton."""

    type = "3hg"
    description = "three-hinge gyri: gyral skeleton vertices joining three or more branches (GyralNet)"
    reference = (
        "Chen H et al. Gyral net: a new representation of cortical folding organization. Med Image Anal 42:14-25 (2017). "
        "doi:10.1016/j.media.2017.07.001"
    )
    defaults: dict = {}

    def extract(self, context, **params):
        """3HG vertices of ``context.vertices``."""
        self.parameters(**params)
        g = context.gyralnet()
        return np.unique(np.loadtxt(os.path.join(g["dir"], f"{context.hemi}_3hinge_ids.txt"), dtype=int, ndmin=1)), {}
