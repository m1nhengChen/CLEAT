"""CLEAT - Cortical Landmark Extraction and Analysis Toolbox.

Cortical landmarks from the white surface of any reconstruction package: three-hinge
gyri (3HGs; GyralNet on a uniformly remeshed surface), gyral peaks, sulcal pits and sulcal fundi (Sulcal Net), with MSMSulc
registration to fsaverage. Analyses: individual landmark maps, population density,
the population zone template, 3HG communities and gyral folding-based cortical
similarity (MIND) networks.

Subpackages
-----------
io        ``surface``: read white surfaces of any format; ``landmarks``: landmark sets (TSV + JSON)
core      ``mesh``: prepare a surface for extraction; ``register``: FreeSurfer + MSMSulc registration to fsaverage
extract   ``base``: extractor interface and registry; ``hinge3``: 3HGs; ``peaks``: gyral peaks; ``pits``: sulcal pits;
          ``fundi``: sulcal fundi; ``gyralnet``: gyral skeleton (GyralNet); ``sulcalnet``: sulcal skeleton (Sulcal Net);
          ``pipeline``: end-to-end processing of one hemisphere (``cleat extract``)
analysis  ``maps``: individual maps, population density, map similarity; ``template``: population zone template;
          ``mind``: cortical similarity networks; ``community``: 3HG communities and their correspondence
cli       command-line interface
"""

__version__ = "1.0.0.dev0"
