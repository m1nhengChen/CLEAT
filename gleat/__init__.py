"""GLEAT - Gyral Landmark Extraction and Analysis Toolbox.

Three-hinge gyral (3HG) landmarks from the white surface of any reconstruction
package (GyralNet on a uniformly remeshed surface, MSMSulc registration to
fsaverage), individual 3HG maps, population density, the 3HG population
template, 3HG communities, gyral folding-based cortical similarity networks and gyral
peaks.

Modules
-------
surface   read and prepare white surfaces of any format
register  FreeSurfer + MSMSulc registration to fsaverage
gyralnet  gyral skeleton and 3HG extraction (GyralNet)
pipeline  end-to-end processing of one hemisphere (``gleat run``)
maps      individual 3HG maps, population density, map similarity
template  3HG population template: build, load and assign
mind      gyral folding-based cortical similarity networks
community 3HG communities and their cross-subject correspondence
peaks     gyral peaks
cli       command-line interface
"""

__version__ = "1.0.0"
