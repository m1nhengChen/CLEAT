# Methods

This page describes the processing steps of CLEAT and the analyses built on them. References are listed in the
[README](../README.md#citation).

## Surface preparation and registration

The white surface is reduced to its largest connected component, holes in the mesh are closed, and all triangles are oriented
outwards. Vertices added to close holes are excluded from the cortex.

Each surface is registered to fsaverage. FreeSurfer spherical registration to the fsaverage folding atlas provides the initial
alignment, which is refined by MSMSulc ([Robinson et al., 2018](https://doi.org/10.1016/j.neuroimage.2017.10.037)) with the strain-based
regularisation of the HCP pipelines. Vertices are then assigned to fsaverage through the standard fs_LR–fsaverage correspondence. The
cortex mask is the cortex of the fsaverage Destrieux atlas, carried back to the individual surface.

## 3HG extraction

Surfaces are remeshed to a uniform edge length of 0.89 mm, so that every step of the extraction operates at the same physical scale
whatever the resolution of the input mesh. Mean curvature and sulcal depth are recomputed on the remeshed surface.

The gyral skeleton is extracted with [GyralNet](https://doi.org/10.1016/j.media.2017.07.001), including the improvements of
[Cao et al. (2026)](https://doi.org/10.1109/ISBI61048.2026.11515619) and [Chen et al. (2026)](https://doi.org/10.1162/IMAG.a.1322). The
gyral region is defined by the sign of sulcal depth and corrected with curvature, thinned in order of curvature, and traced into a
tree, after which missing convex gyri are recovered and adjacent junctions rewired. 3HGs are the skeleton vertices at which three or
more branches meet. Skeleton and 3HGs are mapped back to the input surface.

## Gyral peaks

A gyral peak is a vertex on convex cortex at which the gyral height, the negative sulcal depth, is maximal within a geodesic radius of
8 mm ([Zhang et al., 2023](https://doi.org/10.1093/cercor/bhac537)). This radius corresponds to the 4-ring neighbourhood of the original
method on the HCP 32k_fs_LR mesh. Peaks are detected on the same remeshed surface as the 3HGs.

## Sulcal pits

Sulcal pits are the deepest points of the sulcal basins ([Im et al., 2010](https://doi.org/10.1093/cercor/bhp127);
[Auzias et al., 2015](https://doi.org/10.1016/j.neuroimage.2015.02.008)). CLEAT follows the BrainVISA implementation of Auzias et al.
step by step. Depth is measured by the depth potential function ([Boucher et al., 2009](https://doi.org/10.1016/j.media.2008.09.001)),
computed with α = 0.03 from the finite-element mean curvature of the remeshed white surface. The cortex is segmented by a watershed of
this depth map, flooded from the deepest vertex. When two basins meet, the shallower is merged into the deeper if the ridge between them
is less than 1.5 above the shallower pit and the two pits are less than 20 mm apart along the surface (exact geodesic distance). Basins
smaller than 50 mm² are then merged into the touching basin with which they share the longest border. The distance threshold is scaled by
the Fiedler length of each hemisphere and the area threshold by its surface area, relative to the group averages of the BrainVISA
implementation. Each remaining basin gives one pit. On the same surface, CLEAT and BrainVISA give the same pits. Pits are detected on the
same remeshed surface as the 3HGs.

## Sulcal fundi

Sulcal fundi are extracted with Sulcal Net, the sulcal part of Gyral-Sulcal-Net
([Cao et al., 2026](https://doi.org/10.1109/ISBI61048.2026.11515619)): GyralNet applied to the curvature and sulcal depth with their
signs reversed, so that the sulcal regions are thinned, guided by curvature, into a skeleton one vertex wide that runs along the fundi.
Junctions of the skeleton closer than three edges are resolved as in GyralNet. CLEAT runs the published code with its default parameters
on the same remeshed surface, curvature, sulcal depth and cortex mask as the 3HGs. The output is the set of skeleton vertices, with the
number of skeleton edges at each (three or more at sulcal junctions), and the edges between them.

## Landmark maps and density

An individual landmark map can be computed in two ways. The Gaussian map sums a geodesic Gaussian kernel (σ = 2 mm) centred on each
landmark of the fsaverage white surface and describes where the landmarks lie. The geodesic map
([Chen et al., 2026](https://doi.org/10.1109/ISBI61048.2026.11515351)) gives, at each vertex, the mean geodesic distance to all landmarks
of the hemisphere and describes their configuration as a whole. Maps of the same kind are compared by their spatial correlation.

The population density is the mean of the Gaussian maps of a group, normalised to the expected number of landmarks per mm² per
participant.

## Population template

The template divides the gyral crown of fsaverage into zones, each centred on a density maximum of the population. Seeds are placed at
local maxima of the density that exceed 5% of its maximum and lie at least 10 mm apart. The crown is partitioned into geodesic Voronoi
zones around the seeds, and five Lloyd iterations move each seed to the geodesic medoid of the landmarks in its zone. An individual's
landmarks are assigned to the zone of their fsaverage vertex.

The released template, `hcpya`, was built from the 3HGs of 1027 HCP Young Adult participants and has 142 zones in the left
hemisphere and 141 in the right.

## 3HG communities

Following [Chen et al. (2026)](https://doi.org/10.1016/j.neuroimage.2026.122037), the 3HGs of a hemisphere form a graph in which two 3HGs
are adjacent when the gyral skeleton joins them without passing through another 3HG. Each 3HG is described by its region in a cortical
atlas, optionally together with a fibre trace-map descriptor of the white matter beneath it. A two-layer graph convolutional network
is trained on each graph to assign the 3HGs to 48 communities. Its objective combines graph modularity with terms that favour compact,
connected communities and similar embeddings for 3HGs in adjacent atlas regions. A final refinement ensures that every community is a
connected subgraph.

Communities are put in correspondence across participants by matching each participant to a template participant. The matching cost
of two communities combines the spherical Chamfer distance between their 3HGs with the optimal-transport distance between the
curvature, sulcal depth, surface area and thickness of the surrounding cortex, and the Hungarian algorithm gives a one-to-one mapping.

## Gyral folding-based cortical similarity networks

In these networks ([Chen et al., 2026](https://doi.org/10.1162/IMAG.a.1322)), each 3HG of a participant is a node, represented by the
cortex within five mesh edges of it. Vertices are described by morphometric features such as curvature, sulcal depth, thickness,
surface area and grey-matter volume, standardised across both hemispheres. The similarity of two nodes is computed from the symmetric
Kullback–Leibler divergence between their feature distributions, estimated by nearest neighbours as in
[MIND](https://doi.org/10.1038/s41593-023-01376-7).
