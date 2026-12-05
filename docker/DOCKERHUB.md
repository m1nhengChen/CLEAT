# CLEAT — Cortical Landmark Extraction and Analysis Toolbox

Cortical landmarks, namely three-hinge gyri (**3HGs**, the junctions where three gyral crests meet), gyral peaks, sulcal pits and sulcal fundi, from the
white surface of **any** cortical reconstruction package (FreeSurfer, FastSurfer, HCP Pipelines, fMRIPrep, CIVET, BrainSuite, or any VTK/PLY/OBJ/GIFTI mesh). All
GyralNet inputs are recomputed from the surface geometry, so the result does not depend on the software that produced the surface.

* **Extraction:** GyralNet runs on the surface after remeshing to a uniform 0.89 mm.
* **Registration to fsaverage:** a FreeSurfer spherical initialisation, then MSMSulc (MSM HOCR, strain-based).
* **Analysis:** individual 3HG maps, population 3HG density, the HCP-YA 3HG population template (1027 participants), and 3HG
  gyral folding-based cortical similarity networks.

Tested: for the same participant, this image reproduces exactly the published 3HGs from FreeSurfer, CIVET and BrainSuite reconstructions.

Source code: https://github.com/m1nhengChen/CLEAT

## Quick start

You need a free FreeSurfer license file (https://surfer.nmr.mgh.harvard.edu/registration.html). The image contains no license key.

```bash
docker pull cmh970938523/cleat:1.0.0

docker run --rm --user $(id -u):$(id -g) \
  -v /path/to/freesurfer/license.txt:/license.txt:ro \
  -v /path/to/subject:/data \
  cmh970938523/cleat:1.0.0 extract --surf /data/surf/lh.white --hemi lh --out /data/cleat --type 3hg peak pit fundus
```

Registration takes most of the time: one hemisphere needs about 30–60 min on one core. With `--no-register` the run gives native landmarks
only and takes a few minutes.

## Commands

| Command | What it does |
|---|---|
| `extract` | landmarks of one hemisphere (`--type 3hg peak pit fundus`): native and fsaverage landmarks, gyral skeleton, 3HG map, template zones, QC report |
| `map` | individual 3HG map on fsaverage (geodesic Gaussian, σ = 2 mm) |
| `density` | population 3HG density (3HGs per mm² per participant) |
| `similarity` | spatial similarity (Pearson r) of two 3HG maps |
| `template build` / `template assign` | build a 3HG zone template / assign a participant's 3HGs to the zones of a template (released: `hcpya`) |
| `mind` | gyral folding-based cortical similarity network from per-vertex features such as curv, sulc, thickness, volume and area |
| `check` | check that FreeSurfer, wb_command, msm and the license are usable |

Run `docker run --rm cmh970938523/cleat:1.0.0 <command> --help` for the options of each command.

## Inputs

You need the **white** (grey/white boundary) surface of one hemisphere, in millimetres:

| Package | File |
|---|---|
| FreeSurfer / FastSurfer | `surf/lh.white` |
| HCP Pipelines | `T1w/Native/<sub>.L.white.native.surf.gii` |
| fMRIPrep | `anat/*_hemi-L_white.surf.gii` |
| CIVET | `surfaces/*_white_surface_left_*.obj`, add `--xfm transforms/linear/*_t1_tal.xfm` |
| BrainSuite | `*.left.inner.cortex.dfs` |
| other | `.vtk`, `.vtp`, `.ply`, `.stl`, `.obj` |

## Main outputs

| File | Content |
|---|---|
| `lh.3hg.tsv`, `lh.peak.tsv`, `lh.pit.tsv`, `lh.fundus.tsv` | landmarks: vertex, x, y, z on the native surface and fsaverage (ico7) vertex |
| `lh.fundus.edges.tsv` | edges of the sulcal fundi (pairs of rows of `lh.fundus.tsv`) |
| `lh.3hg.json`, `lh.peak.json`, `lh.pit.json`, `lh.fundus.json` | columns, extraction method and parameters of each landmark file |
| `lh.skeleton.vtk` | gyral skeleton |
| `lh.3hg_map.shape.gii` | individual 3HG map on fsaverage |
| `lh.zones.tsv`, `lh.zone_counts.tsv` | template zone of each 3HG; count per zone |
| `lh.report.json` | preparation, registration QC (`sulc_r_vs_fsaverage`, typically 0.65–0.80), counts, parameters |

## Contents

* CLEAT 1.0.0 on Python 3.8 and Ubuntu 20.04.
* FreeSurfer 7.4.1: the six programs the pipeline uses, and fsaverage.
* Connectome Workbench 2.1.0 (`wb_command`).
* MSM HOCR v3.

## License

CLEAT's own code is released under the **MIT** license. The bundled third-party software keeps its own license:

* FreeSurfer: the FreeSurfer Software License Agreement. Research use only, not for clinical use.
* Connectome Workbench: GPLv2+.
* MSM: **non-commercial research use only**.
* HCP Pipelines resources: BSD-3-style license.
* The `hcpya` template: the WU-Minn HCP Open Access Data Use Terms.

**Because of MSM, this image is for non-commercial research use only.** The license texts are inside the image: start with
`/opt/cleat/THIRD_PARTY_NOTICES.md`.

## Citation

If you use CLEAT, please cite Chen M, Chen T, Cheng J, Dong X, Liu T, Li G, Zhu D. *Three-hinge gyri in the human cerebral cortex: test–retest reliability, individual specificity, and population-level reproducibility* (in preparation, 2026), together with:

* GyralNet: Chen et al., *Medical Image Analysis* 2017, with the improvements of Cao et al., *IEEE ISBI* 2026 (https://doi.org/10.1109/ISBI61048.2026.11515619) and Chen et al., *Imaging Neuroscience* 2026.
* The 3HG definition: Li et al., *NeuroImage* 2010.
* MSM: Robinson et al., *NeuroImage* 2014 and 2018.
* Gyral peaks (when you use `--type peak`): Zhang et al., *Cerebral Cortex* 2023 (https://doi.org/10.1093/cercor/bhac537).
* Sulcal fundi (when you use `--type fundus`): Cao et al., *IEEE ISBI* 2026 (https://doi.org/10.1109/ISBI61048.2026.11515619).
* Sulcal pits (when you use `--type pit`): Auzias et al., *NeuroImage* 2015 (https://doi.org/10.1016/j.neuroimage.2015.02.008); Im et al., *Cerebral Cortex* 2010 (https://doi.org/10.1093/cercor/bhp127); the depth potential function: Boucher et al., *Medical Image Analysis* 2009 (https://doi.org/10.1016/j.media.2008.09.001).
* FreeSurfer: Fischl, *NeuroImage* 2012.
* The HCP Pipelines: Glasser et al., *NeuroImage* 2013.
* Geodesic 3HG maps (`cleat map --method geodesic`): Chen et al., *IEEE ISBI* 2026 (https://doi.org/10.1109/ISBI61048.2026.11515351).
* Gyral folding-based cortical similarity networks (when you use `cleat mind`): Chen et al., *Imaging Neuroscience* 2026 (https://doi.org/10.1162/IMAG.a.1322); the MIND method: Sebenius et al., *Nature Neuroscience* 2023.
