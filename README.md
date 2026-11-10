# GLEAT — Gyral Landmark Extraction and Analysis Toolbox

[![Docker](https://img.shields.io/badge/docker-gleat-brightgreen.svg?logo=docker&style=flat)](https://hub.docker.com/r/cmh970938523/gleat/tags)
[![Docker Pulls](https://img.shields.io/docker/pulls/cmh970938523/gleat.svg)](https://hub.docker.com/r/cmh970938523/gleat)
[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**GLEAT is a toolbox for extracting three-hinge gyral (3HG) landmarks from the white surface of any cortical reconstruction package and
analysing them at the individual and population level.**

A 3HG is a point where three gyral crests meet. 3HGs are small, consistent landmarks of cortical folding. GLEAT recomputes everything the
extraction needs from the surface geometry: mesh resolution, curvature, sulcal depth, cortex mask and correspondence. Surfaces from
FreeSurfer, FastSurfer, HCP Pipelines, fMRIPrep, CIVET, BrainSuite or any triangle mesh are therefore processed in the same way.

* **Extraction**: gyral skeleton and 3HGs with GyralNet, on the surface remeshed to a uniform 0.89 mm.
* **Correspondence**: registration to fsaverage. FreeSurfer spherical registration initialises it, then MSMSulc refines it (MSM HOCR,
  strain-based).
* **Maps**: individual 3HG maps, population 3HG density and the spatial similarity of maps.
* **Template**: a released 3HG population template built from 1027 HCP Young Adult participants. You can assign 3HGs to it or build your
  own.
* **Networks**: 3HG morphometric similarity networks (MIND).

**Contents**
[Installation](#installation) ·
[Quick start](#quick-start) ·
[Commands](#commands) ·
[Inputs](#inputs) ·
[Outputs](#outputs) ·
[Methods](#methods) ·
[Requirements and runtime](#requirements-and-runtime) ·
[Intended use](#intended-use) ·
[Reproducibility](#reproducibility) ·
[Troubleshooting](#troubleshooting) ·
[Citation](#citation) ·
[License](#license)

## Installation

### Docker (recommended)

The image contains GLEAT and every external program it needs: the FreeSurfer 7.4.1 programs used, Connectome Workbench 2.1.0 and
MSM HOCR v3. FreeSurfer needs a free license file. [Register here](https://surfer.nmr.mgh.harvard.edu/registration.html); the image
contains no license key.

```bash
docker pull cmh970938523/gleat:1.0.0
```

### Apptainer / Singularity

The Docker image can be run with Apptainer. Our tests did not cover this.

```bash
apptainer run --cleanenv \
  -B /path/to/freesurfer/license.txt:/license.txt \
  -B /path/to/subject:/data \
  docker://cmh970938523/gleat:1.0.0 run --surf /data/surf/lh.white --hemi lh --out /data/gleat
```

### From source

You need Python ≥ 3.8 and the external programs on your system:

* FreeSurfer 7.x, set through `FREESURFER_HOME` and `FS_LICENSE`
* Connectome Workbench `wb_command`
* MSM HOCR v3 `msm`

```bash
git clone https://github.com/m1nhengChen/GLEAT.git && cd GLEAT
pip install .
export FREESURFER_HOME=/path/to/freesurfer FS_LICENSE=$FREESURFER_HOME/license.txt
export WB_COMMAND=/path/to/wb_command MSM_BIN=/path/to/msm
gleat check            # every line should read "ok"
```

Workbench and MSM are needed only for registration. `gleat run --no-register` needs FreeSurfer alone. `map`, `density`, `similarity`
and `template build` read the fsaverage subject, found through `FREESURFER_HOME` or `FSAVERAGE_DIR`. `mind` needs no external program.

## Quick start

Extract the 3HGs of both hemispheres of a FreeSurfer subject:

```bash
for h in lh rh; do
  docker run --rm --user $(id -u):$(id -g) \
    -v /path/to/freesurfer/license.txt:/license.txt:ro \
    -v /path/to/subjects/sub-01:/data \
    cmh970938523/gleat:1.0.0 run --surf /data/surf/$h.white --hemi $h --out /data/gleat
done
```

`--user` makes the output files yours. All commands run the same way: replace `run ...` with `mind ...`, `check`, `<command> --help`, and so
on. Without Docker, the same commands start with `gleat`, for example `gleat run --surf sub-01/surf/lh.white --hemi lh --out sub-01/gleat`.

Population analyses use the fsaverage 3HGs of many participants (one acquisition per participant):

```bash
ls subjects/*/gleat/lh.3hg.fsaverage.txt > lh_list.txt
gleat density  --ids-list lh_list.txt --hemi lh --out lh_density.shape.gii
gleat similarity --ids sub-01/gleat/lh.3hg.fsaverage.txt sub-02/gleat/lh.3hg.fsaverage.txt --hemi lh
gleat template build  --ids-list lh_list.txt --hemi lh --out my_template_lh.npz
gleat template assign --ids sub-01/gleat/lh.3hg.fsaverage.txt --hemi lh --template hcpya --out sub-01_lh_zones.tsv
```

## Commands

| Command | Description |
|---|---|
| `gleat run` | 3HGs of one hemisphere. Writes native and fsaverage 3HGs, the gyral skeleton, the individual 3HG map, zones in the released template and a QC report |
| `gleat map` | individual 3HG map on fsaverage from a list of fsaverage 3HGs |
| `gleat density` | population 3HG density (3HGs per mm² per participant) |
| `gleat similarity` | spatial similarity (Pearson r) of the 3HG maps of two 3HG sets |
| `gleat template build` | builds a 3HG zone template from a population |
| `gleat template assign` | assigns a participant's 3HGs to the zones of a template (`hcpya` or your own) |
| `gleat mind` | 3HG morphometric similarity network (MIND) |
| `gleat check` | checks that FreeSurfer, `wb_command`, `msm` and the FreeSurfer license are usable |

Options of `gleat run`:

| Option | Effect |
|---|---|
| `--format {auto,freesurfer,gifti,dfs,mni_obj,mesh}` | input format (default: detected) |
| `--xfm FILE` | CIVET only: `t1_tal.xfm`, maps the surface back to native space |
| `--no-register` | native 3HGs only, in a few minutes. Give the cortex with `--cortex`; otherwise the medial wall gives spurious branches |
| `--cortex FILE` | cortex on the input vertices (`.label`, `.annot`, or a 0/1 mask). Overrides the registered cortex mask |
| `--no-maps` | skip the 3HG map and the template zones |
| `--template NAME_OR_NPZ` | template for zone assignment (default `hcpya`) |
| `--keep` | keep intermediate files in `<out>/<hemi>.work/` |

## Inputs

GLEAT needs the **white** (grey/white boundary) surface of one hemisphere, in millimetres, in a right-handed (non-mirrored) frame.
The curvature thresholds of GyralNet are defined on the white surface, so do not use the pial or mid-thickness surface.

| Package | File | Notes |
|---|---|---|
| FreeSurfer / FastSurfer | `surf/lh.white` | |
| HCP Pipelines | `T1w/Native/<sub>.L.white.native.surf.gii` | any GIFTI surface |
| fMRIPrep | `anat/*_hemi-L_white.surf.gii` | |
| CIVET | `surfaces/*_white_surface_left_*.obj` | add `--xfm transforms/linear/*_t1_tal.xfm` |
| BrainSuite | `*.left.inner.cortex.dfs` | open hemispheres are closed automatically |
| other (iBEAT, CAT12 export, ...) | `.vtk`, `.vtp`, `.ply`, `.stl`, Wavefront `.obj` | |

## Outputs

`gleat run --out DIR` writes, per hemisphere:

| File | Content |
|---|---|
| `lh.3hg.native.tsv` | 3HGs on the native surface: vertex, x, y, z (input coordinates) |
| `lh.3hg.fsaverage.txt` | 3HGs as fsaverage (ico7, 163 842 vertices) vertex indices |
| `lh.white.prepared.vtk` | mesh used, with point data `cortex`, `sulc`, `curv`, `fsaverage_vertex` |
| `lh.skeleton.vtk` | gyral skeleton (lines) |
| `lh.3hg_map.shape.gii` | individual 3HG map on fsaverage |
| `lh.zones.tsv` | template zone of each 3HG (−1: none within reach) |
| `lh.zone_counts.tsv` | 3HG count per zone, with the zone's seed and population presence |
| `lh.report.json` | preparation, registration QC, counts, parameters, software version, runtime |

`gleat mind --out PREFIX` writes `PREFIX_mind.txt` and `PREFIX_mind_nodes.tsv`:

* `PREFIX_mind.txt` is a symmetric similarity matrix with unit diagonal, left-hemisphere nodes first.
* `PREFIX_mind_nodes.tsv` lists each node's name, hemisphere, seed vertex and number of vertices.

## Methods

**Preparation.** The surface is reduced to its largest connected component. Holes are closed (for example, BrainSuite hemispheres are
open along the midline); added vertices are never treated as cortex. Triangles are oriented outwards.

**Registration** (skipped with `--no-register`):

1. As in `recon-all`: smoothed white surface, inflation and sulcal depth, curvature, sphere, then `mris_register` to the fsaverage folding
   atlas.
2. MSMSulc as in the HCP pipelines: rotation to fs_LR, then MSM HOCR (strain-based regularisation, configuration
   `MSMSulcStrainFinalconf`) to the HCP reference sulcal depth.
3. Each vertex is assigned the nearest fsaverage vertex through the standard fs_LR–fsaverage correspondence.

The cortex mask is the fsaverage Destrieux cortex carried back to the native surface.

**Extraction.** The surface is remeshed to a uniform 0.89 mm edge length (`mris_remesh`), so that every neighbourhood-based step acts at
the same physical scale whatever the input resolution. Mean curvature (`mris_curvature -a 10`) and sulcal depth (`mris_inflate`) are
recomputed. GyralNet then runs at its published default parameters:

1. The gyral region is defined by the sign of sulcal depth and refined by curvature.
2. The gyral region is eroded in order of curvature, and the eroded region is traced into a tree.
3. Missing convex gyri are recovered and adjacent junctions rewired.

3HGs are skeleton vertices joining three or more branches. They are mapped back to the input vertices.

**Individual 3HG map** (`map`; Chen et al., ISBI 2026). D(v) = Σ_h exp(−g(v,h)²/2σ²) over the participant's 3HGs h:

* g is the geodesic distance on the fsaverage white surface, and σ = 2 mm (truncated at 4σ).
* D ≈ 1 at an isolated 3HG.
* Non-cortical vertices are NaN.

Two maps are compared by their Pearson correlation (`similarity`).

**Population density** (`density`). G(v) = (1/N) Σ_i D_i(v) / (2πσ²), the expected number of 3HGs per mm² per participant.

**Population template** (`template build`). For each hemisphere:

1. Compute the density, with σ = 2 mm truncated at 3σ.
2. Define the domain: the gyral crown, i.e. fsaverage sulcal depth < 0, dilated by 2 mm.
3. Place seeds at density maxima of at least 5% of the maximum and at least 10 mm apart (geodesic).
4. Divide the domain into geodesic Voronoi zones around the seeds.
5. Run 5 Lloyd iterations: each seed moves to the count-weighted geodesic medoid of the 3HGs in its zone.

`template assign` gives each 3HG the zone of its fsaverage vertex if it lies within 4 mm of the crown domain. A zone may receive zero, one
or several 3HGs. The released template `hcpya` has 142 (left) and 141 (right) zones, built from 1027 HCP Young Adult participants; the 44
HCP Retest participants were excluded.

**3HG MIND** (`mind`; Chen et al., *Imaging Neuroscience* 2026). Morphometric INverse Divergence (Sebenius et al., 2023) with 3HGs as nodes:

* Each 3HG is represented by the vertices within 5 mesh edges (or `--radius` mm). Each vertex is described by its features (for example
  `curv sulc thickness volume area`), z-scored over both hemispheres. Vertices where a feature is exactly 0 are dropped.
* Similarity = 1/(1 + KL(a‖b) + KL(b‖a)), with KL estimated by k-nearest neighbours. Nodes with fewer than 10 valid vertices are dropped.
* `--kde` resamples each node from a Gaussian kernel density estimate (seeded, reproducible).
* For FreeSurfer subjects, features named `thickness`, `area`, ... are read from `surf/?h.<name>`. Any other per-vertex file is given as
  `--feature name=LH_FILE,RH_FILE`. 3HGs from `gleat run` are matched to the surface by coordinates.

## Requirements and runtime

| | |
|---|---|
| Platform | Linux x86-64, or any system that runs Docker (the image is `linux/amd64`) |
| Image size | 1.5 GB |
| Runtime per hemisphere | 30–70 min on one core, mostly registration (FreeSurfer 31 min, CIVET 39 min, BrainSuite 69 min in our tests; BrainSuite and CIVET meshes are denser) |
| `--no-register` | a few minutes |
| Parallelism | single-threaded (`OMP_NUM_THREADS=1`); process hemispheres and participants in parallel |

## Intended use

GLEAT is research software. It is not a medical device and must not be used for clinical decisions.

* Check the registration of each hemisphere. `lh.report.json` reports `sulc_r_vs_fsaverage`, the correlation of the registered sulcal
  depth with that of fsaverage; it is typically 0.65–0.80. A low value usually means a wrong hemisphere label, wrong units or a mirrored
  surface, and the run prints a warning.
* Inspect `lh.skeleton.vtk` and the 3HGs on `lh.white.prepared.vtk` (for example in ParaView) for surfaces with reconstruction errors.
* Compare 3HG maps or densities only between participants registered the same way.

## Reproducibility

GLEAT is deterministic: identical input gives identical 3HGs. The study's fsaverage 3HGs were produced with this code:

* HCP-YA, Kirby21 and OASIS-1;
* the FreeSurfer / CIVET / BrainSuite comparison.

`tests/test_reproduce.py` re-extracts one participant from the three reconstructions and checks that the 3HGs are identical to the study's,
both locally and in the Docker image:

```bash
python tests/test_reproduce.py OUTDIR [--docker cmh970938523/gleat:1.0.0]
```

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `gleat check` reports `MISSING / does not start` | program not found, or a shared library is missing (e.g. `libopenblas` for `msm`); set `LD_LIBRARY_PATH` or use Docker |
| `FreeSurfer license ... MISSING` | mount the license at `/license.txt` (Docker) or set `FS_LICENSE` |
| `KeyError: getpwuid` with `--user` in a custom image | set `USER` and `HOME` in the image, as the released image does |
| low `sulc_r_vs_fsaverage`, warning in the log | `--hemi` does not match the surface, the surface is mirrored, or it is not in mm |
| CIVET surface registers poorly | add `--xfm` so that the surface is in native space |
| many 3HGs along the medial wall with `--no-register` | give a cortex mask with `--cortex` |

## Citation

The paper describing GLEAT is in preparation; until it is published, please cite this repository and its Docker image
(`cmh970938523/gleat:1.0.0`). Please also cite the methods GLEAT builds on:

* **3HG definition**: Li K, Guo L, Li G, Nie J, Faraco C, Cui G, Zhao Q, Miller LS, Liu T. Gyral folding pattern analysis via surface
  profiling. *NeuroImage* 52(4):1202–1214, 2010.
* **GyralNet**: Chen H, Li Y, Ge F, Li G, Shen D, Liu T. Gyral net: a new representation of cortical folding organization.
  *Medical Image Analysis* 42:14–25, 2017.
* **MSM**:
  * Robinson EC, Jbabdi S, Glasser MF, et al. MSM: a new flexible framework for multimodal surface matching. *NeuroImage* 100:414–426, 2014.
  * Robinson EC, Garcia K, Glasser MF, et al. Multimodal surface matching with higher-order smoothness constraints. *NeuroImage*
    167:453–465, 2018.
* **FreeSurfer**: Fischl B. FreeSurfer. *NeuroImage* 62(2):774–781, 2012.
* **HCP Pipelines / Workbench**: Glasser MF, Sotiropoulos SN, Wilson JA, et al. The minimal preprocessing pipelines for the Human Connectome
  Project. *NeuroImage* 80:105–124, 2013.
* **Individual 3HG maps** (`map`, `similarity`, `density`): Chen M, et al. Folding-fiducial geodesic representation for morphometric
  similarity networks in neurodegenerative disease characterization. *2026 IEEE 23rd International Symposium on Biomedical Imaging
  (ISBI)*. IEEE, 2026.
* **3HG morphometric similarity networks**, if you use `gleat mind`: Chen M, Cao C, Chen T, Alhamad D, Liu T, Su L, Zhu D. Fine-scale
  individualized gyral folding-based cortical similarity networks reveal distinct organizational patterns in Alzheimer's disease and Lewy
  body dementia. *Imaging Neuroscience* 4:IMAG.a.1322, 2026. https://doi.org/10.1162/IMAG.a.1322
* **MIND method**, if you use `gleat mind`: Sebenius I, Seidlitz J, Warrier V, et al. Robust estimation of cortical similarity networks
  from brain MRI. *Nature Neuroscience* 26:1461–1471, 2023.
* **HCP data**, if you use the released template `hcpya`: see the acknowledgement under [License](#license).

## License

The GLEAT code is released under the **MIT License** (see [`LICENSE`](LICENSE)). `gleat/gyralnet.py` is an adapted version of the GyralNet
implementation (Chen et al., 2017) and remains attributed to its original authors.

The MIT License does not cover the third-party software and data. They keep their own licences, listed with their texts in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md):

| Component | Where | Licence |
|---|---|---|
| FreeSurfer 7.4.1 (six programs, fsaverage files) | Docker image | FreeSurfer Software License Agreement; research use, not for clinical use; no license key included; no endorsement by MGH |
| Connectome Workbench 2.1.0 (`wb_command`) | Docker image | GPLv2+; source: https://github.com/Washington-University/workbench/tree/v2.1.0 |
| MSM HOCR v3 (`msm`) | Docker image | **non-commercial research use only** (MSM, FastPD and ELC/HOCR licences; built from FSL 6) |
| HCP Pipelines resources (fs_LR spheres, reference sulcal depth, MSMSulc configuration) | `gleat/resources/` | HCP Pipelines licence (BSD-3-Clause style), in `gleat/resources/LICENSE.HCPpipelines.md` |
| Released template `hcpya` | `gleat/resources/` | WU-Minn HCP Open Access Data Use Terms |

**Because of MSM, the Docker image is for non-commercial research use only.** `gleat run --no-register` does not use MSM.

The released template was derived from HCP data:

> Data were provided by the Human Connectome Project, WU-Minn Consortium (Principal Investigators: David Van Essen and Kamil Ugurbil;
> 1U54MH091657) funded by the 16 NIH Institutes and Centers that support the NIH Blueprint for Neuroscience Research; and by the McDonnell
> Center for Systems Neuroscience at Washington University.
