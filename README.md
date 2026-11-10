<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/icon-dark.svg">
    <img src="docs/assets/icon-light.svg" alt="GLEAT logo" width="110">
  </picture>
</p>

<h1 align="center">Gyral Landmark Extraction and Analysis Toolbox (GLEAT)</h1>

<p align="center">
  <a href="https://hub.docker.com/r/cmh970938523/gleat/tags"><img src="https://img.shields.io/badge/docker-gleat-brightgreen.svg?logo=docker&style=flat" alt="Docker"></a>
  <a href="https://hub.docker.com/r/cmh970938523/gleat"><img src="https://img.shields.io/docker/pulls/cmh970938523/gleat.svg" alt="Docker pulls"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.8+-blue.svg" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#commands">Commands</a> ·
  <a href="#outputs">Outputs</a> ·
  <a href="#citation">Citation</a>
</p>

GLEAT is a Python toolbox for studying cortical folding through gyral landmarks. It identifies three-hinge gyri (3HGs), where three
gyral crests converge, and gyral peaks on an individual's white surface, and brings them into fsaverage space so that they can be
compared across people. From there, GLEAT builds individual and population 3HG maps, relates each brain to a reference template derived
from 1,027 young adults, and constructs landmark-based morphometric similarity networks. All surface features are recomputed from the
mesh itself, so results are comparable across FreeSurfer, FastSurfer, HCP Pipelines, fMRIPrep, CIVET, BrainSuite and other
reconstruction pipelines.

<p align="center">
  <img src="docs/assets/overview.png" alt="Example outputs of GLEAT" width="100%">
</p>

<table>
  <tr>
    <td width="33%" valign="top"><b>Two gyral landmarks</b><br><sub>3HGs from the gyral skeleton, and gyral peaks as local maxima of gyral height.</sub></td>
    <td width="33%" valign="top"><b>Any reconstruction</b><br><sub>FreeSurfer, FastSurfer, HCP Pipelines, fMRIPrep, CIVET, BrainSuite or a plain mesh file.</sub></td>
    <td width="33%" valign="top"><b>Common space</b><br><sub>FreeSurfer spherical registration followed by MSMSulc, as in the HCP pipelines.</sub></td>
  </tr>
  <tr>
    <td valign="top"><b>Maps and density</b><br><sub>Individual landmark maps, their similarity, and population density.</sub></td>
    <td valign="top"><b>Population template</b><br><sub>A released 3HG template from 1,027 young adults, or your own for either landmark.</sub></td>
    <td valign="top"><b>Similarity networks</b><br><sub>Morphometric similarity networks with 3HGs as nodes.</sub></td>
  </tr>
</table>

## How it works

```mermaid
flowchart LR
    A["White surface<br/><small>any package</small>"] --> B["Prepare<br/><small>component, holes, orientation</small>"]
    B --> C["Register to fsaverage<br/><small>FreeSurfer + MSMSulc</small>"]
    C --> D["Remesh to 0.89 mm<br/><small>curvature, sulcal depth</small>"]
    D --> E["3HGs<br/><small>GyralNet</small>"]
    D --> P["Gyral peaks<br/><small>with --peaks</small>"]
    E --> F["Landmark maps and density"]
    P --> F
    E --> G["Template zones"]
    P --> G
    E --> H["3HG similarity network"]
```

## Installation

### Docker

Docker is the easiest way to run GLEAT. The image includes:

- the FreeSurfer 7.4.1 programs that GLEAT calls;
- Connectome Workbench 2.1.0;
- MSM HOCR v3.

> [!NOTE]
> FreeSurfer needs a license file, which is free ([register here](https://surfer.nmr.mgh.harvard.edu/registration.html)). The image
> does not contain one. Mount yours at `/license.txt`.

```bash
docker pull cmh970938523/gleat:1.0.0
```

### Apptainer / Singularity

Apptainer and Singularity can run the same image. We have not tested this route.

```bash
apptainer run --cleanenv -B license.txt:/license.txt -B /path/to/subject:/data \
  docker://cmh970938523/gleat:1.0.0 run --surf /data/surf/lh.white --hemi lh --out /data/gleat
```

### From source

You need Python 3.8 or newer, FreeSurfer 7, `wb_command` and `msm`.

```bash
git clone https://github.com/m1nhengChen/GLEAT.git && cd GLEAT
pip install .
export FREESURFER_HOME=/path/to/freesurfer FS_LICENSE=$FREESURFER_HOME/license.txt
export WB_COMMAND=/path/to/wb_command MSM_BIN=/path/to/msm
gleat check
```

Workbench and MSM are only used for registration, so `gleat run --no-register` works with FreeSurfer alone. `gleat mind` needs no
external program.

## Quick start

### Extract landmarks

Run both hemispheres of a FreeSurfer subject. `--peaks` adds gyral peaks to the 3HGs:

```bash
for h in lh rh; do
  docker run --rm --user $(id -u):$(id -g) \
    -v /path/to/license.txt:/license.txt:ro \
    -v /path/to/subjects/sub-01:/data \
    cmh970938523/gleat:1.0.0 run --surf /data/surf/$h.white --hemi $h --out /data/gleat --peaks
done
```

Without Docker, the same run is `gleat run --surf sub-01/surf/lh.white --hemi lh --out sub-01/gleat --peaks`.

### Combine participants

Once several participants are done (one acquisition each), combine their fsaverage landmarks. The same commands take 3HGs
(`lh.3hg.fsaverage.txt`) or gyral peaks (`lh.peak.fsaverage.txt`):

```bash
ls subjects/*/gleat/lh.3hg.fsaverage.txt > lh_list.txt

gleat density --ids-list lh_list.txt --hemi lh --out lh_density.shape.gii

ls subjects/*/gleat/lh.peak.fsaverage.txt > lh_peaks.txt
gleat density --ids-list lh_peaks.txt --hemi lh --out lh_peak_density.shape.gii
gleat template build --ids-list lh_peaks.txt --hemi lh --out peak_template_lh.npz

gleat similarity --ids sub-01/gleat/lh.3hg.fsaverage.txt sub-02/gleat/lh.3hg.fsaverage.txt --hemi lh
gleat template assign --ids sub-01/gleat/lh.3hg.fsaverage.txt --hemi lh --template hcpya --out sub-01_lh_zones.tsv
```

### Build a similarity network

Build a 3HG similarity network for a FreeSurfer subject from its thickness, area and volume files:

```bash
gleat mind --surf sub-01/surf/lh.white sub-01/surf/rh.white \
           --3hg sub-01/gleat/lh.3hg.native.tsv sub-01/gleat/rh.3hg.native.tsv \
           --feature curv sulc thickness volume area --out sub-01/gleat/sub-01
```

## Commands

| Command | What it does |
|---|---|
| `gleat run` | Extracts the 3HGs of one hemisphere, and the gyral peaks with `--peaks`, and writes everything listed under [Outputs](#outputs) |
| `gleat map` | Builds an individual landmark map on fsaverage |
| `gleat density` | Computes the population landmark density, in landmarks per mm² per participant |
| `gleat similarity` | Computes the Pearson correlation between two landmark maps |
| `gleat template build` | Builds a zone template from a population |
| `gleat template assign` | Puts a participant's landmarks into the zones of a template |
| `gleat mind` | Builds a 3HG morphometric similarity network (MIND) |
| `gleat check` | Tests that FreeSurfer, `wb_command`, `msm` and the license can be used |

Every command has `--help`.

<details>
<summary><b>Options of <code>gleat run</code></b></summary>

| Option | Meaning |
|---|---|
| `--format` | Input format: `auto` (default), `freesurfer`, `gifti`, `dfs`, `mni_obj` or `mesh` |
| `--xfm FILE` | CIVET only. The `t1_tal.xfm` that takes the surface back to native space |
| `--no-register` | Native 3HGs only, in a few minutes. Pass `--cortex` too, or the medial wall will produce false branches |
| `--cortex FILE` | Cortex on the input vertices: a `.label`, an `.annot`, or a 0/1 mask |
| `--no-maps` | Skip the 3HG map and the template zones |
| `--template` | Template used for the zones. `hcpya` (default) or your own `.npz` |
| `--peaks` | Also extract gyral peaks |
| `--peak-radius` | Neighbourhood radius of the peak search in mm (default 8) |
| `--keep` | Keep the intermediate files in `<out>/<hemi>.work/` |

</details>

## Inputs

Give GLEAT the white (grey/white boundary) surface of one hemisphere. It must be in millimetres and must not be mirrored.

Do not use the pial or mid-thickness surface: GyralNet's curvature thresholds were set on the white surface.

| Package | File |
|---|---|
| FreeSurfer, FastSurfer | `surf/lh.white` |
| HCP Pipelines | `T1w/Native/<sub>.L.white.native.surf.gii` |
| fMRIPrep | `anat/*_hemi-L_white.surf.gii` |
| CIVET | `surfaces/*_white_surface_left_*.obj`, plus `--xfm transforms/linear/*_t1_tal.xfm` |
| BrainSuite | `*.left.inner.cortex.dfs` (the open midline is closed automatically) |
| Anything else | `.vtk`, `.vtp`, `.ply`, `.stl` or Wavefront `.obj` |

## Outputs

`gleat run --out DIR` writes these files for each hemisphere:

| File | Content |
|---|---|
| `lh.3hg.native.tsv` | 3HGs on the native surface: vertex index and x, y, z |
| `lh.3hg.fsaverage.txt` | 3HGs as fsaverage vertex indices |
| `lh.white.prepared.vtk` | The mesh that was used, with `cortex`, `sulc`, `curv` and `fsaverage_vertex` |
| `lh.skeleton.vtk` | Gyral skeleton |
| `lh.3hg_map.shape.gii` | Individual 3HG map on fsaverage |
| `lh.zones.tsv` | Template zone of each 3HG (−1 if it is outside every zone) |
| `lh.zone_counts.tsv` | Number of 3HGs in each zone |
| `lh.peak.native.tsv`, `lh.peak.fsaverage.txt` | Gyral peaks, as for the 3HGs (only with `--peaks`) |
| `lh.report.json` | Mesh checks, registration quality, counts, parameters and run time |

`gleat mind --out PREFIX` writes two files:

- `PREFIX_mind.txt`: the similarity matrix;
- `PREFIX_mind_nodes.tsv`: a table of the matrix's nodes.

## Method

<details>
<summary><b>Preparation and registration</b></summary>

GLEAT first prepares the surface:

- it keeps the largest connected piece;
- it closes holes;
- it turns all triangles outwards.

Vertices added to close a hole are never treated as cortex.

Registration follows FreeSurfer and the HCP pipelines:

1. The surface is smoothed, inflated and mapped to a sphere. `mris_register` aligns it to the fsaverage folding atlas.
2. MSMSulc (MSM HOCR, strain-based, configuration `MSMSulcStrainFinalconf`) aligns its sulcal depth to the HCP reference on fs_LR.
3. Each vertex takes the nearest fsaverage vertex, using the standard fs_LR-to-fsaverage correspondence.

The cortex mask is the fsaverage Destrieux cortex, brought back to the participant through this registration.

</details>

<details>
<summary><b>Landmark extraction: 3HGs</b></summary>

The surface is first remeshed to an even 0.89 mm edge length with `mris_remesh`. This gives every GyralNet neighbourhood the same
physical size, whatever the input resolution. Mean curvature (`mris_curvature -a 10`) and sulcal depth (`mris_inflate`) are then
recomputed on the new mesh.

GyralNet runs with its published defaults:

1. It marks the gyral region by the sign of sulcal depth and corrects it with curvature.
2. It thins the gyral region in order of curvature.
3. It traces the thinned region into a tree.
4. It recovers missing convex gyri and rewires neighbouring junctions.

A 3HG is a skeleton vertex where three or more branches meet. Results are mapped back to the input vertices.

</details>

<details>
<summary><b>Landmark maps, density and template</b></summary>

These steps take any list of fsaverage landmarks, 3HGs or gyral peaks. They are written below for 3HGs.

**Individual 3HG map.** D(v) = Σ exp(−g(v,h)² / 2σ²) is summed over the participant's 3HGs h.

- g is the geodesic distance on the fsaverage white surface.
- σ = 2 mm, and the kernel is cut at 4σ.

D is about 1 at an isolated 3HG and NaN outside cortex. Two maps are compared with a Pearson correlation.

**Population density.** G(v) = (1/N) Σ D_i(v) / (2πσ²), the expected number of 3HGs per mm² per participant.

**Template.** A template is built for each hemisphere:

1. Seeds are placed at density peaks on the gyral crown, which is the region with fsaverage sulcal depth below 0, widened by 2 mm. A
   peak becomes a seed if it reaches 5% of the highest density and lies at least 10 mm from the other seeds.
2. The crown is split into geodesic Voronoi zones around the seeds.
3. Five Lloyd iterations move each seed to the count-weighted geodesic medoid of the 3HGs in its zone.

**Assignment.** When a participant is assigned to a template, each 3HG takes the zone of its fsaverage vertex, if that vertex is within
4 mm of the crown. A zone can receive no 3HG, one, or several.

**Released template.** `hcpya` is a 3HG template with 142 left and 141 right zones. It was built from 1027 HCP Young Adult participants; the 44 HCP Retest
participants were left out.

</details>

<details>
<summary><b>Landmark extraction: gyral peaks</b></summary>

A gyral peak is a vertex on convex cortex whose gyral height (minus the sulcal depth) is the largest within 8 mm along the surface.
This is the definition of Zhang et al. (2023). Their code searches a 4-ring neighbourhood on the HCP 32k_fs_LR mesh, where vertices are
about 2 mm apart. GLEAT uses a radius in millimetres instead, because a ring count covers less cortex on a denser mesh. On one
participant, a 4-ring search found 441, 621 and 927 peaks on the FreeSurfer, CIVET and BrainSuite surfaces.

The search runs on the same 0.89 mm mesh as GyralNet, with the same curvature and sulcal depth. The peaks are then moved to the nearest
input vertex. Running the search on the input mesh would count some peaks several times: the sulcal depth comes from the coarser
mesh, so neighbouring input vertices can share exactly the same value.

Group maps and templates of gyral peaks use the same commands as for 3HGs. Give `gleat density` or `gleat template build` a list of
`lh.peak.fsaverage.txt` files.

</details>

<details>
<summary><b>3HG MIND networks</b></summary>

**Nodes.** Each 3HG becomes a node made of the surface vertices within 5 mesh edges (or within `--radius` mm).

**Features.** Every vertex is described by its features, for example curvature, sulcal depth, thickness, volume and area. Features are
z-scored across both hemispheres.

**Exclusions.** Vertices where a feature is exactly 0 are dropped. Nodes left with fewer than 10 vertices are dropped too.

**Similarity.** The similarity of two nodes is 1 / (1 + KL(a‖b) + KL(b‖a)). As in MIND, the KL divergence is estimated by nearest
neighbours.

**Resampling.** `--kde` first resamples every node from a kernel density estimate, with a fixed seed.

**Feature files.** For a FreeSurfer subject, a feature called `thickness` is read from `surf/lh.thickness`, and so on. Pass other
per-vertex files as `--feature name=LH_FILE,RH_FILE`.

</details>

## Run time

One hemisphere takes 30 to 70 minutes on a single core, almost all of it in registration. In our tests:

| Surface | Time |
|---|---|
| FreeSurfer | 31 minutes |
| CIVET | 39 minutes (denser mesh) |
| BrainSuite | 69 minutes (denser mesh) |

With `--no-register`, a run takes a few minutes.

GLEAT uses one thread, so run hemispheres and participants in parallel. The Docker image is 1.5 GB and built for `linux/amd64`.

## Checking the results

GLEAT is for research. It is not a medical device.

**Registration.** Look at `sulc_r_vs_fsaverage` in `lh.report.json`. This is the correlation between the participant's registered
sulcal depth and that of fsaverage; it is usually between 0.65 and 0.80. GLEAT prints a warning when it is low. A low value almost
always means one of three things:

- the wrong `--hemi`;
- a mirrored surface;
- a surface not in millimetres.

**Skeleton.** For surfaces with reconstruction errors, open `lh.white.prepared.vtk` and `lh.skeleton.vtk` in ParaView and look at the
skeleton.

<details>
<summary><b>Troubleshooting</b></summary>

| Problem | What to do |
|---|---|
| `gleat check` says `MISSING / does not start` | The program is not found or a library is missing (for example `libopenblas` for `msm`). Fix `LD_LIBRARY_PATH` or use Docker |
| `FreeSurfer license ... MISSING` | Mount the license at `/license.txt` in Docker, or set `FS_LICENSE` |
| `KeyError: getpwuid` with `--user` in your own image | Set `USER` and `HOME` in the image, as the released image does |
| Warning about a low `sulc_r_vs_fsaverage` | Check `--hemi`, mirroring and units |
| CIVET surface registers badly | Add `--xfm` |
| Many 3HGs along the medial wall with `--no-register` | Pass a cortex mask with `--cortex` |

</details>

## Reproducibility

The same input always gives the same 3HGs.

In our study, GLEAT produced:

- the fsaverage 3HGs of HCP-YA, Kirby21 and OASIS-1;
- the FreeSurfer, CIVET and BrainSuite comparison.

`tests/test_reproduce.py` runs one participant from all three reconstructions and checks that the 3HGs match the study exactly. It
needs the study data, given through `GLEAT_STUDY`.

```bash
python tests/test_reproduce.py OUTDIR [--docker cmh970938523/gleat:1.0.0]
```

## Citation

If you use GLEAT, please cite:

> Chen M, Chen T, Cheng J, Dong X, Liu T, Li G, Zhu D. Three-hinge gyri in the human cerebral cortex: test–retest reliability,
> individual specificity, and population-level reproducibility. In preparation, 2026.

GitHub's "Cite this repository" button gives the same reference from [`CITATION.cff`](CITATION.cff).

If you use the following parts of GLEAT, please also cite:

- **Individual 3HG maps.** Chen M, et al. Folding-fiducial geodesic representation for morphometric similarity networks in
  neurodegenerative disease characterization. *IEEE ISBI*, 2026.
- **3HG similarity networks (`gleat mind`).** Chen M, Cao C, Chen T, Alhamad D, Liu T, Su L, Zhu D. Fine-scale individualized gyral
  folding-based cortical similarity networks reveal distinct organizational patterns in Alzheimer's disease and Lewy body dementia.
  *Imaging Neuroscience* 4:IMAG.a.1322, 2026. [doi:10.1162/IMAG.a.1322](https://doi.org/10.1162/IMAG.a.1322)
- **MIND.** Sebenius I, et al. Robust estimation of cortical similarity networks from brain MRI. *Nature Neuroscience* 26:1461–1471,
  2023.

GLEAT also builds on the following methods:

- **3HGs.** Li K, et al. Gyral folding pattern analysis via surface profiling. *NeuroImage* 52(4):1202–1214, 2010.
- **Gyral peaks**, if you use `--peaks`. Zhang S, Zhang T, He Z, Li X, Zhang L, Zhu D, Jiang X, Liu T, Han J, Guo L. Gyral peaks and
  patterns in human brains. *Cerebral Cortex* 33(11):6708–6722, 2023. [doi:10.1093/cercor/bhac537](https://doi.org/10.1093/cercor/bhac537)
- **GyralNet.** Chen H, et al. Gyral net: a new representation of cortical folding organization. *Medical Image Analysis* 42:14–25,
  2017.
- **MSM.** Robinson EC, et al. *NeuroImage* 100:414–426, 2014, and *NeuroImage* 167:453–465, 2018.
- **FreeSurfer.** Fischl B. FreeSurfer. *NeuroImage* 62(2):774–781, 2012.
- **HCP Pipelines.** Glasser MF, et al. The minimal preprocessing pipelines for the Human Connectome Project. *NeuroImage*
  80:105–124, 2013.

<details>
<summary><b>BibTeX</b></summary>

```bibtex
@article{chen2026threehinge,
  title   = {Three-Hinge Gyri in the Human Cerebral Cortex: Test--Retest Reliability, Individual Specificity, and
             Population-Level Reproducibility},
  author  = {Chen, Minheng and Chen, Tong and Cheng, Jiale and Dong, Xiuyu and Liu, Tianming and Li, Gang and Zhu, Dajiang},
  year    = {2026},
  note    = {In preparation}
}

@article{chen2026finescale,
  title   = {Fine-scale individualized gyral folding-based cortical similarity networks reveal distinct organizational
             patterns in {Alzheimer's} disease and {Lewy} body dementia},
  author  = {Chen, Minheng and Cao, C. and Chen, T. and Alhamad, D. and Liu, T. and Su, L. and Zhu, D.},
  journal = {Imaging Neuroscience},
  volume  = {4},
  pages   = {IMAG.a.1322},
  year    = {2026},
  doi     = {10.1162/IMAG.a.1322}
}

@inproceedings{chen2026folding,
  title     = {Folding-fiducial geodesic representation for morphometric similarity networks in neurodegenerative
               disease characterization},
  author    = {Chen, Minheng and others},
  booktitle = {2026 IEEE 23rd International Symposium on Biomedical Imaging (ISBI)},
  publisher = {IEEE},
  year      = {2026}
}
```

</details>

## License

The GLEAT code is under the [MIT License](LICENSE). `gleat/gyralnet.py` is adapted from the GyralNet implementation of Chen et al.
(2017) and is still credited to its authors.

The third-party software and data keep their own licenses. Full texts are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

> [!IMPORTANT]
> MSM may only be used for non-commercial research, so the Docker image may only be used for non-commercial research too.
> `gleat run --no-register` does not use MSM.

<details>
<summary><b>Third-party components</b></summary>

| Component | Where | License |
|---|---|---|
| FreeSurfer 7.4.1 (six programs, fsaverage files) | Docker image | FreeSurfer Software License Agreement. Research only, not for clinical use. No license key included. No endorsement by MGH |
| Connectome Workbench 2.1.0 | Docker image | GPLv2+. Source: [v2.1.0](https://github.com/Washington-University/workbench/tree/v2.1.0) |
| MSM HOCR v3 | Docker image | Non-commercial research use only (MSM, FastPD and ELC/HOCR licenses; built from FSL 6) |
| HCP Pipelines files (fs_LR spheres, reference sulcal depth, MSMSulc configuration) | `gleat/resources/` | HCP Pipelines license (BSD-3-Clause style) |
| Released template `hcpya` | `gleat/resources/` | WU-Minn HCP Open Access Data Use Terms |

</details>

The template and the example figures use HCP data. Data were provided by the Human Connectome Project, WU-Minn Consortium (Principal
Investigators: David Van Essen and Kamil Ugurbil; 1U54MH091657) funded by the 16 NIH Institutes and Centers that support the NIH
Blueprint for Neuroscience Research; and by the McDonnell Center for Systems Neuroscience at Washington University.
