<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/icon-dark.svg">
    <img src="docs/assets/icon-light.svg" alt="CLEAT logo" width="110">
  </picture>
</p>

<h1 align="center">Cortical Landmark Extraction and Analysis Toolbox (CLEAT)</h1>

<p align="center">
  <a href="https://hub.docker.com/r/cmh970938523/cleat/tags"><img src="https://img.shields.io/badge/docker-cleat-brightgreen.svg?logo=docker&style=flat" alt="Docker"></a>
  <a href="https://hub.docker.com/r/cmh970938523/cleat"><img src="https://img.shields.io/docker/pulls/cmh970938523/cleat.svg" alt="Docker pulls"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.8+-blue.svg" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#commands">Commands</a> ·
  <a href="#methods">Methods</a> ·
  <a href="#citation">Citation</a>
</p>

CLEAT is a Python toolbox for studying cortical folding through cortical landmarks. It extracts three-hinge gyri (3HGs), gyral peaks,
sulcal pits and sulcal fundi from an individual's white surface, maps them to common surface coordinate, and provides tools to analyse them in individuals and populations:
landmark maps and densities, a population template, communities of 3HGs, and folding-based cortical similarity networks. Surfaces
from most widely used reconstruction pipelines are supported.

<p align="center">
  <img src="docs/assets/overview.png" alt="Example outputs of CLEAT" width="100%">
</p>

## Installation

CLEAT is most easily run from its Docker image:

```bash
docker pull cmh970938523/cleat:1.0.0
```

> [!NOTE]
> FreeSurfer needs a [license file](https://surfer.nmr.mgh.harvard.edu/registration.html). It is free but not included in the image,
> and is mounted at `/license.txt` when the container runs.

CLEAT can also be installed with pip. FreeSurfer, Connectome Workbench and MSM are then installed separately and found through the
`FREESURFER_HOME`, `WB_COMMAND` and `MSM_BIN` environment variables. The `community` extra adds PyTorch and POT, which the 3HG
communities require.

```bash
pip install "cleat[community] @ git+https://github.com/m1nhengChen/CLEAT.git"
cleat check
```

## Usage

The landmarks of a hemisphere are extracted with `cleat extract`, here all four landmark types for a FreeSurfer subject:

```bash
docker run --rm --user $(id -u):$(id -g) \
  -v /path/to/license.txt:/license.txt:ro \
  -v /path/to/sub-01:/data \
  cmh970938523/cleat:1.0.0 extract --surf /data/surf/lh.white --hemi lh --out /data/cleat --type 3hg peak pit fundus
```

With a local installation the command starts with `cleat extract`. Most of the run time, 30 to 60 minutes per hemisphere, is spent on the
registration to fsaverage.

The outputs of several participants are then analysed with the other commands:

```bash
# population density and template zones
cleat density --ids-list lh_files.txt --hemi lh --out lh_density.shape.gii
cleat template assign --ids sub-01/cleat/lh.3hg.tsv --hemi lh --template hcpya --out sub-01_lh_zones.tsv

# individual maps and their similarity
cleat map --ids sub-01/cleat/lh.3hg.tsv --hemi lh --method geodesic --out sub-01_lh_map.shape.gii
cleat similarity --ids sub-01/cleat/lh.3hg.tsv sub-02/cleat/lh.3hg.tsv --hemi lh

# 3HG communities, matched across participants
cleat community partition --run sub-01/cleat --hemi lh
cleat community match --hemi lh --list subjects_lh.tsv --template sub-01 --out communities_lh.tsv

# cortical similarity network
cleat mind --surf sub-01/surf/lh.white sub-01/surf/rh.white \
           --3hg sub-01/cleat/lh.3hg.tsv sub-01/cleat/rh.3hg.tsv \
           --feature curv sulc thickness volume area --out sub-01/cleat/sub-01
```

Maps, densities and templates can be computed from gyral peaks (`lh.peak.tsv`) and sulcal pits (`lh.pit.tsv`) in the same way as
from 3HGs. For community
matching, `subjects_lh.tsv` lists each participant's community file together with its curvature, sulcal depth, surface area and
thickness on fsaverage, such as the files written by `recon-all -qcache`.

### Commands

| Command | Description |
|---|---|
| `cleat extract` | Extract the landmarks of one hemisphere: 3HGs (`--type 3hg`, default), gyral peaks (`peak`), sulcal pits (`pit`) and sulcal fundi (`fundus`) |
| `cleat map` | Individual landmark map, Gaussian or geodesic |
| `cleat density` | Population landmark density |
| `cleat similarity` | Spatial correlation between two landmark maps |
| `cleat template build`, `assign` | Build a population template, or assign landmarks to its zones |
| `cleat community partition`, `match` | Partition 3HGs into communities, and match communities across participants |
| `cleat mind` | Gyral folding-based cortical similarity network |
| `cleat check` | Check the external programs and the FreeSurfer license |

Options are listed by `cleat <command> --help`.

### Inputs

CLEAT takes the white surface of one hemisphere.

| Pipeline | Surface |
|---|---|
| FreeSurfer, FastSurfer | `surf/lh.white` |
| HCP Pipelines | `T1w/Native/<subject>.L.white.native.surf.gii` |
| fMRIPrep | `anat/*_hemi-L_white.surf.gii` |
| CIVET | `surfaces/*_white_surface_left_*.obj`, with `--xfm transforms/linear/*_t1_tal.xfm` |
| BrainSuite | `*.left.inner.cortex.dfs` |
| Other | `.vtk`, `.vtp`, `.ply`, `.stl` or `.obj` |

### Outputs

For each hemisphere, `cleat extract` writes:

| File | Content |
|---|---|
| `lh.3hg.tsv`, `lh.peak.tsv`, `lh.pit.tsv`, `lh.fundus.tsv` | Landmarks of each type: vertex and coordinates on the individual surface, and fsaverage vertex |
| `lh.fundus.edges.tsv` | Edges of the sulcal fundi, as pairs of rows of `lh.fundus.tsv` |
| `lh.3hg.json`, `lh.peak.json`, `lh.pit.json`, `lh.fundus.json` | Description of each landmark file: columns, extraction method and parameters |
| `lh.skeleton.vtk` | Gyral skeleton |
| `lh.white.prepared.vtk` | Processed surface with curvature, sulcal depth and fsaverage correspondence |
| `lh.3hg_map.shape.gii` | Individual 3HG map on fsaverage |
| `lh.zones.tsv`, `lh.zone_counts.tsv` | Template zone of each 3HG, and 3HGs per zone |
| `lh.report.json` | Processing summary and registration quality |

`cleat community partition` adds `lh.community.tsv`, the community of each 3HG.

<details>
<summary><b>Troubleshooting</b></summary>

| Problem | Solution |
|---|---|
| `cleat check` reports a missing program | Check the environment variables and shared libraries, or use the Docker image |
| The FreeSurfer license is not found | Mount it at `/license.txt`, or set `FS_LICENSE` |
| Low `sulc_r_vs_fsaverage` in `lh.report.json` | Check the hemisphere, the units and that the surface is not mirrored |
| A CIVET surface registers poorly | Pass the linear transform with `--xfm` |

</details>

## Methods

<p align="center">
  <img src="docs/assets/pipeline.png" alt="CLEAT processing steps" width="100%">
</p>

Each white surface is registered to fsaverage and remeshed to a uniform resolution. GyralNet traces its gyral skeleton, whose junctions
are the 3HGs; gyral peaks are local maxima of gyral height, sulcal pits the deepest points of the sulcal basins, and sulcal fundi the
skeleton of the sulcal regions traced by the same method on reversed curvature and depth. The methods of each step and analysis are described in
[docs/methods.md](docs/methods.md).

## Citation

If you use CLEAT, please cite:

- Chen M, Chen T, Cheng J, Dong X, Liu T, Li G, Zhu D. Three-hinge gyri in the human cerebral cortex: test–retest reliability,
  individual specificity, and population-level reproducibility. bioRxiv, 2026.

3HG extraction is based on GyralNet and its later improvements:

- Chen H, Li Y, Ge F, Li G, Shen D, Liu T. Gyral net: a new representation of cortical folding organization. *Medical Image Analysis*
  42:14–25, 2017. [doi:10.1016/j.media.2017.07.001](https://doi.org/10.1016/j.media.2017.07.001)
- Cao C, Chen T, Zhao N, Chen M, Qu M, Zhang Z, Shi X, Li X, Liu T, Zhang L. Gyral-Sulcal-Net: an integrated network
  representation of brain folding patterns. *IEEE 23rd International Symposium on Biomedical Imaging (ISBI)*, 1–5, 2026.
  [doi:10.1109/ISBI61048.2026.11515619](https://doi.org/10.1109/ISBI61048.2026.11515619)
- Chen M, Cao C, Chen T, Alhamad D, Liu T, Su L, Zhu D. Fine-scale individualized gyral folding-based cortical similarity
  networks reveal distinct organizational patterns in Alzheimer's disease and Lewy body dementia. *Imaging Neuroscience*
  4:IMAG.a.1322, 2026. [doi:10.1162/IMAG.a.1322](https://doi.org/10.1162/IMAG.a.1322)

Geodesic landmark maps (`cleat map --method geodesic`):

- Chen M, Chen T, Cao C, Zhang J, Su L, Liu T, Zhu D. Folding-fiducial geodesic representation for morphometric similarity networks in
  neurodegenerative disease characterization. *IEEE 23rd International Symposium on Biomedical Imaging (ISBI)*, 1–4, 2026.
  [doi:10.1109/ISBI61048.2026.11515351](https://doi.org/10.1109/ISBI61048.2026.11515351)

3HG communities (`cleat community`):

- Chen M, Chen T, Zhuang Y, Cao C, Zhang J, Liu T, Zhang L, Zhu D. Community-level modeling of gyral folding patterns for robust and
  anatomically informed individualized brain mapping. *NeuroImage* 338:122037, 2026.
  [doi:10.1016/j.neuroimage.2026.122037](https://doi.org/10.1016/j.neuroimage.2026.122037)

Cortical similarity networks (`cleat mind`): Chen et al. (2026), *Imaging Neuroscience*, listed above.

Sulcal fundi (`cleat extract --type fundus`): Cao et al. (2026), Gyral-Sulcal-Net, listed above.

CLEAT also builds on:

- **3HGs.** Li K, et al. Gyral folding pattern analysis via surface profiling. *NeuroImage* 52(4):1202–1214, 2010.
- **Gyral peaks.** Zhang S, Zhang T, He Z, Li X, Zhang L, Zhu D, Jiang X, Liu T, Han J, Guo L. Gyral peaks and
  patterns in human brains. *Cerebral Cortex* 33(11):6708–6722, 2023. [doi:10.1093/cercor/bhac537](https://doi.org/10.1093/cercor/bhac537)
- **Sulcal pits.** Auzias G, Brun L, Deruelle C, Coulon O. Deep sulcal landmarks: algorithmic and conceptual improvements in the
  definition and extraction of sulcal pits. *NeuroImage* 111:12–25, 2015. [doi:10.1016/j.neuroimage.2015.02.008](https://doi.org/10.1016/j.neuroimage.2015.02.008)
  Im K, Jo HJ, Mangin JF, Evans AC, Kim SI, Lee JM. Spatial distribution of deep sulcal landmarks and hemispherical asymmetry on the
  cortical surface. *Cerebral Cortex* 20(3):602–611, 2010. [doi:10.1093/cercor/bhp127](https://doi.org/10.1093/cercor/bhp127)
  Boucher M, Whitesides S, Evans A. Depth potential function for folding pattern representation, registration and analysis.
  *Medical Image Analysis* 13(2):203–214, 2009. [doi:10.1016/j.media.2008.09.001](https://doi.org/10.1016/j.media.2008.09.001)
- **MIND.** Sebenius I, et al. Robust estimation of cortical similarity networks from brain MRI. *Nature Neuroscience* 26:1461–1471,
  2023.
- **MSM.** Robinson EC, et al. *NeuroImage* 100:414–426, 2014, and *NeuroImage* 167:453–465, 2018.
- **FreeSurfer.** Fischl B. FreeSurfer. *NeuroImage* 62(2):774–781, 2012.
- **HCP Pipelines.** Glasser MF, et al. The minimal preprocessing pipelines for the Human Connectome Project. *NeuroImage*
  80:105–124, 2013.

<details>
<summary><b>BibTeX</b></summary>

```bibtex

@article {chen2026threehinge,
	author = {Chen, Minheng and Chen, Tong and Cheng, Jiale and Dong, Xiuyu and Liu, Tianming and Li, Gang and Zhu, Dajiang},
	title = {Three-Hinge Gyri in the Human Cerebral Cortex: Test-Retest Reliability, Individual Specificity, and Population-Level Reproducibility},
	elocation-id = {2026.12.15.774294},
	year = {2026},
	doi = {10.64898/2026.12.15.774294},
	publisher = {Cold Spring Harbor Laboratory},
	journal = {bioRxiv}
}

@article{chen2026finescale,
  title   = {Fine-scale individualized gyral folding-based cortical similarity networks reveal distinct organizational
             patterns in {Alzheimer's} disease and {Lewy} body dementia},
  author  = {Chen, Minheng and Cao, Chao and Chen, Tong and Alhamad, D. and Liu, Tianming and Su, Li and Zhu, Dajiang},
  journal = {Imaging Neuroscience},
  volume  = {4},
  pages   = {IMAG.a.1322},
  year    = {2026},
  doi     = {10.1162/IMAG.a.1322}
}

@article{chen2026community,
  title   = {Community-level modeling of gyral folding patterns for robust and anatomically informed individualized brain mapping},
  author  = {Chen, Minheng and Chen, Tong and Zhuang, Yan and Cao, Chao and Zhang, Jing and Liu, Tianming and Zhang, Lu and Zhu, Dajiang},
  journal = {NeuroImage},
  volume  = {338},
  pages   = {122037},
  year    = {2026},
  doi     = {10.1016/j.neuroimage.2026.122037}
}

@article{chen2017gyralnet,
  title   = {Gyral net: A new representation of cortical folding organization},
  author  = {Chen, Hanbo and Li, Yujie and Ge, Fangfei and Li, Gang and Shen, Dinggang and Liu, Tianming},
  journal = {Medical Image Analysis},
  volume  = {42},
  pages   = {14--25},
  year    = {2017},
  doi     = {10.1016/j.media.2017.07.001}
}

@inproceedings{cao2026gyralsulcal,
  title     = {Gyral-Sulcal-Net: an Integrated Network Representation of Brain Folding Patterns},
  author    = {Cao, Chao and Chen, Tong and Zhao, Nan and Chen, Minheng and Qu, Michael and Zhang, Zeyu and Shi, Xiao and Li, Xiang and
               Liu, Tianming and Zhang, Lu},
  booktitle = {2026 IEEE 23rd International Symposium on Biomedical Imaging (ISBI)},
  pages     = {1--5},
  year      = {2026},
  doi       = {10.1109/ISBI61048.2026.11515619}
}

@inproceedings{chen2026folding,
  title     = {Folding-Fiducial Geodesic Representation for Morphometric Similarity Networks in Neurodegenerative
               Disease Characterization},
  author    = {Chen, Minheng and Chen, Tong and Cao, Chao and Zhang, Jing and Su, Li and Liu, Tianming and Zhu, Dajiang},
  booktitle = {2026 IEEE 23rd International Symposium on Biomedical Imaging (ISBI)},
  pages     = {1--4},
  year      = {2026},
  doi       = {10.1109/ISBI61048.2026.11515351}
}
```

</details>

## License

CLEAT is research software and is not intended for clinical use. Its code is released under the [MIT License](LICENSE).

Third-party software and data keep their own licenses, listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

> [!IMPORTANT]
> MSM is licensed for non-commercial research only, and so is the Docker image.

<details>
<summary><b>Third-party components</b></summary>

| Component | Location | License |
|---|---|---|
| FreeSurfer 7.4.1 (selected programs, fsaverage) | Docker image | FreeSurfer Software License Agreement |
| Connectome Workbench 2.1.0 | Docker image | GPLv2+, [source](https://github.com/Washington-University/workbench/tree/v2.1.0) |
| MSM HOCR v3 | Docker image | Non-commercial research use |
| PyTorch | Docker image | BSD-3-Clause |
| HCP Pipelines files | `cleat/resources/` | HCP Pipelines license |
| Template `hcpya` | `cleat/resources/` | WU-Minn HCP Open Access Data Use Terms |

</details>

The released template and the example figures use data from the Human Connectome Project, WU-Minn Consortium (Principal
Investigators: David Van Essen and Kamil Ugurbil; 1U54MH091657), funded by the 16 NIH Institutes and Centers that support the NIH
Blueprint for Neuroscience Research, and by the McDonnell Center for Systems Neuroscience at Washington University.
