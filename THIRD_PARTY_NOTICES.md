# Third-party software and data

CLEAT's own code is released under the MIT License (`LICENSE`). The MIT License does **not** cover the third-party components below,
which keep their own licences. CLEAT calls the third-party programs as separate processes.

| Component | Version | Licence | Where | Licence text |
|---|---|---|---|---|
| FreeSurfer: `mris_remesh`, `mris_curvature`, `mris_smooth`, `mris_inflate`, `mris_sphere`, `mris_register`; fsaverage `?h.white`, `?h.sulc`, `?h.aparc.a2009s.annot`; `?h.folding.atlas.acfb40.noaparc.i12.2016-08-02.tif` | 7.4.1 (Ubuntu 20.04 build), unmodified | FreeSurfer Software License Agreement (`LicenseRef-FreeSurfer`) | Docker image, `/opt/freesurfer` | `/opt/freesurfer/NOTICE`, `/opt/freesurfer/docs/license.*.txt` |
| Connectome Workbench (`wb_command`) | 2.1.0 (linux64 release), unmodified | GPL-2.0-or-later; the release also bundles third-party libraries under their own licences, e.g. ffmpeg (GPL), Qt (LGPL), OpenSSL | Docker image, `/opt/workbench` | `/opt/workbench/README.txt`; source: `/opt/workbench/SOURCE.txt` |
| MSM HOCR (`msm`) | v3.0FSL release `msm_ubuntu_v3`, unmodified | MSM HOCR licence: **non-commercial research use only**; includes FastPD and ELC/HOCR (non-commercial) and FSL libraries (FSL licence) | Docker image, `/opt/msm` | `/opt/msm/licenses/` |
| HCP Pipelines resources: fs_LR 164k spheres, fsaverage–fs_LR standard-mesh spheres, `?.refsulc.164k_fs_LR.shape.gii`, `MSMSulcStrainFinalconf` | HCPpipelines `global/templates/standard_mesh_atlases`, `MSMConfig` | BSD-3-Clause-style HCP Pipelines licence; the fsaverage spheres originate from FreeSurfer | `cleat/resources/` | `cleat/resources/LICENSE.HCPpipelines.md` |
| Released template `hcpya` (`template_hcpya_*`) | derived from HCP Young Adult data | WU-Minn HCP Open Access Data Use Terms | `cleat/resources/` | https://www.humanconnectome.org/study/hcp-young-adult/document/wu-minn-hcp-consortium-open-access-data-use-terms |
| GyralNet (`cleat/extract/gyralnet.py`) | adapted, with later improvements | credited to its authors (Chen et al., 2017; Cao et al., 2026; Chen et al., 2026) | `cleat/extract/` | — |
| Sulcal Net (`cleat/extract/sulcalnet.py`) | unchanged | credited to its authors (Cao et al., 2026) | `cleat/extract/` | — |

## FreeSurfer

All or portions of this licensed product (such portions are the "Software") have been obtained under license from The General Hospital
Corporation "MGH" and are subject to the terms and conditions of the FreeSurfer Software License Agreement, reproduced in full in
`/opt/freesurfer/NOTICE` of the image and at https://github.com/freesurfer/freesurfer/blob/dev/LICENSE.txt. FreeSurfer is for research use;
clinical applications are neither recommended nor advised. The image contains **no FreeSurfer license key**: register at
https://surfer.nmr.mgh.harvard.edu/registration.html and mount your own `license.txt`. No endorsement by MGH is implied.

## Connectome Workbench

Copyright Washington University School of Medicine, licensed GPLv2+. The corresponding source code of the binary in the image (commit
`99bf66b28572005f6419330d3f58b6262637412d`, tag `v2.1.0`) is at https://github.com/Washington-University/workbench/tree/v2.1.0.

## MSM

Copyright 2016 Emma C Robinson. *"This software may only be used or distributed for non-commercial, research purposes."* MSM relies on
FastPD (research and non-commercial use only) and on the ELC/HOCR library (redistributed in binary form for non-commercial use as part of
MSM, with the author's permission). The binary is built from FSL 6 (FSL licence: https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html).
Source: https://github.com/ecr05/MSM_HOCR (release `v3.0FSL`). **The Docker image is therefore for non-commercial research use only.**
`cleat extract --no-register` does not call MSM (or the registration programs) and gives native landmarks only.

## HCP Pipelines

Copyright (c) 2011-2021 The Human Connectome Project and The Connectome Coordination Facility. Redistributed under the HCP Pipelines
licence; the copyright notice, conditions and disclaimer are reproduced in `cleat/resources/LICENSE.HCPpipelines.md`.

## HCP data

The released template was derived from HCP Young Adult data and is distributed under the WU-Minn HCP Open Access Data Use Terms. Data
were provided by the Human Connectome Project, WU-Minn Consortium (Principal Investigators: David Van Essen and Kamil Ugurbil;
1U54MH091657) funded by the 16 NIH Institutes and Centers that support the NIH Blueprint for Neuroscience Research; and by the McDonnell
Center for Systems Neuroscience at Washington University.
