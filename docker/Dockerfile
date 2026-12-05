# CLEAT (Cortical Landmark Extraction and Analysis Toolbox): 3HG extraction from white surfaces of any reconstruction package.
# Build (from the repository root):   docker build -f docker/Dockerfile -t cleat:1.0.0 .
# Run:  docker run --rm -v /path/to/freesurfer/license.txt:/license.txt:ro -v $PWD:/data cleat:1.0.0 \
#           extract --surf /data/lh.white --hemi lh --out /data/cleat_out
# Only the six FreeSurfer programs used by the pipeline (and the fsaverage atlas files they need) are taken from the official FreeSurfer
# 7.4.1 release (Ubuntu 20.04 build, the one used for the published results); FreeSurfer requires a license (free, https://surfer.nmr.mgh.harvard.edu/registration.html), mounted at run time.
# Third-party licences: THIRD_PARTY_NOTICES.md. MSM is licensed for non-commercial research use only, so this image is too.

FROM ubuntu:20.04 AS freesurfer
ARG FS_URL=https://surfer.nmr.mgh.harvard.edu/pub/dist/freesurfer/7.4.1/freesurfer-linux-ubuntu20_amd64-7.4.1.tar.gz
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /opt && curl -fsSL "$FS_URL" | tar -xz -C /opt --wildcards \
        './freesurfer/build-stamp.txt' './freesurfer/docs/license.*.txt' \
        './freesurfer/bin/mris_remesh' './freesurfer/bin/mris_curvature' './freesurfer/bin/mris_smooth' \
        './freesurfer/bin/mris_inflate' './freesurfer/bin/mris_sphere' './freesurfer/bin/mris_register' \
        './freesurfer/average/?h.folding.atlas.acfb40.noaparc.i12.2016-08-02.tif' \
        './freesurfer/subjects/fsaverage/label/?h.aparc.a2009s.annot' './freesurfer/subjects/fsaverage/label/?h.aparc.annot' \
        './freesurfer/subjects/fsaverage/surf/?h.sphere' \
        './freesurfer/subjects/fsaverage/surf/?h.sulc' './freesurfer/subjects/fsaverage/surf/?h.white' \
 && test -x /opt/freesurfer/bin/mris_register

FROM ubuntu:20.04 AS tools
ARG WB_URL=https://www.humanconnectome.org/storage/app/media/workbench/workbench-linux64-v2.1.0.zip
ARG MSM_URL=https://github.com/ecr05/MSM_HOCR/releases/download/v3.0FSL/msm_ubuntu_v3
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates unzip && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL "$WB_URL" -o /tmp/wb.zip && unzip -q /tmp/wb.zip -d /opt && rm /tmp/wb.zip \
 && mkdir -p /opt/msm && curl -fsSL "$MSM_URL" -o /opt/msm/msm && chmod +x /opt/msm/msm

FROM ubuntu:20.04
LABEL org.opencontainers.image.title="CLEAT" \
      org.opencontainers.image.version="1.0.0" \
      org.opencontainers.image.description="CLEAT - Cortical Landmark Extraction and Analysis Toolbox: three-hinge gyri and gyral peaks, landmark maps, population template, 3HG communities and MIND networks" \
      org.opencontainers.image.licenses="MIT AND LicenseRef-FreeSurfer AND GPL-2.0-or-later AND LicenseRef-MSM-HOCR-NonCommercial AND BSD-3-Clause"
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip libgomp1 libopenblas0 libgl1 libglu1-mesa libxrender1 libglib2.0-0 libexpat1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=freesurfer /opt/freesurfer /opt/freesurfer
COPY --from=tools /opt/workbench /opt/workbench
COPY --from=tools /opt/msm /opt/msm
COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md /opt/cleat/
COPY third_party/FreeSurfer/NOTICE /opt/freesurfer/NOTICE
COPY third_party/workbench/SOURCE.txt /opt/workbench/SOURCE.txt
COPY third_party/MSM_HOCR /opt/msm/licenses
COPY cleat /opt/cleat/cleat
RUN pip3 install --no-cache-dir "numpy>=1.22,<1.25" "scipy>=1.9,<1.11" "nibabel>=4,<5.3" "networkx>=2.8,<3.2" "vtk>=9.2,<9.4" "pyvista>=0.40,<0.44" "potpourri3d>=0.0.8" "pygeodesic>=0.1.8,<0.2" "pot>=0.9,<0.9.6" \
 && pip3 install --no-cache-dir "torch==2.4.1" --index-url https://download.pytorch.org/whl/cpu \
 && pip3 install --no-cache-dir --no-deps /opt/cleat
ENV FREESURFER_HOME=/opt/freesurfer FS_LICENSE=/license.txt \
    WB_COMMAND=/opt/workbench/bin_linux64/wb_command MSM_BIN=/opt/msm/msm \
    PATH=/opt/freesurfer/bin:/opt/workbench/bin_linux64:/opt/msm:$PATH \
    OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 USER=cleat LOGNAME=cleat HOME=/tmp
WORKDIR /data
ENTRYPOINT ["cleat"]
CMD ["--help"]
