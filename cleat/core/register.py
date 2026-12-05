"""Registration of a native white surface to fsaverage with MSMSulc.

The procedure follows the FreeSurfer and HCP PostFreeSurfer pipelines:

1. **FreeSurfer initialisation** (as in ``recon-all``): smoothed white surface
   (``mris_smooth -n 3``), inflated surface and sulcal depth (``mris_inflate``),
   curvature (``mris_curvature -w -a 10``), sphere (``mris_sphere``) and spherical
   registration to the fsaverage folding atlas (``mris_register -curv``).
2. **MSMSulc** (HCP logic): the registered sphere is projected to fs_LR
   (``wb_command -surface-sphere-project-unproject``), the native sphere is rotated
   by the affine fit between the two, and MSM (HOCR v3, strain-based
   regularisation, HCP configuration ``MSMSulcStrainFinalconf``) aligns the
   sulcal depth with the HCP fs_LR reference.
3. **fs_LR to fsaverage**: each native vertex is assigned the nearest fsaverage
   vertex on the fs_LR sphere, using the standard fs_LR-fsaverage correspondence.

External programs
-----------------
* FreeSurfer (``mris_*``), located through ``FREESURFER_HOME``; a FreeSurfer
  license is required (``FS_LICENSE``).
* Connectome Workbench ``wb_command`` (``WB_COMMAND`` or ``PATH``).
* MSM HOCR v3 ``msm`` (``MSM_BIN`` or ``PATH``).
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess

import nibabel as nib
import numpy as np
from nibabel.freesurfer import read_annot, read_geometry, read_morph_data, write_geometry

__all__ = ["register", "tools", "RESOURCES"]

#: Directory with the fs_LR spheres, reference sulcal depth, MSM configuration and
#: fsaverage-on-fs_LR coordinates.
RESOURCES = os.environ.get(
    "CLEAT_RESOURCES", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resources")
)
#: Hemisphere code used by the HCP file names.
_HCP_HEMI = {"lh": "L", "rh": "R"}
#: Number of vertices of fsaverage (ico7).
N_FSAVERAGE = 163842


def tools() -> dict[str, str]:
    """Locate the external programs.

    Returns
    -------
    dict
        ``fsh``: FreeSurfer home directory; ``wb``: ``wb_command``; ``msm``: MSM binary.
    """
    return {
        "fsh": os.environ.get("FREESURFER_HOME", "/opt/freesurfer"),
        "wb": os.environ.get("WB_COMMAND", shutil.which("wb_command") or "wb_command"),
        "msm": os.environ.get("MSM_BIN", shutil.which("msm") or "msm"),
    }


def _environment() -> dict[str, str]:
    """Return the process environment with FreeSurfer on the path."""
    fsh = tools()["fsh"]
    return dict(
        os.environ,
        FREESURFER_HOME=fsh,
        PATH=os.path.join(fsh, "bin") + os.pathsep + os.environ.get("PATH", ""),
        SUBJECTS_DIR="/tmp",
    )


def _run(command: list, cwd: str) -> None:
    """Run an external command and raise with its output if it fails."""
    result = subprocess.run([str(c) for c in command], cwd=cwd, env=_environment(), capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(" ".join(map(str, command)) + "\n" + result.stdout[-3000:] + result.stderr[-3000:])


def _write_gifti(path: str, data: np.ndarray, faces: np.ndarray | None = None) -> None:
    """Write a GIFTI surface (``faces`` given) or shape (``faces`` omitted) file."""
    intent = "NIFTI_INTENT_POINTSET" if faces is not None else "NIFTI_INTENT_SHAPE"
    arrays = [nib.gifti.GiftiDataArray(np.asarray(data, np.float32), intent=intent)]
    if faces is not None:
        arrays.append(nib.gifti.GiftiDataArray(np.asarray(faces, np.int32), intent="NIFTI_INTENT_TRIANGLE"))
    nib.save(nib.GiftiImage(darrays=arrays), path)


def _fsaverage_file(*parts: str) -> str:
    """Path of a file in the FreeSurfer fsaverage subject."""
    return os.path.join(tools()["fsh"], "subjects", "fsaverage", *parts)


def cortex_from_fsaverage(to_fsaverage: np.ndarray, hemi: str, cap: np.ndarray) -> np.ndarray:
    """Native cortex mask carried from fsaverage through the registration.

    A native vertex is cortex if its fsaverage vertex is cortex in the fsaverage
    Destrieux atlas (labels ``Unknown`` and ``Medial_wall`` excluded). Vertices
    added to close holes are never cortex.

    Parameters
    ----------
    to_fsaverage : ndarray of int, shape (n_vertices,)
        fsaverage vertex of each native vertex.
    hemi : {"lh", "rh"}
        Hemisphere.
    cap : ndarray of bool, shape (n_vertices,)
        Vertices added during preparation.

    Returns
    -------
    ndarray of bool, shape (n_vertices,)
        Native cortex mask.
    """
    labels, _, names = read_annot(_fsaverage_file("label", f"{hemi}.aparc.a2009s.annot"))
    names = [x.decode() for x in names]
    non_cortex = [i for i, name in enumerate(names) if name in ("Unknown", "Medial_wall")]
    fsaverage_cortex = ~np.isin(np.maximum(labels, 0), non_cortex)
    mask = fsaverage_cortex[to_fsaverage].copy()
    mask[cap] = False
    return mask


def register(
    vertices: np.ndarray,
    faces: np.ndarray,
    hemi: str,
    workdir: str,
    cap: np.ndarray | None = None,
    keep: bool = False,
) -> dict:
    """Register a native white surface to fsaverage.

    Parameters
    ----------
    vertices : ndarray of shape (n_vertices, 3)
        Vertex coordinates of the prepared native surface (mm).
    faces : ndarray of shape (n_faces, 3)
        Triangles of the prepared native surface.
    hemi : {"lh", "rh"}
        Hemisphere.
    workdir : str
        Working directory; intermediate files are written to ``workdir/register``.
    cap : ndarray of bool, optional
        Vertices added to close holes (excluded from cortex).
    keep : bool, default False
        Keep all intermediate files.

    Returns
    -------
    dict
        ``to_fsavg`` (int array): fsaverage vertex of each native vertex;
        ``cortex`` (bool array): native cortex mask;
        ``qc`` (dict): cortex size, fraction of fsaverage vertices reached and the
        correlation of the registered sulcal depth with the fsaverage sulcal depth
        (``sulc_r_vs_fsaverage``; typically 0.65-0.80).
    """
    hcp = _HCP_HEMI[hemi]
    exe = tools()
    wd = os.path.join(workdir, "register")
    os.makedirs(wd, exist_ok=True)

    # 1. FreeSurfer spherical registration (initialisation)
    write_geometry(os.path.join(wd, f"{hemi}.white"), vertices, faces)
    _run(["mris_smooth", "-n", "3", "-nw", f"{hemi}.white", f"{hemi}.smoothwm"], wd)
    _run(["mris_inflate", f"{hemi}.smoothwm", f"{hemi}.inflated"], wd)
    _run(["mris_curvature", "-w", "-a", "10", f"{hemi}.smoothwm"], wd)
    _run(["mris_sphere", "-seed", "1234", f"{hemi}.inflated", f"{hemi}.sphere"], wd)
    atlas = glob.glob(os.path.join(exe["fsh"], "average", f"{hemi}.folding.atlas.acfb40.noaparc.i12.*.tif"))[0]
    _run(["mris_register", "-curv", f"{hemi}.sphere", atlas, f"{hemi}.sphere.reg"], wd)

    # 2. MSMSulc (HCP PostFreeSurfer / MSMSulc.sh)
    sphere, _ = read_geometry(os.path.join(wd, f"{hemi}.sphere"))
    sphere_reg, _ = read_geometry(os.path.join(wd, f"{hemi}.sphere.reg"))
    _write_gifti(os.path.join(wd, "sphere.surf.gii"), sphere, faces)
    _write_gifti(os.path.join(wd, "sphere.reg.surf.gii"), sphere_reg, faces)
    _run(
        [
            exe["wb"], "-surface-sphere-project-unproject", "sphere.reg.surf.gii",
            f"{RESOURCES}/fsaverage.{hcp}.sphere.164k_fs_{hcp}.surf.gii",
            f"{RESOURCES}/fs_{hcp}-to-fs_LR_fsaverage.{hcp}_LR.spherical_std.164k_fs_{hcp}.surf.gii",
            "sphere.reg.reg_LR.surf.gii",
        ],
        wd,
    )  # fmt: skip
    _run([exe["wb"], "-surface-affine-regression", "sphere.surf.gii", "sphere.reg.reg_LR.surf.gii", "affine.mat"], wd)
    _run([exe["wb"], "-surface-apply-affine", "sphere.surf.gii", "affine.mat", "sphere.rot.surf.gii"], wd)
    _run([exe["wb"], "-surface-modify-sphere", "sphere.rot.surf.gii", "100", "sphere.rot.surf.gii"], wd)
    sulc = read_morph_data(os.path.join(wd, f"{hemi}.sulc"))
    _write_gifti(os.path.join(wd, "sulc.shape.gii"), -sulc)  # HCP sign convention: sulc * -1
    _run(
        [
            exe["msm"], "--inmesh=sphere.rot.surf.gii",
            f"--refmesh={RESOURCES}/{hcp}.sphere.164k_fs_LR.surf.gii",
            "--indata=sulc.shape.gii",
            f"--refdata={RESOURCES}/{hcp}.refsulc.164k_fs_LR.shape.gii",
            f"--conf={RESOURCES}/MSMSulcStrainFinalconf",
            "--out=MSMSulc.", "--verbose",
        ],
        wd,
    )  # fmt: skip

    # 3. fs_LR -> fsaverage: nearest fsaverage vertex on the fs_LR sphere
    registered = nib.load(os.path.join(wd, "MSMSulc.sphere.reg.surf.gii")).darrays[0].data.astype(float)
    registered /= np.linalg.norm(registered, axis=1, keepdims=True)
    from scipy.spatial import cKDTree

    fsaverage_on_fslr = np.load(os.path.join(RESOURCES, f"fsaverage_on_fsLR_{hemi}.npy")).astype(float)
    _, to_fsaverage = cKDTree(fsaverage_on_fslr).query(registered)
    cap = np.zeros(len(vertices), bool) if cap is None else cap
    cortex = cortex_from_fsaverage(to_fsaverage, hemi, cap)

    # Quality control. A mirrored surface, a wrong hemisphere label or wrong units give a low
    # correlation between the registered sulcal depth and the fsaverage sulcal depth.
    qc = {
        "cortex_vertices": int(cortex.sum()),
        "cortex_fraction": float(cortex.mean()),
        "fsaverage_vertices_hit": float(len(np.unique(to_fsaverage)) / N_FSAVERAGE),
    }
    fsaverage_sulc_path = _fsaverage_file("surf", f"{hemi}.sulc")
    if os.path.exists(fsaverage_sulc_path):
        fsaverage_sulc = read_morph_data(fsaverage_sulc_path)
        summed = np.bincount(to_fsaverage, weights=sulc, minlength=len(fsaverage_sulc))
        hits = np.bincount(to_fsaverage, minlength=len(fsaverage_sulc))
        hit = hits > 0
        qc["sulc_r_vs_fsaverage"] = float(np.corrcoef(summed[hit] / hits[hit], fsaverage_sulc[hit])[0, 1])

    if not keep:
        kept = ("MSMSulc.sphere.reg.surf.gii", ".sulc", ".sphere.reg")
        for name in os.listdir(wd):
            path = os.path.join(wd, name)
            if not name.endswith(kept):
                os.remove(path) if os.path.isfile(path) else shutil.rmtree(path)
    return {"to_fsavg": to_fsaverage.astype(np.int32), "cortex": cortex, "qc": qc}
