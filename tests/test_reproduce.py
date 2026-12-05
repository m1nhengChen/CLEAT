"""Reproduction test: CLEAT gives the fsaverage 3HGs used in the study.

Runs ``cleat extract`` on the FreeSurfer, CIVET and BrainSuite reconstructions of
HCP-YA Retest participant 103818 (test acquisition, left hemisphere) and
compares the fsaverage 3HGs with those of the study.

Usage::

    python tests/test_reproduce.py OUTDIR [--docker IMAGE]

The study tree (surfaces of the three reconstructions and the study's 3HGs) is
read from ``$CLEAT_STUDY``; with ``--docker``, ``$FS_LICENSE`` must point to a
FreeSurfer license file.
"""

from __future__ import annotations

import glob
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

STUDY = os.environ["CLEAT_STUDY"]
PIPELINES = os.path.join(STUDY, "data", "pipelines")
SUBJECT = "103818"
CASES = {
    "fs": dict(surf=os.path.join(PIPELINES, "freesurfer", f"{SUBJECT}_test", "surf", "lh.white")),
    "civet": dict(
        surf=glob.glob(os.path.join(PIPELINES, "civet", "out", f"{SUBJECT}T", "surfaces", "*white_surface_left_327680.obj"))[0],
        xfm=glob.glob(os.path.join(PIPELINES, "civet", "out", f"{SUBJECT}T", "transforms", "linear", "*_t1_tal.xfm"))[0],
    ),
    "bs": dict(surf=glob.glob(os.path.join(PIPELINES, "brainsuite", f"sub-{SUBJECT}_ses-test", "anat", "*.left.inner.cortex.dfs"))[0]),
}


def expected(pipeline: str) -> np.ndarray:
    """fsaverage 3HGs of the study for one reconstruction pipeline."""
    path = os.path.join(STUDY, "data", "gyralnet_runs", f"pipe_{pipeline}", f"{SUBJECT}_test", "gyralnet_lh", "lh_3hinge_ids.txt")
    return np.unique(np.loadtxt(path, dtype=int))


def fsaverage_vertices(path: str) -> np.ndarray:
    """Distinct fsaverage vertices of a ``<hemi>.<type>.tsv`` landmark file."""
    header = open(path).readline().rstrip("\n").split("\t")
    return np.unique(np.loadtxt(path, skiprows=1, usecols=header.index("fsaverage_vertex"), dtype=int, ndmin=1))


def run_case(pipeline: str, out: str, docker: str | None) -> str:
    """Run ``cleat extract`` for one case (skipped if its output exists); return the output directory."""
    case = CASES[pipeline]
    out_dir = os.path.join(out, pipeline)
    if os.path.exists(os.path.join(out_dir, "lh.3hg.tsv")):
        return out_dir
    args = ["extract", "--surf", case["surf"], "--hemi", "lh", "--out", out_dir] + (["--xfm", case["xfm"]] if "xfm" in case else [])
    if docker:
        mounts = sorted({os.path.dirname(case["surf"]), os.path.dirname(case.get("xfm", case["surf"])), out})
        command = ["docker", "run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "-v", f"{os.environ['FS_LICENSE']}:/license.txt:ro"]
        command += [x for m in mounts for x in ("-v", f"{m}:{m}")] + [docker] + args
    else:
        command = [sys.executable, "-m", "cleat"] + args
    subprocess.run(command, check=True)
    return out_dir


def main(out: str, docker: str | None = None) -> None:
    """Run all cases in parallel and report whether each reproduces the study."""
    with ThreadPoolExecutor(len(CASES)) as pool:
        out_dirs = dict(zip(CASES, pool.map(lambda p: run_case(p, out, docker), CASES)))
    ok = True
    for pipeline, out_dir in out_dirs.items():
        got = fsaverage_vertices(os.path.join(out_dir, "lh.3hg.tsv"))
        ref = expected(pipeline)
        same = np.array_equal(got, ref)
        ok &= same
        verdict = "identical" if same else f"DIFFERENT ({len(np.setxor1d(got, ref))} vertices differ)"
        print(f"{pipeline:6s} {len(got)} 3HGs (study {len(ref)}): {verdict}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[sys.argv.index("--docker") + 1] if "--docker" in sys.argv else None)
