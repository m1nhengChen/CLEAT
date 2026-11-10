# GyralNet (gyral skeleton and 3HG extraction).
# Based on: Chen H, Li Y, Ge F, Li G, Shen D, Liu T. Gyral net: a new representation of cortical folding organization.
#   Medical Image Analysis 42:14-25, 2017. https://doi.org/10.1016/j.media.2017.07.001
# With the improvements of:
#   Cao C, Chen T, Zhao N, Chen M, Qu M, Zhang Z, Shi X, Li X, Liu T, Zhang L. Gyral-Sulcal-Net: an integrated network
#   representation of brain folding patterns. IEEE ISBI 2026, 1-5. https://doi.org/10.1109/ISBI61048.2026.11515619
#   Chen M, Cao C, Chen T, Alhamad D, Liu T, Su L, Zhu D. Fine-scale individualized gyral folding-based cortical similarity networks
#   reveal distinct organizational patterns in Alzheimer's disease and Lewy body dementia. Imaging Neuroscience 4:IMAG.a.1322, 2026.
#   https://doi.org/10.1162/IMAG.a.1322
# Surface-only version used in the GLEAT study; run_surface() adds remeshing to 0.89 mm and recomputation of curvature and sulcal
# depth with FreeSurfer.
import vtk
import nibabel.freesurfer.io as io
from collections import defaultdict,deque
import pdb
import numpy as np
import os
import shutil
import time
import networkx as nx
import argparse
import signal
import heapq
import sys
import atexit
from multiprocessing import active_children
from concurrent.futures import ProcessPoolExecutor, as_completed
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk
from vtk.util import numpy_support
import math
from collections import Counter

def _edges_to_adj_list_of_sets(connected_lines_list, point_num=None):
    """
    Build list-of-sets adjacency from an edge list [[u, v], ...].
    If point_num is None, infer from max index.
    """
    if point_num is None:
        point_num = (0 if not connected_lines_list else
                     max(max(u, v) for u, v in connected_lines_list) + 1)
    adj = [set() for _ in range(point_num)]
    for u, v in connected_lines_list:
        u = int(u); v = int(v)
        if u == v: 
            continue
        adj[u].add(v); adj[v].add(u)
    return adj

def _adj_list_of_sets_to_edges(adj):
    """Create de-duplicated undirected edge list from list-of-sets adjacency."""
    edges = []
    for u, nbrs in enumerate(adj):
        for v in nbrs:
            if u < v:
                edges.append([int(u), int(v)])
    return edges

def _to_int_array(mapping_or_array, length=None, fill=-1, dtype=np.int32):
    if isinstance(mapping_or_array, (list, tuple, np.ndarray)):
        arr = np.asarray(mapping_or_array, dtype=dtype)
        return arr
    # dict path
    max_key = max(mapping_or_array.keys(), default=-1)
    size = max((length or 0), max_key + 1)
    arr = np.full(size, fill, dtype=dtype)
    for k, v in mapping_or_array.items():
        arr[int(k)] = int(v)
    return arr

def _to_float_array(mapping_or_array, length=None, fill=0.0, dtype=np.float32):
    if isinstance(mapping_or_array, (list, tuple, np.ndarray)):
        arr = np.asarray(mapping_or_array, dtype=dtype)
        return arr
    # dict path
    max_key = max(mapping_or_array.keys(), default=-1)
    size = max((length or 0), max_key + 1)
    arr = np.full(size, fill, dtype=dtype)
    for k, v in mapping_or_array.items():
        arr[int(k)] = float(v)
    return arr

def _max_index_in_neighbors(mapping) -> int:
    """Return max index found among keys and all neighbor ids; -1 if empty."""
    max_idx = -1
    for k, v in mapping.items():
        ki = int(k)
        if ki > max_idx:
            max_idx = ki
        if v:
            mv = int(max(v))
            if mv > max_idx:
                max_idx = mv
    return max_idx

def _to_neighbors_list(point_connect_points_dict, length=None):
    """
    Normalize neighbors to list[np.ndarray]. Auto-sizes to cover all keys/values.
    """
    import numpy as np

    # If already a list-like, return array-ified copy (optionally pad)
    if isinstance(point_connect_points_dict, list):
        arrs = [np.asarray(x, dtype=np.intp) for x in point_connect_points_dict]
        if length is not None and length > len(arrs):
            # pad with empty arrays
            arrs.extend([np.empty(0, dtype=np.intp) for _ in range(length - len(arrs))])
        return arrs

    # Dict path
    max_needed = _max_index_in_neighbors(point_connect_points_dict)
    size = max((length or 0), max_needed + 1)
    out = [np.empty(0, dtype=np.intp) for _ in range(size)]
    for k, v in point_connect_points_dict.items():
        out[int(k)] = np.asarray(v, dtype=np.intp)
    return out



def read_vtk_file(vtk_file):
    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(vtk_file)
    reader.ReadAllVectorsOn()
    reader.ReadAllScalarsOn()
    reader.Update()

    Header = reader.GetHeader()

    polydata = reader.GetOutput()

    nCells = polydata.GetNumberOfCells()
    nPolys = polydata.GetNumberOfPolys()
    nLines = polydata.GetNumberOfLines()
    nStrips = polydata.GetNumberOfStrips()
    nPieces = polydata.GetNumberOfPieces()
    nVerts = polydata.GetNumberOfVerts()
    nPoints = polydata.GetNumberOfPoints()
    Points = polydata.GetPoints()
    Point = polydata.GetPoints().GetPoint(0)

    return polydata


def get_point_data_array(polydata, array_name: str) -> np.ndarray:
    arr = polydata.GetPointData().GetArray(array_name)
    if arr is None:
        raise ValueError(f"Point data array '{array_name}' not found on surface")

    values = vtk_to_numpy(arr)

    # ensure 1D
    if values.ndim > 1 and values.shape[1] == 1:
        values = values.ravel()

    # avoid copy if already float64
    if values.dtype == np.float64:
        return values

    # otherwise cast, no extra copy if NumPy can reuse memory
    return values.astype(np.float64, copy=False)

EXECUTOR = None


def _terminate_children_and_exit():
    try:
        if EXECUTOR is not None:
            try:
                EXECUTOR.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
    except Exception:
        pass
    try:
        for p in active_children():
            try:
                p.terminate()
            except Exception:
                pass
    except Exception:
        pass
    try:
        _kill_all_child_processes()
    except Exception:
        pass
    sys.exit(1)


def _signal_handler(signum, frame):
    print('Received signal ' + str(signum) + ', terminating...', flush=True)
    _terminate_children_and_exit()


def _list_child_pids_linux(parent_pid):
    child_pids = []
    try:
        for pid in os.listdir('/proc'):
            if pid.isdigit():
                status_path = '/proc/' + pid + '/status'
                try:
                    with open(status_path, 'r') as f:
                        for line in f:
                            if line.startswith('PPid:'):
                                ppid = int(line.split()[1])
                                if ppid == parent_pid:
                                    pid_int = int(pid)
                                    child_pids.append(pid_int)
                                    child_pids.extend(_list_child_pids_linux(pid_int))
                                break
                except Exception:
                    continue
    except Exception:
        pass
    # de-duplicate
    return list(set(child_pids))


def _kill_all_child_processes():
    if os.name != 'posix':
        return
    # Best-effort: SIGTERM then SIGKILL
    child_pids = _list_child_pids_linux(os.getpid())
    for pid in child_pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            pass
    try:
        time.sleep(0.5)
    except Exception:
        pass
    for pid in child_pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass


atexit.register(lambda: _kill_all_child_processes())





def get_connect_points(surf_polydata):
    """
    Build undirected vertex adjacency from a triangle mesh.
    Returns defaultdict(list) mapping point_id -> list of unique neighbors.
    """
    n_pts = surf_polydata.GetNumberOfPoints()
    cell_num = surf_polydata.GetNumberOfCells()
    ca = surf_polydata.GetPolys()

    # Try legacy layout: [3, a, b, c] * cell_num
    tri = None
    data = ca.GetData()
    if data is not None:
        arr = vtk_to_numpy(data)
        if arr.size == cell_num * 4:                      # legacy triangle cell array
            tri = arr.reshape(cell_num, 4)[:, 1:4].astype(np.intp, copy=False)

    # Fallback for VTK9 separated storage (offsets + connectivity)
    if tri is None:
        conn = vtk_to_numpy(ca.GetConnectivityArray())
        offs = vtk_to_numpy(ca.GetOffsetsArray())
        counts = np.diff(np.r_[offs, conn.size])

        # If not purely triangles, handle polygons generically
        if not np.all(counts == 3):
            adj_sets = [set() for _ in range(n_pts)]
            start = 0
            for cnt in counts:
                face = conn[start:start+cnt]
                start += cnt
                m = len(face)
                for i in range(m):
                    u = int(face[i]); v = int(face[(i+1) % m])
                    if u != v:
                        adj_sets[u].add(v); adj_sets[v].add(u)
            out = defaultdict(list)
            for i, s in enumerate(adj_sets):
                if s:
                    out[i] = list(s)
            return out

        tri = conn.reshape(cell_num, 3).astype(np.intp, copy=False)

    # tri: (N,3) with columns a,b,c
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]

    # Build each undirected edge once: (a,b), (a,c), (b,c)
    u = np.concatenate([a, a, b]).astype(np.intp, copy=False)
    v = np.concatenate([b, c, c]).astype(np.intp, copy=False)

    # Fill adjacency sets; sets dedupe shared edges across triangles
    adj_sets = [set() for _ in range(n_pts)]
    for ui, vi in zip(u, v):
        ui = int(ui); vi = int(vi)
        if ui != vi:
            adj_sets[ui].add(vi)
            adj_sets[vi].add(ui)

    # Convert to requested type
    out = defaultdict(list)
    for i, s in enumerate(adj_sets):
        if s:   # only store non-empty entries (matches your behavior)
            out[i] = list(s)
    return out


def get_connect_points_gyri_part(surf_polydata, sulc_data):
    """
    Build adjacency only between vertices whose sulc < 0.
    Returns: defaultdict(list) mapping point -> list of neighbors (unique, order unspecified).
    """
    n_pts = surf_polydata.GetNumberOfPoints()
    cell_num = surf_polydata.GetNumberOfCells()

    # Legacy vtkCellArray layout for triangles: [3, a, b, c] * cell_num
    polys = surf_polydata.GetPolys().GetData()
    arr = vtk_to_numpy(polys)
    # Fast path: reshape to (cell_num, 4) → take the last 3 columns as triangle vertex ids
    tri = arr.reshape(cell_num, 4)[:, 1:4]   # shape (N,3), columns = a,b,c

    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]

    # Mask of "sulci" vertices (your condition uses < 0)
    is_sulc = (sulc_data < 0)

    # Masks for edges that should be connected (both ends sulc < 0)
    m_ab = is_sulc[a] & is_sulc[b]
    m_ac = is_sulc[a] & is_sulc[c]
    m_bc = is_sulc[b] & is_sulc[c]

    # Collect all undirected edges to add
    u = np.concatenate([a[m_ab], a[m_ac], b[m_bc]]).astype(np.intp, copy=False)
    v = np.concatenate([b[m_ab], c[m_ac], c[m_bc]]).astype(np.intp, copy=False)

    # Array-of-sets is faster than dict-of-sets when ids are 0..n-1
    adj_sets = [set() for _ in range(n_pts)]
    # Insert both directions
    for ui, vi in zip(u, v):
        adj_sets[ui].add(int(vi))
        adj_sets[vi].add(int(ui))

    # Convert to requested type: defaultdict(list)
    out = defaultdict(list)
    for i, s in enumerate(adj_sets):
        if s:  # only store non-empty keys, like your original
            out[i] = list(s)
    return out



def delete_isolated_point(point_num, point_neighbor_points_dict, sulc_data):
    # Unpack marginals once
    marginal_points, marginal_points_gyri, marginal_points_sulc = \
        find_marginal_point(list(point_neighbor_points_dict.keys()),
                            point_neighbor_points_dict, sulc_data)

    # Boolean masks for O(1) membership checks
    marginal_gyri_mask = np.zeros(point_num, dtype=bool)
    marginal_gyri_mask[np.asarray(marginal_points_gyri, dtype=np.int64)] = True
    marginal_sulc_mask = np.zeros(point_num, dtype=bool)
    marginal_sulc_mask[np.asarray(marginal_points_sulc, dtype=np.int64)] = True

    # Normalize neighbors to NumPy arrays for faster indexing
    nbr = {}
    for p, lst in point_neighbor_points_dict.items():
        nbr[p] = np.asarray(lst, dtype=np.int64)

    # Main sweep (in-place like original)
    for point in range(point_num):
        sulc = sulc_data[point]
        if sulc == 0:
            continue  # matches original behavior (no branch triggers)

        n1 = nbr[point]
        n1_sulc = sulc_data[n1]

        # isolated point check (all neighbors opposite sign)
        if sulc > 0:
            if (n1_sulc < 0).all():
                sulc_data[point] = -1
                continue
            # one-round patch: exclude marginal gyri
            first = n1[~marginal_gyri_mask[n1]]
        else:  # sulc < 0
            if (n1_sulc > 0).all():
                sulc_data[point] = 1
                continue
            # one-round patch: exclude marginal sulc
            first = n1[~marginal_sulc_mask[n1]]

        # Build 2nd ring efficiently:
        # union of neighbors-of-first, excluding self and the first ring itself
        if first.size == 0:
            second = np.empty(0, dtype=np.int64)
        else:
            second_set = set()
            # Avoid creating a new list each iteration by reading from prebuilt arrays
            for f in first:
                second_set.update(nbr[f])
            # exclude self and first ring
            if second_set:
                second_set.discard(point)
                if first.size:
                    second_set.difference_update(first.tolist())
            second = np.fromiter(second_set, dtype=np.int64, count=len(second_set))

        # Note: .all() on empty arrays is True, matching your original sum==len behavior
        if sulc > 0:
            if (sulc_data[second] < 0).all():
                sulc_data[np.r_[point, first]] = -1
        else:  # sulc < 0
            if (sulc_data[second] > 0).all():
                sulc_data[np.r_[point, first]] = 1

    return sulc_data


def delete_isolated_point1(point_num, point_neighbor_points_dict, sulc_data):
    for point in range(point_num):
        sulc = sulc_data[point]
        '''isolated point'''
        nerighbor_sulcs = sulc_data[point_neighbor_points_dict[point]]
        if sulc > 0 and np.sum(nerighbor_sulcs < 0) == nerighbor_sulcs.shape[0]:
            sulc_data[point] = -1
        elif sulc < 0 and np.sum(nerighbor_sulcs > 0) == nerighbor_sulcs.shape[0]:
            sulc_data[point] = 1
        '''isolated one-round patch'''
        first_neighbor_list = point_neighbor_points_dict[point]
        second_neighbor_list = list()
        for first_neighbor in first_neighbor_list:
            neighbors_of_first_round = point_neighbor_points_dict[first_neighbor]
            for neighbor_of_first_round in neighbors_of_first_round:
                if neighbor_of_first_round not in [point] + first_neighbor_list:
                    second_neighbor_list.append(neighbor_of_first_round)
        second_neighbor_list = list(set(second_neighbor_list))
        if sulc > 0 and np.sum(sulc_data[second_neighbor_list] < 0) == len(second_neighbor_list):
            sulc_data[[point] + first_neighbor_list] = -1
        elif sulc < 0 and np.sum(sulc_data[second_neighbor_list] > 0) == len(second_neighbor_list):
            sulc_data[[point] + first_neighbor_list] = 1

    return sulc_data


def find_marginal_point(points_list, point_neighbor_points_dict, sulc_data):
    """
    A point is 'marginal' if its neighbors are not all <0 and not all >0.
    Return: (marginal_points, marginal_points_gyri, marginal_points_sulc) as lists.
    """
    n = len(sulc_data)
    # normalize neighbors to list[np.ndarray] for speed
    nbrs = _to_neighbors_list(point_neighbor_points_dict, n)

    marginal_points = []
    marginal_points_gyri = []
    marginal_points_sulc = []

    sulc = np.asarray(sulc_data)
    for p in points_list:
        idx = nbrs[p]
        if idx.size == 0:
            continue
        ns = sulc[idx]
        all_neg = (ns < 0).all()
        all_pos = (ns > 0).all()
        if not all_neg and not all_pos:
            marginal_points.append(p)
            if sulc[p] < 0:
                marginal_points_gyri.append(p)
            else:
                marginal_points_sulc.append(p)

    return marginal_points, marginal_points_gyri, marginal_points_sulc


def update_marginal_points_incremental(marginal_points_set,
                                       marginal_points_gyri_set,
                                       marginal_points_sulc_set,
                                       candidates_set,
                                       point_neighbor_points_dict,
                                       sulc_data):
    """
    Incrementally update marginal point sets based on a local candidate region.
    Only re-evaluates candidates and their 1-hop neighbors, avoiding full-surface scans.
    """
    # Points whose marginal status may change: candidates and their neighbors
    points_to_check = set(candidates_set)
    for p in list(candidates_set):
        points_to_check.update(point_neighbor_points_dict[p])

    for point in points_to_check:
        neighbor_points = point_neighbor_points_dict[point]
        if not neighbor_points:
            # isolated vertex shouldn't happen; ensure removed
            marginal_points_set.discard(point)
            marginal_points_gyri_set.discard(point)
            marginal_points_sulc_set.discard(point)
            continue
        neighbor_sulcs = sulc_data[neighbor_points]
        is_marginal = (np.sum(neighbor_sulcs < 0) != len(neighbor_points)) and (np.sum(neighbor_sulcs > 0) != len(neighbor_points))
        if is_marginal:
            marginal_points_set.add(point)
            if sulc_data[point] < 0:
                marginal_points_gyri_set.add(point)
                marginal_points_sulc_set.discard(point)
            else:
                marginal_points_sulc_set.add(point)
                marginal_points_gyri_set.discard(point)
        else:
            marginal_points_set.discard(point)
            marginal_points_gyri_set.discard(point)
            marginal_points_sulc_set.discard(point)

    return marginal_points_set, marginal_points_gyri_set, marginal_points_sulc_set


def write_featured_sphere_from_file(orig_sphere_polydata, feature_file_dict, output):
    point_num = orig_sphere_polydata.GetNumberOfPoints()
    cell_num = orig_sphere_polydata.GetNumberOfCells()

    f = open(output, 'w')
    f.write("# vtk DataFile Version 3.0\n")
    f.write("mesh surface\n")
    f.write("ASCII\n")
    f.write("DATASET POLYDATA\n")
    f.write("POINTS " + str(point_num) + " float\n")

    for point in range(point_num):
        coordinate = orig_sphere_polydata.GetPoints().GetPoint(point)
        f.write(str(coordinate[0]) + " " + str(coordinate[1]) + " " + str(coordinate[2]) + '\n')

    f.write("POLYGONS " + str(cell_num) + " " + str(4 * cell_num) + '\n')
    CellArray = orig_sphere_polydata.GetPolys()
    Polygons = CellArray.GetData()
    for i in range(0, cell_num):
        triangle = [Polygons.GetValue(j) for j in range(i * 4 + 1, i * 4 + 4)]
        f.write(str(3) + " " + str(triangle[0]) + " " + str(triangle[1]) + " " + str(triangle[2]) + '\n')

    f.write("POINT_DATA " + str(point_num) + '\n')
    scale_dict = {'sulc': 0.0, 'curv': 0.0, 'thickness': 0.00000000001}
    for feature_name in scale_dict.keys():
        feature_file = feature_file_dict[feature_name]
        features = io.read_morph_data(feature_file)

        f.write("SCALARS " + feature_name + '_binary' + " float" + '\n')
        f.write("LOOKUP_TABLE " + feature_name + '_binary' + '\n')

        for point in range(point_num):
            if features[point] >= scale_dict[feature_name]:
                f.write(str(1) + '\n')
            elif features[point] < -1*scale_dict[feature_name]:
                f.write(str(-1) + '\n')
            else:
                f.write(str(0) + '\n')

        f.write("SCALARS " + feature_name + " float" + '\n')
        f.write("LOOKUP_TABLE " + feature_name + '\n')

        for point in range(point_num):
            f.write(str(features[point]) + '\n')

    f.close()


def write_featured_sphere_from_surface(orig_sphere_polydata,
                                       feature_source_polydata,
                                       output,
                                       *,
                                       thresholds=None,        # e.g. {'sulc':0.0,'curv':0.0,'thickness':1e-11}
                                       dtype=np.float32,
                                       binary_file=True,
                                       copy_polydata=True,
                                       replace_existing=True):
    """
    Fast .vtk writer using vtkPolyDataWriter (no manual ASCII loops).
    For each feature in `thresholds`, writes two point-data arrays:
      <name>_binary  (values in {-1,0,1} as float)
      <name>         (raw values copied from feature_source_polydata)

    Parameters
    ----------
    orig_sphere_polydata : vtkPolyData
        Geometry (points/polys) to write.
    feature_source_polydata : vtkPolyData
        Source of per-point arrays named in `thresholds`.
    output : str
        Output path. '.vtk' will be appended if missing.
    thresholds : dict[str,float] | None
        Per-feature threshold: >=thr → 1, <=-thr → -1, else 0.
        Default: {'sulc':0.0,'curv':0.0,'thickness':1e-11}
    dtype : np.dtype
        Storage dtype for arrays (float32 by default).
    binary_file : bool
        Write legacy .vtk as binary (faster/smaller). Set False for ASCII.
    copy_polydata : bool
        ShallowCopy geometry before adding arrays (avoid mutating input).
    replace_existing : bool
        Remove arrays with same names if they already exist on the mesh.
    """
    n_pts = orig_sphere_polydata.GetNumberOfPoints()
    if thresholds is None:
        thresholds = {'sulc': 0.0, 'curv': 0.0, 'thickness': 1e-11}

    # Work on a shallow copy so we don't mutate the input mesh
    pd = vtk.vtkPolyData()
    if copy_polydata:
        pd.ShallowCopy(orig_sphere_polydata)
    else:
        pd = orig_sphere_polydata

    pdat = pd.GetPointData()
    src_pd = feature_source_polydata.GetPointData()

    # Optionally drop pre-existing arrays with the same names
    if replace_existing:
        existing_names = {pdat.GetArrayName(i) for i in range(pdat.GetNumberOfArrays())}
        for base in thresholds.keys():
            for nm in (f"{base}_binary", base):
                if nm in existing_names:
                    pdat.RemoveArray(nm)

    # Choose VTK scalar type to match requested dtype
    vtk_scalar_type = vtk.VTK_FLOAT if np.dtype(dtype) == np.float32 else vtk.VTK_DOUBLE

    first_vtk_arr = None
    for feat_name, thr in thresholds.items():
        # Pull source values
        src_arr = src_pd.GetArray(feat_name)
        if src_arr is None:
            raise ValueError(f"Point data array '{feat_name}' not found on feature_source_polydata")

        feats = vtk_to_numpy(src_arr).astype(dtype, copy=False)
        if feats.ndim != 1 or feats.shape[0] != n_pts:
            raise ValueError(f"Feature '{feat_name}' must be 1D with length {n_pts}, got {feats.shape}")

        # Build binary array {-1,0,1}
        bin_arr = np.zeros_like(feats, dtype=dtype)
        if thr == 0:
            bin_arr[feats > 0]  = 1
            bin_arr[feats < 0]  = -1
        else:
            bin_arr[feats >=  thr] = 1
            bin_arr[feats <= -thr] = -1

        # Attach <feat_name>_binary
        vtk_bin = numpy_to_vtk(num_array=np.ascontiguousarray(bin_arr),
                               deep=False, array_type=vtk_scalar_type)
        vtk_bin.SetName(f"{feat_name}_binary")
        pdat.AddArray(vtk_bin)
        if first_vtk_arr is None:
            first_vtk_arr = vtk_bin  # make this the active Scalars later

        # Attach raw <feat_name>
        vtk_raw = numpy_to_vtk(num_array=np.ascontiguousarray(feats),
                               deep=False, array_type=vtk_scalar_type)
        vtk_raw.SetName(feat_name)
        pdat.AddArray(vtk_raw)

    # Make the first added array active (matches typical VTK behavior for display)
    if first_vtk_arr is not None:
        pdat.SetScalars(first_vtk_arr)

    # Ensure .vtk extension
    if not output.lower().endswith(".vtk"):
        output = output + ".vtk"

    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(output)
    writer.SetInputData(pd)
    writer.SetFileTypeToBinary() if binary_file else writer.SetFileTypeToASCII()
    if writer.Write() != 1:
        raise RuntimeError(f"Failed to write VTK file: {output}")
    

def write_featured_sphere_from_variable(orig_sphere_polydata,
                                        feature_name_variable_dict,
                                        output,
                                        *,
                                        dtype=np.float32,
                                        binary=True,
                                        set_active_scalars=True,
                                        copy_polydata=True,
                                        replace_existing=True):
    """
    Write a legacy .vtk PolyData file using VTK's writer (no manual line-by-line I/O).

    - orig_sphere_polydata : vtkPolyData (points & polys already set)
    - feature_name_variable_dict : {name: 1D array-like len == n_points}
    - output : path ('.vtk' will be appended if missing)
    - dtype : stored scalar dtype (default float32)
    - binary : write binary legacy .vtk (smaller/faster). Set False for ASCII.
    - set_active_scalars : make the first array the active Scalars
    - copy_polydata : ShallowCopy before adding arrays (don’t mutate the original)
    - replace_existing : if an array with the same name exists, replace it
    """
    n_pts = orig_sphere_polydata.GetNumberOfPoints()

    # Work on a shallow copy to avoid mutating the original mesh (safe & cheap)
    pd = vtk.vtkPolyData()
    if copy_polydata:
        pd.ShallowCopy(orig_sphere_polydata)
    else:
        pd = orig_sphere_polydata

    pdat = pd.GetPointData()

    # Optionally remove old arrays with the same names
    if replace_existing:
        existing_names = {pdat.GetArrayName(i) for i in range(pdat.GetNumberOfArrays())}
        for name in feature_name_variable_dict.keys():
            if name in existing_names:
                arr = pdat.GetArray(name)
                if arr is not None:
                    pdat.RemoveArray(name)

    first_vtk_arr = None
    for name, values in feature_name_variable_dict.items():
        arr = np.asarray(values, dtype=dtype)
        if arr.ndim != 1 or arr.shape[0] != n_pts:
            raise ValueError(f"Feature '{name}' must be 1D of length {n_pts}, got {arr.shape}")
        # Create VTK array without deep copy (fast); writer will serialize it
        vtk_arr = numpy_to_vtk(num_array=arr, deep=False,
                               array_type=vtk.VTK_FLOAT if np.dtype(dtype) == np.float32 else vtk.VTK_DOUBLE)
        vtk_arr.SetName(str(name))
        pdat.AddArray(vtk_arr)
        if first_vtk_arr is None:
            first_vtk_arr = vtk_arr

    if set_active_scalars and first_vtk_arr is not None:
        pdat.SetScalars(first_vtk_arr)

    # Ensure .vtk extension
    if not output.lower().endswith(".vtk"):
        output = output + ".vtk"

    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(output)
    writer.SetInputData(pd)
    if binary:
        writer.SetFileTypeToBinary()
    else:
        writer.SetFileTypeToASCII()

    if writer.Write() != 1:
        raise RuntimeError(f"Failed to write VTK file: {output}")


def write_featured_sphere_from_variable_single(orig_sphere_polydata,
                                               feature_name,
                                               feature_variable,
                                               output,
                                               *,
                                               dtype=np.float32,
                                               binary=True,
                                               copy_polydata=True):
    """
    Write a legacy .vtk PolyData with one per-point scalar array.
    Faster than manual ASCII writes; uses vtkPolyDataWriter internally.

    - feature_variable must be 1D with length == number of points.
    - dtype controls storage (default float32 to match your original 'float').
    - binary=True for smaller/faster files (set False for ASCII).
    """
    n_pts = orig_sphere_polydata.GetNumberOfPoints()

    # Work on a shallow copy so we don't mutate the original mesh
    pd = vtk.vtkPolyData()
    if copy_polydata:
        pd.ShallowCopy(orig_sphere_polydata)
    else:
        pd = orig_sphere_polydata

    arr = np.asarray(feature_variable, dtype=dtype)
    if arr.ndim != 1 or arr.shape[0] != n_pts:
        raise ValueError(f"Feature array must be 1D of length {n_pts}, got {arr.shape}")

    vtk_type = vtk.VTK_FLOAT if np.dtype(dtype) == np.float32 else vtk.VTK_DOUBLE
    vtk_arr = numpy_to_vtk(num_array=arr, deep=False, array_type=vtk_type)
    vtk_arr.SetName(str(feature_name))

    pd.GetPointData().AddArray(vtk_arr)
    pd.GetPointData().SetScalars(vtk_arr)  # make it the active Scalars

    if not output.lower().endswith(".vtk"):
        output = output + ".vtk"

    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(output)
    writer.SetInputData(pd)
    writer.SetFileTypeToBinary() if binary else writer.SetFileTypeToASCII()

    if writer.Write() != 1:
        raise RuntimeError(f"Failed to write VTK file: {output}")


def find_round_n_neighbor(point, n, point_neighbor_points_dict):
    """
    BFS expansion up to n rounds using sets to avoid duplicates; returns lists for compatibility.
    """
    visited = set()
    current_outer = {point}
    while n > 0:
        visited |= current_outer
        next_outer = set()
        for p in current_outer:
            for neighbor in point_neighbor_points_dict[p]:
                if neighbor not in visited:
                    next_outer.add(neighbor)
        current_outer = next_outer
        n -= 1
    neighbor_list = list(visited | current_outer)
    return neighbor_list, list(current_outer)


def find_missing_gyri_by_sulc_and_curv(sulc_data, curv_data, outer_gyri_curv_thres):
    idx = np.flatnonzero((sulc_data >= 0) & (curv_data < outer_gyri_curv_thres))
    return idx.tolist()




def find_inner_sulci_by_sulc_and_curv(
    sulc_data,
    curv_data,
    point_neighbor_points_dict,
    inner_sulci_curv_thres,
    inner_sulci_round_thres,
    inner_sulci_neighbor_curv_thres,
):
    """
    Find 'inner sulci' points based on sulc, curvature, and local neighborhood checks.

    Parameters
    ----------
    sulc_data : np.ndarray
        Per-vertex sulc values (negative = sulci, positive = gyri).
    curv_data : np.ndarray
        Per-vertex curvature values.
    point_neighbor_points_dict : Dict[int, Sequence[int]]
        Mapping from vertex index -> list/array of 1-ring neighbors.
        This is passed to `find_round_n_neighbor` to obtain n-ring neighborhoods.
    inner_sulci_curv_thres : float
        Candidate center must have curv_data[point] > this threshold.
    inner_sulci_round_thres : int
        The 'n' for n-ring neighbors (argument to `find_round_n_neighbor`).
    inner_sulci_neighbor_curv_thres : float
        The n-ring must contain at least one vertex with curvature > this threshold.

    Returns
    -------
    List[int]
        List of neighbor indices that satisfy the conditions.
        Order and duplicates are preserved exactly like the original implementation.
    """

    # Local aliases (micro-optimization: fewer attribute lookups)
    curv = curv_data
    sulc = sulc_data

    # Precompute boolean masks to avoid repeating the same comparisons in the loop
    # Candidate center vertices: sulc < 0 and curv > inner_sulci_curv_thres
    cand_mask = (sulc < 0) & (curv > inner_sulci_curv_thres)

    # For the n-ring check: whether a vertex has curvature above neighbor threshold
    curv_gt_neighbor_thres = (curv > inner_sulci_neighbor_curv_thres)

    # For the final append step: we only append neighbors with positive curvature
    curv_pos = (curv > 0)

    result = []

    # Iterate only over candidates (saves time vs. scanning every vertex)
    for p in np.flatnonzero(cand_mask):
        # Get:
        #  - neighbor_collection: neighbors we may append to result (keep order/dups)
        #  - round_n_neighbors: vertices used to decide if the n-ring passes the test
        neighbor_collection, round_n_neighbors = find_round_n_neighbor(
            p, inner_sulci_round_thres, point_neighbor_points_dict
        )

        # Convert to ndarray for fast boolean indexing
        rnn = np.asarray(round_n_neighbors, dtype=np.int64)

        # Check if the n-ring contains ANY vertex with curvature > threshold.
        # .any() is faster and clearer than np.sum(...) > 0.
        # Note: .any() on an empty array is False, matching np.sum(...) > 0.
        if curv_gt_neighbor_thres[rnn].any():
            # Only if the ring passes, filter neighbor_collection by curv > 0
            nc = np.asarray(neighbor_collection, dtype=np.int64)

            # Boolean mask preserves original order and duplicates
            keep = curv_pos[nc]
            if keep.any():
                # Convert to Python ints and extend the result list
                result.extend(nc[keep].tolist())

    return result


def find_inner_sulci_robust(sulc_data, curv_data, point_neighbor_points_dict, curv_thres, round_thres, min_cluster, fill_thres):
    """Robust variant: a candidate is a *connected cluster* of >= min_cluster gyral vertices with curv > curv_thres
    (one noisy vertex cannot trigger a cut); the cut covers the vertices within round_thres rings of the cluster
    whose curvature exceeds fill_thres (not merely > 0)."""
    n = len(sulc_data)
    cand = (sulc_data < 0) & (curv_data > curv_thres)
    seen = np.zeros(n, bool); result = []
    for p in np.flatnonzero(cand):
        if seen[p]:
            continue
        comp = [p]; seen[p] = True; q = [p]
        while q:
            u = q.pop()
            for v in point_neighbor_points_dict[u]:
                if cand[v] and not seen[v]:
                    seen[v] = True; comp.append(v); q.append(v)
        if len(comp) < min_cluster:
            continue
        for c in comp:
            nc, _ = find_round_n_neighbor(c, round_thres, point_neighbor_points_dict)
            nc = np.asarray(nc, dtype=np.int64)
            result.extend(nc[curv_data[nc] > fill_thres].tolist())
    return result


def update_sulc_data(original_sulc_data, missing_gyri_point_list, inner_sulci_point_list):
    updated_sulc_data = np.array(original_sulc_data, copy=True)
    if len(missing_gyri_point_list):
        updated_sulc_data[np.array(missing_gyri_point_list, dtype=int)] = -1
    if len(inner_sulci_point_list):
        updated_sulc_data[np.array(inner_sulci_point_list, dtype=int)] = 1
    return updated_sulc_data


def thickness_denoise(point_num, point_neighbor_points_dict, thickness_data_raw):
    # Work in-place (same as your original aliasing behavior)
    thickness_data = thickness_data_raw

    # Boolean mask of "positive" (thickness > 0); keep it in sync with thickness_data updates
    pos = (thickness_data > 0)

    # Iterate only points that are zero
    zero_points = np.flatnonzero(~pos)

    # Cache for n-ring queries: (point, step) -> (neighbor_idx_array, outer_idx_array)
    cache = {}

    def get_round_n(point, step):
        key = (point, step)
        if key in cache:
            return cache[key]
        # Expect lists; convert once to numpy arrays for fast boolean indexing
        nbrs, outer = find_round_n_neighbor(point, step, point_neighbor_points_dict)
        nbrs = np.asarray(nbrs, dtype=np.int64)
        outer = np.asarray(outer, dtype=np.int64)
        cache[key] = (nbrs, outer)
        return nbrs, outer

    for p in zero_points:
        # Skip if p was turned positive by an earlier update
        if pos[p]:
            continue
        for step in range(1, 6):  # 1..5
            nbrs, outer = get_round_n(p, step)
            # Check all outer-ring points are positive (no sums; no temporary int array)
            if pos[outer].all():
                # Promote the whole neighborhood
                thickness_data[nbrs] = 1
                pos[nbrs] = True  # keep mask consistent, avoids recomputing (thickness_data > 0)
                break
    return thickness_data

def update_and_delete_isolated(
    point_num,
    point_neighbor_points_dict,
    sulc_data,
    missing_gyri_point_list,
    inner_sulci_point_list,
):
    """
    Equivalent to:
      out = update_sulc_data(sulc_data, missing_gyri_point_list, inner_sulci_point_list)
      out = delete_isolated_point(point_num, point_neighbor_points_dict, out)
    but in one pass with fewer allocations. Returns a new np.ndarray.
    """

    # 1) Start from a copy (same dtype as input; original remains unchanged)
    out = np.array(sulc_data, copy=True)

    # 2) Apply index updates (inner_sulci wins on overlaps, matching your original order)
    mg = np.asarray(missing_gyri_point_list, dtype=np.intp)
    if mg.size:
        out[mg] = -1
    ins = np.asarray(inner_sulci_point_list, dtype=np.intp)
    if ins.size:
        out[ins] = 1

    # 3) Prepare data structures for the isolation cleanup
    #    (marginals computed from the already-updated array, same as your pipeline)
    marginal_points, marginal_points_gyri, marginal_points_sulc = \
        find_marginal_point(list(point_neighbor_points_dict.keys()),
                            point_neighbor_points_dict, out)

    marginal_gyri_mask = np.zeros(point_num, dtype=bool)
    if len(marginal_points_gyri):
        marginal_gyri_mask[np.asarray(marginal_points_gyri, dtype=np.intp)] = True

    marginal_sulc_mask = np.zeros(point_num, dtype=bool)
    if len(marginal_points_sulc):
        marginal_sulc_mask[np.asarray(marginal_points_sulc, dtype=np.intp)] = True

    # Normalize adjacency to NumPy arrays once
    neighbors = [np.asarray(point_neighbor_points_dict[p], dtype=np.intp)
                 for p in range(point_num)]

    # Sign masks kept in sync with writes to `out`
    pos = (out > 0)
    neg = (out < 0)

    # Reusable stamping buffer to build the 2nd ring without Python sets
    stamp_buf = np.zeros(point_num, dtype=np.int32)
    stamp = np.int32(1)

    # 4) Isolation cleanup (same logic as your optimized version)
    for point in range(point_num):
        s = out[point]
        if s == 0:
            continue

        n1 = neighbors[point]
        if s > 0:
            if neg[n1].all():
                out[point] = -1
                pos[point] = False
                neg[point] = True
                continue
            first = n1[~marginal_gyri_mask[n1]]
        else:  # s < 0
            if pos[n1].all():
                out[point] = 1
                pos[point] = True
                neg[point] = False
                continue
            first = n1[~marginal_sulc_mask[n1]]

        if first.size == 0:
            second = np.empty(0, dtype=np.intp)
        else:
            stamp += 1
            for f in first:
                stamp_buf[neighbors[f]] = stamp
            stamp_buf[point] = stamp + 1
            stamp_buf[first] = stamp + 1
            second = np.flatnonzero(stamp_buf == stamp)
            stamp += 1

        # Note: .all() on empty arrays is True (same as sum==len behavior)
        if s > 0:
            if neg[second].all():
                idx = np.r_[point, first]
                out[idx] = -1
                pos[idx] = False
                neg[idx] = True
        else:
            if pos[second].all():
                idx = np.r_[point, first]
                out[idx] = 1
                pos[idx] = True
                neg[idx] = False

    return out
INNER_MODE = {'mode': 'orig'}


def initialize_sulc_data(orig_sphere_polydata, orig_surf_polydata, point_neighbor_points_dict, inner_sulci_curv_thres, inner_sulci_round_thres, outer_gyri_curv_thres, inner_sulci_neighbor_curv_thres, output_prefix):
    point_num = orig_sphere_polydata.GetNumberOfPoints()
    # cell_num = orig_sphere_polydata.GetNumberOfCells()
    # CellArray = orig_sphere_polydata.GetPolys()
    # Polygons = CellArray.GetData()

    print('update the sulc value by curv:\t' + time.asctime(time.localtime(time.time())))

    thickness_data_raw = get_point_data_array(orig_surf_polydata, 'thickness')
    thickness_data = thickness_denoise(point_num, point_neighbor_points_dict, thickness_data_raw)
    sulc_data_raw = get_point_data_array(orig_surf_polydata, 'sulc')
    sulc_data_delete_thicknessZero = sulc_data_raw.copy()
    sulc_data_delete_thicknessZero[thickness_data <= 0] = 0
    sulc_data_binary = np.where(sulc_data_delete_thicknessZero >= 0, 1, -1)
    sulc_data = delete_isolated_point(point_num, point_neighbor_points_dict, sulc_data_binary)
    curv_data_raw = get_point_data_array(orig_surf_polydata, 'curv')
    curv_data_delete_thicknessZero = np.where(thickness_data > 0, curv_data_raw, 0)
    missing_gyri_point_list = find_missing_gyri_by_sulc_and_curv(sulc_data, curv_data_delete_thicknessZero, outer_gyri_curv_thres)
    mode = INNER_MODE.get('mode', 'orig')
    if mode == 'off':
        inner_sulci_point_list = []
    elif mode == 'cluster':
        inner_sulci_point_list = find_inner_sulci_robust(sulc_data, curv_data_delete_thicknessZero, point_neighbor_points_dict, inner_sulci_curv_thres, inner_sulci_round_thres, INNER_MODE.get('min_cluster', 10), INNER_MODE.get('fill_thres', 0.0))
    else:
        inner_sulci_point_list = find_inner_sulci_by_sulc_and_curv(sulc_data, curv_data_delete_thicknessZero, point_neighbor_points_dict, inner_sulci_curv_thres, inner_sulci_round_thres, inner_sulci_neighbor_curv_thres)
    # updated_sulc_data = update_sulc_data(sulc_data, missing_gyri_point_list, inner_sulci_point_list)
    # updated_sulc_data = delete_isolated_point(point_num, point_neighbor_points_dict, updated_sulc_data)
    updated_sulc_data = update_and_delete_isolated(point_num, point_neighbor_points_dict, sulc_data, missing_gyri_point_list, inner_sulci_point_list)

    print('draw updated sulc colorful sphere:\t' + time.asctime(time.localtime(time.time())))
    feature_name_variable_dict = {'thickness_data_raw': thickness_data_raw, 'thickness_de_noise': thickness_data,
                                  'sulc_data_raw': sulc_data_raw,
                                  'sulc_data_delete_thicknessZero': sulc_data_delete_thicknessZero,
                                  'sulc_data_binary': sulc_data_binary, 'sulc_data_de_isolation': sulc_data,
                                  'curv_data_raw': curv_data_raw,
                                  'curv_data_delete_thicknessZero': curv_data_delete_thicknessZero,
                                  'updated_sulc_data': updated_sulc_data}
    write_featured_sphere_from_variable(orig_sphere_polydata, feature_name_variable_dict,
                                        output_prefix + '_sphere_feature_updated.vtk')
    write_featured_sphere_from_variable(orig_surf_polydata, feature_name_variable_dict,
                                        output_prefix + '_surf_feature_updated.vtk')
    return updated_sulc_data, sulc_data, curv_data_delete_thicknessZero


def write_thin_gyri_on_sphere_point_marginal_sulc_curv(orig_sphere_polydata, orig_surf_polydata, point_neighbor_points_dict, updated_sulc_data, curv_data_delete_thicknessZero, expend_curv_step_size, output_prefix):
    print('================= begin erosion:\t' + time.asctime(time.localtime(time.time())) + '=========================')
    point_num = orig_sphere_polydata.GetNumberOfPoints()
    cell_num = orig_sphere_polydata.GetNumberOfCells()
    CellArray = orig_sphere_polydata.GetPolys()
    Polygons = CellArray.GetData()

    print('create triangles connection:\t' + time.asctime(time.localtime(time.time())))
    triangle_set = set()
    for cell in range(cell_num):
        v1 = Polygons.GetValue(cell * 4 + 1)
        v2 = Polygons.GetValue(cell * 4 + 2)
        v3 = Polygons.GetValue(cell * 4 + 3)
        triangle_set.add(frozenset((v1, v2, v3)))

    print('find initial marginal points:\t' + time.asctime(time.localtime(time.time())))
    marginal_points, marginal_points_gyri, marginal_points_sulc = find_marginal_point(list(point_neighbor_points_dict.keys()), point_neighbor_points_dict, updated_sulc_data)
    # Initialize incremental sets
    marginal_points_set = set(marginal_points)
    marginal_points_gyri_set = set(marginal_points_gyri)
    marginal_points_sulc_set = set(marginal_points_sulc)
    # pdb.set_trace()

    min_curv = curv_data_delete_thicknessZero.min()
    print('min curv:', min_curv)
    print('begin expending:\t' + time.asctime(time.localtime(time.time())))
    round = 0
    current_curv = 0
    curv_step = expend_curv_step_size
    
    while current_curv >= min_curv:
        current_curv = current_curv - curv_step
        finish = 1
        print('\n================ current curv:', current_curv, '====================')
        curv_mask = (curv_data_delete_thicknessZero >= current_curv)
        while finish > 0:
            round += 1
            if round % 50 == 1:
                print('round', str(round), ':\t', time.asctime(time.localtime(time.time())))
            finish = 0
            redlize_points = list()
            marginal_points_candidate_set = set()
            updated_sulc_negative = (updated_sulc_data < 0)
            for point in marginal_points_sulc:
                sulc = updated_sulc_data[point]
                if sulc < 0:
                    print('updated_sulc_data sulc value error!')
                    exit()
                else:
                    # neighbor_points = point_neighbor_points_dict[point]
                    neighbor_points = point_neighbor_points_dict[point]
                
                    for neighbor_point in neighbor_points:
                        if updated_sulc_negative[neighbor_point] and curv_mask[neighbor_point]:
                            second_neighbors = point_neighbor_points_dict[neighbor_point]
                            marginal_gyri_num = 0
                            marginal_gyri_points = list()
                            for second_neighbor in second_neighbors:
                                if updated_sulc_negative[second_neighbor] and second_neighbor in marginal_points_gyri_set:
                                    marginal_gyri_num += 1
                                    marginal_gyri_points.append(second_neighbor)
                            is_triangle = False
                            if marginal_gyri_num == 2:
                                tri = frozenset((marginal_gyri_points[0], marginal_gyri_points[1], neighbor_point))
                                is_triangle = tri in triangle_set
                            if (marginal_gyri_num < 2) or (marginal_gyri_num == 2 and (np.sum(updated_sulc_negative[second_neighbors]) > 2 or is_triangle)):
                                redlize_points.append(neighbor_point)
                                for sn in second_neighbors:
                                    marginal_points_candidate_set.add(sn)
                                finish = 1
            updated_sulc_data[redlize_points] = 1
            # Incremental update on candidate neighborhood
            marginal_points_set, marginal_points_gyri_set, marginal_points_sulc_set = update_marginal_points_incremental(
                marginal_points_set,
                marginal_points_gyri_set,
                marginal_points_sulc_set,
                marginal_points_candidate_set,
                point_neighbor_points_dict,
                updated_sulc_data
            )
            marginal_points = list(marginal_points_set)
            marginal_points_gyri = list(marginal_points_gyri_set)
            marginal_points_sulc = list(marginal_points_sulc_set)
            # pdb.set_trace()
            if round % 500 == 0:
                write_featured_sphere_from_variable(orig_sphere_polydata, {'sulc_updated': updated_sulc_data}, output_prefix + '_sphere_round(' + str(round) + ')_marginal_point.vtk')

    print('draw final thin path on sphere:\t' + time.asctime(time.localtime(time.time())))
    write_featured_sphere_from_variable(orig_sphere_polydata, {'sulc_updated': updated_sulc_data}, output_prefix + '_sphere_thin.vtk')
    write_featured_sphere_from_variable(orig_surf_polydata, {'sulc_updated': updated_sulc_data}, output_prefix + '_surf_thin.vtk')
    return updated_sulc_data


def find_the_patchSize_of_gyri_point(sulc_data, point_neighbor_points_dict):
    """
    Returns {point: patch_size}, where:
      - sulc_data[point] > 0  -> -1
      - sulc_data[point] == 0 -> 0
      - sulc_data[point] < 0  -> graph distance in rings to the nearest vertex with sulc >= 0
    """
    n = len(sulc_data)
    # neighbors: assume dict[int] -> Sequence[int]
    neighbors = point_neighbor_points_dict

    # Multi-source BFS from all non-sulci (sulc >= 0)
    non_sulci = (sulc_data >= 0)
    dist = np.full(n, -1, dtype=np.int32)

    q = deque()
    for i in range(n):
        if non_sulci[i]:
            dist[i] = 0
            q.append(i)

    # Propagate distances into sulci-only region
    while q:
        u = q.popleft()
        du = dist[u]
        for v in neighbors[u]:
            # Only enter sulci nodes that don't have a distance yet
            if sulc_data[v] < 0 and dist[v] == -1:
                dist[v] = du + 1
                q.append(v)

    # Build the dict result (same type as your original function)
    result = {}
    for i in range(n):
        if sulc_data[i] > 0:          # gyri
            result[i] = -1
        else:                          # sulci or zero
            result[i] = int(dist[i])   # 0 for zeros, >=1 for sulci; -1 only if no boundary reachable
    return result


def find_the_max_patchSize_point(unconnected_points_list, point_patchSize_dict_updated):
    """
    Retained for compatibility, but uses a heap-friendly single call.
    Note: if you adopt the heap version in create_tree below, this helper
    is no longer used.
    """
    if not unconnected_points_list:
        raise ValueError("unconnected_points_list is empty")
    pps = point_patchSize_dict_updated
    return max(unconnected_points_list, key=pps.__getitem__)

def _to_patch_array(point_patchSize_dict_updated, point_num):
    """
    Normalize patch sizes to a NumPy array for O(1) indexed access.
    Accepts dict[int->float] or array-like; returns np.ndarray shape (point_num,).
    Missing entries (dict) default to 0.0.
    """
    if isinstance(point_patchSize_dict_updated, (list, tuple, np.ndarray)):
        arr = np.asarray(point_patchSize_dict_updated, dtype=float)
        if arr.shape[0] != point_num:
            raise ValueError("patch size array length != point_num")
        return arr
    # dict path
    arr = np.zeros(point_num, dtype=float)
    for k, v in point_patchSize_dict_updated.items():
        arr[int(k)] = float(v)
    return arr

def find_the_max_patchSize_candidate_connection(point_patchSize_dict_updated, connected_candidate_dict):
    """
    Choose among neighbors grouped by 'point' (child) with:
      1) largest patch size at the child (point),
      2) tie-break by largest patch size at the parent (candidate[1]).
    Returns one [child, parent] pair.
    """
    pps = point_patchSize_dict_updated

    # Track best child patch size and the list of candidate connections for those best children
    best_child_size = -1
    best_conn_list = []  # list of [child, parent]

    for child, conns in connected_candidate_dict.items():
        s = pps[child]
        if s > best_child_size:
            best_child_size = s
            # copy to avoid aliasing the dict's list
            best_conn_list = list(conns)
        elif s == best_child_size:
            # extend our own list, keep order/dups
            if conns:
                best_conn_list.extend(conns)

    # If only one connection is in the best group, return it
    if len(best_conn_list) == 1:
        return best_conn_list[0]

    # Otherwise pick the one whose PARENT has the largest patch size.
    # max(...) returns the first on ties, matching original "> only" behavior.
    return max(best_conn_list, key=lambda cand: pps[cand[1]])


def write_skelenton_by_connectionPair(orig_sphere_polydata, connected_lines_list, output):
    points_new = vtk.vtkPoints()
    lines_cell_new = vtk.vtkCellArray()
    line_id = 0
    for line in connected_lines_list:
        coordinate1 = orig_sphere_polydata.GetPoints().GetPoint(line[0])
        points_new.InsertNextPoint(coordinate1)
        coordinate2 = orig_sphere_polydata.GetPoints().GetPoint(line[1])
        points_new.InsertNextPoint(coordinate2)

        line = vtk.vtkLine()
        line.GetPointIds().SetNumberOfIds(2)
        line.GetPointIds().SetId(0, line_id*2)
        line.GetPointIds().SetId(1, line_id*2 + 1)
        lines_cell_new.InsertNextCell(line)
        line_id += 1

    polygonPolyData = vtk.vtkPolyData()
    polygonPolyData.SetPoints(points_new)
    polygonPolyData.SetLines(lines_cell_new)
    polygonPolyData.Modified()

    if vtk.VTK_MAJOR_VERSION <= 5:
        polygonPolyData = polygonPolyData.GetProducerPort()
    else:
        polygonPolyData = polygonPolyData

    writer = vtk.vtkPolyDataWriter()
    writer.SetInputData(polygonPolyData)
    writer.SetFileName(output)
    writer.Write()


def write_allPoints_and_skelenton_by_connectionPair(orig_sphere_polydata, connected_lines_list, output):
    point_num = orig_sphere_polydata.GetNumberOfPoints()
    cell_num = orig_sphere_polydata.GetNumberOfCells()
    points_new = vtk.vtkPoints()
    lines_cell_new = vtk.vtkCellArray()
    for point in range(point_num):
        coordinate = orig_sphere_polydata.GetPoints().GetPoint(point)
        points_new.InsertNextPoint(coordinate)

    for connection in connected_lines_list:
        line = vtk.vtkLine()
        line.GetPointIds().SetNumberOfIds(2)
        line.GetPointIds().SetId(0, connection[0])
        line.GetPointIds().SetId(1, connection[1])
        lines_cell_new.InsertNextCell(line)

    polygonPolyData = vtk.vtkPolyData()
    polygonPolyData.SetPoints(points_new)
    polygonPolyData.SetLines(lines_cell_new)
    polygonPolyData.Modified()

    if vtk.VTK_MAJOR_VERSION <= 5:
        polygonPolyData = polygonPolyData.GetProducerPort()
    else:
        polygonPolyData = polygonPolyData

    writer = vtk.vtkPolyDataWriter()
    writer.SetInputData(polygonPolyData)
    writer.SetFileName(output)
    writer.Write()


def create_gyri_connection_count(point_connect_points_dict_thin_gyri_parts):
    # Build {point: number_of_neighbors} in one pass without extra dict indexing
    return {point: len(neighbors)
            for point, neighbors in point_connect_points_dict_thin_gyri_parts.items()}


def create_tree(orig_sphere_polydata, orig_surf_polydata,
                point_patchSize_dict_updated, point_connect_points_dict_thin_gyri_parts,
                thin_sulc_data, output_prefix, priority=None):
    print('================= create tree:\t' + time.asctime(time.localtime()) + ' =========================')
    point_num = orig_sphere_polydata.GetNumberOfPoints()

    # Normalize adjacency to NumPy arrays for fast indexing
    neighbors = [np.asarray(point_connect_points_dict_thin_gyri_parts[p], dtype=np.intp)
                 for p in range(point_num)]

    # Patch sizes as an array (or an alternative growth priority, e.g. smoothed ridge strength)
    pps = _to_patch_array(point_patchSize_dict_updated, point_num) if priority is None else np.asarray(priority, dtype=float)

    # Degree per point (modifiable)
    gyri_connection_count = np.array(
        [len(point_connect_points_dict_thin_gyri_parts[p]) for p in range(point_num)],
        dtype=np.int32
    )

    # Unconnected = sulci (<0). Track with a boolean mask for O(1) checks.
    unconnected_mask = (np.asarray(thin_sulc_data) < 0)

    connected_points_list = []
    connected_points_set  = set()
    connected_lines_list  = []        # list of [child, parent]
    father_dict = {}

    # Max-heap (lazy) for picking the next seed of a new component
    # Store (-patch_size, point) so largest pops first.
    seed_heap = [(-pps[i], int(i)) for i in range(point_num) if unconnected_mask[i]]
    heapq.heapify(seed_heap)

    # Candidate children heap keyed by child patch size (lazy)
    cand_heap = []  # elements: (-pps[child], child)
    # For each candidate child, keep the list of possible parents (connected nodes)
    candidate_parents = defaultdict(list)

    def add_seed(point):
        """Connect a new component seed."""
        connected_points_list.append(point)
        connected_points_set.add(point)
        unconnected_mask[point] = False
        father_dict[point] = point
        # Seed contributes candidates: its unconnected neighbors can attach to it
        for nbr in neighbors[point]:
            if unconnected_mask[nbr]:
                if not candidate_parents[nbr]:
                    heapq.heappush(cand_heap, (-pps[nbr], int(nbr)))
                candidate_parents[nbr].append(point)

    def attach_child(child, parent):
        """Attach child to parent and update structures."""
        connected_points_list.append(child)
        connected_points_set.add(child)
        unconnected_mask[child] = False
        connected_lines_list.append([int(child), int(parent)])
        father_dict[child] = int(parent)

        # Update degrees for neighbors of the child
        for c in neighbors[child]:
            gyri_connection_count[c] -= 1

        # Child itself can now serve as parent for its unconnected neighbors
        # (this grows the frontier incrementally)
        for nbr in neighbors[child]:
            if unconnected_mask[nbr]:
                if not candidate_parents[nbr]:
                    heapq.heappush(cand_heap, (-pps[nbr], int(nbr)))
                candidate_parents[nbr].append(child)

        # Optional: free memory for child's candidate list if it existed
        if child in candidate_parents:
            del candidate_parents[child]

    # --- Main loop ---
    while unconnected_mask.any():
        # Try to attach the best candidate child (if any)
        chosen = None
        while cand_heap:
            # Lazy pop: skip children that are no longer unconnected
            _, child = heapq.heappop(cand_heap)
            if not unconnected_mask[child]:
                continue
            # Pick the best parent for this child (max pps among valid-degree parents)
            valid_parents = [p for p in candidate_parents[child] if gyri_connection_count[p] > 0]
            if not valid_parents:
                # No valid parent anymore; drop this candidate
                del candidate_parents[child]
                continue
            parent = max(valid_parents, key=lambda pr: pps[pr])
            chosen = (child, parent)
            break

        if chosen is not None:
            child, parent = chosen
            attach_child(child, parent)
            continue

        # No candidate available: start a new component from the best remaining seed
        while seed_heap and not unconnected_mask[seed_heap[0][1]]:
            heapq.heappop(seed_heap)  # discard stale entries
        if not seed_heap:
            break  # should not happen; safety
        _, seed = heapq.heappop(seed_heap)
        add_seed(seed)

    # Sanity check for duplicated reverse connections
    seen = set()
    for a, b in connected_lines_list:
        if (b, a) in seen:
            print('connection already in connected_lines_list')
            raise SystemExit(1)
        seen.add((a, b))

    write_skelenton_by_connectionPair(
        orig_sphere_polydata, connected_lines_list, output_prefix + '_sphere_initial_tree.vtk'
    )
    write_skelenton_by_connectionPair(
        orig_surf_polydata, connected_lines_list, output_prefix + '_surf_initial_tree.vtk'
    )

    return connected_lines_list, father_dict


def find_skelenton(orig_sphere_polydata, orig_surf_polydata,
                   point_patchSize_dict_updated,
                   curv_data_delete_thicknessZero,
                   original_sulc_data, thin_sulc_data,
                   point_neighbor_points_dict,
                   point_connect_points_dict_thin_gyri_parts,
                   connected_lines_list, father_dict,
                   length_thres_of_long_gyri, neighbor_missing_path_smallest_step,
                   flat_threshold_for_convex_gyri, nearest_skeleton_num,
                   island_gyri_length_thres, output_prefix):
    print('================= build skeleton:\t' + time.asctime(time.localtime(time.time())) + ' =======================')

    n = orig_sphere_polydata.GetNumberOfPoints()
    # normalize helpers
    father = _to_int_array(father_dict, n)
    # gyri_nbrs = _to_neighbors_list(point_connect_points_dict_thin_gyri_parts, n)

    # marginal points (lists as before)
    marginal_points, marginal_points_gyri, marginal_points_sulc = \
        find_marginal_point(list(range(n)), point_neighbor_points_dict, thin_sulc_data)

    # ---- trimming stage ----
    print('begin trimming  \t' + time.asctime(time.localtime(time.time())))
    tree_adj = create_tree_connection_dict(connected_lines_list)  # LoS
    inner_gyri_mask = np.ones(n, dtype=bool)
    inner_gyri_mask[marginal_points_gyri] = False
    tree_adj, deleted_round1_points = trim_allRound1_long(
        tree_adj, point_patchSize_dict_updated, point_connect_points_dict_thin_gyri_parts,
        father, inner_gyri_mask
    )
    initial_edges = create_connectingPair(tree_adj)
    print('draw initial skelenton  \t' + time.asctime(time.localtime(time.time())))
    write_skelenton_by_connectionPair(orig_sphere_polydata, initial_edges, output_prefix + '_sphere_initial_skelenton.vtk')
    write_skelenton_by_connectionPair(orig_surf_polydata,   initial_edges, output_prefix + '_surf_initial_skelenton.vtk')

    # ---- connect breaks ----
    print('connecting breaks in skelenton  \t' + time.asctime(time.localtime(time.time())))
    final_adj = connect_break_in_circle(tree_adj, point_connect_points_dict_thin_gyri_parts,
                                        deleted_round1_points, father, verbose=False)
    final_edges = create_connectingPair(final_adj)
    write_allPoints_and_skelenton_by_connectionPair(orig_sphere_polydata, final_edges, output_prefix + '_sphere_skelenton_connect_break_allpoints.vtk')
    write_allPoints_and_skelenton_by_connectionPair(orig_surf_polydata,   final_edges, output_prefix + '_surf_skelenton_connect_break_allpoints.vtk')

    # old code: "clear_empty_point_in_dict" – not needed for LoS; edges already reflect connectivity

    # ---- missing gyri ----
    print('find missing gyri  \t' + time.asctime(time.localtime(time.time())))
    final_adj = create_tree_connection_dict(final_edges)  # LoS from edges for the next stage
    final_adj = create_connection_for_missing_gyri(
        orig_surf_polydata, orig_sphere_polydata, final_adj, original_sulc_data,
        curv_data_delete_thicknessZero, length_thres_of_long_gyri, neighbor_missing_path_smallest_step,
        flat_threshold_for_convex_gyri, nearest_skeleton_num, island_gyri_length_thres, output_prefix
    )  # <-- NOTE: update create_connection_for_missing_gyri to accept LoS; return LoS

    all_edges = create_connectingPair(final_adj)
    write_allPoints_and_skelenton_by_connectionPair(orig_sphere_polydata, all_edges, output_prefix + '_sphere_skelenton_allpoints_final.vtk')
    write_allPoints_and_skelenton_by_connectionPair(orig_surf_polydata,   all_edges, output_prefix + '_surf_skelenton_allpoints_final.vtk')

    all_point_lines_adj = create_tree_connection_dict(all_edges)  # LoS

    # ---- 3-hinge ----
    print('find and draw 3hinge ' + time.asctime(time.localtime(time.time())))
    hinge3_list = create_3hinge(all_point_lines_adj)  # list[int], same as before
    with open(output_prefix + '_3hinge_ids.txt', "w") as f:
        for h in hinge3_list:
            f.write(str(h) + "\n")
    draw_3hinge_on_surf(orig_sphere_polydata, hinge3_list, output_prefix + '_sphere_3hinge_vertex.vtk')
    draw_3hinge_on_surf(orig_surf_polydata,   hinge3_list, output_prefix + '_surf_3hinge_vertex.vtk')



def los_to_nx(adj_los, *, add_coords=None):
    """
    Convert a list-of-sets adjacency (LoS) to a networkx.Graph.

    Parameters
    ----------
    adj_los : List[Set[int]]
        adj_los[i] is the set of neighbors of vertex i. Missing/empty allowed.
    add_coords : Optional[Union[vtk.vtkPoints, np.ndarray shape (N,3)]]
        If provided, attach node attributes x,y,z.

    Returns
    -------
    G : nx.Graph
    """
    n = len(adj_los)
    G = nx.Graph()
    G.add_nodes_from(range(n))

    # Edges (add each undirected edge once)
    for u, nbrs in enumerate(adj_los):
        for v in nbrs:
            if u < v:  # avoid duplicates
                G.add_edge(u, v)

    # Optional: attach coordinates from VTK or ndarray
    if add_coords is not None:
        if hasattr(add_coords, 'GetNumberOfPoints'):  # vtk.vtkPoints
            for i in range(n):
                x, y, z = add_coords.GetPoint(i)
                G.nodes[i]['x'] = float(x)
                G.nodes[i]['y'] = float(y)
                G.nodes[i]['z'] = float(z)
        else:
            coords = np.asarray(add_coords)
            if coords.shape[0] != n or coords.shape[1] != 3:
                raise ValueError(f"coords must be (N,3), got {coords.shape}")
            for i in range(n):
                x, y, z = coords[i]
                G.nodes[i]['x'] = float(x)
                G.nodes[i]['y'] = float(y)
                G.nodes[i]['z'] = float(z)

    return G




def nx_to_los(G, *, size=None):
    """
    Convert a networkx.Graph back to list-of-sets adjacency (LoS).

    Parameters
    ----------
    G : nx.Graph
    size : Optional[int]
        If provided, pad the LoS to this number of nodes.
        Defaults to max_node_id+1.

    Returns
    -------
    adj_los : List[Set[int]]
    """
    if size is None:
        size = (max(G.nodes) + 1) if len(G) else 0
    adj_los = [set() for _ in range(size)]
    for u, v in G.edges():
        if u >= size or v >= size:
            raise ValueError("size too small for node ids in G")
        adj_los[u].add(v)
        adj_los[v].add(u)
    return adj_los



def keep_largest_component_inplace(G: nx.Graph) -> None:
    """Remove all nodes not in the largest connected component (modifies G)."""
    if G.number_of_nodes() == 0:
        return
    largest_cc = max(nx.connected_components(G), key=len)
    G.remove_nodes_from(set(G.nodes) - set(largest_cc))

def keep_largest_component_copy(G: nx.Graph) -> nx.Graph:
    """Return a new graph containing only the largest connected component."""
    if G.number_of_nodes() == 0:
        return G.copy()
    largest_cc = max(nx.connected_components(G), key=len)
    return G.subgraph(largest_cc).copy()

def keep_largest_component_edges_inplace(G: nx.Graph):
    """
    Keep all nodes, but remove edges that are not entirely inside
    the largest connected component. This preserves node IDs, so
    downstream arrays (VTK point indices) remain valid.
    """
    if G.number_of_edges() == 0:
        return
    comps = list(nx.connected_components(G))
    if not comps:
        return
    largest = max(comps, key=len)
    G.remove_edges_from([(u, v) for u, v in G.edges()
                         if u not in largest or v not in largest])


def build_surface_graph(polydata):
    """Mesh 1-ring graph with Euclidean edge weights."""
    pts = polydata.GetPoints()
    nbrs = get_connect_points(polydata)  # you already have this
    Gs = nx.Graph()
    Gs.add_nodes_from(range(polydata.GetNumberOfPoints()))
    for u, vs in nbrs.items():
        u = int(u)
        x1, y1, z1 = pts.GetPoint(u)
        for v in vs:
            v = int(v)
            if u < v:
                x2, y2, z2 = pts.GetPoint(v)
                w = math.sqrt((x1-x2)**2 + (y1-y2)**2 + (z1-z2)**2)
                Gs.add_edge(u, v, weight=w)
    return Gs

def skeleton_shortest_path(G, a, b):
    """Hop-shortest path on the skeleton."""
    return nx.shortest_path(G, int(a), int(b))

def middle_on_path(path, tie='right'):
    """Middle vertex on a skeleton path (by hops)."""
    L = len(path) - 1
    if L % 2 == 0:
        return int(path[L // 2])
    i1, i2 = (L-1)//2, (L+1)//2
    if tie == 'left': return int(path[i1])
    if tie == 'lower_id': return int(min(path[i1], path[i2]))
    return int(path[i2])

def walk_branch_k_hops(G, hub, first_step, k):
    """Chain [hub, n1, n2, ...] walking away up to k edges; stop at leaf or junction."""
    chain = [int(hub), int(first_step)]
    par, cur = int(hub), int(first_step); steps = 1
    while steps < k:
        nxt = next((w for w in G.neighbors(cur) if w != par), None)
        if nxt is None or G.degree(cur) != 2:
            break
        chain.append(int(nxt))
        par, cur = cur, int(nxt); steps += 1
    return chain

def choose_branch_to_edit(G, hub, corridor_neighbor, k=3):
    """Pick one non-corridor neighbor with the longest k-hop chain (tiebreak lower id)."""
    cand = [v for v in G.neighbors(hub) if v != corridor_neighbor]
    if not cand: return None, None
    best_n, best_chain, best_len = None, None, -1
    for n1 in cand:
        chain = walk_branch_k_hops(G, hub, n1, k)
        clen = len(chain) - 1
        if clen > best_len or (clen == best_len and (best_n is None or n1 < best_n)):
            best_n, best_chain, best_len = n1, chain, clen
    return best_n, best_chain

def cut_chain_edges(G, chain):
    """Remove edges along chain [v0,...,vt]; return cut endpoint t."""
    if not chain or len(chain) < 2: return None
    for i in range(len(chain)-1):
        u, v = chain[i], chain[i+1]
        if G.has_edge(u, v): G.remove_edge(u, v)
    return int(chain[-1])

def skeleton_edges_set(G):
    """Set of undirected edges (min,max) in the skeleton."""
    return {(min(u,v), max(u,v)) for u, v in G.edges()}

def routing_graph_excluding_skeleton(Gsurf, skel_edges, allow_touch_dst=None):
    """Surface routing graph with all current skeleton edges removed.
       If allow_touch_dst is set, keep edges that touch that node."""
    H = Gsurf.copy()
    if allow_touch_dst is None:
        H.remove_edges_from(skel_edges)
    else:
        to_remove = []
        for (u, v) in skel_edges:
            if u == allow_touch_dst or v == allow_touch_dst: continue
            if H.has_edge(u, v): to_remove.append((u, v))
        H.remove_edges_from(to_remove)
    return H


# ---- helpers: canonicalize and safe add/remove --------------------------------

def _canon_edge(u, v):
    u = int(u); v = int(v)
    return (u, v) if u <= v else (v, u)

def _add_edge_if_absent(G, u, v):
    """Canonicalize (u,v), skip self-loops, add only if missing. Returns True if added."""
    u, v = _canon_edge(u, v)
    if u == v:
        return False
    if not G.has_edge(u, v):
        G.add_edge(u, v)
        return True
    return False

def _remove_edge_if_present(G, u, v):
    """Canonicalize (u,v) and remove if present. Returns True if removed."""
    u, v = _canon_edge(u, v)
    if G.has_edge(u, v):
        G.remove_edge(u, v)
        return True
    return False

# (Optional) make sure we always work with canonical skeleton edge set
def skeleton_edges_set(G):
    """Set of undirected edges (min,max) in the skeleton."""
    return {_canon_edge(u, v) for u, v in G.edges()}

# ---- patched rewire -----------------------------------------------------------

def rewire_pair_cut3_surface(G, Gsurf, a, b, *, k_cut=3,
                             allow_last_hop_to_middle=True, middle_tie='right'):
    """
    Protect the corridor a↔b; cut up to k_cut hops on one non-corridor branch
    at each hub; route cut endpoints to the corridor 'mid' via surface-shortest
    paths that avoid walking along the corridor (except the last hop into 'mid').

    Removed edges are NOT blacklisted from the router; they can be reused.
    """
    if isinstance(G, (nx.MultiGraph, nx.MultiDiGraph)):
        raise TypeError("Use networkx.Graph (simple, undirected), not MultiGraph.")

    a, b = int(a), int(b)
    if a == b or not (G.has_node(a) and G.has_node(b)):
        return None

    path = skeleton_shortest_path(G, a, b)  # hop-shortest on skeleton
    if len(path) < 2:
        return None

    mid = middle_on_path(path, tie=middle_tie)   # for d=1, 'left'→a, 'right'→b
    nb_a = path[1]            # corridor neighbor of a
    nb_b = path[-2]           # corridor neighbor of b

    # --- cut a non-corridor branch at each hub, collecting canonical removed edges
    def cut_branch(hub, corridor_neighbor):
        n1, chain = choose_branch_to_edit(G, hub, corridor_neighbor, k=k_cut)
        removed = []
        tip = None
        if chain and len(chain) >= 2:
            for i in range(len(chain) - 1):
                u, v = chain[i], chain[i+1]
                if _remove_edge_if_present(G, u, v):
                    removed.append(_canon_edge(u, v))
            tip = int(chain[-1])
        # de-dup in case chain had repeats
        if removed:
            removed = sorted(set(removed))
        return tip, removed, chain

    tipA, removedA, chainA = cut_branch(a, nb_a)
    tipB, removedB, chainB = cut_branch(b, nb_b)

    L = len(path) - 1

    if tipA is None and tipB is None:
        return mid

    # Build router graph from surface; drop CURRENT skeleton edges (canonical),
    # allow last hop into mid, and allow using previously removed edges.
    H = routing_graph_excluding_skeleton(
        Gsurf,
        skeleton_edges_set(G),
        allow_touch_dst=mid if allow_last_hop_to_middle else None
    )

    corridor_nodes = set(path) - {mid}  # forbid walking along the corridor itself

    def route_and_splice(src, dst, label):
        if src is None:
            return []
        H2 = H.copy()
        H2.remove_nodes_from(corridor_nodes)

        try:
            p = nx.shortest_path(H2, src, dst, weight='weight')
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            print(f"[3HG-REWIRE]   route{label} NO-PATH src={src} -> dst={dst} (corridor nodes forbidden)")
            return []

        added = []
        for i in range(len(p) - 1):
            u, v = _canon_edge(p[i], p[i+1])
            if _add_edge_if_absent(G, u, v):
                added.append((u, v))
        # if added:
        #     # print unique, canonical
        #     print(f"[3HG-REWIRE]   route{label} tip={src} -> mid={dst}: path={p} edges_added={added}")
        # else:
        #     print(f"[3HG-REWIRE]   route{label} tip={src} -> mid={dst}: path={p} (no new edges needed)")
        return added

    route_and_splice(tipA, mid, "A")
    route_and_splice(tipB, mid, "B")
    return mid





def rewire_all_pairs(G, Gsurf, *, hop_cutoff=3, k_cut=3,
                     allow_last_hop_to_middle=True, middle_tie='right'):
    """Batch pass: for every 3hg pair within ≤ hop_cutoff, apply rewiring."""
    three_hg = {v for v in G.nodes() if G.degree(v) >= 3}
    pairs = []
    for u in sorted(three_hg):
        for v, d in nx.single_source_shortest_path_length(G, u, cutoff=hop_cutoff).items():
            if v in three_hg and v > u and d >= 1:
                pairs.append((u, v, d))
    pairs.sort(key=lambda t: (-t[2], t[0], t[1]))  # longer first
    for u, v, _ in pairs:
        if G.degree(u) < 3 or G.degree(v) < 3:  # may have changed
            continue
        rewire_pair_cut3_surface(G, Gsurf, u, v,
                                 k_cut=k_cut,
                                 allow_last_hop_to_middle=allow_last_hop_to_middle,
                                 middle_tie=middle_tie)



def three_hinge_set(G):
    """Nodes that are 3-hinge (degree ≥ 3)."""
    return {v for v in G.nodes() if G.degree(v) >= 3}

def find_close_3hg_pairs(G, max_hops=3, *, min_hops=1):
    """
    Return all unordered 3-hinge pairs (u<v) with hop distance d in [min_hops, max_hops].
    Distances are computed on the CURRENT skeleton G.
    """
    three_hg = three_hinge_set(G)
    pairs = []
    for u in sorted(three_hg):
        dmap = nx.single_source_shortest_path_length(G, u, cutoff=max_hops)
        for v, d in dmap.items():
            if v in three_hg and v > u and min_hops <= d <= max_hops:
                pairs.append((u, v, d))
    # longest first, deterministic tiebreak
    pairs.sort(key=lambda t: (-t[2], t[0], t[1]))
    return pairs

def summarize_close_3hg_pairs(pairs, *, print_examples=5):
    """
    Print a compact summary: total count, count per distance, a few examples,
    and the minimum distance between any 3-hinge pair if available.
    """
    if not pairs:
        print("[3HG-CHECK] No close 3-hinge pairs found in the requested hop range.")
        return

    by_d = defaultdict(int)
    for _, _, d in pairs:
        by_d[d] += 1

    mins = min(d for *_, d in pairs)
    print(f"[3HG-CHECK] Found {len(pairs)} close 3-hinge pairs; "
          f"min distance among them = {mins} hop(s).")
    for d in sorted(by_d):
        print(f"  - distance {d}: {by_d[d]} pair(s)")

    print(f"  Examples (up to {print_examples}):")
    for (u, v, d) in pairs[:print_examples]:
        print(f"    (u={u}, v={v}, d={d})")



def assert_no_close_3hg(G, *, max_hops=1):
    """
    Raise an AssertionError if ANY 3-hinge pair remains within ≤ max_hops.
    Useful as a hard guard in a pipeline.
    """
    pairs = find_close_3hg_pairs(G, max_hops=max_hops, min_hops=1)
    assert not pairs, (f"{len(pairs)} 3-hinge pairs remain within ≤{max_hops} hop(s); "
                       f"example: {pairs[0]}")

def count_close_3hg(G, *, max_hops=3, min_hops=1):
    return len(find_close_3hg_pairs(G, max_hops=max_hops, min_hops=min_hops))

def skeleton_edges_set(G):  # tiny helper
    return set(G.edges())

def clean_adjacent_3hg_pairs(G, Gsurf, *, tries_per_pair=3, target_deg=2, allow_reroute=True):
    pairs = find_close_3hg_pairs(G, max_hops=1, min_hops=1)  # d = 1 only
    for u, v, _ in pairs:
        # Demote by repeated branch cuts
        for _ in range(tries_per_pair):
            if not nx.has_path(G, u, v) or nx.shortest_path_length(G, u, v) != 1:
                break
            # stop once either endpoint is no longer a hinge
            if G.degree(u) <= target_deg or G.degree(v) <= target_deg:
                break
            rewire_pair_cut3_surface(
                G, Gsurf, u, v,
                k_cut=6,  # a bit more aggressive for d=1
                allow_last_hop_to_middle=True,
                middle_tie='right'
            )

        # If still adjacent hinge-hinge, try replacing edge with a longer surface path
        if (allow_reroute and
            nx.has_path(G, u, v) and
            nx.shortest_path_length(G, u, v) == 1 and
            G.degree(u) >= 3 and G.degree(v) >= 3):
            H = routing_graph_excluding_skeleton(Gsurf, skeleton_edges_set(G))
            removed = False
            if G.has_edge(u, v):
                G.remove_edge(u, v); removed = True
            try:
                p = nx.shortest_path(H, u, v, weight='weight')
                for i in range(len(p)-1):
                    G.add_edge(p[i], p[i+1])
            except nx.NetworkXNoPath:
                if removed:
                    G.add_edge(u, v)  # restore if no alternative

def report_close_3hg_pairs(G, *, close_k=3, min_hops=1, label=""):
    """
    Print all 3-hinge pairs (u<v) with hop distance d in [min_hops, close_k],
    plus a per-distance summary. Uses your existing find_close_3hg_pairs().
    """
    pairs = find_close_3hg_pairs(G, max_hops=close_k, min_hops=min_hops)  # (u,v,d)
    print(f"[3HG-REPORT] {label} | cutoff ≤{close_k} hop(s) | total={len(pairs)}")
    if not pairs:
        return pairs

    # Summary by distance
    dist_counts = Counter(d for _, _, d in pairs)
    by_d = ", ".join(f"d={d}:{dist_counts[d]}" for d in sorted(dist_counts))
    print(f"  by distance -> {by_d}")

    # Detailed list (sorted: longer first, then u,v)
    pairs.sort(key=lambda t: (-t[2], t[0], t[1]))
    print("u,v,d,deg_u,deg_v")
    for u, v, d in pairs:
        print(f"{u},{v},{d},{G.degree(u)},{G.degree(v)}")

    return pairs

def find_skelenton_missing(orig_sphere_polydata, orig_surf_polydata,
                           skeleton_polydata, curv_data_delete_thicknessZero,
                           original_sulc_data, length_thres_of_long_gyri,
                           neighbor_missing_path_smallest_step,
                           flat_threshold_for_convex_gyri, nearest_skeleton_num,
                           island_gyri_length_thres, output_prefix):
    print('================= build skeleton:\t' + time.asctime(time.localtime(time.time())) + ' =======================')
    final_edges = read_connection_of_skelenton_file(skeleton_polydata)
    final_adj = create_tree_connection_dict(final_edges)

    print('find missing gyri  \t' + time.asctime(time.localtime(time.time())))
    final_adj = create_connection_for_missing_gyri(
        orig_surf_polydata, orig_sphere_polydata, final_adj, original_sulc_data,
        curv_data_delete_thicknessZero, length_thres_of_long_gyri,
        neighbor_missing_path_smallest_step, flat_threshold_for_convex_gyri,
        nearest_skeleton_num, island_gyri_length_thres, output_prefix
    )  # <-- accept+return LoS

    all_edges = create_connectingPair(final_adj)


    write_allPoints_and_skelenton_by_connectionPair(orig_sphere_polydata, all_edges, output_prefix + '_sphere_skelenton_allpoints_final.vtk')
    write_allPoints_and_skelenton_by_connectionPair(orig_surf_polydata,   all_edges, output_prefix + '_surf_skelenton_allpoints_final.vtk')

    all_point_lines_adj = create_tree_connection_dict(all_edges)


    # ---- NEW: edit via NetworkX and convert back ----
    coords = orig_sphere_polydata.GetPoints()  # optional for geometry
    G = los_to_nx(all_point_lines_adj, add_coords=coords)

    # >>> Do your edits on G here <<<
    # Example: keep only the largest connected component's edges
    keep_largest_component_edges_inplace(G)

    # BEFORE
    CLOSE_K = 4  # define what "close" means for your check
    
    # (You can insert your rewiring passes here and mutate G directly)
    Gsurf = build_surface_graph(orig_sphere_polydata)
    # MULTI-PASS REWIRE to cover the same notion of "close" as reported
    for _ in range(3):
        rewire_all_pairs(
            G, Gsurf,
            hop_cutoff=CLOSE_K,   # was 2; make it match your report
            k_cut=5,
            allow_last_hop_to_middle=True,
            middle_tie='right'
        )
        # AFTER

    # Convert back to LoS, preserving the full point-id space
    n_points = orig_sphere_polydata.GetNumberOfPoints()
    all_point_lines_adj = nx_to_los(G, size=n_points)

    # (Optional) re-export the edited skeleton to VTK so you can visualize it
    all_edges = create_connectingPair(all_point_lines_adj)

    write_allPoints_and_skelenton_by_connectionPair(orig_sphere_polydata, all_edges, output_prefix + '_sphere_skelenton_allpoints_final_refine.vtk')
    write_allPoints_and_skelenton_by_connectionPair(orig_surf_polydata,   all_edges, output_prefix + '_surf_skelenton_allpoints_final_refine.vtk')
    # write_allPoints_and_skelenton_by_connectionPair(orig_sphere_polydata, all_edges, output_prefix + '_sphere_skeleton_allpoints_post_nx.vtk')
    # write_allPoints_and_skelenton_by_connectionPair(orig_surf_polydata,   all_edges, output_prefix + '_surf_skeleton_allpoints_post_nx.vtk')
    # ---- END NEW ----

    print('find and draw 3hinge ' + time.asctime(time.localtime(time.time())))
    hinge3_list = create_3hinge(all_point_lines_adj)
    with open(output_prefix + '_3hinge_ids.txt', "w") as f:
        for h in hinge3_list:
            f.write(str(h) + "\n")
    draw_3hinge_on_surf(orig_sphere_polydata, hinge3_list, output_prefix + '_sphere_3hinge_vertex.vtk')
    draw_3hinge_on_surf(orig_surf_polydata,   hinge3_list, output_prefix + '_surf_3hinge_vertex.vtk')


def read_connection_of_skelenton_file(skelenten_polydata):
    connected_lines_list = list()
    line_num = skelenten_polydata.GetNumberOfCells()
    for line in range(line_num):
        pointID1 = skelenten_polydata.GetCell(line).GetPointIds().GetId(0)
        pointID2 = skelenten_polydata.GetCell(line).GetPointIds().GetId(1)
        connected_lines_list.append([pointID1, pointID2])
    return connected_lines_list


def find_convex_marginal_points_of_long_gyri(orig_sphere_polydata, final_point_lines_dict, point_neighbor_points_dict, point_connect_points_dict_gyri_parts, marginal_points_gyri, original_sulc_data, curv_data_delete_thicknessZero, point_patchSize_dict_orig, length_thres_of_long_gyri, nearest_skeleton_num, island_gyri_length_thres):
    print('find convex marginal points of long gyri  \t' + time.asctime(time.localtime(time.time())))
    convex_marginal_points_gyri = list()
    for point in marginal_points_gyri:
        first_gyri_neighbor = [first_neighbor for first_neighbor in point_neighbor_points_dict[point] if original_sulc_data[first_neighbor] < 0]
        first_sulc_neighbor = [first_neighbor for first_neighbor in point_neighbor_points_dict[point] if original_sulc_data[first_neighbor] > 0]
        if (len(first_gyri_neighbor) - 2 < len(first_sulc_neighbor)) and curv_data_delete_thicknessZero[point] < 0:
            convex_marginal_points_gyri.append(point)
    convex_marginal_points_length_dict = defaultdict(list)
    long_convax_marginal_points_list = list()
    island_convex_marginal_points_length_dict = defaultdict(list)
    for convex_marginal_point in convex_marginal_points_gyri:
        from_marginal_to_skelenton_father_sons_dict = defaultdict(list)
        from_skelenton_to_marginal_son_fathers_dict = defaultdict(list)
        path = 0
        reach_skelenton = 0
        max_step_after_reach_skelenton = 6
        skelenton_point_set = set()
        current_outer_points_list = list()
        current_outer_points_list.append(convex_marginal_point)
        while max_step_after_reach_skelenton and (not reach_skelenton):
            next_outer_points_list = list()
            for point in current_outer_points_list:
                neighbors = [neighbor for neighbor in point_connect_points_dict_gyri_parts[point] if neighbor not in from_marginal_to_skelenton_father_sons_dict.keys() and neighbor not in current_outer_points_list and curv_data_delete_thicknessZero[neighbor] < 0]
                if point in from_marginal_to_skelenton_father_sons_dict.keys():
                    print('from_marginal_to_skelenton_father_sons_dict error!')
                else:
                    from_marginal_to_skelenton_father_sons_dict[point] = neighbors
                for neighbor in neighbors:
                    if neighbor not in from_skelenton_to_marginal_son_fathers_dict.keys():
                        from_skelenton_to_marginal_son_fathers_dict[neighbor] = [point]
                    else:
                        from_skelenton_to_marginal_son_fathers_dict[neighbor].append(point)

                next_outer_points_list = next_outer_points_list + neighbors

            if len(next_outer_points_list):

                path = path + 1

                # test single point
                # if convex_marginal_point == 71363:
                #     draw_3hinge_on_surf(orig_sphere_polydata, next_outer_points_list,
                #                         output_prefix + '_71363_path_' + str(path) + '.vtk')
                #     print(path)

                skelenton_point_set = skelenton_point_set | (set(next_outer_points_list) & set(final_point_lines_dict.keys()))
                if skelenton_point_set:
                    if max_step_after_reach_skelenton == 6:
                        real_path = path
                        averaged_patchSize = 0
                        for skelenton_point in skelenton_point_set:
                            averaged_patchSize = averaged_patchSize + point_patchSize_dict_orig[skelenton_point]
                        averaged_patchSize = averaged_patchSize / len(skelenton_point_set)
                    max_step_after_reach_skelenton -= 1
                if len(skelenton_point_set) >= nearest_skeleton_num:
                    reach_skelenton = 1
                    if real_path - averaged_patchSize > length_thres_of_long_gyri:
                        convex_marginal_points_length_dict[convex_marginal_point] = [real_path, from_marginal_to_skelenton_father_sons_dict, from_skelenton_to_marginal_son_fathers_dict]
                        long_convax_marginal_points_list.append(convex_marginal_point)
                else:
                    current_outer_points_list = set(next_outer_points_list)
            else:
                if path > island_gyri_length_thres:
                    island_convex_marginal_points_length_dict[convex_marginal_point] = [path, from_marginal_to_skelenton_father_sons_dict, from_skelenton_to_marginal_son_fathers_dict]
                break

    return long_convax_marginal_points_list, convex_marginal_points_length_dict, island_convex_marginal_points_length_dict


def select_convex_endpoint_for_each_missing_gyri(long_path_convex_points_list, convex_marginal_points_length_dict, curv_data_delete_thicknessZero, point_connect_points_dict_gyri_parts, neighbor_missing_path_smallest_step):
    print('select convex endpoint for each missing gyri \t' + time.asctime(time.localtime(time.time())))
    delete_list = list()
    for convex_point in long_path_convex_points_list:
        point_connection = [point for point in convex_marginal_points_length_dict[convex_point][1].keys() if point in long_path_convex_points_list]
        current_point = point_connection[0]
        max_path = convex_marginal_points_length_dict[current_point][0]
        step_n_neighbor_list, _ = find_round_n_neighbor(convex_point, neighbor_missing_path_smallest_step, point_connect_points_dict_gyri_parts)
        for point in point_connection:
            if point in step_n_neighbor_list:
                path = convex_marginal_points_length_dict[point][0]
                if path < max_path:
                    delete_list.append(point)
                elif path > max_path:
                    max_path = path
                    delete_list.append(current_point)
                    current_point = point
                else:
                    if curv_data_delete_thicknessZero[point] < curv_data_delete_thicknessZero[current_point]:
                        delete_list.append(current_point)
                        current_point = point
    delete_list = list(set(delete_list))
    for point in delete_list:
        long_path_convex_points_list.remove(point)
    return long_path_convex_points_list


def build_point_id_graphIndex_mapping(convex_point, from_skelenton_to_marginal_son_fathers_dict):
    index = 0
    pointId_graphIndex_dict = dict()
    graphIndex_pointId_dict = dict()
    pointId_graphIndex_dict[convex_point] = index
    graphIndex_pointId_dict[index] = convex_point
    for point in from_skelenton_to_marginal_son_fathers_dict.keys():
        index += 1
        pointId_graphIndex_dict[point] = index
        graphIndex_pointId_dict[index] = point
    return pointId_graphIndex_dict, graphIndex_pointId_dict


def build_graph_for_convex_point(convex_point, id_graphIndex_dict, from_marginal_to_skelenton_father_sons_dict, curv_data_delete_thicknessZero):
    """
    Build a sparse weighted graph (NetworkX) instead of an NxN dense matrix to avoid OOM.
    Nodes are graph indices; edges connect father-son pairs with symmetric weights.
    """
    G = nx.Graph()
    for father_point in from_marginal_to_skelenton_father_sons_dict.keys():
        for son_point in from_marginal_to_skelenton_father_sons_dict[father_point]:
            weight = 1 / (pow(curv_data_delete_thicknessZero[son_point], 2) + 0.000000001)
            u = id_graphIndex_dict[father_point]
            v = id_graphIndex_dict[son_point]
            G.add_edge(u, v, weight=weight)
    return G


def find_connections_for_long_convex_marginal_point(long_convex_marginal_point, final_point_lines_dict, point_connect_points_dict_gyri_parts, curv_data_delete_thicknessZero):
    from_marginal_to_skelenton_father_sons_dict = defaultdict(list)
    from_skelenton_to_marginal_son_fathers_dict = defaultdict(list)
    connection_dicts_list = list()
    reach_skelenton = 0
    skelenton_point_set = set()
    current_outer_points_list = list()
    current_outer_points_list.append(long_convex_marginal_point)
    while not reach_skelenton:
        next_outer_points_list = list()
        for point in current_outer_points_list:
            neighbors = [neighbor for neighbor in point_connect_points_dict_gyri_parts[point] if
                         neighbor not in from_marginal_to_skelenton_father_sons_dict.keys() and neighbor not in current_outer_points_list and
                         curv_data_delete_thicknessZero[neighbor] < 0]
            if point in from_marginal_to_skelenton_father_sons_dict.keys():
                print('from_marginal_to_skelenton_father_sons_dict error!')
            else:
                from_marginal_to_skelenton_father_sons_dict[point] = neighbors
            for neighbor in neighbors:
                if neighbor not in from_skelenton_to_marginal_son_fathers_dict.keys():
                    from_skelenton_to_marginal_son_fathers_dict[neighbor] = [point]
                else:
                    from_skelenton_to_marginal_son_fathers_dict[neighbor].append(point)

            next_outer_points_list = next_outer_points_list + neighbors

        if len(next_outer_points_list):
            skelenton_point_set = skelenton_point_set | (
                        set(next_outer_points_list) & set(final_point_lines_dict.keys()))
            if len(skelenton_point_set) >= 6:
                reach_skelenton = 1
                connection_dicts_list.append(from_marginal_to_skelenton_father_sons_dict)
                connection_dicts_list.append(from_skelenton_to_marginal_son_fathers_dict)

            else:
                current_outer_points_list = set(next_outer_points_list)
        else:
            break
    return connection_dicts_list


def find_connections_for_long_island_convex_marginal_point(long_convex_marginal_point, point_connect_points_dict_gyri_parts, curv_data_delete_thicknessZero):
    from_marginal_to_skelenton_father_sons_dict = defaultdict(list)
    from_skelenton_to_marginal_son_fathers_dict = defaultdict(list)
    connection_dicts_list = list()
    reach_end = 0
    current_outer_points_list = list()
    current_outer_points_list.append(long_convex_marginal_point)
    while not reach_end:
        next_outer_points_list = list()
        for point in current_outer_points_list:
            neighbors = [neighbor for neighbor in point_connect_points_dict_gyri_parts[point] if
                         neighbor not in from_marginal_to_skelenton_father_sons_dict.keys() and neighbor not in current_outer_points_list and
                         curv_data_delete_thicknessZero[neighbor] < 0]
            if point in from_marginal_to_skelenton_father_sons_dict.keys():
                print('from_marginal_to_skelenton_father_sons_dict error!')
            else:
                from_marginal_to_skelenton_father_sons_dict[point] = neighbors
            for neighbor in neighbors:
                if neighbor not in from_skelenton_to_marginal_son_fathers_dict.keys():
                    from_skelenton_to_marginal_son_fathers_dict[neighbor] = [point]
                else:
                    from_skelenton_to_marginal_son_fathers_dict[neighbor].append(point)

            next_outer_points_list = next_outer_points_list + neighbors

        if len(next_outer_points_list):
            current_outer_points_list = set(next_outer_points_list)
        else:
            connection_dicts_list.append(from_marginal_to_skelenton_father_sons_dict)
            connection_dicts_list.append(from_skelenton_to_marginal_son_fathers_dict)
            connection_dicts_list.append(current_outer_points_list)
            reach_end = 1
    return connection_dicts_list


def build_missing_connection_recurrently(long_path_convex_points_list_sorted, final_point_lines_dict, point_connect_points_dict_gyri_parts, point_patchSize_dict_orig, curv_data_delete_thicknessZero, flat_threshold_for_convex_gyri):
    missing_connection_list = list()
    for long_convex_marginal_point in long_path_convex_points_list_sorted:
        connection_dicts_list = find_connections_for_long_convex_marginal_point(long_convex_marginal_point,
                                                                                final_point_lines_dict,
                                                                                point_connect_points_dict_gyri_parts,
                                                                                curv_data_delete_thicknessZero)
        if connection_dicts_list:
            from_marginal_to_skelenton_father_sons_dict = connection_dicts_list[0]
            from_skelenton_to_marginal_son_fathers_dict = connection_dicts_list[1]
            pointId_graphIndex_dict, graphIndex_pointId_dict = build_point_id_graphIndex_mapping(long_convex_marginal_point,
                                                                                                 from_skelenton_to_marginal_son_fathers_dict)
            graph = build_graph_for_convex_point(long_convex_marginal_point, pointId_graphIndex_dict,
                                                 from_marginal_to_skelenton_father_sons_dict,
                                                 curv_data_delete_thicknessZero)
            skelenton_point_list = [point for point in from_skelenton_to_marginal_son_fathers_dict.keys() if
                                    point in final_point_lines_dict.keys()]
            shortest_length = 100000000
            shortest_path = []
            for skelenton_point in skelenton_point_list:
                skelenton_graph_id = pointId_graphIndex_dict[skelenton_point]
                long_convex_marginal_point_id = pointId_graphIndex_dict[long_convex_marginal_point]
                path_list, length = create_shortest_path(graph, long_convex_marginal_point_id, skelenton_graph_id)
                if length < shortest_length:
                    shortest_path = path_list
                    shortest_length = length
            if shortest_path:
                if determine_real_long_path(shortest_path, graphIndex_pointId_dict, point_patchSize_dict_orig, curv_data_delete_thicknessZero, flat_threshold_for_convex_gyri):
                    for i in range(len(shortest_path) - 1):
                        if [graphIndex_pointId_dict[shortest_path[i]], graphIndex_pointId_dict[shortest_path[i + 1]]] not in missing_connection_list and [graphIndex_pointId_dict[shortest_path[i + 1]], graphIndex_pointId_dict[shortest_path[i]]] not in missing_connection_list:
                            missing_connection_list.append([graphIndex_pointId_dict[shortest_path[i]], graphIndex_pointId_dict[shortest_path[i + 1]]])

                        if graphIndex_pointId_dict[shortest_path[i]] not in final_point_lines_dict.keys():
                            final_point_lines_dict[graphIndex_pointId_dict[shortest_path[i]]] = {graphIndex_pointId_dict[shortest_path[i + 1]]}
                        else:
                            final_point_lines_dict[graphIndex_pointId_dict[shortest_path[i]]].add(graphIndex_pointId_dict[shortest_path[i + 1]])
                        if graphIndex_pointId_dict[shortest_path[i + 1]] not in final_point_lines_dict.keys():
                            final_point_lines_dict[graphIndex_pointId_dict[shortest_path[i + 1]]] = {graphIndex_pointId_dict[shortest_path[i]]}
                        else:
                            final_point_lines_dict[graphIndex_pointId_dict[shortest_path[i + 1]]].add(graphIndex_pointId_dict[shortest_path[i]])
    return missing_connection_list, final_point_lines_dict


def build_main_skeleton_for_missing_island_gyri(longest_island_convex_point, final_point_lines_dict, point_connect_points_dict_gyri_parts, point_patchSize_dict_orig, curv_data_delete_thicknessZero, flat_threshold_for_convex_gyri):
    print('build main skeleton for missing island \t' + time.asctime(time.localtime(time.time())))
    current_island_convex_point = longest_island_convex_point
    connection_dicts_list = find_connections_for_long_island_convex_marginal_point(current_island_convex_point,
                                                                                   point_connect_points_dict_gyri_parts,
                                                                                   curv_data_delete_thicknessZero)
    if connection_dicts_list:
        from_marginal_to_skelenton_father_sons_dict = connection_dicts_list[0]
        from_skelenton_to_marginal_son_fathers_dict = connection_dicts_list[1]
        pointId_graphIndex_dict, graphIndex_pointId_dict = build_point_id_graphIndex_mapping(current_island_convex_point,
                                                                                             from_skelenton_to_marginal_son_fathers_dict)
        graph = build_graph_for_convex_point(current_island_convex_point, pointId_graphIndex_dict,
                                             from_marginal_to_skelenton_father_sons_dict,
                                             curv_data_delete_thicknessZero)
        skelenton_point_list = connection_dicts_list[2]
        shortest_length = 100000000
        shortest_path = []
        for skelenton_point in skelenton_point_list:
            skelenton_graph_id = pointId_graphIndex_dict[skelenton_point]
            long_convex_marginal_point_id = pointId_graphIndex_dict[current_island_convex_point]
            path_list, length = create_shortest_path(graph, long_convex_marginal_point_id, skelenton_graph_id)
            if length < shortest_length:
                shortest_path = path_list
                shortest_length = length
        if determine_real_long_path(shortest_path, graphIndex_pointId_dict, point_patchSize_dict_orig,
                                    curv_data_delete_thicknessZero, flat_threshold_for_convex_gyri):
            for i in range(len(shortest_path) - 1):
                if graphIndex_pointId_dict[shortest_path[i]] not in final_point_lines_dict.keys():
                    final_point_lines_dict[graphIndex_pointId_dict[shortest_path[i]]] = {graphIndex_pointId_dict[shortest_path[i + 1]]}
                else:
                    final_point_lines_dict[graphIndex_pointId_dict[shortest_path[i]]].add(graphIndex_pointId_dict[shortest_path[i + 1]])
                if graphIndex_pointId_dict[shortest_path[i + 1]] not in final_point_lines_dict.keys():
                    final_point_lines_dict[graphIndex_pointId_dict[shortest_path[i + 1]]] = {graphIndex_pointId_dict[shortest_path[i]]}
                else:
                    final_point_lines_dict[graphIndex_pointId_dict[shortest_path[i + 1]]].add(graphIndex_pointId_dict[shortest_path[i]])
    return final_point_lines_dict, connection_dicts_list


def determine_real_long_path_by_curv(path, graphIndex_pointId_dict, curv_data_delete_thicknessZero):
    curv_of_path = list()
    for index in path:
        point = graphIndex_pointId_dict[index]
        curv_of_path.append(curv_data_delete_thicknessZero[point])
    return curv_of_path


def determine_real_long_path(path, graphIndex_pointId_dict, point_patchSize_dict_orig, curv_data_delete_thicknessZero, flat_threshold_for_convex_gyri):
    max_patchsize = 0
    for index in path:
        point = graphIndex_pointId_dict[index]
        if point_patchSize_dict_orig[point] > max_patchsize:
            max_patchsize = point_patchSize_dict_orig[point]
    if len(path) < 2 * max_patchsize:
        curv_of_path = determine_real_long_path_by_curv(path, graphIndex_pointId_dict, curv_data_delete_thicknessZero)
        curv_of_path_array = np.stack(curv_of_path)
        if np.sum(curv_of_path_array[0:6] > - 0.1) >= flat_threshold_for_convex_gyri:
            return False
        else:
            return True
    else:
        return True


def sort_the_long_path_convex_point(long_path_convex_points_list, convex_marginal_points_length_dict):
    long_path_convex_points_pathLength_dict = dict()
    for long_convex_point in long_path_convex_points_list:
        long_path_convex_points_pathLength_dict[long_convex_point] = convex_marginal_points_length_dict[long_convex_point][0]
    long_path_convex_points_pathLength_dict_sorted = sorted(long_path_convex_points_pathLength_dict.items(), key=lambda x: x[1], reverse=True)
    long_path_convex_points_list_sorted = [item[0] for item in long_path_convex_points_pathLength_dict_sorted]
    return long_path_convex_points_list_sorted



def _adj_los_to_dict_sets_nonempty(adj):
    """list[set] -> dict[int->set], dropping empty vertices (matches old dict behavior)."""
    d = {}
    for i, s in enumerate(adj):
        if s:
            d[i] = set(s)
    return d

def _dict_sets_to_adj_los(d, point_num):
    """dict[int->set/list] -> list[set] with length = point_num."""
    adj = [set() for _ in range(point_num)]
    for u, nbrs in d.items():
        su = adj[int(u)]
        for v in nbrs:
            su.add(int(v))
            adj[int(v)].add(int(u))
    return adj


def create_connection_for_missing_gyri(
    orig_surf_polydata,
    orig_sphere_polydata,
    final_point_lines_adj,             # <-- LoS input: list[set]
    original_sulc_data,
    curv_data_delete_thicknessZero,
    length_thres_of_long_gyri,
    neighbor_missing_path_smallest_step,
    flat_threshold_for_convex_gyri,
    nearest_skeleton_num,
    island_gyri_length_thres,
    output_prefix,
):
    """
    Accepts and returns LoS adjacency (list[set]).
    Internally converts to dict-of-sets only for helpers that still expect dicts.
    """

    # Mesh size for conversions back to LoS
    point_num = orig_sphere_polydata.GetNumberOfPoints()

    # Build graph helpers (these already return dict-like neighbor maps)
    point_connect_points_dict_gyri_parts = get_connect_points_gyri_part(orig_sphere_polydata, original_sulc_data)
    point_neighbor_points_dict = get_connect_points(orig_sphere_polydata)

    # Patch sizes (dict[int->int] as in your original)
    point_patchSize_dict_orig = find_the_patchSize_of_gyri_point(original_sulc_data, point_neighbor_points_dict)
    draw_patchSize_colorful_file(orig_sphere_polydata, orig_surf_polydata, point_patchSize_dict_orig, output_prefix, 'orig')

    # Marginals (expects dict neighbors + explicit key list like before)
    _, marginal_points_gyri, _ = find_marginal_point(
        list(point_neighbor_points_dict.keys()),
        point_neighbor_points_dict,
        original_sulc_data,
    )
    draw_3hinge_on_surf(orig_sphere_polydata, marginal_points_gyri, output_prefix + '_sphere_marginal.vtk')
    draw_3hinge_on_surf(orig_surf_polydata,    marginal_points_gyri, output_prefix + '_surf_marginal.vtk')

    # Convert current LoS skeleton to dict form for helper functions
    final_point_lines_dict = _adj_los_to_dict_sets_nonempty(final_point_lines_adj)

    # 1) Find convex marginal points on long gyri paths
    all_long_path_convex_points_list, convex_marginal_points_length_dict, island_convex_marginal_points_length_dict = \
        find_convex_marginal_points_of_long_gyri(
            orig_sphere_polydata,
            final_point_lines_dict,                  # dict form
            point_neighbor_points_dict,
            point_connect_points_dict_gyri_parts,
            marginal_points_gyri,
            original_sulc_data,
            curv_data_delete_thicknessZero,
            point_patchSize_dict_orig,
            length_thres_of_long_gyri,
            nearest_skeleton_num,
            island_gyri_length_thres,
        )

    draw_3hinge_on_surf(orig_sphere_polydata, all_long_path_convex_points_list, output_prefix + '_sphere_convex_marginal.vtk')
    draw_3hinge_on_surf(orig_surf_polydata,    all_long_path_convex_points_list, output_prefix + '_surf_convex_marginal.vtk')

    # 2) Choose endpoints and sort by path length
    long_path_convex_points_list = select_convex_endpoint_for_each_missing_gyri(
        all_long_path_convex_points_list,
        convex_marginal_points_length_dict,
        curv_data_delete_thicknessZero,
        point_connect_points_dict_gyri_parts,
        neighbor_missing_path_smallest_step,
    )
    draw_3hinge_on_surf(orig_sphere_polydata, long_path_convex_points_list, output_prefix + '_sphere_convex_marginal_long.vtk')
    draw_3hinge_on_surf(orig_surf_polydata,    long_path_convex_points_list, output_prefix + '_surf_convex_marginal_long.vtk')

    long_path_convex_points_list_sorted = sort_the_long_path_convex_point(
        long_path_convex_points_list,
        convex_marginal_points_length_dict,
    )

    # 3) Build missing connections (recurrently). Returns: list of edges, and UPDATED dict skeleton.
    missing_connection_list, final_point_lines_dict = build_missing_connection_recurrently(
        long_path_convex_points_list_sorted,
        final_point_lines_dict,                    # dict form
        point_connect_points_dict_gyri_parts,
        point_patchSize_dict_orig,
        curv_data_delete_thicknessZero,
        flat_threshold_for_convex_gyri,
    )

    # Write newly added missing connections
    write_skelenton_by_connectionPair(orig_sphere_polydata, missing_connection_list, output_prefix + '_sphere_missing_connection.vtk')
    write_skelenton_by_connectionPair(orig_surf_polydata,   missing_connection_list, output_prefix + '_surf_missing_connection.vtk')

    # Convert dict → LoS once here; keep LoS as the working structure going forward
    final_point_lines_adj = _dict_sets_to_adj_los(final_point_lines_dict, point_num)

    # ------------------ Handle island gyri ------------------

    long_path_island_convex_candicate_points_list = list(island_convex_marginal_points_length_dict.keys())

    while long_path_island_convex_candicate_points_list:
        long_path_island_convex_candicate_points_list_sorted = sort_the_long_path_convex_point(
            long_path_island_convex_candicate_points_list,
            island_convex_marginal_points_length_dict,
        )
        current_longest_island_convex_point = long_path_island_convex_candicate_points_list_sorted[0]

        # Convert to dict before calling helper
        final_point_lines_dict = _adj_los_to_dict_sets_nonempty(final_point_lines_adj)

        # This helper returns UPDATED dict skeleton + connection info dicts
        final_point_lines_dict, connection_dicts_list = build_main_skeleton_for_missing_island_gyri(
            current_longest_island_convex_point,
            final_point_lines_dict,                 # dict form
            point_connect_points_dict_gyri_parts,
            point_patchSize_dict_orig,
            curv_data_delete_thicknessZero,
            flat_threshold_for_convex_gyri,
        )

        # Back to LoS working structure
        final_point_lines_adj = _dict_sets_to_adj_los(final_point_lines_dict, point_num)

        from_marginal_to_skelenton_father_sons_dict = connection_dicts_list[0]
        from_skelenton_to_marginal_son_fathers_dict = connection_dicts_list[1]

        # Points that are still candidates AND not yet in the skeleton
        # (In LoS, "in skeleton" == degree > 0)
        island_convex_marginal_point_list = [
            p for p in from_skelenton_to_marginal_son_fathers_dict.keys()
            if p in island_convex_marginal_points_length_dict
            and len(final_point_lines_adj[p]) == 0
        ]

        # Re-scan for islands with the updated skeleton (helpers expect dict)
        final_point_lines_dict = _adj_los_to_dict_sets_nonempty(final_point_lines_adj)

        all_long_path_island_convex_points_list, convex_marginal_island_points_length_dict, _ = \
            find_convex_marginal_points_of_long_gyri(
                orig_sphere_polydata,
                final_point_lines_dict,              # dict form
                point_neighbor_points_dict,
                point_connect_points_dict_gyri_parts,
                island_convex_marginal_point_list,
                original_sulc_data,
                curv_data_delete_thicknessZero,
                point_patchSize_dict_orig,
                length_thres_of_long_gyri,
                nearest_skeleton_num,
                island_gyri_length_thres,
            )

        long_path_island_convex_points_list = select_convex_endpoint_for_each_missing_gyri(
            all_long_path_island_convex_points_list,
            convex_marginal_island_points_length_dict,
            curv_data_delete_thicknessZero,
            point_connect_points_dict_gyri_parts,
            neighbor_missing_path_smallest_step,
        )

        long_path_island_convex_points_list_sorted = sort_the_long_path_convex_point(
            long_path_island_convex_points_list,
            convex_marginal_island_points_length_dict,
        )

        # Build the remaining connections for islands; update dict skeleton
        _, final_point_lines_dict = build_missing_connection_recurrently(
            long_path_island_convex_points_list_sorted,
            final_point_lines_dict,                 # dict form
            point_connect_points_dict_gyri_parts,
            point_patchSize_dict_orig,
            curv_data_delete_thicknessZero,
            flat_threshold_for_convex_gyri,
        )

        # Back to LoS for the loop condition/updates
        final_point_lines_adj = _dict_sets_to_adj_los(final_point_lines_dict, point_num)

        # Remove handled candidates (present in either connection dict)
        finished = [
            p for p in island_convex_marginal_points_length_dict.keys()
            if p in from_marginal_to_skelenton_father_sons_dict
            or p in from_skelenton_to_marginal_son_fathers_dict
        ]
        if finished:
            sfin = set(finished)
            long_path_island_convex_candicate_points_list = [
                p for p in long_path_island_convex_candicate_points_list
                if p not in sfin
            ]
    return final_point_lines_adj


def find_the_max_sulc_point(points_list, original_sulc_data):
    max = -0
    for point in points_list:
        if original_sulc_data[point] < max:
            max = original_sulc_data[point]
            max_sulc_point = point
    return max_sulc_point


def read_thin_sphere_surf(file):
    thin_sphere_polydata = read_vtk_file(file)
    point_num = thin_sphere_polydata.GetNumberOfPoints()
    thin_sulc_data = list()
    for point in range(point_num):
        sulc = thin_sphere_polydata.GetPointData().GetArray('sulc_updated').GetTuple(point)[0]
        thin_sulc_data.append(sulc)
    thin_sulc_data = np.stack(thin_sulc_data)
    return thin_sphere_polydata, thin_sulc_data


def create_tree_connection_dict(connected_lines_list):
    """
    Faster: return list-of-sets adjacency instead of dict.
    (Callers in this file now consume LoS; external outputs remain unchanged.)
    """
    # infer point count from edges
    point_num = 0 if not connected_lines_list else max(max(u, v) for u, v in connected_lines_list) + 1
    return _edges_to_adj_list_of_sets(connected_lines_list, point_num)


def step_n_father(point, n, father_dict):
    point_father_list = list()
    current_father = father_dict[point]
    for step in range(n):
        point_father_list.append(current_father)
        current_father = father_dict[current_father]
    return point_father_list


def get_connection_degree_of_step_n_father(start_point, end_father, father_dict, point_lines_dict):
    connection_degrees = list()
    father = father_dict[start_point]
    while father != end_father:
        degree = len(point_lines_dict[father])
        connection_degrees.append(degree)
        father = father_dict[father]
    degree = len(point_lines_dict[father])
    connection_degrees.append(degree)
    return connection_degrees


def connect_break_in_circle(point_lines_adj,
                            point_connect_points_dict_thin_gyri_parts,
                            deleted_round1_points,
                            father_dict,
                            verbose=False):
    n = len(point_lines_adj)
    father = _to_int_array(father_dict, n)
    nbrs = _to_neighbors_list(point_connect_points_dict_thin_gyri_parts, n)

    # membership mask for deleted_round1_points
    del_mask = np.zeros(n, dtype=bool)
    for d in deleted_round1_points:
        del_mask[int(d)] = True

    for p in range(n):
        if len(point_lines_adj[p]) != 1:
            continue

        found = False

        # Case 1: direct 1-ring endpoint
        for nb in nbrs[p]:
            if len(point_lines_adj[nb]) == 1:
                if not set(step_n_father(p, 10, father)) & set(step_n_father(nb, 10, father)):
                    point_lines_adj[p].add(int(nb))
                    point_lines_adj[int(nb)].add(p)
                    found = True
                    break
                elif verbose:
                    pass  # same-branch; skip noisy prints

        if found:
            continue

        # Case 2: via deleted round1 neighbor
        for nb in nbrs[p]:
            if not del_mask[nb]:
                continue
            for nb2 in nbrs[nb]:
                if len(point_lines_adj[nb2]) == 1 and nb2 != p:
                    if not set(step_n_father(p, 10, father)) & set(step_n_father(nb2, 10, father)):
                        point_lines_adj[p].add(int(nb))
                        point_lines_adj[int(nb)] = {p}
                        point_lines_adj[int(nb)].add(int(nb2))
                        point_lines_adj[int(nb2)].add(int(nb))
                        found = True
                        break
            if found:
                break

        if found:
            continue

        # Case 3: connect via father’s 1-ring endpoint
        f = father[p]
        if f != -1:
            for fn in nbrs[f]:
                if fn != p and len(point_lines_adj[fn]) == 1:
                    if not set(step_n_father(f, 10, father)) & set(step_n_father(fn, 10, father)):
                        point_lines_adj[f].add(int(fn))
                        point_lines_adj[int(fn)].add(int(f))
                        # remove p--f
                        if f in point_lines_adj[p]: point_lines_adj[p].remove(int(f))
                        if p in point_lines_adj[f]: point_lines_adj[f].remove(int(p))
                        found = True
                        break
            if found:
                continue

        # Case 4: 2-step via a non-skeleton neighbor then to a 1-degree vertex
        forbid = {p, father[p]} | ({father[father[p]]} if father[p] != -1 and father[father[p]] != -1 else set())
        pairs = []
        for nb in nbrs[p]:
            if nb in forbid:
                continue
            if len(point_lines_adj[nb]) > 0:
                # neighbor already in skeleton; skip (original printed a note)
                continue
            for nb2 in nbrs[nb]:
                if nb2 in forbid or nb2 == p:
                    continue
                if len(point_lines_adj[nb2]) == 1:
                    pairs.append((int(nb), int(nb2)))

        for nb, nb2 in pairs:
            if not set(step_n_father(p, 10, father)) & set(step_n_father(nb2, 10, father)):
                point_lines_adj[p].add(nb)
                point_lines_adj[nb] = {p}
                point_lines_adj[nb].add(nb2)
                point_lines_adj[nb2].add(nb)
                found = True
                break

        if found:
            continue

        # Case 5: two deleted-round1 steps to a 1-degree vertex
        d1 = [nb for nb in nbrs[p] if del_mask[nb]]
        for nb1 in d1:
            d2 = [nb2 for nb2 in nbrs[nb1] if del_mask[nb2] and nb2 != nb1]
            for nb2 in d2:
                for nb3 in nbrs[nb2]:
                    if len(point_lines_adj[nb3]) == 1:
                        if not set(step_n_father(p, 10, father)) & set(step_n_father(nb3, 10, father)):
                            point_lines_adj[p].add(int(nb1))
                            point_lines_adj[int(nb1)].add(p)
                            point_lines_adj[int(nb1)].add(int(nb2))
                            point_lines_adj[int(nb2)].add(int(nb1))
                            point_lines_adj[int(nb2)].add(int(nb3))
                            point_lines_adj[int(nb3)].add(int(nb2))
                            found = True
                            break
                if found: break
            if found: break

        # If still not found, we silently continue (no spammy prints)
    return point_lines_adj



def clear_empty_point_in_dict(point_lines_adj):
    """
    Convert LoS -> defaultdict(set) but only include non-empty vertices (old behavior).
    """
    out = defaultdict(set)
    for u, nbrs in enumerate(point_lines_adj):
        if nbrs:
            out[u] = set(nbrs)
    return out


def trim_allRound1_long(point_lines_adj,
                        point_patchSize_dict_updated,
                        point_connect_points_dict_thin_gyri_parts,
                        father_dict,
                        inner_gyri_points):

    n_skel = len(point_lines_adj)

    # Arrays that auto-grow to cover their own max keys
    patch  = _to_float_array(point_patchSize_dict_updated, n_skel)
    father = _to_int_array(father_dict, n_skel)

    # Compute the true max index we may touch: skeleton, father, and neighbors
    max_f = int(father[father >= 0].max()) if np.any(father >= 0) else -1
    max_nbr = _max_index_in_neighbors(point_connect_points_dict_thin_gyri_parts)
    point_num_full = max(n_skel, max_f + 1, max_nbr + 1)

    # Build neighbors once with safe size
    nbrs = _to_neighbors_list(point_connect_points_dict_thin_gyri_parts, point_num_full)

    # Build inner mask (accepts bool mask or list of ids)
    if isinstance(inner_gyri_points, np.ndarray) and inner_gyri_points.dtype == bool:
        inner_mask = np.zeros(point_num_full, dtype=bool)
        # copy (truncate/pad) to point_num_full
        upto = min(point_num_full, inner_gyri_points.size)
        inner_mask[:upto] = inner_gyri_points[:upto]
    else:
        inner_mask = np.zeros(point_num_full, dtype=bool)
        for i in inner_gyri_points:
            inner_mask[int(i)] = True

    deleted_round1_points = []

    # ---- delete round-1 short branches ----
    for p in range(n_skel):
        nbr_list = list(point_lines_adj[p])
        if not nbr_list:
            continue
        degs = [len(point_lines_adj[q]) for q in nbr_list]
        long_edges = sum(d > 1 for d in degs)

        short_best = None
        short_best_ps = -np.inf
        for q, d in zip(nbr_list, degs):
            if d == 1:
                ps = patch[q]
                if ps > short_best_ps:
                    short_best_ps = ps
                    short_best = q

        current_deleted = []
        if long_edges < len(nbr_list):
            for q, d in zip(nbr_list, degs):
                if d == 1 and q != short_best:
                    if q in point_lines_adj[p]:
                        point_lines_adj[p].remove(q)
                    if p in point_lines_adj[q]:
                        point_lines_adj[q].remove(p)
                    current_deleted.append(q)
            if long_edges > 1 and short_best is not None:
                if short_best in point_lines_adj[p]:
                    point_lines_adj[p].remove(short_best)
                if p in point_lines_adj[short_best]:
                    point_lines_adj[short_best].remove(p)
                current_deleted.append(short_best)

        if long_edges == 1 and current_deleted:
            deleted_round1_points.extend(current_deleted)

    if deleted_round1_points:
        deleted_round1_points = list(set(deleted_round1_points))

    # ---- delete long branches ----
    endpoints = [u for u in range(n_skel) if len(point_lines_adj[u]) == 1]

    for endpoint in endpoints:
        step_n_father_list = step_n_father(endpoint, 6, father)

        reference_points = []
        # first ring
        for ref in nbrs[endpoint]:
            if ref < n_skel and len(point_lines_adj[ref]) >= 2:
                ok = (ref not in step_n_father_list
                      or (ref in step_n_father_list and
                          max(get_connection_degree_of_step_n_father(endpoint, ref, father, point_lines_adj)) > 2))
                if ok:
                    reference_points.append(int(ref))

        if not reference_points:
            # via inner gyri
            for inner_nb in nbrs[endpoint]:
                if not inner_mask[inner_nb]:
                    continue
                for ref in nbrs[inner_nb]:
                    if ref < n_skel and len(point_lines_adj[ref]) >= 2:
                        ok = (ref not in step_n_father_list
                              or (ref in step_n_father_list and
                                  max(get_connection_degree_of_step_n_father(endpoint, ref, father, point_lines_adj)) > 2))
                        if ok:
                            reference_points.append(int(ref))
            reference_points = list(set(reference_points))

        # same-branch check
        same_branch = False
        if reference_points:
            f_ep = father[endpoint]
            f_f_ep = father[f_ep] if f_ep != -1 else -1
            for ref in reference_points:
                fr = father[ref]
                cond = False
                if f_ep != -1 and f_ep < point_num_full:
                    cond |= (fr in nbrs[f_ep])
                if f_f_ep != -1 and f_f_ep < point_num_full:
                    cond |= (fr in nbrs[f_f_ep])
                if cond:
                    same_branch = True
                    break
                ep_chain = set(step_n_father(endpoint, 12, father))
                ref_chain = set(step_n_father(ref, 12, father))
                if ep_chain & ref_chain:
                    same_branch = True
                    break

        if same_branch:
            cur = endpoint
            while len(point_lines_adj[cur]) == 1:
                nxt = next(iter(point_lines_adj[cur]))
                point_lines_adj[cur].remove(nxt)
                point_lines_adj[nxt].remove(cur)
                cur = nxt

    return point_lines_adj, deleted_round1_points


def create_connectingPair(point_lines_adj):
    """
    Build a de-duplicated undirected edge list from list-of-sets adjacency.
    Return type unchanged: List[List[int]] (pairs).
    """
    return _adj_list_of_sets_to_edges(point_lines_adj)


def create_3hinge(point_lines_adj):
    """
    Return all vertices with degree >= 3. Return type unchanged: List[int].
    """
    return [i for i, nbrs in enumerate(point_lines_adj) if len(nbrs) >= 3]


def draw_3hinge_on_surf(surf_polydata, hinge3_list, output_3hinge_vertex):
    points_new = vtk.vtkPoints()
    vertices_new = vtk.vtkCellArray()
    vertex_num = 0
    for point in hinge3_list:
        coordinate = surf_polydata.GetPoints().GetPoint(point)
        points_new.InsertNextPoint(coordinate)
        vertex = vtk.vtkVertex()
        vertex.GetPointIds().SetId(0, vertex_num)
        vertices_new.InsertNextCell(vertex)
        vertex_num += 1
    polygonPolyData = vtk.vtkPolyData()
    polygonPolyData.SetPoints(points_new)
    polygonPolyData.SetVerts(vertices_new)
    polygonPolyData.Modified()

    if vtk.VTK_MAJOR_VERSION <= 5:
        polygonPolyData = polygonPolyData.GetProducerPort()
    else:
        polygonPolyData = polygonPolyData

    writer = vtk.vtkPolyDataWriter()
    writer.SetInputData(polygonPolyData)
    writer.SetFileName(output_3hinge_vertex)
    writer.Write()


def create_shortest_path(adj_or_graph, start, end):
    """
    Compute Dijkstra shortest path given either a NetworkX Graph or a dense adjacency matrix.
    Prefers Graph to avoid converting large matrices.
    """
    if isinstance(adj_or_graph, nx.Graph):
        G = adj_or_graph
    else:
        G = nx.Graph(adj_or_graph)
    r_list_numpy_index = nx.dijkstra_path(G, source=start, target=end, weight='weight')
    length = nx.dijkstra_path_length(G, source=start, target=end, weight='weight')
    return r_list_numpy_index, length


def draw_patchSize_colorful_file(sphere_polydata, surf_polydata, point_patchSize_dict, output_prefix, type):
    patchSize_data = list()
    for point in range(sphere_polydata.GetNumberOfPoints()):
        patchSize_data.append(point_patchSize_dict[point])
    write_featured_sphere_from_variable_single(sphere_polydata, type, patchSize_data, output_prefix + '_sphere_patchSize_' + type + '.vtk')
    write_featured_sphere_from_variable_single(surf_polydata, type, patchSize_data, output_prefix + '_surf_patchSize_' + type + '.vtk')


def process_subject(subject, args):
    INNER_MODE.update(dict(mode=getattr(args, 'inner_mode', 'orig'), min_cluster=int(getattr(args, 'inner_min_cluster', 10)), fill_thres=float(getattr(args, 'inner_fill_thres', 0.0))))
    root = args.root_dir
    sphere_list = args.sphere_list
    out_dir = root + '/' + subject + '/' + args.out_dir
    if args.force and os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    timings = defaultdict(float)
    t_total_start = time.perf_counter()
    for sphere in sphere_list:
        sphere_file = root + '/' + subject + '/' + args.input_dir + '/' + sphere + args.sphere_file
        surf_file = root + '/' + subject + '/' + args.input_dir + '/' + sphere + args.surf_file
        output_prefix = out_dir + '/' + sphere

        t0 = time.perf_counter()
        sphere_polydata = read_vtk_file(sphere_file)
        surf_polydata = read_vtk_file(surf_file)
        timings['read_mesh'] += time.perf_counter() - t0
        run_pipeline(sphere_polydata, surf_polydata, output_prefix, args, timings)

    timings['total'] = time.perf_counter() - t_total_start
    write_timings(out_dir, timings)


def write_timings(out_dir, timings):
    try:
        timing_file = os.path.join(out_dir, 'timings.txt')
        with open(timing_file, 'w') as f:
            for k in sorted(timings.keys()):
                f.write(f"{k}\t{timings[k]:.3f}\n")
        print('Timing written to', timing_file)
        print('\n'.join([f"{k}: {timings[k]:.3f}s" for k in sorted(timings.keys())]))
    except Exception as e:
        print('Failed to write timing file:', e)


def run_pipeline(sphere_polydata, surf_polydata, output_prefix, args, timings):
    """The GyralNet pipeline on one hemisphere. `sphere_polydata` is only used for mesh topology and for the
    *_sphere_* copies of the outputs; passing the surface itself is valid (surface-only mode)."""
    if True:
        t0 = time.perf_counter()
        write_featured_sphere_from_surface(sphere_polydata, surf_polydata, output_prefix + '_sphere_features.vtk')
        write_featured_sphere_from_surface(surf_polydata, surf_polydata, output_prefix + '_surf_features.vtk')
        timings['export_features'] += time.perf_counter() - t0

        print('create points connection dict:\t' + time.asctime(time.localtime(time.time())))
        t0 = time.perf_counter()
        point_neighbor_points_dict = get_connect_points(sphere_polydata)
        timings['build_adjacency'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        updated_sulc_data, original_sulc_data, curv_data_delete_thicknessZero = initialize_sulc_data(
            sphere_polydata,
            surf_polydata,
            point_neighbor_points_dict,
            args.inner_sulci_curv_thres,
            args.inner_sulci_round_thres,
            args.outer_gyri_curv_thres,
            args.inner_sulci_neighbor_curv_thres,
            output_prefix)
        timings['initialize_sulc_data'] += time.perf_counter() - t0

        print('calculate patchsize of gyri part:\t' + time.asctime(time.localtime(time.time())))
        t0 = time.perf_counter()
        point_patchSize_dict_updated = find_the_patchSize_of_gyri_point(updated_sulc_data, point_neighbor_points_dict)
        timings['calc_patchsize'] += time.perf_counter() - t0

        print('draw patchSize colorful sphere:\t' + time.asctime(time.localtime(time.time())))
        t0 = time.perf_counter()
        draw_patchSize_colorful_file(sphere_polydata, surf_polydata, point_patchSize_dict_updated, output_prefix, 'updated')
        timings['export_patchsize'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        thin_sulc_data = write_thin_gyri_on_sphere_point_marginal_sulc_curv(
            sphere_polydata,
            surf_polydata,
            point_neighbor_points_dict,
            updated_sulc_data,
            curv_data_delete_thicknessZero,
            args.expend_curv_step_size,
            output_prefix)
        timings['erosion_thin'] += time.perf_counter() - t0

        print('create thin gyri connection dict \t' + time.asctime(time.localtime(time.time())))
        t0 = time.perf_counter()
        point_connect_points_dict_thin_gyri_parts = get_connect_points_gyri_part(sphere_polydata, thin_sulc_data)
        timings['build_adjacency_thin'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        priority = None
        if getattr(args, 'tree_priority', 'patch') != 'patch':
            base = -np.asarray(curv_data_delete_thicknessZero, float) if args.tree_priority == 'curv' else -np.asarray(get_point_data_array(surf_polydata, 'sulc'), float)
            nb = [np.asarray(point_neighbor_points_dict[p], dtype=np.intp) for p in range(sphere_polydata.GetNumberOfPoints())]
            x = base.copy()
            for _ in range(int(getattr(args, 'tree_priority_smooth', 10))):
                x = 0.5 * x + 0.5 * np.array([x[n].mean() if len(n) else x[i] for i, n in enumerate(nb)])
            priority = x
        connected_lines_list, father_dict = create_tree(
            sphere_polydata,
            surf_polydata,
            point_patchSize_dict_updated,
            point_connect_points_dict_thin_gyri_parts,
            thin_sulc_data,
            output_prefix, priority=priority)
        timings['create_tree'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        find_skelenton(
            sphere_polydata,
            surf_polydata,
            point_patchSize_dict_updated,
            curv_data_delete_thicknessZero,
            original_sulc_data,
            thin_sulc_data,
            point_neighbor_points_dict,
            point_connect_points_dict_thin_gyri_parts,
            connected_lines_list,
            father_dict,
            args.length_thres_of_long_gyri,
            args.neighbor_missing_path_smallest_step,
            args.flat_threshold_for_convex_gyri,
            args.nearest_skeleton_num,
            args.island_gyri_length_thres,
            output_prefix)
        timings['build_skeleton'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        skeleton_polydata = read_vtk_file(output_prefix + '_sphere_skelenton_connect_break_allpoints.vtk')
        timings['read_skeleton_polydata'] += time.perf_counter() - t0

        t0 = time.perf_counter()
        find_skelenton_missing(
            sphere_polydata,
            surf_polydata,
            skeleton_polydata,
            curv_data_delete_thicknessZero,
            original_sulc_data,
            args.length_thres_of_long_gyri,
            args.neighbor_missing_path_smallest_step,
            args.flat_threshold_for_convex_gyri,
            args.nearest_skeleton_num,
            args.island_gyri_length_thres,
            output_prefix)
        timings['connect_missing'] += time.perf_counter() - t0


# ----------------------------------------------------------------------------------------------------
# Surface-only entry: one white-surface VTK (points + triangles) is the only input. curv and sulc are
# recomputed with FreeSurfer (mris_curvature -a 10 -> mean curvature H; mris_inflate -sulc), the cortex
# mask comes from a label file (default: fsaverage Destrieux Medial_wall/Unknown when the mesh is ico7),
# and no sphere is read or written.
# ----------------------------------------------------------------------------------------------------
FS_HOME = os.environ.get('FREESURFER_HOME', '/usr/local/freesurfer')
FSAVERAGE = os.environ.get('FSAVERAGE_DIR', os.path.join(FS_HOME, 'subjects', 'fsaverage'))


def read_surface_geometry(surf_file):
    pd = read_vtk_file(surf_file)
    n = pd.GetNumberOfPoints()
    V = np.array([pd.GetPoints().GetPoint(i) for i in range(n)], dtype=np.float64)
    polys = pd.GetPolys(); polys.InitTraversal(); ids = vtk.vtkIdList(); F = []
    while polys.GetNextCell(ids):
        F.append([ids.GetId(k) for k in range(ids.GetNumberOfIds())])
    F = np.asarray(F, dtype=np.int64)
    if F.shape[1] != 3:
        raise ValueError('surface must be a triangle mesh')
    return V, F


EDGE_LEN_MM = 0.89   # mean edge length of FreeSurfer native meshes (1 vertex / mm^2), independent of brain size


def compute_fs_features(V, F, hemi='lh', curv_avg=10, edge_len=EDGE_LEN_MM):
    """curv and sulc exactly as recon-all defines them, at recon-all's spatial scale.
    recon-all: ?h.curv = mean curvature from the second fundamental form, 2-ring neighbourhood, averaged 10x
    (mris_place_surface --curv-map 2 10 == mris_curvature -a 10, r=1.0000 on the same mesh); ?h.sulc = mris_inflate of
    smoothwm (white smoothed 3 iterations). Both operate on a mesh whose edge length is ~0.89 mm for every brain, so
    the neighbourhood/averaging act at a fixed metric scale. On a fixed-vertex-count mesh (163842 for every brain)
    the edge length scales with brain size and |curv| ends up inversely proportional to brain size (r=-0.89 with
    area), so the surface is first remeshed to that edge length (mris_remesh), the features are computed there, and
    mapped back to the input vertices by nearest point (the remeshed surface lies on the same geometry)."""
    import subprocess, tempfile
    from nibabel.freesurfer import write_geometry, read_geometry, read_morph_data
    from scipy.spatial import cKDTree
    env = dict(os.environ, FREESURFER_HOME=FS_HOME, PATH=os.path.join(FS_HOME, 'bin') + ':' + os.environ.get('PATH', ''), SUBJECTS_DIR=tempfile.gettempdir())
    wd = tempfile.mkdtemp(prefix='gyralnet_fs_')
    try:
        surf0 = os.path.join(wd, hemi + '.white.in'); write_geometry(surf0, V, F)
        surf = os.path.join(wd, hemi + '.white')
        if edge_len and edge_len > 0:
            subprocess.run(['mris_remesh', '--edge-len', str(edge_len), '-i', surf0, '-o', surf], env=env, check=True, capture_output=True)
        else:
            shutil.copy(surf0, surf)
        subprocess.run(['mris_curvature', '-w', '-a', str(curv_avg), surf], env=env, check=True, capture_output=True)
        subprocess.run(['mris_smooth', '-n', '3', '-nw', surf, os.path.join(wd, hemi + '.smoothwm')], env=env, check=True, capture_output=True)
        subprocess.run(['mris_inflate', '-sulc', 'sulc', os.path.join(wd, hemi + '.smoothwm'), os.path.join(wd, hemi + '.inflated')], env=env, check=True, capture_output=True)
        curv = read_morph_data(surf + '.H').astype(np.float32)
        sulc = read_morph_data(os.path.join(wd, hemi + '.sulc')).astype(np.float32)
        Vr, _ = read_geometry(surf)
        if len(Vr) != len(V) or not np.allclose(Vr, V):
            _, nn = cKDTree(Vr).query(V); curv, sulc = curv[nn], sulc[nn]
    finally:
        shutil.rmtree(wd, ignore_errors=True)
    return curv, sulc


def cortex_mask(n_points, hemi='lh', label_file=None):
    """1 inside cortex, 0 on the medial wall. `label_file` may be a FreeSurfer .annot (Medial_wall/Unknown
    excluded) or a .label (its vertices are cortex). Default: fsaverage Destrieux annot for ico7 meshes."""
    from nibabel.freesurfer import read_annot, read_label
    if label_file is None:
        if n_points != 163842:
            print('WARNING: no cortex label given and mesh is not fsaverage ico7 -> whole surface treated as cortex')
            return np.ones(n_points, np.float32)
        label_file = os.path.join(FSAVERAGE, 'label', hemi + '.aparc.a2009s.annot')
    if label_file.endswith('.annot'):
        annot, _, names = read_annot(label_file); names = [x.decode() if isinstance(x, bytes) else x for x in names]
        bad = [i for i, x in enumerate(names) if x in ('Unknown', 'Medial_wall')]
        m = ~np.isin(np.maximum(annot, 0), bad)
    else:
        m = np.zeros(n_points, bool); m[read_label(label_file)] = True
    return m.astype(np.float32)


def surface_polydata_with_features(V, F, curv, sulc, mask):
    pts = vtk.vtkPoints(); pts.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(V), deep=True))
    cells = vtk.vtkCellArray()
    cells.SetCells(len(F), numpy_support.numpy_to_vtkIdTypeArray(np.hstack([np.full((len(F), 1), 3, np.int64), F]).ravel(), deep=True))
    pd = vtk.vtkPolyData(); pd.SetPoints(pts); pd.SetPolys(cells)
    for name, arr in (('curv', curv), ('sulc', sulc), ('thickness', mask)):
        a = numpy_support.numpy_to_vtk(np.ascontiguousarray(arr, dtype=np.float32), deep=True); a.SetName(name); pd.GetPointData().AddArray(a)
    return pd


def remesh_surface(V, F, edge_len=EDGE_LEN_MM):
    """mris_remesh to a uniform target edge length (FreeSurfer native density). Returns (Vr, Fr)."""
    import subprocess, tempfile
    from nibabel.freesurfer import write_geometry, read_geometry
    env = dict(os.environ, FREESURFER_HOME=FS_HOME, PATH=os.path.join(FS_HOME, 'bin') + ':' + os.environ.get('PATH', ''), SUBJECTS_DIR=tempfile.gettempdir())
    wd = tempfile.mkdtemp(prefix='gyralnet_rm_')
    try:
        a = os.path.join(wd, 'in.white'); b = os.path.join(wd, 'out.white'); write_geometry(a, V, F)
        subprocess.run(['mris_remesh', '--edge-len', str(edge_len), '-i', a, '-o', b], env=env, check=True, capture_output=True)
        Vr, Fr = read_geometry(b)
    finally:
        shutil.rmtree(wd, ignore_errors=True)
    return np.asarray(Vr, np.float64), np.asarray(Fr, np.int64)


def _skeleton_edges(vtk_file):
    pd = read_vtk_file(vtk_file); lines = pd.GetLines(); lines.InitTraversal(); ids = vtk.vtkIdList(); E = []
    while lines.GetNextCell(ids):
        for k in range(ids.GetNumberOfIds() - 1):
            E.append((ids.GetId(k), ids.GetId(k + 1)))
    return np.asarray(E, dtype=np.int64).reshape(-1, 2)


def _map_skeleton(src_vtk, nn_to_orig, orig_polydata, dst_vtk, Vr=None):
    """Skeleton on the remeshed surface -> same skeleton on the input vertices (nearest point), degenerate edges dropped.
    Files whose points are not the mesh vertices (initial_skelenton: one point pair per edge) are first mapped to the
    remeshed vertices by coordinates."""
    from scipy.spatial import cKDTree
    pd = read_vtk_file(src_vtk); E = _skeleton_edges(src_vtk)
    if Vr is not None and pd.GetNumberOfPoints() != len(Vr):
        P = np.array([pd.GetPoints().GetPoint(i) for i in range(pd.GetNumberOfPoints())]); _, pid = cKDTree(Vr).query(P); E = pid[E]
    E = nn_to_orig[E]; E = E[E[:, 0] != E[:, 1]]
    E = np.unique(np.sort(E, 1), axis=0) if len(E) else E
    write_allPoints_and_skelenton_by_connectionPair(orig_polydata, [list(e) for e in E], dst_vtk)
    return E


SLIM_KEEP = ('_3hinge_ids.txt', '_surf_features.vtk', '_surf_initial_skelenton.vtk', '_surf_skelenton_allpoints_final_refine.vtk', '_surf_skelenton_allpoints_final.vtk')


def run_surface(surf_file, out_dir, args, hemi='lh', label_file=None, keep_sphere_copies=False):
    """Single-entry GyralNet: surface VTK in -> out_dir/<hemi>_* outputs on the input vertices. Returns the output prefix.
    args.remesh_pipeline (default True): the whole pipeline runs on the surface remeshed to args.edge_len (0.89 mm, FreeSurfer
    native density), so every ring/step parameter and the curvature thresholds act at a fixed physical scale regardless of brain
    size or of the input mesh's sampling; outputs are mapped back to the input vertices by nearest point (the remeshed outputs are
    kept in out_dir/remesh/). args.slim: delete intermediate files afterwards."""
    INNER_MODE.update(dict(mode=getattr(args, 'inner_mode', 'orig'), min_cluster=int(getattr(args, 'inner_min_cluster', 10)), fill_thres=float(getattr(args, 'inner_fill_thres', 0.0))))
    if getattr(args, 'force', False) and os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    output_prefix = os.path.join(out_dir, hemi)
    timings = defaultdict(float); t_total = time.perf_counter()
    t0 = time.perf_counter()
    V, F = read_surface_geometry(surf_file)
    mask = cortex_mask(len(V), hemi, label_file)
    edge_len = float(getattr(args, 'edge_len', EDGE_LEN_MM)); remesh = bool(getattr(args, 'remesh_pipeline', True)) and edge_len > 0
    if remesh:
        from scipy.spatial import cKDTree
        Vr, Fr = remesh_surface(V, F, edge_len)
        _, nn_r2o = cKDTree(V).query(Vr)            # remeshed vertex -> nearest input vertex
        _, nn_o2r = cKDTree(Vr).query(V)            # input vertex -> nearest remeshed vertex
        curv, sulc = compute_fs_features(Vr, Fr, hemi, getattr(args, 'curv_avg', 10), edge_len=0)
        surf_r = surface_polydata_with_features(Vr, Fr, curv, sulc, mask[nn_r2o])
        surf_o = surface_polydata_with_features(V, F, curv[nn_o2r], sulc[nn_o2r], mask)
        timings['features'] += time.perf_counter() - t0
        rdir = os.path.join(out_dir, 'remesh'); os.makedirs(rdir, exist_ok=True); rprefix = os.path.join(rdir, hemi)
        run_pipeline(surf_r, surf_r, rprefix, args, timings)
        t0 = time.perf_counter()
        write_featured_sphere_from_surface(surf_o, surf_o, output_prefix + '_surf_features.vtk')
        for name in ('_surf_initial_skelenton.vtk', '_surf_skelenton_allpoints_final.vtk', '_surf_skelenton_allpoints_final_refine.vtk'):
            if os.path.exists(rprefix + name):
                E = _map_skeleton(rprefix + name, nn_r2o, surf_o, output_prefix + name, Vr)
        deg = np.bincount(E.ravel(), minlength=len(V)) if len(E) else np.zeros(len(V), int)
        hinge = np.where(deg >= 3)[0]
        with open(output_prefix + '_3hinge_ids.txt', 'w') as fh:
            fh.write('\n'.join(str(int(h)) for h in hinge) + ('\n' if len(hinge) else ''))
        timings['map_back'] += time.perf_counter() - t0
        for f in os.listdir(rdir):
            if f.startswith(hemi + '_sphere_') or (getattr(args, 'slim', False) and not f.endswith(SLIM_KEEP)):
                os.remove(os.path.join(rdir, f))
    else:
        curv, sulc = compute_fs_features(V, F, hemi, getattr(args, 'curv_avg', 10), edge_len)
        surf_polydata = surface_polydata_with_features(V, F, curv, sulc, mask)
        timings['features'] += time.perf_counter() - t0
        run_pipeline(surf_polydata, surf_polydata, output_prefix, args, timings)
        for f in os.listdir(out_dir):
            if f.startswith(hemi + '_sphere_') and not keep_sphere_copies:
                os.remove(os.path.join(out_dir, f))
            elif getattr(args, 'slim', False) and f.startswith(hemi + '_') and not f.endswith(SLIM_KEEP):
                os.remove(os.path.join(out_dir, f))
    timings['total'] = time.perf_counter() - t_total
    write_timings(out_dir, timings)
    return output_prefix


def main(args):
    root = args.root_dir
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)
    subjects_list = [name for name in os.listdir(root) if name.isdigit() and os.path.isdir(os.path.join(root, name))]
    # Single-subject mode overrides range filtering
    if getattr(args, 'subject_id', None):
        subjects_list = [str(args.subject_id)] if os.path.isdir(os.path.join(root, str(args.subject_id))) else []
    # Apply subject ID range filter if provided
    try:
        start_id = int(args.subject_list_start_id) if args.subject_list_start_id is not None else None
        end_id = int(args.subject_list_end_id) if args.subject_list_end_id is not None else None
    except Exception:
        start_id, end_id = None, None
    if start_id is not None and end_id is not None:
        if start_id > end_id:
            start_id, end_id = end_id, start_id
        subjects_list = [s for s in subjects_list if start_id <= int(s) <= end_id]
    subjects_list.sort()
    print(subjects_list)
    if getattr(args, 'subject_id', None):
        for subject in subjects_list:
            process_subject(subject, args)
    elif getattr(args, 'num_workers', 1) and args.num_workers > 1:
        print('Running in parallel with workers:', args.num_workers)
        global EXECUTOR
        EXECUTOR = ProcessPoolExecutor(max_workers=args.num_workers)
        try:
            with EXECUTOR as executor:
                futures = [executor.submit(process_subject, subject, args) for subject in subjects_list]
                for f in as_completed(futures):
                    try:
                        f.result()
                    except Exception as e:
                        print('Subject failed with exception:', e)
        except KeyboardInterrupt:
            print('KeyboardInterrupt received in main, cancelling futures...')
            _terminate_children_and_exit()
        finally:
            EXECUTOR = None
    else:
        for subject in subjects_list:
            process_subject(subject, args)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="GyralNet creation by expending algorithm")
    parser.add_argument('-root_dir', '--root_dir', type=str, default='/home/tong/Desktop/test_gnet_refine/', help='root for input data')

    parser.add_argument('-subject_list_start_id', '--subject_list_start_id', type=int, default=100206, help='subjects list start and end ids')
    parser.add_argument('-subject_list_end_id', '--subject_list_end_id', type=int, default=9967782, help='subjects list start and end ids')

    parser.add_argument('-input_dir', '--input_dir', type=str, default='recon_all_result/surf', help='input dir within each subject')
    parser.add_argument('-out_dir', '--out_dir', type=str, default='gyralnet_island_resample_163842_scanner', help='out dir within each subject')
    parser.add_argument('-sphere_list', '--sphere_list', type=list, default=['lh','rh'], help='spheres')
    parser.add_argument('-sphere_file', '--sphere_file', type=str, default='.sphere.resample.163842.scanner.vtk', help='sphere_file name')
    parser.add_argument('-surf_file', '--surf_file', type=str, default='.white.resample.163842.scanner.vtk', help='surf_file name')
    # The following feature files are now read from surface point data instead of external files.
    # parser.add_argument('-curv_file', '--curv_file', type=str, default='.curv', help='curv_file name')
    # parser.add_argument('-sulc_file', '--sulc_file', type=str, default='.sulc', help='sulc_file name')
    # parser.add_argument('-thickness_file', '--thickness_file', type=str, default='.thickness', help='thickness_file name')

    parser.add_argument('-inner_sulci_curv_thres', '--inner_sulci_curv_thres', type=float, default=0.06, help='the curv threshold to identify sulci in the gyri part')
    parser.add_argument('-inner_sulci_neighbor_curv_thres', '--inner_sulci_neighbor_curv_thres', type=float, default=0.006, help='the curv threshold to change the neighbor to sulci')
    parser.add_argument('-inner_sulci_round_thres', '--inner_sulci_round_thres', type=int, default=6, help='the patch size threshold to identify sulci in the gyri part')
    parser.add_argument('-outer_gyri_curv_thres', '--outer_gyri_curv_thres', type=float, default=-0.03, help='the curv threshold to identify gyri in the sulci part')
    parser.add_argument('-expend_curv_step_size', '--expend_curv_step_size', type=float, default=0.02, help='during expending, the edges with small curv will be erosen first')
    parser.add_argument('-length_thres_of_long_gyri', '--length_thres_of_long_gyri', type=int, default=6, help='length threshold to select missing long gyri')
    parser.add_argument('-neighbor_missing_path_smallest_step', '--neighbor_missing_path_smallest_step', type=int, default=15, help='length threshold to select missing long gyri')
    parser.add_argument('-flat_threshold_for_convex_gyri', '--flat_threshold_for_convex_gyri', type=int, default=4, help='to evaluate if the long path represent a convex gyri')
    parser.add_argument('-nearest_skeleton_num', '--nearest_skeleton_num', type=int, default=6, help='the number of nearest skeleton points to each marginal convex point')
    parser.add_argument('-island_gyri_length_thres', '--island_gyri_length_thres', type=int, default=20, help='the lower bound the the length of island gyri to be connected')
    parser.add_argument('-num_workers', '--num_workers', type=int, default=1, help='number of parallel workers over subjects')
    parser.add_argument('--tree_priority', type=str, default='patch', help='tree growth order: patch | curv | sulc (smoothed ridge strength)')
    parser.add_argument('--inner_mode', type=str, default='orig', help='inner-sulci rule: orig | off | cluster')
    parser.add_argument('--inner_min_cluster', type=int, default=10)
    parser.add_argument('--inner_fill_thres', type=float, default=0.0)
    parser.add_argument('--tree_priority_smooth', type=int, default=10, help='smoothing iterations for the ridge priority')
    parser.add_argument('-subject_id', '--subject_id', type=str, default='', help='run a single subject id (overrides range and parallel)')
    parser.add_argument('-f', '--force', action='store_true', help='force remove and recreate per-subject output directory')

    parser.add_argument('--surf', type=str, default='', help='surface-only mode: a single white-surface VTK (points + triangles); curv/sulc are recomputed with FreeSurfer, no sphere needed')
    parser.add_argument('--out', type=str, default='', help='surface-only mode: output directory')
    parser.add_argument('--hemi', type=str, default='lh', help='surface-only mode: hemisphere (for the cortex label)')
    parser.add_argument('--cortex_label', type=str, default=None, help='surface-only mode: .annot or .label defining cortex (default: fsaverage Destrieux)')
    parser.add_argument('--curv_avg', type=int, default=10, help='surface-only mode: mris_curvature -a averaging iterations')
    parser.add_argument('--edge_len', type=float, default=EDGE_LEN_MM, help='surface-only mode: remesh to this edge length (mm); 0 = no remeshing')
    parser.add_argument('--remesh_pipeline', type=int, default=1, help='surface-only mode: 1 = run the whole pipeline on the remeshed surface (physical scale), 0 = only compute curv/sulc on it')
    parser.add_argument('--slim', type=int, default=0, help='surface-only mode: 1 = delete intermediate outputs')

    args = parser.parse_args()
    print(args)
    if args.surf:
        run_surface(args.surf, args.out or os.path.splitext(args.surf)[0] + '_gyralnet', args, args.hemi, args.cortex_label)
    else:
        main(args)

