import sys
import importlib.util
from pathlib import Path

import gmsh
import numpy as np

from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCP.Bnd import Bnd_Box
from OCP.GeomAbs import GeomAbs_CN
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TColStd import TColStd_Array1OfReal
from OCP.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_ON
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt, gp_Pnt2d

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.py"
config_spec = importlib.util.spec_from_file_location("step_mesher_config", CONFIG_PATH)
config_module = importlib.util.module_from_spec(config_spec)
config_spec.loader.exec_module(config_module)

STEP1_MESH_PROFILE_DEFAULT = config_module.STEP1_MESH_PROFILE_DEFAULT
get_step1_mesh_profile = config_module.get_step1_mesh_profile

step_file = sys.argv[1]
out_npz = sys.argv[2]
mesh_size = float(sys.argv[3])
mesh_profile_name = sys.argv[4] if len(sys.argv) > 4 else STEP1_MESH_PROFILE_DEFAULT
mesh_profile = get_step1_mesh_profile(mesh_profile_name)


def _bbox_center(bb):
    return np.array([
        0.5 * (bb[0] + bb[3]),
        0.5 * (bb[1] + bb[4]),
        0.5 * (bb[2] + bb[5]),
    ], dtype=float)


def _bbox_sizes(bb):
    return np.array([
        bb[3] - bb[0],
        bb[4] - bb[1],
        bb[5] - bb[2],
    ], dtype=float)


def _bbox_diag(bb):
    return float(np.linalg.norm(_bbox_sizes(bb)))


def _as_occ_face(shape):
    return TopoDS.Face_s(shape) if hasattr(TopoDS, "Face_s") else shape


def _read_occ_faces(step_path):
    reader = STEPControl_Reader()
    status = reader.ReadFile(str(step_path))
    if status != IFSelect_RetDone:
        raise RuntimeError(f"OCC STEP read failed, status={status}")
    reader.TransferRoots()
    shape = reader.OneShape()

    faces = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        faces.append(_as_occ_face(exp.Current()))
        exp.Next()
    return faces


def _face_descriptor_occ(face):
    bb = Bnd_Box()
    BRepBndLib.Add_s(face, bb)
    x0, y0, z0, x1, y1, z1 = bb.Get()
    bbox = np.array([x0, y0, z0, x1, y1, z1], dtype=float)

    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props, 1e-9)

    return {
        "bb": bbox,
        "center": _bbox_center(bbox),
        "sizes": _bbox_sizes(bbox),
        "diag": _bbox_diag(bbox),
        "area": float(props.Mass()),
    }


def _face_descriptor_gmsh(face_tag):
    bb = np.asarray(gmsh.model.getBoundingBox(2, int(face_tag)), dtype=float)
    try:
        area = float(gmsh.model.occ.getMass(2, int(face_tag)))
    except Exception:
        area = np.nan
    return {
        "bb": bb,
        "center": _bbox_center(bb),
        "sizes": _bbox_sizes(bb),
        "diag": _bbox_diag(bb),
        "area": area,
    }


def _descriptor_cost(gm_face, occ_face, model_diag, area_scale):
    center_term = np.linalg.norm(gm_face["center"] - occ_face["center"]) / max(model_diag, 1e-15)
    sizes_term = np.linalg.norm(gm_face["sizes"] - occ_face["sizes"]) / max(model_diag, 1e-15)
    diag_term = abs(gm_face["diag"] - occ_face["diag"]) / max(model_diag, 1e-15)
    bb_term = np.linalg.norm(gm_face["bb"] - occ_face["bb"]) / max(model_diag, 1e-15)

    if np.isfinite(gm_face["area"]) and np.isfinite(occ_face["area"]):
        area_term = abs(gm_face["area"] - occ_face["area"]) / max(area_scale, 1e-15)
    else:
        area_term = 0.0

    return 5.0 * bb_term + 4.0 * center_term + 4.0 * sizes_term + 2.0 * diag_term + 2.0 * area_term


def _array1_values(arr):
    try:
        return [float(x) for x in arr]
    except TypeError:
        pass

    lower = int(arr.Lower()) if hasattr(arr, "Lower") else 1
    upper = int(arr.Upper()) if hasattr(arr, "Upper") else (lower - 1)
    values = []
    for i in range(lower, upper + 1):
        if hasattr(arr, "Value"):
            values.append(float(arr.Value(i)))
        elif hasattr(arr, "GetValue"):
            values.append(float(arr.GetValue(i)))
        else:
            raise TypeError("Unsupported TColStd_Array1OfReal access pattern")
    return values


def _surface_point(adaptor, u, v):
    try:
        p = adaptor.Value(float(u), float(v))
    except Exception:
        p = gp_Pnt()
        adaptor.D0(float(u), float(v), p)
    return np.array([float(p.X()), float(p.Y()), float(p.Z())], dtype=float)


def _continuity_breaks(adaptor, axis):
    if axis == "u":
        n_intervals = int(adaptor.NbUIntervals(GeomAbs_CN))
        if n_intervals <= 1:
            return []
        arr = TColStd_Array1OfReal(1, n_intervals + 1)
        adaptor.UIntervals(arr, GeomAbs_CN)
    else:
        n_intervals = int(adaptor.NbVIntervals(GeomAbs_CN))
        if n_intervals <= 1:
            return []
        arr = TColStd_Array1OfReal(1, n_intervals + 1)
        adaptor.VIntervals(arr, GeomAbs_CN)

    values = _array1_values(arr)
    if len(values) <= 2:
        return []

    first = float(values[0])
    last = float(values[-1])
    tol = 1e-12 * max(1.0, abs(first), abs(last))

    out = []
    for val in values[1:-1]:
        val = float(val)
        if abs(val - first) <= tol or abs(val - last) <= tol:
            continue
        if out and abs(val - out[-1]) <= tol:
            continue
        out.append(val)
    return out


def _sample_iso_segments(face, adaptor, classifier, *, const_dir, const_val, n_samples):
    umin = float(adaptor.FirstUParameter())
    umax = float(adaptor.LastUParameter())
    vmin = float(adaptor.FirstVParameter())
    vmax = float(adaptor.LastVParameter())

    if not np.all(np.isfinite([umin, umax, vmin, vmax])):
        return []

    if const_dir == "u":
        t0, t1 = vmin, vmax

        def uv_of(t):
            return float(const_val), float(t)
    else:
        t0, t1 = umin, umax

        def uv_of(t):
            return float(t), float(const_val)

    if abs(t1 - t0) <= 1e-15:
        return []

    # Sampling + face classification keeps helpers inside trimmed faces without
    # turning them into real CAD edges in the exported topology.
    ts = np.linspace(t0, t1, int(max(3, n_samples)))
    segments = []
    current = []
    point_tol = 1e-11

    for t in ts:
        u, v = uv_of(t)
        state = classifier.Perform(gp_Pnt2d(float(u), float(v)), True)
        is_inside = (state == TopAbs_IN) or (state == TopAbs_ON)

        if is_inside:
            xyz = _surface_point(adaptor, u, v)
            if current and np.linalg.norm(xyz - current[-1]) <= point_tol:
                continue
            current.append(xyz)
        else:
            if len(current) >= 2:
                segments.append(np.asarray(current, dtype=float))
            current = []

    if len(current) >= 2:
        segments.append(np.asarray(current, dtype=float))

    return segments


def _polyline_length(points):
    if len(points) < 2:
        return 0.0
    diffs = np.diff(points, axis=0)
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def _deduplicate_points(points, tol):
    out = []
    for p in np.asarray(points, dtype=float):
        if not out or np.linalg.norm(p - out[-1]) > tol:
            out.append(np.asarray(p, dtype=float))
    return np.asarray(out, dtype=float) if out else np.zeros((0, 3), dtype=float)


def _resample_polyline_by_spacing(points, target_spacing, min_points=3, protected_points=None):
    points = np.asarray(points, dtype=float)
    if len(points) <= min_points or target_spacing <= 0.0:
        return points

    seg_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    total_length = float(np.sum(seg_lengths))
    if total_length <= 1e-14:
        return points

    n_target = int(np.ceil(total_length / float(target_spacing))) + 1
    n_target = max(int(min_points), min(int(n_target), len(points)))
    if n_target >= len(points):
        return points

    cumulative = np.concatenate(([0.0], np.cumsum(seg_lengths)))

    protected_s = []
    if protected_points is not None:
        projection_tol = max(1e-8, 1e-3 * total_length)
        for protected in np.asarray(protected_points, dtype=float):
            best_dist = np.inf
            best_s = None
            for k, (a, b) in enumerate(zip(points[:-1], points[1:])):
                ab = b - a
                denom = float(np.dot(ab, ab))
                if denom <= 1e-30:
                    alpha = 0.0
                    q = a
                else:
                    alpha = float(np.dot(protected - a, ab) / denom)
                    alpha = max(0.0, min(1.0, alpha))
                    q = a + alpha * ab
                dist = float(np.linalg.norm(protected - q))
                if dist < best_dist:
                    best_dist = dist
                    best_s = float(cumulative[k] + alpha * seg_lengths[k])
            if best_s is not None and best_dist <= projection_tol:
                if 1e-12 < best_s < total_length - 1e-12:
                    protected_s.append(best_s)

    base_targets = np.linspace(0.0, total_length, n_target)
    keep_distance = 0.35 * float(target_spacing)
    targets = [0.0, total_length]
    targets.extend(protected_s)
    for s in base_targets[1:-1]:
        if protected_s and min(abs(float(s) - ps) for ps in protected_s) < keep_distance:
            continue
        targets.append(float(s))
    targets = np.asarray(sorted(targets), dtype=float)
    if len(targets) > 1:
        filtered = [float(targets[0])]
        min_sep = max(1e-12, 0.1 * float(target_spacing))
        for s in targets[1:]:
            if s - filtered[-1] >= min_sep or abs(s - total_length) <= 1e-12:
                filtered.append(float(s))
        targets = np.asarray(filtered, dtype=float)

    out = []
    seg_idx = 0
    for s in targets:
        while seg_idx < len(seg_lengths) - 1 and cumulative[seg_idx + 1] < s:
            seg_idx += 1
        denom = seg_lengths[seg_idx]
        if denom <= 1e-14:
            out.append(points[seg_idx].copy())
        else:
            alpha = (s - cumulative[seg_idx]) / denom
            out.append((1.0 - alpha) * points[seg_idx] + alpha * points[seg_idx + 1])
    return np.asarray(out, dtype=float)


def _add_helper_curve(points):
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return None

    point_tol = 1e-11
    points = _deduplicate_points(points, tol=point_tol)
    if len(points) < 2:
        return None
    if _polyline_length(points) <= 1e-12:
        return None

    closed = np.linalg.norm(points[0] - points[-1]) <= point_tol
    if closed and len(points) >= 2:
        points = points[:-1]
        points = _deduplicate_points(points, tol=point_tol)
        if len(points) < 3:
            closed = False

    point_tags = [
        gmsh.model.occ.addPoint(float(p[0]), float(p[1]), float(p[2]), 0.0)
        for p in points
    ]
    if len(point_tags) < 2:
        return None

    if closed:
        point_tags.append(point_tags[0])

    if len(point_tags) == 2:
        return gmsh.model.occ.addLine(point_tags[0], point_tags[1])
    return gmsh.model.occ.addSpline(point_tags)


def _curve_samples(curve_tag, n_samples):
    pmin, pmax = gmsh.model.getParametrizationBounds(1, int(curve_tag))
    if len(pmin) == 0 or len(pmax) == 0:
        return np.zeros((0, 3), dtype=float)

    a = float(pmin[0])
    b = float(pmax[0])
    if not np.isfinite(a) or not np.isfinite(b):
        return np.zeros((0, 3), dtype=float)

    params = np.linspace(a, b, int(max(2, n_samples)), dtype=float).tolist()
    coords = np.asarray(gmsh.model.getValue(1, int(curve_tag), params), dtype=float)
    if coords.size == 0:
        return np.zeros((0, 3), dtype=float)
    return coords.reshape(-1, 3)


def _dist_point_to_polyline(point, polyline):
    point = np.asarray(point, dtype=float)
    polyline = np.asarray(polyline, dtype=float)

    if len(polyline) == 0:
        return np.inf
    if len(polyline) == 1:
        return float(np.linalg.norm(point - polyline[0]))

    best = np.inf
    for a, b in zip(polyline[:-1], polyline[1:]):
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom <= 1e-30:
            dist = float(np.linalg.norm(point - a))
        else:
            t = float(np.dot(point - a, ab) / denom)
            t = max(0.0, min(1.0, t))
            q = a + t * ab
            dist = float(np.linalg.norm(point - q))
        if dist < best:
            best = dist
    return best


def _curve_distance_to_reference_polyline(sample_points, reference_polyline):
    sample_points = np.asarray(sample_points, dtype=float)
    reference_polyline = np.asarray(reference_polyline, dtype=float)

    if len(sample_points) == 0 or len(reference_polyline) == 0:
        return np.inf, np.inf

    dists = [_dist_point_to_polyline(p, reference_polyline) for p in sample_points]
    return float(np.mean(dists)), float(np.max(dists))


def _vertex_point(vertex_tag):
    try:
        coords = np.asarray(gmsh.model.getValue(0, int(vertex_tag), []), dtype=float)
        if coords.size >= 3 and np.all(np.isfinite(coords[:3])):
            return coords[:3]
    except Exception:
        pass

    bb = np.asarray(gmsh.model.getBoundingBox(0, int(vertex_tag)), dtype=float)
    return _bbox_center(bb)


def _build_face_helper_curves(face, target_spacing=None):
    adaptor = BRepAdaptor_Surface(face, True)

    try:
        is_doubly_periodic = bool(adaptor.IsUPeriodic()) and bool(adaptor.IsVPeriodic())
    except Exception:
        is_doubly_periodic = False
    try:
        is_doubly_closed = bool(adaptor.IsUClosed()) and bool(adaptor.IsVClosed())
    except Exception:
        is_doubly_closed = False

    if is_doubly_periodic or is_doubly_closed:
        # Closed genus-one faces (e.g. a torus-like sweep exported as a single
        # periodic B-spline face) have seam-loop bookkeeping that is fragile
        # under OCC fragmentation. Gmsh can mesh the original face directly;
        # adding internal helper curves can make the 1D mesh appear open.
        return [], {
            "u_break_count": 0,
            "v_break_count": 0,
        }

    try:
        face_tol = max(float(adaptor.Tolerance()), 1e-9)
    except Exception:
        face_tol = 1e-9

    try:
        classifier = BRepTopAdaptor_FClass2d(face, face_tol)
    except Exception:
        return [], {
            "u_break_count": 0,
            "v_break_count": 0,
        }

    u_breaks = _continuity_breaks(adaptor, "u")
    v_breaks = _continuity_breaks(adaptor, "v")

    if not u_breaks and not v_breaks:
        return [], {
            "u_break_count": 0,
            "v_break_count": 0,
        }

    n_u_intervals = max(1, int(adaptor.NbUIntervals(GeomAbs_CN)))
    n_v_intervals = max(1, int(adaptor.NbVIntervals(GeomAbs_CN)))

    helpers = []

    def add_segments(segments, protected_points, axis, const_val):
        for segment in segments:
            if target_spacing is None:
                sampled = segment
            else:
                sampled = _resample_polyline_by_spacing(
                    segment,
                    target_spacing=target_spacing,
                    min_points=5,
                    protected_points=protected_points,
                )
            helpers.append({
                "points": sampled,
                "axis": str(axis),
                "param": float(const_val),
            })

    for u0 in u_breaks:
        protected_points = [
            _surface_point(adaptor, u0, v0)
            for v0 in v_breaks
        ]
        add_segments(
            _sample_iso_segments(
                face,
                adaptor,
                classifier,
                const_dir="u",
                const_val=u0,
                n_samples=max(49, 12 * n_v_intervals + 1),
            ),
            protected_points,
            "u",
            u0,
        )
    for v0 in v_breaks:
        protected_points = [
            _surface_point(adaptor, u0, v0)
            for u0 in u_breaks
        ]
        add_segments(
            _sample_iso_segments(
                face,
                adaptor,
                classifier,
                const_dir="v",
                const_val=v0,
                n_samples=max(49, 12 * n_u_intervals + 1),
            ),
            protected_points,
            "v",
            v0,
        )

    return helpers, {
        "u_break_count": len(u_breaks),
        "v_break_count": len(v_breaks),
    }


gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)

gmsh.model.occ.importShapes(step_file)
gmsh.model.occ.synchronize()

# Step 1 only needs a surface mesh. Removing imported volumes lets us fragment
# the surface shell without leaving overlapping copies of the original solid
# faces in the model.
volumes = list(gmsh.model.getEntities(3))
if volumes:
    gmsh.model.occ.remove(volumes, recursive=False)
    gmsh.model.occ.synchronize()

original_vertices = list(gmsh.model.getEntities(0))
original_curves = list(gmsh.model.getEntities(1))
original_faces = list(gmsh.model.getEntities(2))

original_vertex_tags = {int(tag) for _, tag in original_vertices}
original_curve_tags = {int(tag) for _, tag in original_curves}
original_face_tags = [int(tag) for _, tag in original_faces]
face_tags_unique_sorted = sorted(original_face_tags)

curve_tags_unique = np.array([int(ctag) for _, ctag in original_curves], dtype=int)

# ------------------------------------------------------------
# Snapshot original CAD topology BEFORE any temporary fragmentation
# ------------------------------------------------------------
curve_endpoint_vertices = []
for ctag in curve_tags_unique.tolist():
    bnd = gmsh.model.getBoundary([(1, int(ctag))], combined=False, oriented=False, recursive=False)
    verts = [int(tag) for dim, tag in bnd if dim == 0 and int(tag) in original_vertex_tags]

    verts_unique = []
    for v in verts:
        if v not in verts_unique:
            verts_unique.append(v)

    if len(verts_unique) >= 2:
        curve_endpoint_vertices.append([verts_unique[0], verts_unique[1]])
    elif len(verts_unique) == 1:
        curve_endpoint_vertices.append([verts_unique[0], verts_unique[0]])
    else:
        curve_endpoint_vertices.append([-1, -1])

curve_endpoint_vertices = np.asarray(curve_endpoint_vertices, dtype=int)

face_boundary_curve_flat_list = []
face_boundary_curve_offsets = [0]
for ftag in face_tags_unique_sorted:
    bnd = gmsh.model.getBoundary([(2, int(ftag))], combined=False, oriented=False, recursive=False)
    curves_on_face = [int(tag) for dim, tag in bnd if dim == 1 and int(tag) in original_curve_tags]

    curves_unique = []
    for c in curves_on_face:
        if c not in curves_unique:
            curves_unique.append(c)

    face_boundary_curve_flat_list.extend(curves_unique)
    face_boundary_curve_offsets.append(len(face_boundary_curve_flat_list))

face_boundary_curve_flat = np.asarray(face_boundary_curve_flat_list, dtype=int)
face_boundary_curve_offsets = np.asarray(face_boundary_curve_offsets, dtype=int)

original_face_desc_by_tag = {
    int(ftag): _face_descriptor_gmsh(int(ftag))
    for ftag in face_tags_unique_sorted
}
original_curve_sample_map = {
    int(ctag): _curve_samples(int(ctag), 401)
    for _, ctag in original_curves
}
original_vertex_point_map = {
    int(vtag): _vertex_point(int(vtag))
    for _, vtag in original_vertices
}

# ------------------------------------------------------------
# Continuity-aware temporary face fragmentation
# ------------------------------------------------------------
occ_faces = _read_occ_faces(step_file)
occ_face_desc = [_face_descriptor_occ(face) for face in occ_faces]

if len(occ_faces) != len(original_faces):
    print(
        "Warning: OCC/Gmsh face counts differ during Step 1 helper construction "
        f"({len(occ_faces)} OCC vs {len(original_faces)} Gmsh). Continuing with descriptor matching.",
        flush=True,
    )

gmsh_faces = {
    int(ftag): original_face_desc_by_tag[int(ftag)]
    for ftag in face_tags_unique_sorted
}

all_occ_bb = np.vstack([desc["bb"] for desc in occ_face_desc]) if occ_face_desc else np.zeros((0, 6), dtype=float)
if len(all_occ_bb) > 0:
    mins = np.min(all_occ_bb[:, :3], axis=0)
    maxs = np.max(all_occ_bb[:, 3:], axis=0)
    model_diag = float(np.linalg.norm(maxs - mins))
else:
    model_diag = 1.0

area_values = [desc["area"] for desc in occ_face_desc]
area_values.extend(desc["area"] for desc in gmsh_faces.values())
finite_areas = [abs(float(a)) for a in area_values if np.isfinite(a)]
area_scale = max(finite_areas) if finite_areas else 1.0

gm_face_to_occ = {}
used_occ = set()
for ftag in face_tags_unique_sorted:
    best_idx = None
    best_cost = np.inf
    for occ_idx, occ_desc in enumerate(occ_face_desc):
        if occ_idx in used_occ:
            continue
        cost = _descriptor_cost(gmsh_faces[ftag], occ_desc, model_diag=model_diag, area_scale=area_scale)
        if cost < best_cost:
            best_cost = cost
            best_idx = occ_idx
    if best_idx is None:
        for occ_idx, occ_desc in enumerate(occ_face_desc):
            cost = _descriptor_cost(gmsh_faces[ftag], occ_desc, model_diag=model_diag, area_scale=area_scale)
            if cost < best_cost:
                best_cost = cost
                best_idx = occ_idx
    if best_idx is None:
        raise RuntimeError(f"Could not match Gmsh face tag {ftag} to an OCC face during Step 1 helper construction.")
    gm_face_to_occ[int(ftag)] = int(best_idx)
    used_occ.add(int(best_idx))

helper_curve_count = 0
continuity_break_count = 0
helper_curve_tags_all = []
helper_curve_to_original_face = {}
helper_curve_to_axis = {}
helper_curve_to_param = {}
helper_curve_spacing_factor = float(mesh_profile.get("helper_curve_spacing_factor", 0.75))
helper_curve_target_spacing = max(1e-10, helper_curve_spacing_factor * float(mesh_size))

for original_ftag in face_tags_unique_sorted:
    occ_face = occ_faces[gm_face_to_occ[int(original_ftag)]]
    helper_point_sets, helper_meta = _build_face_helper_curves(
        occ_face,
        target_spacing=helper_curve_target_spacing,
    )
    continuity_break_count += int(helper_meta["u_break_count"]) + int(helper_meta["v_break_count"])
    if not helper_point_sets:
        continue

    helper_curve_tags = []
    for helper_record in helper_point_sets:
        if isinstance(helper_record, dict):
            point_set = helper_record["points"]
            axis = str(helper_record.get("axis", ""))
            param = float(helper_record.get("param", np.nan))
        else:
            point_set = helper_record
            axis = ""
            param = np.nan

        curve_tag = _add_helper_curve(point_set)
        if curve_tag is None:
            continue
        helper_curve_tags.append(int(curve_tag))
        helper_curve_tags_all.append(int(curve_tag))
        helper_curve_to_original_face[int(curve_tag)] = int(original_ftag)
        helper_curve_to_axis[int(curve_tag)] = axis
        helper_curve_to_param[int(curve_tag)] = float(param)
        helper_curve_count += 1

current_face_to_original_face = {
    int(ftag): int(ftag) for ftag in face_tags_unique_sorted
}
current_helper_curves_by_original_face = {}
current_helper_curve_axis = {}
current_helper_curve_param = {}
fragmented_face_count = 0

if helper_curve_tags_all:
    gmsh.model.occ.synchronize()
    object_faces = [(2, int(ftag)) for ftag in face_tags_unique_sorted]
    tool_curves = [(1, int(ctag)) for ctag in helper_curve_tags_all]
    _, out_dim_tags_map = gmsh.model.occ.fragment(
        object_faces,
        tool_curves,
        removeObject=True,
        removeTool=True,
    )
    gmsh.model.occ.synchronize()

    # Fragment all faces in one OCC operation. This imprints helper-curve
    # endpoints onto the true shared CAD edges, so neighboring faces reuse the
    # same split boundary curves and Gmsh can generate a conforming shell mesh.
    current_face_to_original_face = {}
    for map_idx, original_ftag in enumerate(face_tags_unique_sorted):
        if map_idx >= len(out_dim_tags_map):
            continue
        fragment_faces = [int(tag) for dim, tag in out_dim_tags_map[map_idx] if int(dim) == 2]
        for current_ftag in fragment_faces:
            current_face_to_original_face[int(current_ftag)] = int(original_ftag)
        if len(fragment_faces) != 1 or int(fragment_faces[0]) != int(original_ftag):
            fragmented_face_count += 1

    helper_map_offset = len(object_faces)
    for local_idx, original_ctag in enumerate(helper_curve_tags_all):
        map_idx = helper_map_offset + local_idx
        if map_idx >= len(out_dim_tags_map):
            continue

        original_ftag = helper_curve_to_original_face.get(int(original_ctag))
        if original_ftag is None:
            continue

        for dim, tag in out_dim_tags_map[map_idx]:
            if int(dim) != 1:
                continue
            current_helper_curves_by_original_face.setdefault(int(original_ftag), set()).add(int(tag))
            current_helper_curve_axis[int(tag)] = helper_curve_to_axis.get(int(original_ctag), "")
            current_helper_curve_param[int(tag)] = helper_curve_to_param.get(int(original_ctag), np.nan)

    # OCC fragmentation is excellent for making helper endpoints agree with the
    # true CAD edges, but on some B-spline faces Gmsh can leave internal helper
    # curves as geometric curves without consistently constraining the 2D
    # triangulation.  Explicit mesh embedding makes those remaining detached
    # helpers hard 1D constraints for their owning surface, without exporting
    # them as real STEP edges to later stages.
    for original_ftag, helper_curves in sorted(current_helper_curves_by_original_face.items()):
        target_faces = [
            int(current_ftag)
            for current_ftag, mapped_original_ftag in current_face_to_original_face.items()
            if int(mapped_original_ftag) == int(original_ftag)
        ]
        for current_ctag in sorted(helper_curves):
            try:
                upward_faces, _ = gmsh.model.getAdjacencies(1, int(current_ctag))
            except Exception:
                upward_faces = []

            already_on_target_face = any(
                current_face_to_original_face.get(int(upward_ftag)) == int(original_ftag)
                for upward_ftag in upward_faces
            )
            if already_on_target_face:
                continue

            for current_ftag in target_faces:
                try:
                    gmsh.model.mesh.embed(1, [int(current_ctag)], 2, int(current_ftag))
                except Exception:
                    # If OCC already made the curve a boundary of a split face,
                    # there is nothing extra to embed for that pair.
                    pass

current_faces = list(gmsh.model.getEntities(2))
current_curves = list(gmsh.model.getEntities(1))
current_vertices = list(gmsh.model.getEntities(0))

curve_match_tol = max(1e-10, 1e-4 * max(1.0, model_diag))
current_curve_to_original_curve = {}
unmatched_current_curve_count = 0
for _, current_ctag in current_curves:
    sample_points = _curve_samples(int(current_ctag), 21)
    if len(sample_points) == 0:
        continue

    best_original_curve = None
    best_mean_dist = np.inf
    best_max_dist = np.inf
    for original_ctag, reference_polyline in original_curve_sample_map.items():
        mean_dist, max_dist = _curve_distance_to_reference_polyline(sample_points, reference_polyline)
        if (mean_dist < best_mean_dist) or (
            abs(mean_dist - best_mean_dist) <= 1e-18 and max_dist < best_max_dist
        ):
            best_original_curve = int(original_ctag)
            best_mean_dist = float(mean_dist)
            best_max_dist = float(max_dist)

    if best_original_curve is not None and best_max_dist <= curve_match_tol:
        current_curve_to_original_curve[int(current_ctag)] = int(best_original_curve)
    else:
        unmatched_current_curve_count += 1

internal_current_curve_to_original_face = {}
for _, current_ctag in current_curves:
    if int(current_ctag) in current_curve_to_original_curve:
        continue

    upward, _ = gmsh.model.getAdjacencies(1, int(current_ctag))
    mapped_faces = []
    for ftag in upward:
        original_ftag = current_face_to_original_face.get(int(ftag))
        if original_ftag is not None and original_ftag not in mapped_faces:
            mapped_faces.append(int(original_ftag))
    if len(mapped_faces) == 1:
        internal_current_curve_to_original_face[int(current_ctag)] = int(mapped_faces[0])

for original_ftag, helper_curves in current_helper_curves_by_original_face.items():
    for current_ctag in helper_curves:
        internal_current_curve_to_original_face.setdefault(int(current_ctag), int(original_ftag))

vertex_match_tol = max(1e-10, 1e-8 * max(1.0, model_diag))
current_vertex_to_original_vertex = {}
for _, current_vtag in current_vertices:
    current_point = _vertex_point(int(current_vtag))
    best_original_vertex = None
    best_dist = np.inf
    for original_vtag, original_point in original_vertex_point_map.items():
        dist = float(np.linalg.norm(current_point - original_point))
        if dist < best_dist:
            best_dist = dist
            best_original_vertex = int(original_vtag)
    if best_original_vertex is not None and best_dist <= vertex_match_tol:
        current_vertex_to_original_vertex[int(current_vtag)] = int(best_original_vertex)

print(f"Fragmented continuity helper curves: {helper_curve_count}", flush=True)
print(f"Detected continuity break lines      : {continuity_break_count}", flush=True)
print(f"Faces split for meshing              : {fragmented_face_count}", flush=True)
print(f"Remapped current vertices to CAD pts : {len(current_vertex_to_original_vertex)}", flush=True)
print(f"Remapped current curves to CAD curves: {len(current_curve_to_original_curve)}", flush=True)
print(f"Internal split curves kept as faces  : {len(internal_current_curve_to_original_face)}", flush=True)
if unmatched_current_curve_count > 0:
    print(f"Unmatched current curves             : {unmatched_current_curve_count}", flush=True)

# ------------------------------------------------------------
# Mesh generation
# ------------------------------------------------------------
mesh_size_min = mesh_size * float(mesh_profile["hmin_factor"])
mesh_size_max = mesh_size * float(mesh_profile["hmax_factor"])

print(f"Step 1 Gmsh profile: {mesh_profile['name']}", flush=True)
print(f"  hmin = {mesh_size_min:.16e}", flush=True)
print(f"  hmax = {mesh_size_max:.16e}", flush=True)

gmsh.option.setNumber("Mesh.CharacteristicLengthMin", mesh_size_min)
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", mesh_size_max)
gmsh.option.setNumber("Mesh.ElementOrder", 1)

# The rigid profile preserves the original convergence-study behavior.
# Adaptive profiles let Gmsh refine locally near difficult CAD features.
gmsh.option.setNumber("Mesh.MeshSizeFromPoints", mesh_profile["mesh_size_from_points"])
gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", mesh_profile["mesh_size_from_curvature"])
gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", mesh_profile["mesh_size_extend_from_boundary"])

if mesh_profile["minimum_curve_nodes"] is not None:
    gmsh.option.setNumber("Mesh.MinimumCurveNodes", mesh_profile["minimum_curve_nodes"])
if mesh_profile["minimum_circle_nodes"] is not None:
    gmsh.option.setNumber("Mesh.MinimumCircleNodes", mesh_profile["minimum_circle_nodes"])
if mesh_profile["algorithm"] is not None:
    gmsh.option.setNumber("Mesh.Algorithm", mesh_profile["algorithm"])
if mesh_profile.get("smoothing") is not None:
    gmsh.option.setNumber("Mesh.Smoothing", mesh_profile["smoothing"])

gmsh.model.mesh.generate(2)

if mesh_profile.get("optimizer"):
    try:
        gmsh.model.mesh.optimize(
            str(mesh_profile["optimizer"]),
            niter=int(mesh_profile.get("optimizer_niter", 1)),
        )
    except Exception as exc:
        print(f"Warning: Gmsh mesh optimizer failed: {exc}", flush=True)

# ------------------------------------------------------------
# Global node set
# ------------------------------------------------------------
node_tags, node_coords, _ = gmsh.model.mesh.getNodes(-1, -1)
nodes_3d = np.asarray(node_coords, dtype=float).reshape(-1, 3)
node_tags = np.asarray(node_tags, dtype=int)

# ------------------------------------------------------------
# Node classification by minimum topological dimension
# Helper entities are intentionally ignored here: they should improve only the
# flat triangulation, not become new CAD edges/vertices for later stages.
# ------------------------------------------------------------
node_dim = {}
node_entity = {}

for current_vtag, original_vtag in current_vertex_to_original_vertex.items():
    n_tags, _, _ = gmsh.model.mesh.getNodes(0, int(current_vtag))
    n_tags = np.asarray(n_tags, dtype=int)
    for nt in n_tags:
        prev = node_dim.get(int(nt), 99)
        if 0 < prev:
            node_dim[int(nt)] = 0
            node_entity[int(nt)] = int(original_vtag)

for _, current_vtag in current_vertices:
    if int(current_vtag) in current_vertex_to_original_vertex:
        continue

    upward_curves, _ = gmsh.model.getAdjacencies(0, int(current_vtag))
    original_curve_candidates = []
    original_face_candidates = []
    for curve_tag in upward_curves:
        curve_tag = int(curve_tag)
        original_ctag = current_curve_to_original_curve.get(curve_tag)
        if original_ctag is not None and original_ctag not in original_curve_candidates:
            original_curve_candidates.append(int(original_ctag))
        original_ftag = internal_current_curve_to_original_face.get(curve_tag)
        if original_ftag is not None and original_ftag not in original_face_candidates:
            original_face_candidates.append(int(original_ftag))

    target_dim = None
    target_entity = None
    if len(original_curve_candidates) == 1:
        target_dim = 1
        target_entity = int(original_curve_candidates[0])
    elif len(original_face_candidates) == 1:
        target_dim = 2
        target_entity = int(original_face_candidates[0])
    else:
        continue

    n_tags, _, _ = gmsh.model.mesh.getNodes(0, int(current_vtag))
    n_tags = np.asarray(n_tags, dtype=int)
    for nt in n_tags:
        prev = node_dim.get(int(nt), 99)
        if target_dim < prev:
            node_dim[int(nt)] = int(target_dim)
            node_entity[int(nt)] = int(target_entity)

for current_ctag, original_ctag in current_curve_to_original_curve.items():
    n_tags, _, _ = gmsh.model.mesh.getNodes(1, int(current_ctag))
    n_tags = np.asarray(n_tags, dtype=int)
    for nt in n_tags:
        prev = node_dim.get(int(nt), 99)
        if 1 < prev:
            node_dim[int(nt)] = 1
            node_entity[int(nt)] = int(original_ctag)

for current_ctag, original_ftag in internal_current_curve_to_original_face.items():
    n_tags, _, _ = gmsh.model.mesh.getNodes(1, int(current_ctag))
    n_tags = np.asarray(n_tags, dtype=int)
    for nt in n_tags:
        prev = node_dim.get(int(nt), 99)
        if 2 < prev:
            node_dim[int(nt)] = 2
            node_entity[int(nt)] = int(original_ftag)

for _, current_ftag in current_faces:
    original_ftag = current_face_to_original_face.get(int(current_ftag))
    if original_ftag is None:
        continue
    n_tags, _, _ = gmsh.model.mesh.getNodes(2, int(current_ftag))
    n_tags = np.asarray(n_tags, dtype=int)
    for nt in n_tags:
        prev = node_dim.get(int(nt), 99)
        if 2 < prev:
            node_dim[int(nt)] = 2
            node_entity[int(nt)] = int(original_ftag)

# ------------------------------------------------------------
# Triangles on faces
# ------------------------------------------------------------
tri_nodes_list = []
tri_face_tags_list = []

for _, current_ftag in current_faces:
    original_ftag = current_face_to_original_face.get(int(current_ftag))
    if original_ftag is None:
        continue
    elem_types, elem_tags, elem_node_tags = gmsh.model.mesh.getElements(2, int(current_ftag))

    for etype, enodes in zip(elem_types, elem_node_tags):
        props = gmsh.model.mesh.getElementProperties(etype)
        name = props[0]
        num_nodes = props[3]

        if "Triangle" in name and num_nodes == 3:
            arr = np.asarray(enodes, dtype=int).reshape(-1, 3)
            tri_nodes_list.append(arr)
            tri_face_tags_list.extend([int(original_ftag)] * len(arr))

if len(tri_nodes_list) > 0:
    tri_nodes = np.vstack(tri_nodes_list)
else:
    tri_nodes = np.zeros((0, 3), dtype=int)

tri_face_tags = np.asarray(tri_face_tags_list, dtype=int)

# ------------------------------------------------------------
# 1D boundary line elements and curve tags
# Only export original STEP curves, not helper curves or detached duplicates.
# ------------------------------------------------------------
line_nodes_list = []
line_curve_tags_list = []
seen_line_segments = set()

for current_ctag, original_ctag in sorted(current_curve_to_original_curve.items()):
    elem_types, elem_tags, elem_node_tags = gmsh.model.mesh.getElements(1, int(current_ctag))

    for etype, enodes in zip(elem_types, elem_node_tags):
        props = gmsh.model.mesh.getElementProperties(etype)
        name = props[0]
        num_nodes = props[3]

        if ("Line" in name) and num_nodes == 2:
            arr = np.asarray(enodes, dtype=int).reshape(-1, 2)
            for seg in arr.tolist():
                a = int(seg[0])
                b = int(seg[1])
                key = (min(a, b), max(a, b), int(original_ctag))
                if key in seen_line_segments:
                    continue
                seen_line_segments.add(key)
                line_nodes_list.append([a, b])
                line_curve_tags_list.append(int(original_ctag))

if len(line_nodes_list) > 0:
    line_nodes = np.asarray(line_nodes_list, dtype=int).reshape(-1, 2)
else:
    line_nodes = np.zeros((0, 2), dtype=int)

line_curve_tags = np.asarray(line_curve_tags_list, dtype=int)

# ------------------------------------------------------------
# Auxiliary internal feature-line elements
# These are continuity helpers only: later stages may use them as high-order
# geometric carriers, but they are still classified as ordinary face nodes and
# are not exported as real CAD boundary curves.
# ------------------------------------------------------------
feature_line_nodes_list = []
feature_line_face_tags_list = []
feature_line_axis_list = []
feature_line_param_list = []
seen_feature_segments = set()

for current_ctag, original_ftag in sorted(internal_current_curve_to_original_face.items()):
    if int(current_ctag) in current_curve_to_original_curve:
        continue

    elem_types, elem_tags, elem_node_tags = gmsh.model.mesh.getElements(1, int(current_ctag))

    for etype, enodes in zip(elem_types, elem_node_tags):
        props = gmsh.model.mesh.getElementProperties(etype)
        name = props[0]
        num_nodes = props[3]

        if ("Line" in name) and num_nodes == 2:
            arr = np.asarray(enodes, dtype=int).reshape(-1, 2)
            for seg in arr.tolist():
                a = int(seg[0])
                b = int(seg[1])
                if a == b:
                    continue
                key = (min(a, b), max(a, b), int(original_ftag))
                if key in seen_feature_segments:
                    continue
                seen_feature_segments.add(key)
                feature_line_nodes_list.append([a, b])
                feature_line_face_tags_list.append(int(original_ftag))
                axis = current_helper_curve_axis.get(int(current_ctag), "")
                if axis == "u":
                    axis_code = 0
                elif axis == "v":
                    axis_code = 1
                else:
                    axis_code = -1
                feature_line_axis_list.append(int(axis_code))
                feature_line_param_list.append(float(current_helper_curve_param.get(int(current_ctag), np.nan)))

if len(feature_line_nodes_list) > 0:
    feature_line_nodes = np.asarray(feature_line_nodes_list, dtype=int).reshape(-1, 2)
else:
    feature_line_nodes = np.zeros((0, 2), dtype=int)

feature_line_face_tags = np.asarray(feature_line_face_tags_list, dtype=int)
feature_line_axis = np.asarray(feature_line_axis_list, dtype=int)
feature_line_param = np.asarray(feature_line_param_list, dtype=float)

# Some OCC fragments expose helper-boundary nodes through the adjacent triangle
# elements but not through the entity-node queries above. They are meshing
# artifacts only, so keep them as ordinary face nodes of the original face.
for tri, original_ftag in zip(tri_nodes.tolist(), tri_face_tags.tolist()):
    for nt in tri:
        if int(nt) not in node_dim:
            node_dim[int(nt)] = 2
            node_entity[int(nt)] = int(original_ftag)

node_dims = np.array([node_dim.get(int(t), -1) for t in node_tags], dtype=int)
node_entities = np.array([node_entity.get(int(t), -1) for t in node_tags], dtype=int)

# Detached duplicate curves can introduce extra mesh nodes that are not used by
# any exported triangle or true CAD-curve segment. Drop them here so later
# stages only see the effective scaffold topology.
used_node_tags = []
if tri_nodes.size > 0:
    used_node_tags.extend(tri_nodes.ravel().tolist())
if line_nodes.size > 0:
    used_node_tags.extend(line_nodes.ravel().tolist())
if feature_line_nodes.size > 0:
    used_node_tags.extend(feature_line_nodes.ravel().tolist())
if used_node_tags:
    used_node_tags = np.asarray(sorted(set(int(t) for t in used_node_tags)), dtype=int)
    keep_mask = np.isin(node_tags, used_node_tags)
    nodes_3d = nodes_3d[keep_mask]
    node_tags = node_tags[keep_mask]
    node_dims = node_dims[keep_mask]
    node_entities = node_entities[keep_mask]

# ------------------------------------------------------------
# Robust face descriptors for later OCC/Gmsh remapping
# ------------------------------------------------------------
face_tags_unique_list = []
face_bboxes_list = []
face_centers_list = []
face_sizes_list = []
face_diags_list = []
face_areas_list = []

for ftag in face_tags_unique_sorted:
    desc = original_face_desc_by_tag[int(ftag)]
    face_tags_unique_list.append(int(ftag))
    face_bboxes_list.append(desc["bb"])
    face_centers_list.append(desc["center"])
    face_sizes_list.append(desc["sizes"])
    face_diags_list.append(desc["diag"])
    face_areas_list.append(desc["area"])

np.savez(
    out_npz,
    nodes_3d=nodes_3d,
    node_tags=node_tags,
    node_dims=node_dims,
    node_entities=node_entities,
    tri_nodes=tri_nodes,
    tri_face_tags=tri_face_tags,
    line_nodes=line_nodes,
    line_curve_tags=line_curve_tags,
    feature_line_nodes=feature_line_nodes,
    feature_line_face_tags=feature_line_face_tags,
    feature_line_axis=feature_line_axis,
    feature_line_param=feature_line_param,
    face_tags_unique=np.asarray(face_tags_unique_list, dtype=int),
    face_bboxes=np.asarray(face_bboxes_list, dtype=float),
    face_centers=np.asarray(face_centers_list, dtype=float),
    face_sizes=np.asarray(face_sizes_list, dtype=float),
    face_diags=np.asarray(face_diags_list, dtype=float),
    face_areas=np.asarray(face_areas_list, dtype=float),
    curve_tags_unique=curve_tags_unique,
    curve_endpoint_vertices=curve_endpoint_vertices,
    face_boundary_curve_offsets=face_boundary_curve_offsets,
    face_boundary_curve_flat=face_boundary_curve_flat,
)

gmsh.finalize()
