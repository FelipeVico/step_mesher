import sys
import numpy as np
import cadquery as cq

from OCP.Interface import Interface_Static
from OCP.TopExp import TopExp_Explorer, TopExp
from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE
from OCP.TopTools import TopTools_IndexedMapOfShape
from OCP.TopoDS import TopoDS
from OCP.BRepAdaptor import BRepAdaptor_Surface, BRepAdaptor_Curve
from OCP.BRepBndLib import BRepBndLib
from OCP.Bnd import Bnd_Box
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.BRep import BRep_Tool
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.Extrema import Extrema_ExtPC
from OCP.gp import gp_Pnt, gp_Vec


# ------------------------------------------------------------
# STEP read config for this worker process
# ------------------------------------------------------------
def _call_first_available(obj, names, *args):
    for name in names:
        fn = getattr(obj, name, None)
        if fn is None:
            continue
        try:
            return fn(*args)
        except TypeError:
            continue
    raise AttributeError(f"Could not call any of {names} on {obj}")

def set_ival(name, value: int):
    return _call_first_available(Interface_Static, ["SetIVal_s", "SetIVal"], name, int(value))

def set_rval(name, value: float):
    return _call_first_available(Interface_Static, ["SetRVal_s", "SetRVal"], name, float(value))

# ------------------------------------------------------------
# Inputs
# ------------------------------------------------------------
step_file = sys.argv[1]
in_npz = sys.argv[2]
out_npz = sys.argv[3]
tol = float(sys.argv[4])
maxiter_edge = int(sys.argv[5])
maxiter_vertex = int(sys.argv[6])
precision_mm = float(sys.argv[7])
maxprecision_mm = float(sys.argv[8])
maxprecision_mode = int(sys.argv[9])
sameparameter = int(sys.argv[10])
surfacecurve_mode = int(sys.argv[11])

set_ival("read.precision.mode", 1)
set_rval("read.precision.val", precision_mm)
set_rval("read.maxprecision.val", maxprecision_mm)
set_ival("read.maxprecision.mode", maxprecision_mode)
set_ival("read.stdsameparameter.mode", sameparameter)
set_ival("read.surfacecurve.mode", surfacecurve_mode)

data = np.load(in_npz)

nodes_3d = data["nodes_3d"]
node_tags = data["node_tags"]
node_dims = data["node_dims"]
node_entities = data["node_entities"]
tri_nodes = data["tri_nodes"]
tri_face_tags = data["tri_face_tags"]
line_nodes = data["line_nodes"]
line_curve_tags = data["line_curve_tags"]
feature_line_nodes = data["feature_line_nodes"] if "feature_line_nodes" in data.files else np.zeros((0, 2), dtype=int)
feature_line_face_tags = data["feature_line_face_tags"] if "feature_line_face_tags" in data.files else np.zeros((0,), dtype=int)
feature_line_axis = data["feature_line_axis"] if "feature_line_axis" in data.files else np.zeros((len(feature_line_nodes),), dtype=int) - 1
feature_line_param = data["feature_line_param"] if "feature_line_param" in data.files else np.full((len(feature_line_nodes),), np.nan, dtype=float)

gm_face_tags = data["face_tags_unique"]
gm_face_bboxes = data["face_bboxes"]
gm_face_centers = data["face_centers"]
gm_face_sizes = data["face_sizes"]
gm_face_diags = data["face_diags"]
gm_face_areas = data["face_areas"]

curve_tags_unique = data["curve_tags_unique"]
curve_endpoint_vertices = data["curve_endpoint_vertices"]
face_boundary_curve_offsets = data["face_boundary_curve_offsets"]
face_boundary_curve_flat = data["face_boundary_curve_flat"]


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------
def _enum_name(e):
    s = str(e)
    if "." in s:
        s = s.split(".")[-1]
    return s

def _as_occ_shape(obj):
    if hasattr(obj, "val") and callable(obj.val):
        cq_shape = obj.val()
    else:
        cq_shape = obj
    occ_shape = getattr(cq_shape, "wrapped", None)
    if occ_shape is None:
        raise TypeError("Could not obtain OCC shape")
    return occ_shape

def _face_descriptor_occ(face):
    bb = Bnd_Box()
    BRepBndLib.Add_s(face, bb)
    x0, y0, z0, x1, y1, z1 = bb.Get()
    bbox = np.array([x0, y0, z0, x1, y1, z1], dtype=float)

    center = np.array([
        0.5 * (x0 + x1),
        0.5 * (y0 + y1),
        0.5 * (z0 + z1),
    ], dtype=float)

    sizes = np.array([
        x1 - x0,
        y1 - y0,
        z1 - z0,
    ], dtype=float)

    diag = float(np.linalg.norm(sizes))

    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props, 1e-9)
    area = float(props.Mass())

    return bbox, center, sizes, diag, area

def _make_surface_adaptor(face, restriction=False):
    try:
        return BRepAdaptor_Surface(face, restriction)
    except TypeError:
        ad = BRepAdaptor_Surface()
        try:
            ad.Initialize(face, restriction)
        except TypeError:
            ad.Initialize(face)
        return ad

def _get_support_surface(face):
    surf = None
    for name in ["Surface_s", "Surface"]:
        fn = getattr(BRep_Tool, name, None)
        if fn is None:
            continue
        try:
            surf = fn(face)
            break
        except Exception:
            continue
    if surf is None:
        raise RuntimeError("Could not obtain support surface from face")
    return surf

def _project_to_face_support(face, x):
    """
    Closest-point projection to the SUPPORT surface of this OCC face.
    Uses the support-surface parameter box (restriction=False).
    """
    surf = _get_support_surface(face)

    ad = _make_surface_adaptor(face, restriction=False)
    umin = float(ad.FirstUParameter())
    umax = float(ad.LastUParameter())
    vmin = float(ad.FirstVParameter())
    vmax = float(ad.LastVParameter())

    P = gp_Pnt(float(x[0]), float(x[1]), float(x[2]))

    proj = GeomAPI_ProjectPointOnSurf(P, surf, umin, umax, vmin, vmax)
    if (not proj.IsDone()) or proj.NbPoints() < 1:
        proj = GeomAPI_ProjectPointOnSurf(P, surf)
        if (not proj.IsDone()) or proj.NbPoints() < 1:
            raise RuntimeError("Projection failed")

    u, v = proj.LowerDistanceParameters()
    q = proj.NearestPoint()
    dist = float(proj.LowerDistance())

    return np.array([q.X(), q.Y(), q.Z()], dtype=float), float(u), float(v), dist

def _surface_point(face, u, v):
    ad = _make_surface_adaptor(face, restriction=False)
    try:
        p = ad.Value(float(u), float(v))
    except Exception:
        p = gp_Pnt()
        ad.D0(float(u), float(v), p)
    return np.array([p.X(), p.Y(), p.Z()], dtype=float)

def _surf_eval_d1d2(face, u, v):
    ad = _make_surface_adaptor(face, restriction=False)

    P = gp_Pnt()
    Xu = gp_Vec()
    Xv = gp_Vec()
    Xuu = gp_Vec()
    Xvv = gp_Vec()
    Xuv = gp_Vec()

    ad.D2(float(u), float(v), P, Xu, Xv, Xuu, Xvv, Xuv)

    X   = np.array([P.X(),   P.Y(),   P.Z()],   dtype=float)
    Xu  = np.array([Xu.X(),  Xu.Y(),  Xu.Z()],  dtype=float)
    Xv  = np.array([Xv.X(),  Xv.Y(),  Xv.Z()],  dtype=float)
    Xuu = np.array([Xuu.X(), Xuu.Y(), Xuu.Z()], dtype=float)
    Xvv = np.array([Xvv.X(), Xvv.Y(), Xvv.Z()], dtype=float)
    Xuv = np.array([Xuv.X(), Xuv.Y(), Xuv.Z()], dtype=float)

    return X, Xu, Xv, Xuu, Xvv, Xuv

def _safe_norm(v):
    return float(np.linalg.norm(v))

def _safe_unit(v):
    n = _safe_norm(v)
    if n < 1e-30:
        return None
    return v / n

VERTEX_NORMAL_NORM_TOL = 1e-14
VERTEX_NORMAL_SVD_REL_TOL = 1e-8
VERTEX_NORMAL_SVD_ABS_TOL = 1e-12
EDGE_NORMAL_NORM_TOL = 1e-14
EDGE_NORMAL_SVD_REL_TOL = 1e-8
EDGE_NORMAL_SVD_ABS_TOL = 1e-12

def pnt_to_np(p):
    return np.array([p.X(), p.Y(), p.Z()], dtype=float)

def point_to_curve_projection(Pxyz, curve_adaptor):
    p = gp_Pnt(float(Pxyz[0]), float(Pxyz[1]), float(Pxyz[2]))
    ext = Extrema_ExtPC(p, curve_adaptor)
    if (not ext.IsDone()) or ext.NbExt() <= 0:
        return np.inf, None, None
    best_d2 = float("inf")
    best_u = None
    best_P = None
    for k in range(1, ext.NbExt() + 1):
        d2 = float(ext.SquareDistance(k))
        if d2 < best_d2:
            pon = ext.Point(k)
            best_d2 = d2
            best_u = float(pon.Parameter())
            best_P = pnt_to_np(pon.Value())
    return float(np.sqrt(best_d2)), best_u, best_P

def _normalize(v, tol=1e-15):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n < tol:
        return None
    return v / n

def _same_axis_dir(a, b, tol=1e-10):
    a = _normalize(a)
    b = _normalize(b)
    if a is None or b is None:
        return False
    return (np.linalg.norm(a - b) < tol) or (np.linalg.norm(a + b) < tol)

def _same_point(a, b, tol=1e-9):
    return np.linalg.norm(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) < tol

def _vertex_support_normal_rank(face1, face2, face3, x0,
                                normal_norm_tol=VERTEX_NORMAL_NORM_TOL,
                                svd_rel_tol=VERTEX_NORMAL_SVD_REL_TOL,
                                svd_abs_tol=VERTEX_NORMAL_SVD_ABS_TOL):
    unit_normals = []

    for face in (face1, face2, face3):
        _, u, v, _ = _project_to_face_support(face, x0)
        _, Xu, Xv, _, _, _ = _surf_eval_d1d2(face, u, v)
        n = np.cross(Xu, Xv)
        n_norm = _safe_norm(n)
        if n_norm < normal_norm_tol:
            return 0, np.asarray([], dtype=float)
        unit_normals.append(n / n_norm)

    normal_matrix = np.column_stack(unit_normals)
    singular_values = np.linalg.svd(normal_matrix, compute_uv=False)
    if singular_values.size == 0:
        return 0, singular_values

    cutoff = max(float(svd_abs_tol), float(svd_rel_tol) * float(singular_values[0]))
    rank = int(np.sum(singular_values > cutoff))
    return rank, singular_values

def _edge_support_normal_rank(face1, face2, x0,
                              normal_norm_tol=EDGE_NORMAL_NORM_TOL,
                              svd_rel_tol=EDGE_NORMAL_SVD_REL_TOL,
                              svd_abs_tol=EDGE_NORMAL_SVD_ABS_TOL):
    unit_normals = []

    for face in (face1, face2):
        _, u, v, _ = _project_to_face_support(face, x0)
        _, Xu, Xv, _, _, _ = _surf_eval_d1d2(face, u, v)
        n = np.cross(Xu, Xv)
        n_norm = _safe_norm(n)
        if n_norm < normal_norm_tol:
            return 0, np.asarray([], dtype=float)
        unit_normals.append(n / n_norm)

    normal_matrix = np.column_stack(unit_normals)
    singular_values = np.linalg.svd(normal_matrix, compute_uv=False)
    if singular_values.size == 0:
        return 0, singular_values

    cutoff = max(float(svd_abs_tol), float(svd_rel_tol) * float(singular_values[0]))
    rank = int(np.sum(singular_values > cutoff))
    return rank, singular_values

def _surface_signature(face):
    ad = _make_surface_adaptor(face, restriction=False)
    try:
        stype = int(ad.GetType())
    except Exception:
        return None

    try:
        if stype == 0:  # plane
            pln = ad.Plane()
            ax3 = pln.Position()
            loc = np.array([ax3.Location().X(), ax3.Location().Y(), ax3.Location().Z()], dtype=float)
            direc = np.array([ax3.Direction().X(), ax3.Direction().Y(), ax3.Direction().Z()], dtype=float)
            return ("plane", loc, direc)

        if stype == 1:  # cylinder
            cyl = ad.Cylinder()
            ax3 = cyl.Position()
            loc = np.array([ax3.Location().X(), ax3.Location().Y(), ax3.Location().Z()], dtype=float)
            direc = np.array([ax3.Direction().X(), ax3.Direction().Y(), ax3.Direction().Z()], dtype=float)
            rad = float(cyl.Radius())
            return ("cylinder", loc, direc, rad)

        if stype == 2:  # cone
            con = ad.Cone()
            ax3 = con.Position()
            loc = np.array([ax3.Location().X(), ax3.Location().Y(), ax3.Location().Z()], dtype=float)
            direc = np.array([ax3.Direction().X(), ax3.Direction().Y(), ax3.Direction().Z()], dtype=float)
            rad = float(con.RefRadius())
            ang = float(con.SemiAngle())
            return ("cone", loc, direc, rad, ang)

        if stype == 3:  # sphere
            sph = ad.Sphere()
            ax3 = sph.Position()
            loc = np.array([ax3.Location().X(), ax3.Location().Y(), ax3.Location().Z()], dtype=float)
            rad = float(sph.Radius())
            return ("sphere", loc, rad)

        return None
    except Exception:
        return None

def _same_support_surface(face1, face2, tol_len=1e-8, tol_ang=1e-10):
    s1 = _surface_signature(face1)
    s2 = _surface_signature(face2)

    if s1 is None or s2 is None:
        return False

    if s1[0] != s2[0]:
        return False

    kind = s1[0]

    if kind == "plane":
        _, loc1, dir1 = s1
        _, loc2, dir2 = s2
        if not _same_axis_dir(dir1, dir2, tol=tol_ang):
            return False
        n1 = _normalize(dir1)
        d1 = float(np.dot(n1, loc1))
        d2 = float(np.dot(n1, loc2))
        return abs(d1 - d2) < tol_len

    if kind == "cylinder":
        _, loc1, dir1, r1 = s1
        _, loc2, dir2, r2 = s2
        if abs(r1 - r2) > tol_len:
            return False
        if not _same_axis_dir(dir1, dir2, tol=tol_ang):
            return False
        v = _normalize(dir1)
        d = loc2 - loc1
        perp = d - np.dot(d, v) * v
        return np.linalg.norm(perp) < tol_len

    if kind == "cone":
        _, loc1, dir1, r1, a1 = s1
        _, loc2, dir2, r2, a2 = s2
        if abs(r1 - r2) > tol_len:
            return False
        if abs(a1 - a2) > 1e-12:
            return False
        if not _same_axis_dir(dir1, dir2, tol=tol_ang):
            return False
        v = _normalize(dir1)
        d = loc2 - loc1
        perp = d - np.dot(d, v) * v
        return np.linalg.norm(perp) < tol_len

    if kind == "sphere":
        _, c1, r1 = s1
        _, c2, r2 = s2
        return (_same_point(c1, c2, tol=tol_len) and abs(r1 - r2) < tol_len)

    return False

def _project_to_best_occ_edge(best_rec, x):
    if best_rec is None or best_rec.get("curve", None) is None:
        return None, np.nan
    dist, _, P0 = point_to_curve_projection(x, best_rec["curve"])
    if P0 is None or not np.all(np.isfinite(P0)):
        return None, np.nan
    return P0, dist

def _deduplicate_occ_face_indices_by_support(face_indices):
    unique_face_indices = []
    for occ_idx in face_indices:
        occ_idx = int(occ_idx)
        is_duplicate = False
        for prev_idx in unique_face_indices:
            if _same_support_surface(occ_faces[occ_idx], occ_faces[prev_idx]):
                is_duplicate = True
                break
        if not is_duplicate:
            unique_face_indices.append(occ_idx)
    return unique_face_indices

def _edge_newton_4x4_nearest(face1, face2, x0, tol=1e-14, maxiter=25):
    """
    Exact 4x4 Newton system for:
      1) intersection of two support surfaces
      2) nearest point to x0 on the intersection curve

    Unknowns: y = (u1, v1, u2, v2)

    Residual:
      r[0:3] = S1(u1,v1) - S2(u2,v2)
      r[3]   = (S1(u1,v1)-x0) . t

    where
      n1 = S1_u x S1_v
      n2 = S2_u x S2_v
      t  = n1 x n2
    """
    P1_proj, u1, v1, _ = _project_to_face_support(face1, x0)
    P2_proj, u2, v2, _ = _project_to_face_support(face2, x0)

    # Early exit for tangential intersections
    match_dist = float(np.linalg.norm(P1_proj - P2_proj))
    if match_dist < max(tol * 100, 1e-12):
        x = 0.5 * (P1_proj + P2_proj)
        return x, match_dist

    y = np.array([u1, v1, u2, v2], dtype=float)

    for _ in range(maxiter):
        X1, X1u, X1v, X1uu, X1vv, X1uv = _surf_eval_d1d2(face1, y[0], y[1])
        X2, X2u, X2v, X2uu, X2vv, X2uv = _surf_eval_d1d2(face2, y[2], y[3])

        if np.linalg.norm(X1 - X2) < tol:
            x = 0.5 * (X1 + X2)
            return x, float(np.linalg.norm(X1 - X2))

        n1 = np.cross(X1u, X1v)
        n2 = np.cross(X2u, X2v)
        t = np.cross(n1, n2)

        dn1_du = np.cross(X1uu, X1v) + np.cross(X1u, X1uv)
        dn1_dv = np.cross(X1uv, X1v) + np.cross(X1u, X1vv)

        dn2_du = np.cross(X2uu, X2v) + np.cross(X2u, X2uv)
        dn2_dv = np.cross(X2uv, X2v) + np.cross(X2u, X2vv)

        dt_du1 = np.cross(dn1_du, n2)
        dt_dv1 = np.cross(dn1_dv, n2)
        dt_du2 = np.cross(n1, dn2_du)
        dt_dv2 = np.cross(n1, dn2_dv)

        d = X1 - x0

        r = np.zeros(4, dtype=float)
        r[0:3] = X1 - X2
        r[3] = float(np.dot(d, t))

        J = np.zeros((4, 4), dtype=float)
        J[0:3, 0] = X1u
        J[0:3, 1] = X1v
        J[0:3, 2] = -X2u
        J[0:3, 3] = -X2v

        J[3, 0] = float(np.dot(X1u, t) + np.dot(d, dt_du1))
        J[3, 1] = float(np.dot(X1v, t) + np.dot(d, dt_dv1))
        J[3, 2] = float(np.dot(d, dt_du2))
        J[3, 3] = float(np.dot(d, dt_dv2))

        try:
            dy = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            dy, *_ = np.linalg.lstsq(J, -r, rcond=None)

        step_norm = float(np.linalg.norm(dy))
        if step_norm > 2.0:
            dy = dy * (2.0 / step_norm)

        y = y + dy

        if np.linalg.norm(r) < tol and np.linalg.norm(dy) < tol:
            break

    X1, _, _, _, _, _ = _surf_eval_d1d2(face1, y[0], y[1])
    X2, _, _, _, _, _ = _surf_eval_d1d2(face2, y[2], y[3])
    x = 0.5 * (X1 + X2)

    n1 = np.cross(_surf_eval_d1d2(face1, y[0], y[1])[1], _surf_eval_d1d2(face1, y[0], y[1])[2])
    n2 = np.cross(_surf_eval_d1d2(face2, y[2], y[3])[1], _surf_eval_d1d2(face2, y[2], y[3])[2])
    t = np.cross(n1, n2)
    d = X1 - x0

    res = float(np.sqrt(np.linalg.norm(X1 - X2)**2 + (np.dot(d, t))**2))
    return x, res
def _vertex_newton_9x9(face1, face2, face3, x0, tol=1e-14, maxiter=30):
    """
    Exact 9x9 Newton system for intersection of three support surfaces.

    Unknowns:
      y = (x, u1, v1, u2, v2, u3, v3)
      x in R^3

    Residual:
      r1 = x - S1(u1,v1)
      r2 = x - S2(u2,v2)
      r3 = x - S3(u3,v3)
    """
    _, u1, v1, _ = _project_to_face_support(face1, x0)
    _, u2, v2, _ = _project_to_face_support(face2, x0)
    _, u3, v3, _ = _project_to_face_support(face3, x0)

    y = np.zeros(9, dtype=float)
    y[0:3] = np.asarray(x0, dtype=float)
    y[3:5] = [u1, v1]
    y[5:7] = [u2, v2]
    y[7:9] = [u3, v3]

    for _ in range(maxiter):
        x = y[0:3].copy()

        X1, X1u, X1v, _, _, _ = _surf_eval_d1d2(face1, y[3], y[4])
        X2, X2u, X2v, _, _, _ = _surf_eval_d1d2(face2, y[5], y[6])
        X3, X3u, X3v, _, _, _ = _surf_eval_d1d2(face3, y[7], y[8])

        r = np.zeros(9, dtype=float)
        r[0:3] = x - X1
        r[3:6] = x - X2
        r[6:9] = x - X3

        J = np.zeros((9, 9), dtype=float)

        # block 1
        J[0:3, 0:3] = np.eye(3)
        J[0:3, 3] = -X1u
        J[0:3, 4] = -X1v

        # block 2
        J[3:6, 0:3] = np.eye(3)
        J[3:6, 5] = -X2u
        J[3:6, 6] = -X2v

        # block 3
        J[6:9, 0:3] = np.eye(3)
        J[6:9, 7] = -X3u
        J[6:9, 8] = -X3v

        try:
            dy = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            dy, *_ = np.linalg.lstsq(J, -r, rcond=None)

        y = y + dy

        if np.linalg.norm(r) < tol and np.linalg.norm(dy) < tol:
            break

    x = y[0:3].copy()

    X1, _, _, _, _, _ = _surf_eval_d1d2(face1, y[3], y[4])
    X2, _, _, _, _, _ = _surf_eval_d1d2(face2, y[5], y[6])
    X3, _, _, _, _, _ = _surf_eval_d1d2(face3, y[7], y[8])

    res = float(np.sqrt(
        np.linalg.norm(x - X1)**2 +
        np.linalg.norm(x - X2)**2 +
        np.linalg.norm(x - X3)**2
    ))
    return x, res

def _build_curve_to_faces(gm_face_tags, face_boundary_curve_offsets, face_boundary_curve_flat):
    curve_to_faces = {}
    for k, ftag in enumerate(gm_face_tags.tolist()):
        a = int(face_boundary_curve_offsets[k])
        b = int(face_boundary_curve_offsets[k + 1])
        curves = face_boundary_curve_flat[a:b]
        for ctag in curves.tolist():
            curve_to_faces.setdefault(int(ctag), []).append(int(ftag))

    # unique-preserve-order
    for ctag in list(curve_to_faces.keys()):
        out = []
        for f in curve_to_faces[ctag]:
            if f not in out:
                out.append(f)
        curve_to_faces[ctag] = out

    return curve_to_faces

def _build_vertex_to_faces(curve_tags_unique, curve_endpoint_vertices, curve_to_faces):
    vertex_to_faces = {}
    for ic, ctag in enumerate(curve_tags_unique.tolist()):
        endpoints = curve_endpoint_vertices[ic].tolist()
        inc_faces = curve_to_faces.get(int(ctag), [])
        for vtag in endpoints:
            if int(vtag) < 0:
                continue
            vertex_to_faces.setdefault(int(vtag), [])
            for ftag in inc_faces:
                if int(ftag) not in vertex_to_faces[int(vtag)]:
                    vertex_to_faces[int(vtag)].append(int(ftag))
    return vertex_to_faces


# ------------------------------------------------------------
# Load OCC shape and enumerate faces
# ------------------------------------------------------------
imported = cq.importers.importStep(step_file)
occ_shape = _as_occ_shape(imported)

occ_faces = []
exp = TopExp_Explorer(occ_shape, TopAbs_FACE)
while exp.More():
    occ_faces.append(TopoDS.Face_s(exp.Current()))
    exp.Next()

occ_desc = []
for face in occ_faces:
    occ_desc.append(_face_descriptor_occ(face))

# global scales
all_bb = Bnd_Box()
BRepBndLib.Add_s(occ_shape, all_bb)
x0, y0, z0, x1, y1, z1 = all_bb.Get()
model_diag = float(np.linalg.norm([x1 - x0, y1 - y0, z1 - z0]))
area_scale = 1.0
if len(occ_desc) > 0:
    area_scale = max(sum(d[4] for d in occ_desc), 1e-30)

# OCC edge -> adjacent OCC faces
face_map = TopTools_IndexedMapOfShape()
edge_map = TopTools_IndexedMapOfShape()
_call_first_available(TopExp, ["MapShapes_s", "MapShapes"], occ_shape, TopAbs_FACE, face_map)
_call_first_available(TopExp, ["MapShapes_s", "MapShapes"], occ_shape, TopAbs_EDGE, edge_map)

edge_to_faces = {i: {} for i in range(1, edge_map.Extent() + 1)}

face_exp2 = TopExp_Explorer(occ_shape, TopAbs_FACE)
while face_exp2.More():
    face = TopoDS.Face_s(face_exp2.Current())
    face_id = int(face_map.FindIndex(face))

    edge_exp = TopExp_Explorer(face, TopAbs_EDGE)
    while edge_exp.More():
        edge = TopoDS.Edge_s(edge_exp.Current())
        edge_id = int(edge_map.FindIndex(edge))
        edge_to_faces[edge_id][face_id] = face
        edge_exp.Next()

    face_exp2.Next()

edge_to_face_ids = {eid: sorted(d.keys()) for eid, d in edge_to_faces.items()}
edge_to_faces = {eid: list(d.values()) for eid, d in edge_to_faces.items()}

edge_records = []
for eid in range(1, edge_map.Extent() + 1):
    edge = TopoDS.Edge_s(edge_map.FindKey(eid))

    try:
        deg = bool(_call_first_available(BRep_Tool, ["Degenerated_s", "Degenerated"], edge))
    except Exception:
        deg = False

    try:
        curve = BRepAdaptor_Curve(edge) if not deg else None
    except Exception:
        curve = None

    edge_records.append({
        "edge_id": eid,
        "edge": edge,
        "curve": curve,
        "faces": edge_to_faces.get(eid, []),
        "face_ids": edge_to_face_ids.get(eid, []),
        "degenerated": deg,
    })

def _descriptor_cost(gm_idx, occ_idx):
    gb, gc, gs, gd, ga = (
        gm_face_bboxes[gm_idx],
        gm_face_centers[gm_idx],
        gm_face_sizes[gm_idx],
        float(gm_face_diags[gm_idx]),
        float(gm_face_areas[gm_idx]),
    )
    ob, oc, os, od, oa = occ_desc[occ_idx]

    c = 0.0
    c += np.linalg.norm(gc - oc) / max(model_diag, 1e-30)
    c += np.linalg.norm(gs - os) / max(model_diag, 1e-30)
    c += np.linalg.norm(gb - ob) / max(model_diag, 1e-30)
    c += abs(gd - od) / max(model_diag, 1e-30)
    c += abs(ga - oa) / max(area_scale, 1e-30)
    return float(c)

# Greedy but unique face remapping: gmsh face tag -> occ face index
gm_face_to_occ = {}
used_occ = set()

for i, ftag in enumerate(gm_face_tags.tolist()):
    best_j = None
    best_c = np.inf
    for j in range(len(occ_faces)):
        if j in used_occ:
            continue
        c = _descriptor_cost(i, j)
        if c < best_c:
            best_c = c
            best_j = j
    if best_j is None:
        for j in range(len(occ_faces)):
            c = _descriptor_cost(i, j)
            if c < best_c:
                best_c = c
                best_j = j
    gm_face_to_occ[int(ftag)] = int(best_j)
    used_occ.add(int(best_j))

curve_to_faces = _build_curve_to_faces(gm_face_tags, face_boundary_curve_offsets, face_boundary_curve_flat)
vertex_to_faces = _build_vertex_to_faces(curve_tags_unique, curve_endpoint_vertices, curve_to_faces)

def _best_occ_edge_for_curve_tag(ctag, preferred_occ_face_ids=None):
    node_set = set()
    for seg, seg_ctag in zip(line_nodes.tolist(), line_curve_tags.tolist()):
        if int(seg_ctag) != int(ctag):
            continue
        node_set.add(int(seg[0]))
        node_set.add(int(seg[1]))

    if len(node_set) == 0:
        return None

    sample_pts = np.array([nodes_3d[np.where(node_tags == nt)[0][0]] for nt in sorted(node_set)], dtype=float)
    if len(sample_pts) > 8:
        keep = np.linspace(0, len(sample_pts) - 1, 8).round().astype(int)
        sample_pts = sample_pts[keep]

    preferred = set(int(i) for i in (preferred_occ_face_ids or []))
    best_rec = None
    best_key = None

    for rec in edge_records:
        if rec["degenerated"] or rec["curve"] is None:
            continue

        overlap = len(preferred.intersection(rec.get("face_ids", []))) if preferred else 0
        dists = []
        for p in sample_pts:
            d, _, _ = point_to_curve_projection(p, rec["curve"])
            dists.append(d)
        mean_dist = float(np.mean(dists)) if len(dists) > 0 else np.inf
        key = (-overlap, mean_dist)
        if best_key is None or key < best_key:
            best_key = key
            best_rec = rec

    return best_rec

curve_to_best_occ_edge = {}
for ctag in curve_tags_unique.tolist():
    preferred_occ_face_ids = [
        gm_face_to_occ[int(ft)]
        for ft in curve_to_faces.get(int(ctag), [])
        if int(ft) in gm_face_to_occ
    ]
    best_rec = _best_occ_edge_for_curve_tag(int(ctag), preferred_occ_face_ids=preferred_occ_face_ids)
    if best_rec is not None:
        curve_to_best_occ_edge[int(ctag)] = best_rec

feature_node_constraints = {}
for seg, ftag, axis_code, const_param in zip(
    feature_line_nodes,
    feature_line_face_tags,
    feature_line_axis,
    feature_line_param,
):
    axis_code = int(axis_code)
    const_param = float(const_param)
    if axis_code not in (0, 1) or not np.isfinite(const_param):
        continue
    for ntag in np.asarray(seg, dtype=int).tolist():
        feature_node_constraints.setdefault(int(ntag), []).append(
            (int(ftag), axis_code, const_param)
        )

def _project_to_internal_feature_constraints(face, x, constraints):
    q0, u, v, _ = _project_to_face_support(face, x)

    u_vals = []
    v_vals = []
    for _, axis_code, const_param in constraints:
        if int(axis_code) == 0:
            u_vals.append(float(const_param))
        elif int(axis_code) == 1:
            v_vals.append(float(const_param))

    if u_vals:
        u = float(np.median(np.asarray(u_vals, dtype=float)))
    if v_vals:
        v = float(np.median(np.asarray(v_vals, dtype=float)))

    q = _surface_point(face, u, v)
    return q, float(np.linalg.norm(q - np.asarray(x, dtype=float)))

# ------------------------------------------------------------
# Node-wise correction
# ------------------------------------------------------------
nodes_3d_precise = nodes_3d.copy()
node_proj_kind = np.full(len(node_tags), -1, dtype=int)   # 2=face,1=edge,0=vertex,-1=fallback
node_proj_residual = np.full(len(node_tags), np.nan, dtype=float)
node_edge_method = np.full(len(node_tags), -1, dtype=int)  # -1=not-edge, 0=true_newton, 1=single-surface-skip, 2=rank<2 skip
n_vertex_rank_reject = 0

for i, (ntag, dim, ent) in enumerate(zip(node_tags.tolist(), node_dims.tolist(), node_entities.tolist())):
    x = nodes_3d[i].copy()

    try:
        if int(dim) == 2:
            # face interior node
            occ_idx = gm_face_to_occ[int(ent)]
            face = occ_faces[occ_idx]
            constraints = feature_node_constraints.get(int(ntag), [])
            if constraints:
                q, dist = _project_to_internal_feature_constraints(face, x, constraints)
            else:
                q, _, _, dist = _project_to_face_support(face, x)
            nodes_3d_precise[i] = q
            node_proj_kind[i] = 2
            node_proj_residual[i] = dist

        elif int(dim) == 1:
            # edge node
            ctag = int(ent)
            inc_faces = curve_to_faces.get(ctag, [])
            inc_faces = [gm_face_to_occ[int(ft)] for ft in inc_faces if int(ft) in gm_face_to_occ]
            inc_faces = list(dict.fromkeys(inc_faces))
            inc_faces = _deduplicate_occ_face_indices_by_support(inc_faces)

            if len(inc_faces) == 2:
                f1 = occ_faces[inc_faces[0]]
                f2 = occ_faces[inc_faces[1]]
                normal_rank, _ = _edge_support_normal_rank(f1, f2, x)
                if normal_rank < 2:
                    nodes_3d_precise[i] = x
                    node_proj_kind[i] = -1
                    node_proj_residual[i] = np.nan
                    node_edge_method[i] = 2
                else:
                    q, res = _edge_newton_4x4_nearest(f1, f2, x, tol=tol, maxiter=maxiter_edge)
                    nodes_3d_precise[i] = q
                    node_proj_kind[i] = 1
                    node_proj_residual[i] = res
                    node_edge_method[i] = 0
            else:
                nodes_3d_precise[i] = x
                node_proj_kind[i] = -1
                node_proj_residual[i] = np.nan
                node_edge_method[i] = 1

        elif int(dim) == 0:
            # vertex / wedge point
            vtag = int(ent)
            inc_faces = vertex_to_faces.get(vtag, [])
            inc_faces = [gm_face_to_occ[int(ft)] for ft in inc_faces if int(ft) in gm_face_to_occ]
            inc_faces = list(dict.fromkeys(inc_faces))

            if len(inc_faces) == 3:
                f1 = occ_faces[inc_faces[0]]
                f2 = occ_faces[inc_faces[1]]
                f3 = occ_faces[inc_faces[2]]
                normal_rank, _ = _vertex_support_normal_rank(f1, f2, f3, x)
                if normal_rank < 3:
                    nodes_3d_precise[i] = x
                    node_proj_kind[i] = -1
                    node_proj_residual[i] = np.nan
                    n_vertex_rank_reject += 1
                else:
                    q, res = _vertex_newton_9x9(f1, f2, f3, x, tol=tol, maxiter=maxiter_vertex)
                    nodes_3d_precise[i] = q
                    node_proj_kind[i] = 0
                    node_proj_residual[i] = res
            else:
                nodes_3d_precise[i] = x
                node_proj_kind[i] = -1
                node_proj_residual[i] = np.nan

        else:
            nodes_3d_precise[i] = x
            node_proj_kind[i] = -1
            node_proj_residual[i] = np.nan

    except Exception:
        nodes_3d_precise[i] = x
        node_proj_kind[i] = -1
        node_proj_residual[i] = np.nan

np.savez(
    out_npz,
    nodes_3d_precise=nodes_3d_precise,
    node_proj_kind=node_proj_kind,
    node_proj_residual=node_proj_residual,
    node_edge_method=node_edge_method,
    n_vertex_rank_reject=np.array([n_vertex_rank_reject], dtype=int),
)
