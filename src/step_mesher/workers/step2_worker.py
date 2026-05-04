import sys
import numpy as np

from modepy.quadrature.jacobi_gauss import legendre_gauss_lobatto_nodes

from OCP.Interface import Interface_Static
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_EDGE
from OCP.TopExp import TopExp_Explorer, TopExp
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
# INPUTS
# ------------------------------------------------------------
step_file = sys.argv[1]
smart_npz = sys.argv[2]
precise_npz = sys.argv[3]
out_npz = sys.argv[4]
curve_order = int(sys.argv[5])
tol = float(sys.argv[6])
maxiter_edge = int(sys.argv[7])
precision_mm = float(sys.argv[8])
maxprecision_mm = float(sys.argv[9])
maxprecision_mode = int(sys.argv[10])
sameparameter = int(sys.argv[11])
surfacecurve_mode = int(sys.argv[12])

# ------------------------------------------------------------
# APPLY OCCT STEP READ SETTINGS INSIDE WORKER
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

set_ival("read.precision.mode", 1)
set_rval("read.precision.val", precision_mm)
set_rval("read.maxprecision.val", maxprecision_mm)
set_ival("read.maxprecision.mode", maxprecision_mode)
set_ival("read.stdsameparameter.mode", sameparameter)
set_ival("read.surfacecurve.mode", surfacecurve_mode)

# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------
def pnt_to_np(p):
    return np.array([p.X(), p.Y(), p.Z()], dtype=float)

def vec_to_np(v):
    return np.array([v.X(), v.Y(), v.Z()], dtype=float)

def bbox_diag(shape):
    bb = Bnd_Box()
    _call_first_available(BRepBndLib, ["Add_s", "Add"], shape, bb)
    x0, y0, z0, x1, y1, z1 = bb.Get()
    return float(np.linalg.norm([x1 - x0, y1 - y0, z1 - z0]))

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

def _surface_point(face, u, v):
    ad = _make_surface_adaptor(face, restriction=False)
    try:
        p = ad.Value(float(u), float(v))
    except Exception:
        p = gp_Pnt()
        ad.D0(float(u), float(v), p)
    return np.array([p.X(), p.Y(), p.Z()], dtype=float)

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

def _edge_newton_4x4_nearest(face1, face2, x0, tol=1e-14, maxiter=25):
    P1_proj, u1, v1, _ = _project_to_face_support(face1, x0)
    P2_proj, u2, v2, _ = _project_to_face_support(face2, x0)

    # Early exit for tangential intersections: if the independent projections
    # onto both support surfaces already coincide, the surfaces are tangent
    # here and the standard 4x4 Jacobian (which uses t = n1 x n2) is singular.
    # Return the average immediately.
    match_dist = float(np.linalg.norm(P1_proj - P2_proj))
    if match_dist < max(tol * 100, 1e-12):
        x = 0.5 * (P1_proj + P2_proj)
        return x, match_dist, True

    y = np.array([u1, v1, u2, v2], dtype=float)

    for _ in range(maxiter):
        X1, X1u, X1v, X1uu, X1vv, X1uv = _surf_eval_d1d2(face1, y[0], y[1])
        X2, X2u, X2v, X2uu, X2vv, X2uv = _surf_eval_d1d2(face2, y[2], y[3])

        # Early convergence on the matching condition
        if np.linalg.norm(X1 - X2) < tol:
            x = 0.5 * (X1 + X2)
            return x, float(np.linalg.norm(X1 - X2)), True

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
            dy, _, _, _ = np.linalg.lstsq(J, -r, rcond=None)

        # Step damping: prevent divergence from ill-conditioned Jacobians
        step_norm = float(np.linalg.norm(dy))
        if step_norm > 2.0:
            dy = dy * (2.0 / step_norm)

        y = y + dy

        if np.linalg.norm(r) < tol and np.linalg.norm(dy) < tol:
            break

    X1, X1u, X1v, _, _, _ = _surf_eval_d1d2(face1, y[0], y[1])
    X2, X2u, X2v, _, _, _ = _surf_eval_d1d2(face2, y[2], y[3])
    x = 0.5 * (X1 + X2)

    n1 = np.cross(X1u, X1v)
    n2 = np.cross(X2u, X2v)
    t = np.cross(n1, n2)
    d = X1 - x0

    res = float(np.sqrt(np.linalg.norm(X1 - X2)**2 + (np.dot(d, t))**2))
    return x, res, True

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

EDGE_NORMAL_NORM_TOL = 1e-14
EDGE_NORMAL_SVD_REL_TOL = 1e-8
EDGE_NORMAL_SVD_ABS_TOL = 1e-12

def _safe_norm(v):
    return float(np.linalg.norm(v))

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

def _surface_kind_name(face):
    sig = _surface_signature(face)
    if sig is None:
        return "other"
    return str(sig[0])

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

def _deduplicate_occ_face_ids_by_support(face_ids):
    out = []
    for face_id in face_ids:
        face_id = int(face_id)
        duplicate = False
        for prev_id in out:
            if _same_support_surface(occ_faces[face_id], occ_faces[prev_id]):
                duplicate = True
                break
        if not duplicate:
            out.append(face_id)
    return out

# ------------------------------------------------------------
# LOAD STEP WITH OCC
# ------------------------------------------------------------
reader = STEPControl_Reader()
status = reader.ReadFile(step_file)
if status != IFSelect_RetDone:
    raise RuntimeError(f"STEP read failed, status={status}")
reader.TransferRoots()
shape = reader.OneShape()

model_diag = bbox_diag(shape)

# ------------------------------------------------------------
# Enumerate OCC faces
# ------------------------------------------------------------
occ_faces = []
face_exp = TopExp_Explorer(shape, TopAbs_FACE)
while face_exp.More():
    occ_faces.append(TopoDS.Face_s(face_exp.Current()) if hasattr(TopoDS, "Face_s") else face_exp.Current())
    face_exp.Next()

occ_desc = []
for face in occ_faces:
    occ_desc.append(_face_descriptor_occ(face))

area_scale = max(sum(d[4] for d in occ_desc), 1e-30) if len(occ_desc) > 0 else 1.0

# ------------------------------------------------------------
# OCC edge -> adjacent OCC faces
# ------------------------------------------------------------
face_map = TopTools_IndexedMapOfShape()
edge_map = TopTools_IndexedMapOfShape()
_call_first_available(TopExp, ["MapShapes_s", "MapShapes"], shape, TopAbs_FACE, face_map)
_call_first_available(TopExp, ["MapShapes_s", "MapShapes"], shape, TopAbs_EDGE, edge_map)

edge_to_faces = {i: {} for i in range(1, edge_map.Extent() + 1)}

face_exp2 = TopExp_Explorer(shape, TopAbs_FACE)
while face_exp2.More():
    face = TopoDS.Face_s(face_exp2.Current()) if hasattr(TopoDS, "Face_s") else face_exp2.Current()
    face_id = int(face_map.FindIndex(face))

    edge_exp = TopExp_Explorer(face, TopAbs_EDGE)
    while edge_exp.More():
        edge = TopoDS.Edge_s(edge_exp.Current()) if hasattr(TopoDS, "Edge_s") else edge_exp.Current()
        edge_id = int(edge_map.FindIndex(edge))
        edge_to_faces[edge_id][face_id] = face
        edge_exp.Next()

    face_exp2.Next()

edge_to_face_ids = {eid: sorted(d.keys()) for eid, d in edge_to_faces.items()}
edge_to_faces = {eid: list(d.values()) for eid, d in edge_to_faces.items()}

edge_records = []
for eid in range(1, edge_map.Extent() + 1):
    edge = TopoDS.Edge_s(edge_map.FindKey(eid)) if hasattr(TopoDS, "Edge_s") else edge_map.FindKey(eid)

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

# ------------------------------------------------------------
# LOAD SCAFFOLD + PRECISE STEP1b NODES
# ------------------------------------------------------------
smart = np.load(smart_npz, allow_pickle=False)
prec  = np.load(precise_npz, allow_pickle=False)

node_tags = smart["node_tags"]
nodes_3d = smart["nodes_3d"]
line_nodes = smart["line_nodes"]
line_curve_tags = smart["line_curve_tags"]
feature_line_nodes = smart["feature_line_nodes"] if "feature_line_nodes" in smart.files else np.zeros((0, 2), dtype=int)
feature_line_face_tags = smart["feature_line_face_tags"] if "feature_line_face_tags" in smart.files else np.zeros((0,), dtype=int)
feature_line_axis = smart["feature_line_axis"] if "feature_line_axis" in smart.files else np.zeros((len(feature_line_nodes),), dtype=int) - 1
feature_line_param = smart["feature_line_param"] if "feature_line_param" in smart.files else np.full((len(feature_line_nodes),), np.nan, dtype=float)

gm_face_tags = smart["face_tags_unique"]
gm_face_bboxes = smart["face_bboxes"]
gm_face_centers = smart["face_centers"]
gm_face_sizes = smart["face_sizes"]
gm_face_diags = smart["face_diags"]
gm_face_areas = smart["face_areas"]

nodes_3d_precise = prec["nodes_3d_precise"]

tag_to_idx = {int(t): i for i, t in enumerate(node_tags.tolist())}

# ------------------------------------------------------------
# Remap Gmsh faces -> OCC faces using descriptors
# ------------------------------------------------------------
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

gm_face_tags_step2 = np.asarray(gm_face_tags, dtype=int)
gm_face_surface_kinds = np.asarray([
    _surface_kind_name(occ_faces[gm_face_to_occ[int(ftag)]])
    for ftag in gm_face_tags_step2
], dtype="<U32")

# ------------------------------------------------------------
# Build face-boundary topology from scaffold
# For each curve tag, infer adjacent Gmsh faces from the triangles using that segment.
# ------------------------------------------------------------
edge_to_tri_faces = {}
for tri, ftag in zip(smart["tri_nodes"], smart["tri_face_tags"]):
    a, b, c = [int(x) for x in tri.tolist()]
    pairs = [(a,b), (b,c), (c,a)]
    for p, q in pairs:
        key = tuple(sorted((p, q)))
        edge_to_tri_faces.setdefault(key, set()).add(int(ftag))

curve_to_gm_faces = {}
for seg, ctag in zip(line_nodes, line_curve_tags):
    a = int(seg[0]); b = int(seg[1])
    key = tuple(sorted((a, b)))
    fset = edge_to_tri_faces.get(key, set())
    curve_to_gm_faces.setdefault(int(ctag), set()).update(fset)

curve_to_occ_faces = {}
for ctag, gfset in curve_to_gm_faces.items():
    occ_ids = []
    for gft in sorted(gfset):
        if int(gft) in gm_face_to_occ:
            occ_ids.append(int(gm_face_to_occ[int(gft)]))
    uniq = []
    for j in occ_ids:
        if j not in uniq:
            uniq.append(j)
    curve_to_occ_faces[int(ctag)] = uniq

def best_occ_edge_for_curve_tag(ctag, preferred_occ_face_ids=None):
    node_set = set()
    for seg, seg_ctag in zip(line_nodes.tolist(), line_curve_tags.tolist()):
        if int(seg_ctag) != int(ctag):
            continue
        node_set.add(int(seg[0]))
        node_set.add(int(seg[1]))

    if len(node_set) == 0:
        return None

    # Use the Step 1b-corrected scaffold nodes to identify the matching OCC edge.
    # Geometric fit must dominate topological overlap here: on some models the
    # face-remapping heuristic can be imperfect, and choosing an edge with
    # incompatible geometry (even if it shares a preferred face id) produces
    # wildly incorrect boundary carriers downstream.
    sample_pts = np.array([nodes_3d_precise[tag_to_idx[nt]] for nt in sorted(node_set)], dtype=float)
    if len(sample_pts) > 8:
        keep = np.linspace(0, len(sample_pts) - 1, 8).round().astype(int)
        sample_pts = sample_pts[keep]

    preferred = set(int(i) for i in (preferred_occ_face_ids or []))
    finite_candidates = []
    fallback_candidates = []

    for rec in edge_records:
        if rec["degenerated"] or rec["curve"] is None:
            continue

        overlap = len(preferred.intersection(rec.get("face_ids", []))) if preferred else 0

        dists = []
        for p in sample_pts:
            d, _, _ = point_to_curve_projection(p, rec["curve"])
            dists.append(d)
        mean_dist = float(np.mean(dists)) if len(dists) > 0 else np.inf
        candidate = (mean_dist, -overlap, rec)
        if np.isfinite(mean_dist):
            finite_candidates.append(candidate)
        else:
            fallback_candidates.append(candidate)

    if finite_candidates:
        finite_candidates.sort(key=lambda item: (item[0], item[1]))
        return finite_candidates[0][2]

    if fallback_candidates:
        fallback_candidates.sort(key=lambda item: (item[1], item[0]))
        return fallback_candidates[0][2]

    return None

curve_to_best_occ_edge = {}
for ctag, occ_face_ids in curve_to_occ_faces.items():
    best_rec = best_occ_edge_for_curve_tag(int(ctag), preferred_occ_face_ids=occ_face_ids)
    if best_rec is not None:
        curve_to_best_occ_edge[int(ctag)] = best_rec

# ------------------------------------------------------------
# Generate high-order 1D GLL nodes INCLUDING endpoints
# ------------------------------------------------------------
gll_nodes_1d = legendre_gauss_lobatto_nodes(curve_order)
if gll_nodes_1d.ndim == 2:
    gll_nodes_1d = gll_nodes_1d[0]
alphas = (gll_nodes_1d + 1.0) / 2.0

# ------------------------------------------------------------
# MAIN LOOP OVER SCAFFOLD CURVE SEGMENTS
# ------------------------------------------------------------
curved_edges_3d = []
n_newton_success = 0
n_curve_projection_success = 0
n_fallback_points = 0
n_fallback_segments = 0

segment_mode_codes = []   # 0=true-edge curve projection + 4x4 Newton, 1=true-edge curve projection only, 2=flat/linear
true_geometry_segment_flags = []
line_nodes_step2 = []

def sample_internal_feature_segment(face, c1, c2, axis_code=-1, const_param=np.nan):
    try:
        _, u1, v1, _ = _project_to_face_support(face, c1)
        _, u2, v2, _ = _project_to_face_support(face, c2)
    except Exception:
        return None

    vals = np.array([u1, v1, u2, v2], dtype=float)
    if not np.all(np.isfinite(vals)):
        return None

    du = abs(float(u2) - float(u1))
    dv = abs(float(v2) - float(v1))
    pts = []

    if int(axis_code) == 0 and np.isfinite(const_param):
        use_u_axis = True
    elif int(axis_code) == 1 and np.isfinite(const_param):
        use_u_axis = False
    else:
        use_u_axis = du <= dv

    if use_u_axis:
        u0 = float(const_param) if np.isfinite(const_param) else 0.5 * (float(u1) + float(u2))
        for a in alphas:
            a = float(a)
            if abs(a) < 1e-15:
                pts.append(c1)
            elif abs(a - 1.0) < 1e-15:
                pts.append(c2)
            else:
                pts.append(_surface_point(face, u0, (1.0 - a) * float(v1) + a * float(v2)))
    else:
        v0 = float(const_param) if np.isfinite(const_param) else 0.5 * (float(v1) + float(v2))
        for a in alphas:
            a = float(a)
            if abs(a) < 1e-15:
                pts.append(c1)
            elif abs(a - 1.0) < 1e-15:
                pts.append(c2)
            else:
                pts.append(_surface_point(face, (1.0 - a) * float(u1) + a * float(u2), v0))

    pts = np.asarray(pts, dtype=float)
    return pts if np.all(np.isfinite(pts)) else None

for seg_idx, ((n1, n2), ctag) in enumerate(zip(line_nodes, line_curve_tags)):
    n1 = int(n1)
    n2 = int(n2)
    ctag = int(ctag)

    i1 = tag_to_idx[n1]
    i2 = tag_to_idx[n2]

    c1 = np.asarray(nodes_3d_precise[i1], dtype=float)
    c2 = np.asarray(nodes_3d_precise[i2], dtype=float)

    # Every Step-2 segment comes from a scaffold CAD curve entity.
    # A segment touching a CAD vertex must still carry the CAD edge geometry.
    is_true_geometry_segment = True
    true_geometry_segment_flags.append(1)

    occ_face_ids = curve_to_occ_faces.get(ctag, [])
    occ_face_ids = _deduplicate_occ_face_ids_by_support(occ_face_ids)
    rec = curve_to_best_occ_edge.get(ctag)
    curve = rec["curve"] if (rec is not None and (not rec["degenerated"]) and rec["curve"] is not None) else None

    pts = []
    used_newton = False
    used_curve_projection = False
    used_linear_fallback = False
    segment_mode = 2

    if len(occ_face_ids) == 2:
        f1 = occ_faces[occ_face_ids[0]]
        f2 = occ_faces[occ_face_ids[1]]
    else:
        f1 = None
        f2 = None

    for a in alphas:
        a = float(a)

        if abs(a) < 1e-15:
            pts.append(c1)
            continue
        if abs(a - 1.0) < 1e-15:
            pts.append(c2)
            continue

        seed_linear = (1.0 - a) * c1 + a * c2
        seed_on_curve = seed_linear

        if curve is not None:
            _, _, projected = point_to_curve_projection(seed_linear, curve)
            if projected is not None and np.all(np.isfinite(projected)):
                seed_on_curve = projected
                used_curve_projection = True
                n_curve_projection_success += 1
            else:
                used_linear_fallback = True
                n_fallback_points += 1
        else:
            used_linear_fallback = True
            n_fallback_points += 1

        final_point = seed_on_curve
        if f1 is not None and f2 is not None:
            normal_rank, _ = _edge_support_normal_rank(f1, f2, seed_on_curve)
            if normal_rank >= 2:
                p_new, _, ok = _edge_newton_4x4_nearest(f1, f2, seed_on_curve, tol=tol, maxiter=maxiter_edge)
                if ok and p_new is not None and np.all(np.isfinite(p_new)):
                    final_point = p_new
                    used_newton = True
                    n_newton_success += 1

        pts.append(final_point)

    if used_newton:
        segment_mode = 0
    elif used_curve_projection:
        segment_mode = 1
    else:
        segment_mode = 2

    if used_linear_fallback:
        n_fallback_segments += 1

    curved_edges_3d.append(np.asarray(pts, dtype=float))
    segment_mode_codes.append(int(segment_mode))
    line_nodes_step2.append([n1, n2])

for (n1, n2), face_tag, axis_code, const_param in zip(
    feature_line_nodes,
    feature_line_face_tags,
    feature_line_axis,
    feature_line_param,
):
    n1 = int(n1)
    n2 = int(n2)
    face_tag = int(face_tag)

    i1 = tag_to_idx[n1]
    i2 = tag_to_idx[n2]

    c1 = np.asarray(nodes_3d_precise[i1], dtype=float)
    c2 = np.asarray(nodes_3d_precise[i2], dtype=float)

    occ_idx = gm_face_to_occ.get(face_tag)
    pts = None
    if occ_idx is not None:
        pts = sample_internal_feature_segment(
            occ_faces[int(occ_idx)],
            c1,
            c2,
            axis_code=int(axis_code),
            const_param=float(const_param),
        )

    if pts is None:
        pts = np.asarray([(1.0 - float(a)) * c1 + float(a) * c2 for a in alphas], dtype=float)
        n_fallback_segments += 1
        n_fallback_points += max(0, len(alphas) - 2)
        segment_mode = 2
        true_flag = 0
    else:
        segment_mode = 3
        true_flag = 1

    curved_edges_3d.append(np.asarray(pts, dtype=float))
    segment_mode_codes.append(int(segment_mode))
    true_geometry_segment_flags.append(int(true_flag))
    line_nodes_step2.append([n1, n2])

curved_edges_3d = np.asarray(curved_edges_3d, dtype=float)
segment_mode_codes = np.asarray(segment_mode_codes, dtype=int)
line_nodes_step2 = np.asarray(line_nodes_step2, dtype=int)
true_geometry_segment_flags = np.asarray(true_geometry_segment_flags, dtype=int)

np.savez(
    out_npz,
    curved_edges_3d=curved_edges_3d,
    n_newton_success=np.array([n_newton_success], dtype=int),
    n_curve_projection_success=np.array([n_curve_projection_success], dtype=int),
    n_fallback_points=np.array([n_fallback_points], dtype=int),
    n_fallback_segments=np.array([n_fallback_segments], dtype=int),
    segment_mode_codes=segment_mode_codes,
    true_geometry_segment_flags=true_geometry_segment_flags,
    line_nodes_step2=line_nodes_step2,
    gm_face_tags_step2=gm_face_tags_step2,
    gm_face_surface_kinds=gm_face_surface_kinds,
)

print(f"Step-2 edge carriers saved to: {out_npz}")
print(f"Successful Newton corrections:   {n_newton_success}")
print(f"Successful curve projections:    {n_curve_projection_success}")
print(f"Fallback points used:            {n_fallback_points}")
print(f"Fallback segments used:          {n_fallback_segments}")
