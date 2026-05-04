import sys
import numpy as np

from OCP.Interface import Interface_Static
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE
from OCP.BRep import BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepBndLib import BRepBndLib
from OCP.Bnd import Bnd_Box
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.gp import gp_Pnt, gp_Vec
from OCP.TopoDS import TopoDS
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp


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


def bbox_center(bb):
    return np.array([0.5 * (bb[0] + bb[3]), 0.5 * (bb[1] + bb[4]), 0.5 * (bb[2] + bb[5])], dtype=float)


def bbox_sizes(bb):
    return np.array([bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]], dtype=float)


def bbox_diag(bb):
    return float(np.linalg.norm(bbox_sizes(bb)))


def face_area(face):
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props, 1e-9)
    return float(props.Mass())


def descriptor_cost(g, o, model_diag, area_scale):
    center_term = np.linalg.norm(g["center"] - o["center"]) / max(model_diag, 1e-15)
    sizes_term = np.linalg.norm(g["sizes"] - o["sizes"]) / max(model_diag, 1e-15)
    diag_term = abs(g["diag"] - o["diag"]) / max(model_diag, 1e-15)
    bb_term = np.linalg.norm(g["bb"] - o["bb"]) / max(model_diag, 1e-15)
    if np.isfinite(g["area"]) and np.isfinite(o["area"]):
        area_term = abs(g["area"] - o["area"]) / max(area_scale, 1e-15)
    else:
        area_term = 0.0
    return 5.0 * bb_term + 4.0 * center_term + 4.0 * sizes_term + 2.0 * diag_term + 2.0 * area_term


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
    return _call_first_available(BRep_Tool, ["Surface_s", "Surface"], face)


def _reasonable_param_box(umin, umax, vmin, vmax):
    vals = np.array([umin, umax, vmin, vmax], dtype=float)
    if not np.all(np.isfinite(vals)):
        return False
    if np.max(np.abs(vals)) > 1e50:
        return False
    if abs(umax - umin) < 1e-30 or abs(vmax - vmin) < 1e-30:
        return False
    return True


def _project_to_support(face, xyz):
    surf = _get_support_surface(face)
    ad = _make_surface_adaptor(face, restriction=False)
    umin = float(ad.FirstUParameter()); umax = float(ad.LastUParameter())
    vmin = float(ad.FirstVParameter()); vmax = float(ad.LastVParameter())

    pt = gp_Pnt(float(xyz[0]), float(xyz[1]), float(xyz[2]))

    proj = None
    if _reasonable_param_box(umin, umax, vmin, vmax):
        try:
            proj = GeomAPI_ProjectPointOnSurf(pt, surf, umin, umax, vmin, vmax)
        except Exception:
            proj = None

    if proj is None or (not proj.IsDone()) or proj.NbPoints() <= 0:
        proj = GeomAPI_ProjectPointOnSurf(pt, surf)

    if (not proj.IsDone()) or proj.NbPoints() <= 0:
        raise RuntimeError("Projection failed")

    nearest = proj.NearestPoint()
    ex = float(nearest.X()); ey = float(nearest.Y()); ez = float(nearest.Z())
    u_val, v_val = proj.LowerDistanceParameters()
    dist = float(np.linalg.norm(np.array([ex, ey, ez], dtype=float) - np.asarray(xyz, dtype=float)))

    pnt_d1 = gp_Pnt()
    vec_du = gp_Vec()
    vec_dv = gp_Vec()
    surf.D1(float(u_val), float(v_val), pnt_d1, vec_du, vec_dv)

    return (
        ex, ey, ez,
        dist,
        float(u_val), float(v_val),
        float(vec_du.X()), float(vec_du.Y()), float(vec_du.Z()),
        float(vec_dv.X()), float(vec_dv.Y()), float(vec_dv.Z()),
    )


step_file = sys.argv[1]
smart_npz = sys.argv[2]
blended_npz = sys.argv[3]
out_npz = sys.argv[4]
precision_mm = float(sys.argv[5])
maxprecision_mm = float(sys.argv[6])
maxprecision_mode = int(sys.argv[7])
sameparameter = int(sys.argv[8])
surfacecurve_mode = int(sys.argv[9])

set_ival("read.precision.mode", 1)
set_rval("read.precision.val", precision_mm)
set_rval("read.maxprecision.val", maxprecision_mm)
set_ival("read.maxprecision.mode", maxprecision_mode)
set_ival("read.stdsameparameter.mode", sameparameter)
set_ival("read.surfacecurve.mode", surfacecurve_mode)

smart_data = np.load(smart_npz, allow_pickle=False)
stored_face_tags = smart_data["face_tags_unique"]
stored_face_bboxes = smart_data["face_bboxes"]
stored_face_centers = smart_data["face_centers"]
stored_face_sizes = smart_data["face_sizes"]
stored_face_diags = smart_data["face_diags"]
stored_face_areas = smart_data["face_areas"]

blended_data = np.load(blended_npz, allow_pickle=False)
vr_x = blended_data["vr_x"]
vr_y = blended_data["vr_y"]
vr_z = blended_data["vr_z"]
tri_face_tags = blended_data["tri_face_tags"] if "tri_face_tags" in blended_data else smart_data["tri_face_tags"]
parent_coarse_tri = blended_data["parent_coarse_tri"] if "parent_coarse_tri" in blended_data else np.arange(len(tri_face_tags), dtype=int)

reader = STEPControl_Reader()
status = reader.ReadFile(step_file)
if status != IFSelect_RetDone:
    raise RuntimeError(f"STEP read failed, status={status}")
reader.TransferRoots()
shape = reader.OneShape()

shape_bb = Bnd_Box()
BRepBndLib.Add_s(shape, shape_bb)
sx0, sy0, sz0, sx1, sy1, sz1 = shape_bb.Get()
model_diag = float(np.linalg.norm([sx1 - sx0, sy1 - sy0, sz1 - sz0]))

occ_faces = []
explorer = TopExp_Explorer(shape, TopAbs_FACE)
occ_face_idx = 0
while explorer.More():
    face = TopoDS.Face_s(explorer.Current())
    bbox = Bnd_Box()
    BRepBndLib.Add_s(face, bbox)
    x0, y0, z0, x1, y1, z1 = bbox.Get()
    bb = np.array([x0, y0, z0, x1, y1, z1], dtype=float)
    occ_faces.append({
        "occ_face_idx": occ_face_idx,
        "face": face,
        "bb": bb,
        "center": bbox_center(bb),
        "sizes": bbox_sizes(bb),
        "diag": bbox_diag(bb),
        "area": face_area(face),
    })
    occ_face_idx += 1
    explorer.Next()

gmsh_faces = []
for i, tag in enumerate(stored_face_tags):
    gmsh_faces.append({
        "tag": int(tag),
        "bb": np.asarray(stored_face_bboxes[i], dtype=float),
        "center": np.asarray(stored_face_centers[i], dtype=float),
        "sizes": np.asarray(stored_face_sizes[i], dtype=float),
        "diag": float(stored_face_diags[i]),
        "area": float(stored_face_areas[i]),
    })

occ_areas = np.array([f["area"] for f in occ_faces], dtype=float)
gmsh_areas = np.array([f["area"] for f in gmsh_faces], dtype=float)
area_scale = np.nanmax(np.abs(np.concatenate([occ_areas, gmsh_areas]))) if (len(occ_areas) + len(gmsh_areas)) > 0 else 1.0
area_scale = max(float(area_scale), 1e-15)

face_tag_to_occ_face = {}
for g in gmsh_faces:
    best_cost = float("inf")
    best_occ = None
    for o in occ_faces:
        c = descriptor_cost(g, o, model_diag=model_diag, area_scale=area_scale)
        if c < best_cost:
            best_cost = c
            best_occ = o
    face_tag_to_occ_face[int(g["tag"])] = best_occ["face"]

num_triangles = len(tri_face_tags)
total_nodes = len(vr_x)
if num_triangles <= 0:
    raise RuntimeError("No triangles found in Step 3 sampled data")
if total_nodes % num_triangles != 0:
    raise RuntimeError(f"Total VR nodes ({total_nodes}) is not divisible by number of triangles ({num_triangles})")

nodes_per_tri = total_nodes // num_triangles

exact_x = np.zeros(total_nodes, dtype=float)
exact_y = np.zeros(total_nodes, dtype=float)
exact_z = np.zeros(total_nodes, dtype=float)
projection_distances = np.zeros(total_nodes, dtype=float)

u_params = np.zeros(total_nodes, dtype=float)
v_params = np.zeros(total_nodes, dtype=float)
dSdu_x = np.zeros(total_nodes, dtype=float)
dSdu_y = np.zeros(total_nodes, dtype=float)
dSdu_z = np.zeros(total_nodes, dtype=float)
dSdv_x = np.zeros(total_nodes, dtype=float)
dSdv_y = np.zeros(total_nodes, dtype=float)
dSdv_z = np.zeros(total_nodes, dtype=float)

fallback_n = 0
for i in range(num_triangles):
    face_tag = int(tri_face_tags[i])
    face = face_tag_to_occ_face[face_tag]
    for j in range(nodes_per_tri):
        idx = i * nodes_per_tri + j
        xyz = np.array([float(vr_x[idx]), float(vr_y[idx]), float(vr_z[idx])], dtype=float)
        try:
            ex, ey, ez, dist, u_val, v_val, dux, duy, duz, dvx, dvy, dvz = _project_to_support(face, xyz)
            exact_x[idx] = ex
            exact_y[idx] = ey
            exact_z[idx] = ez
            projection_distances[idx] = dist
            u_params[idx] = u_val
            v_params[idx] = v_val
            dSdu_x[idx] = dux
            dSdu_y[idx] = duy
            dSdu_z[idx] = duz
            dSdv_x[idx] = dvx
            dSdv_y[idx] = dvy
            dSdv_z[idx] = dvz
        except Exception:
            exact_x[idx] = xyz[0]
            exact_y[idx] = xyz[1]
            exact_z[idx] = xyz[2]
            projection_distances[idx] = 0.0
            fallback_n += 1

np.savez(
    out_npz,
    exact_x=exact_x,
    exact_y=exact_y,
    exact_z=exact_z,
    proj_dist=projection_distances,
    u_params=u_params,
    v_params=v_params,
    dSdu_x=dSdu_x,
    dSdu_y=dSdu_y,
    dSdu_z=dSdu_z,
    dSdv_x=dSdv_x,
    dSdv_y=dSdv_y,
    dSdv_z=dSdv_z,
    tri_face_tags=np.asarray(tri_face_tags, dtype=int),
    parent_coarse_tri=np.asarray(parent_coarse_tri, dtype=int),
)

print(f"Projection complete. Fallback nodes: {fallback_n}")
