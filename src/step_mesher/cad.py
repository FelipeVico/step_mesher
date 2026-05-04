from pathlib import Path

import cadquery as cq
import numpy as np
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.Bnd import Bnd_Box
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS


def load_geometry_context(step_file):
    step_file = Path(step_file)
    if not step_file.exists():
        raise FileNotFoundError(f"STEP file not found: {step_file}")

    imported_solid = cq.importers.importStep(str(step_file))
    if hasattr(imported_solid, "val") and callable(imported_solid.val):
        cq_shape = imported_solid.val()
    else:
        cq_shape = imported_solid

    occ_shape = getattr(cq_shape, "wrapped", None)
    if occ_shape is None:
        raise TypeError(f"Could not obtain OCC shape from imported_solid of type {type(imported_solid)!r}")

    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(occ_shape, props, 1e-9)
    exact_cad_area = float(props.Mass())

    bb = Bnd_Box()
    BRepBndLib.Add_s(occ_shape, bb)
    x0, y0, z0, x1, y1, z1 = bb.Get()
    model_diagonal = float(np.linalg.norm([x1 - x0, y1 - y0, z1 - z0]))

    n_faces = 0
    exp = TopExp_Explorer(occ_shape, TopAbs_FACE)
    while exp.More():
        n_faces += 1
        exp.Next()

    per_face_occ_areas = {}
    exp_f = TopExp_Explorer(occ_shape, TopAbs_FACE)
    face_idx = 0
    while exp_f.More():
        face = TopoDS.Face_s(exp_f.Current())
        fp = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, fp, 1e-9)
        per_face_occ_areas[face_idx] = float(fp.Mass())
        face_idx += 1
        exp_f.Next()

    return {
        "step_file": step_file,
        "imported_solid": imported_solid,
        "cq_shape": cq_shape,
        "occ_shape": occ_shape,
        "exact_cad_area": exact_cad_area,
        "model_diagonal": model_diagonal,
        "n_faces": n_faces,
        "per_face_occ_areas": per_face_occ_areas,
    }
