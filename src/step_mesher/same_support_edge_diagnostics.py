from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cadquery as cq
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.GeomAPI import GeomAPI_ProjectPointOnCurve
from OCP.GeomAbs import GeomAbs_Sphere
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.gp import gp_Pnt


def _load_npz(path: Path) -> np.lib.npyio.NpzFile:
    return np.load(path, allow_pickle=False)


def _load_occ_shape(step_file: Path):
    return cq.importers.importStep(str(step_file)).val().wrapped


def _occ_faces_and_edges(shape) -> Tuple[List[object], List[object]]:
    faces = []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        faces.append(TopoDS.Face_s(exp.Current()))
        exp.Next()

    edges = []
    exp = TopExp_Explorer(shape, TopAbs_EDGE)
    while exp.More():
        edges.append(TopoDS.Edge_s(exp.Current()))
        exp.Next()

    return faces, edges


def _face_record(face, idx: int) -> Dict[str, object]:
    surf = BRepAdaptor_Surface(face, True)
    kind = surf.GetType()

    prop = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, prop)
    cface = cq.Face(face)
    bbx = cface.BoundingBox()

    record = {
        "occ_face_idx": int(idx),
        "kind_enum": kind,
        "kind_name": str(kind),
        "area": float(prop.Mass()),
        "bbox": np.array([bbx.xmin, bbx.ymin, bbx.zmin, bbx.xmax, bbx.ymax, bbx.zmax], dtype=float),
    }

    if kind == GeomAbs_Sphere:
        sphere = surf.Sphere()
        center = sphere.Location()
        record["surface_kind"] = "sphere"
        record["center"] = np.array([center.X(), center.Y(), center.Z()], dtype=float)
        record["radius"] = float(sphere.Radius())
    else:
        record["surface_kind"] = "other"
        record["center"] = None
        record["radius"] = None

    return record


def _same_support(record_a: Dict[str, object], record_b: Dict[str, object], tol: float = 1.0e-12) -> bool:
    if record_a["surface_kind"] != record_b["surface_kind"]:
        return False

    if record_a["surface_kind"] == "sphere":
        center_a = np.asarray(record_a["center"], dtype=float)
        center_b = np.asarray(record_b["center"], dtype=float)
        radius_a = float(record_a["radius"])
        radius_b = float(record_b["radius"])
        return (
            np.linalg.norm(center_a - center_b) <= tol
            and abs(radius_a - radius_b) <= tol
        )

    return False


def _gm_to_occ_face_map(smart_data, occ_face_records: List[Dict[str, object]]) -> Dict[int, int]:
    gm_bboxes = np.asarray(smart_data["face_bboxes"], dtype=float)
    gm_areas = np.asarray(smart_data["face_areas"], dtype=float)
    gm_face_tags = np.asarray(smart_data["face_tags_unique"], dtype=int)

    gm_to_occ: Dict[int, int] = {}
    used_occ = set()

    for gm_bbox, gm_area, gm_tag in zip(gm_bboxes, gm_areas, gm_face_tags):
        gm_center = 0.5 * (gm_bbox[:3] + gm_bbox[3:])
        best_occ = None
        best_score = None

        for record in occ_face_records:
            occ_idx = int(record["occ_face_idx"])
            if occ_idx in used_occ:
                continue
            occ_bbox = np.asarray(record["bbox"], dtype=float)
            occ_center = 0.5 * (occ_bbox[:3] + occ_bbox[3:])
            score = (
                np.linalg.norm(occ_center - gm_center)
                + 1.0e-6 * np.linalg.norm(occ_bbox - gm_bbox)
                + 1.0e-9 * abs(float(record["area"]) - float(gm_area))
            )
            if best_score is None or score < best_score:
                best_score = score
                best_occ = occ_idx

        gm_to_occ[int(gm_tag)] = int(best_occ)
        used_occ.add(int(best_occ))

    return gm_to_occ


def _curve_to_face_tags(smart_data) -> Dict[int, List[int]]:
    tri_nodes = np.asarray(smart_data["tri_nodes"], dtype=int)
    tri_face_tags = np.asarray(smart_data["tri_face_tags"], dtype=int)
    line_nodes = np.asarray(smart_data["line_nodes"], dtype=int)
    line_curve_tags = np.asarray(smart_data["line_curve_tags"], dtype=int)

    edge_to_curve = {
        tuple(sorted((int(a), int(b)))): int(curve_tag)
        for (a, b), curve_tag in zip(line_nodes, line_curve_tags)
    }

    curve_to_faces: Dict[int, set] = defaultdict(set)
    for tri, face_tag in zip(tri_nodes, tri_face_tags):
        a, b, c = [int(x) for x in tri.tolist()]
        for p, q in ((a, b), (b, c), (c, a)):
            curve_tag = edge_to_curve.get(tuple(sorted((p, q))))
            if curve_tag is not None:
                curve_to_faces[int(curve_tag)].add(int(face_tag))

    return {curve_tag: sorted(face_tags) for curve_tag, face_tags in curve_to_faces.items()}


def _curve_sample_points(smart_data, curve_tag: int) -> np.ndarray:
    line_nodes = np.asarray(smart_data["line_nodes"], dtype=int)
    line_curve_tags = np.asarray(smart_data["line_curve_tags"], dtype=int)
    nodes_3d = np.asarray(smart_data["nodes_3d"], dtype=float)

    pts = []
    for (a, b), tag in zip(line_nodes, line_curve_tags):
        if int(tag) != int(curve_tag):
            continue
        pts.append(nodes_3d[int(a) - 1])
        pts.append(nodes_3d[int(b) - 1])

    if not pts:
        raise ValueError(f"No smart-mesh segments found for curve tag {curve_tag}.")

    return np.asarray(pts, dtype=float)


def _point_to_underlying_curve_distance(point_xyz: np.ndarray, occ_edge) -> float:
    adaptor = BRepAdaptor_Curve(occ_edge)
    curve = adaptor.Curve().Curve()
    projector = GeomAPI_ProjectPointOnCurve(gp_Pnt(*[float(x) for x in point_xyz]), curve)
    if projector.NbPoints() < 1:
        return np.inf
    nearest = projector.NearestPoint()
    return float(
        np.sqrt(
            (nearest.X() - float(point_xyz[0])) ** 2
            + (nearest.Y() - float(point_xyz[1])) ** 2
            + (nearest.Z() - float(point_xyz[2])) ** 2
        )
    )


def _best_occ_edge_for_curve_tag(smart_data, occ_edges: List[object], curve_tag: int) -> int:
    sample_points = _curve_sample_points(smart_data, curve_tag)
    best_edge_idx = None
    best_score = None

    for occ_edge_idx, occ_edge in enumerate(occ_edges):
        distances = [
            _point_to_underlying_curve_distance(point_xyz, occ_edge)
            for point_xyz in sample_points
        ]
        score = float(np.mean(distances))
        if best_score is None or score < best_score:
            best_score = score
            best_edge_idx = occ_edge_idx

    if best_edge_idx is None:
        raise RuntimeError(f"Could not match curve tag {curve_tag} to an OCC edge.")

    return int(best_edge_idx)


def _edge_to_curve_tag_map(smart_data) -> Dict[Tuple[int, int], int]:
    line_nodes = np.asarray(smart_data["line_nodes"], dtype=int)
    line_curve_tags = np.asarray(smart_data["line_curve_tags"], dtype=int)
    return {
        tuple(sorted((int(a), int(b)))): int(curve_tag)
        for (a, b), curve_tag in zip(line_nodes, line_curve_tags)
    }


def _curve_adjacent_triangles(base_data, smart_data, curve_tag: int) -> List[int]:
    tri_nodes = np.asarray(base_data["tri_nodes"], dtype=int)
    edge_to_curve = _edge_to_curve_tag_map(smart_data)

    tri_ids = []
    for tri_idx, tri in enumerate(tri_nodes):
        a, b, c = [int(x) for x in tri.tolist()]
        curves_here = {
            edge_to_curve.get(tuple(sorted((p, q))))
            for p, q in ((a, b), (b, c), (c, a))
        }
        if int(curve_tag) in curves_here:
            tri_ids.append(int(tri_idx))

    return tri_ids


def _support_sphere_abs_radial_error(points_xyz: np.ndarray, face_tag: int, gm_to_occ: Dict[int, int], occ_face_records: List[Dict[str, object]]) -> np.ndarray:
    occ_face_idx = int(gm_to_occ[int(face_tag)])
    face_record = occ_face_records[occ_face_idx]
    if face_record["surface_kind"] != "sphere":
        raise ValueError(f"Face tag {face_tag} is not spherical.")
    center = np.asarray(face_record["center"], dtype=float)
    radius = float(face_record["radius"])
    return np.abs(np.linalg.norm(points_xyz - center[None, :], axis=1) - radius)


def analyze_same_support_interface(
    step_file: str | Path,
    workdir: str | Path,
    orders: Iterable[int] = (4, 6, 8),
    refinement_levels: Iterable[int] = (0, 1, 2, 3),
) -> Dict[str, object]:
    step_file = Path(step_file).resolve()
    workdir = Path(workdir).resolve()

    smart_data = _load_npz(workdir / "base_mf0p10000_smart_mesh.npz")
    precise_data = _load_npz(workdir / "base_mf0p10000_precise_nodes.npz")
    curve_data = _load_npz(workdir / "base_mf0p10000_curved_edges.npz")
    base_data = _load_npz(workdir / "base_mf0p10000_base_triangles.npz")

    occ_shape = _load_occ_shape(step_file)
    occ_faces, occ_edges = _occ_faces_and_edges(occ_shape)
    occ_face_records = [_face_record(face, idx) for idx, face in enumerate(occ_faces)]
    gm_to_occ = _gm_to_occ_face_map(smart_data, occ_face_records)
    curve_to_face_tags = _curve_to_face_tags(smart_data)

    same_support_curve_rows = []
    same_support_curve_tags = []
    for curve_tag, gm_face_tags in sorted(curve_to_face_tags.items()):
        if len(gm_face_tags) != 2:
            continue
        face_a = occ_face_records[int(gm_to_occ[int(gm_face_tags[0])])]
        face_b = occ_face_records[int(gm_to_occ[int(gm_face_tags[1])])]
        if _same_support(face_a, face_b):
            same_support_curve_tags.append(int(curve_tag))
            same_support_curve_rows.append(
                {
                    "curve_tag": int(curve_tag),
                    "gm_face_tags": tuple(int(x) for x in gm_face_tags),
                    "occ_face_indices": (int(gm_to_occ[int(gm_face_tags[0])]), int(gm_to_occ[int(gm_face_tags[1])])), 
                    "surface_kind": str(face_a["surface_kind"]),
                    "center_x": float(face_a["center"][0]),
                    "center_y": float(face_a["center"][1]),
                    "center_z": float(face_a["center"][2]),
                    "radius": float(face_a["radius"]),
                }
            )

    if not same_support_curve_tags:
        raise RuntimeError("No same-support interface curve was detected in this study.")

    target_curve_tag = int(same_support_curve_tags[0])
    target_occ_edge_idx = _best_occ_edge_for_curve_tag(smart_data, occ_edges, target_curve_tag)

    line_nodes = np.asarray(smart_data["line_nodes"], dtype=int)
    line_curve_tags = np.asarray(smart_data["line_curve_tags"], dtype=int)
    node_dims = np.asarray(smart_data["node_dims"], dtype=int)
    node_entities = np.asarray(smart_data["node_entities"], dtype=int)
    raw_nodes = np.asarray(smart_data["nodes_3d"], dtype=float)
    precise_nodes = np.asarray(precise_data["nodes_3d_precise"], dtype=float)
    node_proj_kind = np.asarray(precise_data["node_proj_kind"], dtype=int)
    node_proj_residual = np.asarray(precise_data["node_proj_residual"], dtype=float)
    node_edge_method = np.asarray(precise_data["node_edge_method"], dtype=int)

    curve_node_idx = np.where((node_dims == 1) & (node_entities == target_curve_tag))[0]
    target_occ_edge = occ_edges[target_occ_edge_idx]
    raw_curve_dist = np.asarray([
        _point_to_underlying_curve_distance(raw_nodes[idx], target_occ_edge)
        for idx in curve_node_idx
    ], dtype=float)
    precise_curve_dist = np.asarray([
        _point_to_underlying_curve_distance(precise_nodes[idx], target_occ_edge)
        for idx in curve_node_idx
    ], dtype=float)
    residuals_here = np.asarray(node_proj_residual[curve_node_idx], dtype=float)
    finite_residuals_here = residuals_here[np.isfinite(residuals_here)]
    max_residual_here = float(np.max(finite_residuals_here)) if finite_residuals_here.size else np.nan

    step1b_report = pd.DataFrame(
        [
            {
                "curve_tag": target_curve_tag,
                "n_curve_nodes": int(len(curve_node_idx)),
                "proj_kind_counts": dict(Counter(node_proj_kind[curve_node_idx].tolist())),
                "edge_method_counts": dict(Counter(node_edge_method[curve_node_idx].tolist())),
                "raw_to_curve_max": float(np.max(raw_curve_dist)),
                "raw_to_curve_mean": float(np.mean(raw_curve_dist)),
                "precise_to_curve_max": float(np.max(precise_curve_dist)),
                "precise_to_curve_mean": float(np.mean(precise_curve_dist)),
                "max_residual_on_curve_nodes": max_residual_here,
            }
        ]
    )

    seg_idx = np.where(line_curve_tags == target_curve_tag)[0]
    segment_modes = np.asarray(curve_data["segment_mode_codes"], dtype=int)[seg_idx]
    curved_edges = np.asarray(curve_data["curved_edges_3d"], dtype=float)[seg_idx]
    step2_curve_dist = np.asarray(
        [
            _point_to_underlying_curve_distance(point_xyz, target_occ_edge)
            for point_xyz in curved_edges.reshape(-1, 3)
        ],
        dtype=float,
    )
    step2_report = pd.DataFrame(
        [
            {
                "curve_tag": target_curve_tag,
                "segment_modes": dict(Counter(segment_modes.tolist())),
                "n_segments": int(len(seg_idx)),
                "n_sample_points": int(curved_edges.shape[0] * curved_edges.shape[1]),
                "curve_projection_max": float(np.max(step2_curve_dist)),
                "curve_projection_mean": float(np.mean(step2_curve_dist)),
            }
        ]
    )

    tri_nodes = np.asarray(base_data["tri_nodes"], dtype=int)
    tri_face_tags = np.asarray(base_data["tri_face_tags"], dtype=int)
    single_face_edges = {
        (int(a), int(b))
        for a, b in np.asarray(base_data["single_face_oriented_edges"], dtype=int)
    }
    sphere_flat_edges = {
        (int(a), int(b))
        for a, b in np.asarray(base_data["sphere_single_face_oriented_edges"], dtype=int)
    }
    edge_to_curve = _edge_to_curve_tag_map(smart_data)
    edge_mode = {
        (int(a), int(b)): int(mode)
        for (a, b), mode in zip(line_nodes, np.asarray(curve_data["segment_mode_codes"], dtype=int))
    }
    edge_mode.update({
        (int(b), int(a)): int(mode)
        for (a, b), mode in zip(line_nodes, np.asarray(curve_data["segment_mode_codes"], dtype=int))
    })

    target_tri_ids = _curve_adjacent_triangles(base_data, smart_data, target_curve_tag)
    target_triangle_rows = []
    for tri_idx in target_tri_ids:
        n1, n2, n3 = [int(x) for x in tri_nodes[int(tri_idx)].tolist()]
        edges_here = [(n1, n2), (n2, n3), (n3, n1)]
        curve_ids_here = [
            edge_to_curve.get(tuple(sorted(edge)), -1)
            for edge in edges_here
        ]
        modes_here = [edge_mode.get(edge, -1) for edge in edges_here]
        seam_here = [
            (edge in single_face_edges) and (edge not in sphere_flat_edges)
            for edge in edges_here
        ]
        target_triangle_rows.append(
            {
                "tri_id": int(tri_idx),
                "face_tag": int(tri_face_tags[int(tri_idx)]),
                "edge_nodes": tuple(edges_here),
                "edge_curve_tags": tuple(int(x) for x in curve_ids_here),
                "edge_modes": tuple(int(x) for x in modes_here),
                "seam_flags": tuple(bool(x) for x in seam_here),
                "use_single_face_fix": int(sum(bool(x) for x in seam_here) == 1),
            }
        )

    triangle_report = pd.DataFrame(target_triangle_rows)

    face_tags_on_same_support = set(
        int(face_tag)
        for face_tag in curve_to_face_tags[target_curve_tag]
    )
    preprojection_rows = []
    blended_cache = {}

    for order in orders:
        for refinement_level in refinement_levels:
            case_prefix = f"p{int(order)}_mf0p10000_rl{int(refinement_level)}"
            if case_prefix not in blended_cache:
                blended_cache[case_prefix] = _load_npz(workdir / f"{case_prefix}_blended_vr.npz")
            blended_data = blended_cache[case_prefix]

            nodes_per_tri = int(np.asarray(blended_data["nodes_per_tri"], dtype=int)[0])
            tri_face_tags_case = np.asarray(blended_data["tri_face_tags"], dtype=int)
            vr_points = np.column_stack([
                np.asarray(blended_data["vr_x"], dtype=float),
                np.asarray(blended_data["vr_y"], dtype=float),
                np.asarray(blended_data["vr_z"], dtype=float),
            ]).reshape(-1, nodes_per_tri, 3)

            same_support_other_tri_ids = [
                tri_idx
                for tri_idx, face_tag in enumerate(tri_face_tags_case.tolist())
                if int(face_tag) in face_tags_on_same_support and tri_idx not in target_tri_ids
            ]

            for group_name, tri_id_list in (
                ("same_support_interface", target_tri_ids),
                ("same_support_other", same_support_other_tri_ids),
            ):
                errors = []
                for tri_idx in tri_id_list:
                    errors.extend(
                        _support_sphere_abs_radial_error(
                            vr_points[int(tri_idx)],
                            int(tri_face_tags_case[int(tri_idx)]),
                            gm_to_occ,
                            occ_face_records,
                        ).tolist()
                    )
                errors = np.asarray(errors, dtype=float)
                preprojection_rows.append(
                    {
                        "order": int(order),
                        "refinement_level": int(refinement_level),
                        "group": str(group_name),
                        "n_triangles": int(len(tri_id_list)),
                        "max_abs_radial_error": float(np.max(errors)),
                        "mean_abs_radial_error": float(np.mean(errors)),
                        "p95_abs_radial_error": float(np.quantile(errors, 0.95)),
                    }
                )

    preprojection_report = pd.DataFrame(preprojection_rows)

    return {
        "step_file": step_file,
        "workdir": workdir,
        "smart_data": smart_data,
        "precise_data": precise_data,
        "curve_data": curve_data,
        "base_data": base_data,
        "occ_faces": occ_faces,
        "occ_edges": occ_edges,
        "occ_face_records": occ_face_records,
        "gm_to_occ": gm_to_occ,
        "curve_to_face_tags": curve_to_face_tags,
        "same_support_curve_report": pd.DataFrame(same_support_curve_rows),
        "target_curve_tag": target_curve_tag,
        "target_occ_edge_idx": target_occ_edge_idx,
        "step1b_report": step1b_report,
        "step2_report": step2_report,
        "triangle_report": triangle_report,
        "preprojection_report": preprojection_report,
    }


def make_same_support_preprojection_error_figure(
    analysis_bundle: Dict[str, object],
    order: int = 8,
    refinement_level: int = 3,
) -> go.Figure:
    workdir = Path(analysis_bundle["workdir"])
    base_data = analysis_bundle["base_data"]
    smart_data = analysis_bundle["smart_data"]
    gm_to_occ = analysis_bundle["gm_to_occ"]
    occ_face_records = analysis_bundle["occ_face_records"]
    curve_tag = int(analysis_bundle["target_curve_tag"])

    case_prefix = f"p{int(order)}_mf0p10000_rl{int(refinement_level)}"
    blended_data = _load_npz(workdir / f"{case_prefix}_blended_vr.npz")
    nodes_per_tri = int(np.asarray(blended_data["nodes_per_tri"], dtype=int)[0])
    tri_face_tags = np.asarray(blended_data["tri_face_tags"], dtype=int)
    vr_points = np.column_stack([
        np.asarray(blended_data["vr_x"], dtype=float),
        np.asarray(blended_data["vr_y"], dtype=float),
        np.asarray(blended_data["vr_z"], dtype=float),
    ]).reshape(-1, nodes_per_tri, 3)

    target_tri_ids = _curve_adjacent_triangles(base_data, smart_data, curve_tag)
    target_points = []
    target_errors = []
    for tri_idx in target_tri_ids:
        tri_points = vr_points[int(tri_idx)]
        tri_errors = _support_sphere_abs_radial_error(
            tri_points,
            int(tri_face_tags[int(tri_idx)]),
            gm_to_occ,
            occ_face_records,
        )
        target_points.append(tri_points)
        target_errors.append(tri_errors)

    target_points = np.vstack(target_points)
    target_errors = np.concatenate(target_errors)

    tri_corners = np.asarray(base_data["coarse_tri_corners"], dtype=float)[target_tri_ids]
    line_nodes = np.asarray(smart_data["line_nodes"], dtype=int)
    line_curve_tags = np.asarray(smart_data["line_curve_tags"], dtype=int)
    curved_edges = np.asarray(analysis_bundle["curve_data"]["curved_edges_3d"], dtype=float)

    fig = go.Figure()

    wire_x, wire_y, wire_z = [], [], []
    for tri in tri_corners:
        wire_x.extend([tri[0, 0], tri[1, 0], tri[2, 0], tri[0, 0], None])
        wire_y.extend([tri[0, 1], tri[1, 1], tri[2, 1], tri[0, 1], None])
        wire_z.extend([tri[0, 2], tri[1, 2], tri[2, 2], tri[0, 2], None])
    fig.add_trace(
        go.Scatter3d(
            x=wire_x,
            y=wire_y,
            z=wire_z,
            mode="lines",
            line=dict(color="rgba(80,80,80,0.65)", width=3),
            name="Curve-adjacent coarse triangles",
        )
    )

    for seg_idx, curve_here in enumerate(line_curve_tags.tolist()):
        if int(curve_here) != curve_tag:
            continue
        seg = curved_edges[int(seg_idx)]
        fig.add_trace(
            go.Scatter3d(
                x=seg[:, 0],
                y=seg[:, 1],
                z=seg[:, 2],
                mode="lines",
                line=dict(color="black", width=6),
                name=f"Curve {curve_tag}" if seg_idx == int(np.where(line_curve_tags == curve_tag)[0][0]) else None,
                showlegend=(seg_idx == int(np.where(line_curve_tags == curve_tag)[0][0])),
            )
        )

    fig.add_trace(
        go.Scatter3d(
            x=target_points[:, 0],
            y=target_points[:, 1],
            z=target_points[:, 2],
            mode="markers",
            marker=dict(
                size=4,
                color=target_errors,
                colorscale="Turbo",
                colorbar=dict(title="|radial error|"),
            ),
            name="Pre-projection VR nodes",
        )
    )

    fig.update_layout(
        title=f"Same-support interface diagnostics: p={int(order)}, rl={int(refinement_level)}",
        scene=dict(aspectmode="data"),
        width=1000,
        height=850,
    )
    return fig
