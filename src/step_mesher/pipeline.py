import os
import sys
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import matplotlib.pyplot as plt

import modepy as mp
from modepy.quadrature.jacobi_gauss import legendre_gauss_lobatto_nodes

from OCP.STEPControl import (
    STEPControl_Reader,
    STEPControl_Writer,
    STEPControl_AsIs,
)
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE
from OCP.TopoDS import TopoDS
from OCP.BRepBndLib import BRepBndLib
from OCP.Bnd import Bnd_Box

from .config import (
    EDGE_GLL_ORDER_DEFAULT,
    STEP1_MESH_PROFILE_DEFAULT,
    WORKDIR_DEFAULT,
    get_occt_step_read_worker_args,
    get_step1_mesh_profile,
)

EDGE_GLL_ORDER = EDGE_GLL_ORDER_DEFAULT
WORKDIR = WORKDIR_DEFAULT
WORKERS_DIR = Path(__file__).resolve().parent / "workers"


def _worker_script_path(name):
    return WORKERS_DIR / name


# --- HELPER UTILITIES ---

def _mesh_fraction_token(mesh_fraction):
    return f"{mesh_fraction:.5f}".replace(".", "p")


def make_base_prefix(mesh_fraction):
    return f"base_mf{_mesh_fraction_token(mesh_fraction)}"


def make_case_prefix(order, mesh_fraction, refinement_level):
    return f"p{order}_mf{_mesh_fraction_token(mesh_fraction)}_rl{int(refinement_level)}"


def cleanup_base_files(prefix, workdir=WORKDIR):
    suffixes = [
        "_model.step",
        "_smart_mesh.npz",
        "_curved_edges.npz",
        "_precise_nodes.npz",
        "_step1_for_precise_nodes.npz",
        "_precise_nodes_for_step2.npz",
        "_base_triangles.npz",
        "_worker_step1.py",
        "_worker_step1b.py",
        "_worker_step2.py",
    ]
    for suf in suffixes:
        f = workdir / f"{prefix}{suf}"
        if f.exists():
            f.unlink()


def cleanup_case_files(prefix, workdir=WORKDIR):
    suffixes = [
        "_blended_vr.npz",
        "_exact_vr.npz",
        "_integration.txt",
        "_worker_step4.py",
    ]
    for suf in suffixes:
        f = workdir / f"{prefix}{suf}"
        if f.exists():
            f.unlink()


def export_step_for_case(prefix, imported_solid, workdir=WORKDIR):
    step_path = workdir / f"{prefix}_model.step"
    writer = STEPControl_Writer()
    writer.Transfer(imported_solid.val().wrapped, STEPControl_AsIs)
    writer.Write(str(step_path))
    return step_path


def compute_flat_mesh_metrics(nodes_3d, node_tags, tri_nodes):
    tag_to_idx = {tag: i for i, tag in enumerate(node_tags)}
    edge_lengths = []
    tri_areas = []

    for tri in tri_nodes:
        i, j, k = [tag_to_idx[t] for t in tri]
        p1 = nodes_3d[i]
        p2 = nodes_3d[j]
        p3 = nodes_3d[k]

        edge_lengths.extend([
            np.linalg.norm(p2 - p1),
            np.linalg.norm(p3 - p2),
            np.linalg.norm(p1 - p3),
        ])
        tri_areas.append(0.5 * np.linalg.norm(np.cross(p2 - p1, p3 - p1)))

    edge_lengths = np.asarray(edge_lengths, dtype=float)
    tri_areas = np.asarray(tri_areas, dtype=float)

    return {
        "n_tri": int(len(tri_nodes)),
        "h_max": float(edge_lengths.max()),
        "h_mean": float(edge_lengths.mean()),
        "h_rms": float(np.sqrt(np.mean(edge_lengths**2))),
        "flat_area_sum": float(tri_areas.sum()),
    }


def compute_triangle_mesh_metrics_from_corners(tri_corners):
    tri_corners = np.asarray(tri_corners, dtype=float)
    if len(tri_corners) == 0:
        return {
            "n_tri": 0,
            "h_max": 0.0,
            "h_mean": 0.0,
            "h_rms": 0.0,
            "area_sum": 0.0,
        }

    p1 = tri_corners[:, 0, :]
    p2 = tri_corners[:, 1, :]
    p3 = tri_corners[:, 2, :]
    l12 = np.linalg.norm(p2 - p1, axis=1)
    l23 = np.linalg.norm(p3 - p2, axis=1)
    l31 = np.linalg.norm(p1 - p3, axis=1)

    edge_lengths = np.concatenate([l12, l23, l31])
    tri_areas = 0.5 * np.linalg.norm(np.cross(p2 - p1, p3 - p1), axis=1)

    return {
        "n_tri": int(len(tri_corners)),
        "h_max": float(edge_lengths.max()),
        "h_mean": float(edge_lengths.mean()),
        "h_rms": float(np.sqrt(np.mean(edge_lengths**2))),
        "area_sum": float(tri_areas.sum()),
    }




# --- CELL 5: STEP 1 WRAPPED AS A FUNCTION (ROBUST + EXTRA TOPOLOGY) ---

def run_step1_scaffold(
    imported_solid,
    mesh_fraction,
    prefix,
    make_plot=False,
    workdir=WORKDIR,
    step1_mesh_profile=STEP1_MESH_PROFILE_DEFAULT,
):
    """
    Step 1:
    Generate a flat triangular scaffold directly on the CAD surface and store
    robust face descriptors for later OCC/Gmsh face remapping.

    NEW in this version
    -------------------
    1) Mesh-size control is made cleaner by disabling extra Gmsh size sources.
    2) Extra topological information is stored:
       - curve_tags_unique
       - curve_endpoint_vertices   (Nc, 2)
       - face_boundary_curve_offsets
       - face_boundary_curve_flat
    3) STEP export is more robust to cq.Workplane vs cq.Shape objects.

    Returns
    -------
    dict with:
        smart_npz
        mesh_size_3d
        nodes_3d
        node_tags
        node_dims
        node_entities
        tri_nodes
        tri_face_tags
        line_nodes
        line_curve_tags
        face_tags_unique
        face_bboxes
        face_centers
        face_sizes
        face_diags
        face_areas
        curve_tags_unique
        curve_endpoint_vertices
        face_boundary_curve_offsets
        face_boundary_curve_flat
        mesh_metrics
    """
    print(f"--- STEP 1: SMART TOPOLOGICAL SCAFFOLD [{prefix}] ---")
    mesh_profile = get_step1_mesh_profile(step1_mesh_profile)

    def _as_cq_shape_local(obj):
        """
        Normalize CadQuery object to something exposing .BoundingBox() and .wrapped.
        """
        if hasattr(obj, "val") and callable(obj.val):
            return obj.val()
        return obj

    def _export_step_for_case_local(prefix, imported_solid, workdir=workdir):
        """
        Robust STEP export: works for cq.Workplane-like and cq.Shape-like objects.
        """
        step_path = workdir / f"{prefix}_model.step"

        cq_shape = _as_cq_shape_local(imported_solid)
        occ_shape = getattr(cq_shape, "wrapped", None)
        if occ_shape is None:
            raise TypeError(
                f"Could not obtain OCC shape from imported_solid of type {type(imported_solid)!r}"
            )

        writer = STEPControl_Writer()
        writer.Transfer(occ_shape, STEPControl_AsIs)
        writer.Write(str(step_path))
        return step_path
    worker_script = _worker_script_path("step1_worker.py")
    smart_npz_path = workdir / f"{prefix}_smart_mesh.npz"

    # --- 2. EXPORT GEOMETRY AND RUN THE WORKER ---
    step_path = _export_step_for_case_local(prefix, imported_solid, workdir=workdir)

    cq_shape = _as_cq_shape_local(imported_solid)
    bbox = cq_shape.BoundingBox()
    diagonal_length = float(np.sqrt(bbox.xlen**2 + bbox.ylen**2 + bbox.zlen**2))
    mesh_size_3d = diagonal_length * mesh_fraction

    print(f"Model bounding-box diagonal: {diagonal_length:.12e}")
    print(f"Requested mesh size:         {mesh_size_3d:.12e}")
    print(f"Step 1 Gmsh profile:         {mesh_profile['name']} ({mesh_profile['description']})")

    try:
        subprocess.run(
            [
                sys.executable,
                str(worker_script),
                str(step_path),
                str(smart_npz_path),
                str(mesh_size_3d),
                str(mesh_profile["name"]),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        print("Success! Smart scaffold generated.")
    except subprocess.CalledProcessError as e:
        print("Meshing failed.")
        print("STDOUT:\n", e.stdout)
        print("STDERR:\n", e.stderr)
        raise

    if not smart_npz_path.exists():
        raise FileNotFoundError(f"Expected output file not found: {smart_npz_path}")

    # --- 3. LOAD DATA ---
    data = np.load(smart_npz_path, allow_pickle=False)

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

    face_tags_unique = data["face_tags_unique"]
    face_bboxes = data["face_bboxes"]
    face_centers = data["face_centers"]
    face_sizes = data["face_sizes"]
    face_diags = data["face_diags"]
    face_areas = data["face_areas"]

    curve_tags_unique = data["curve_tags_unique"]
    curve_endpoint_vertices = data["curve_endpoint_vertices"]
    face_boundary_curve_offsets = data["face_boundary_curve_offsets"]
    face_boundary_curve_flat = data["face_boundary_curve_flat"]

    mesh_metrics = compute_flat_mesh_metrics(nodes_3d, node_tags, tri_nodes)

    print(f"n_tri   = {mesh_metrics['n_tri']}")
    print(f"h_max   = {mesh_metrics['h_max']:.12e}")
    print(f"h_mean  = {mesh_metrics['h_mean']:.12e}")
    print(f"stored {len(face_tags_unique)} face descriptors for remapping")
    print(f"stored {len(curve_tags_unique)} curve endpoint descriptors")

    # --- 4. OPTIONAL VISUALIZATION ---
    if make_plot:
        print("Loading visualization data...")
        tag_to_idx = {tag: i for i, tag in enumerate(node_tags)}

        idx_0d = np.where(node_dims == 0)[0]
        idx_1d = np.where(node_dims == 1)[0]
        idx_2d = np.where(node_dims == 2)[0]

        fig = go.Figure()

        fig.add_trace(go.Scatter3d(
            x=nodes_3d[idx_2d, 0], y=nodes_3d[idx_2d, 1], z=nodes_3d[idx_2d, 2],
            mode='markers', marker=dict(size=2, color='lightgray'), name='2D Face Interior'
        ))

        fig.add_trace(go.Scatter3d(
            x=nodes_3d[idx_1d, 0], y=nodes_3d[idx_1d, 1], z=nodes_3d[idx_1d, 2],
            mode='markers', marker=dict(size=4, color='blue'), name='1D Curve Boundaries'
        ))

        fig.add_trace(go.Scatter3d(
            x=nodes_3d[idx_0d, 0], y=nodes_3d[idx_0d, 1], z=nodes_3d[idx_0d, 2],
            mode='markers', marker=dict(size=6, color='red'), name='0D CAD Vertices'
        ))

        edge_x, edge_y, edge_z = [], [], []
        for tri in tri_nodes:
            idx = [tag_to_idx[t] for t in tri]
            edge_x.extend([
                nodes_3d[idx[0], 0], nodes_3d[idx[1], 0], nodes_3d[idx[2], 0],
                nodes_3d[idx[0], 0], None
            ])
            edge_y.extend([
                nodes_3d[idx[0], 1], nodes_3d[idx[1], 1], nodes_3d[idx[2], 1],
                nodes_3d[idx[0], 1], None
            ])
            edge_z.extend([
                nodes_3d[idx[0], 2], nodes_3d[idx[1], 2], nodes_3d[idx[2], 2],
                nodes_3d[idx[0], 2], None
            ])

        fig.add_trace(go.Scatter3d(
            x=edge_x, y=edge_y, z=edge_z, mode='lines',
            line=dict(color='black', width=1), opacity=0.2, name='Flat Scaffolding'
        ))

        fig.update_layout(
            title=f"Topological Scaffold (CAD-origin colored) [{prefix}]",
            scene=dict(aspectmode='data', xaxis_title='X', yaxis_title='Y', zaxis_title='Z'),
            width=1000, height=800
        )
        fig.show()

    return {
        "smart_npz": smart_npz_path,
        "mesh_size_3d": mesh_size_3d,
        "step1_mesh_profile": mesh_profile["name"],
        "step1_mesh_profile_settings": mesh_profile,
        "nodes_3d": nodes_3d,
        "node_tags": node_tags,
        "node_dims": node_dims,
        "node_entities": node_entities,
        "tri_nodes": tri_nodes,
        "tri_face_tags": tri_face_tags,
        "line_nodes": line_nodes,
        "line_curve_tags": line_curve_tags,
        "feature_line_nodes": feature_line_nodes,
        "feature_line_face_tags": feature_line_face_tags,
        "feature_line_axis": feature_line_axis,
        "feature_line_param": feature_line_param,
        "face_tags_unique": face_tags_unique,
        "face_bboxes": face_bboxes,
        "face_centers": face_centers,
        "face_sizes": face_sizes,
        "face_diags": face_diags,
        "face_areas": face_areas,
        "curve_tags_unique": curve_tags_unique,
        "curve_endpoint_vertices": curve_endpoint_vertices,
        "face_boundary_curve_offsets": face_boundary_curve_offsets,
        "face_boundary_curve_flat": face_boundary_curve_flat,
        "mesh_metrics": mesh_metrics,
    }



# --- NEW CELL: STEP 1b / PRECISE NODE-WISE GEOMETRIC CORRECTION (EDGE 4x4 EXACT + WEDGE 9x9 EXACT) ---

def run_step1b_precise_nodes(
    imported_solid,
    step1_data,
    prefix,
    tol=1e-14,
    maxiter_edge=25,
    maxiter_vertex=30,
    workdir=WORKDIR,
):
    """
    Refine the flat scaffold nodes from Step 1 node-by-node:

      dim = 2 (face interior): project to the support surface of the matched OCC face
      dim = 1 (curve node):     exact 4x4 Newton only when exactly 2 distinct support surfaces
                                remain after same-support deduplication and the two support normals
                                have numerical rank 2; otherwise keep the scaffold node
      dim = 0 (vertex / wedge): exact 9x9 Newton only when exactly 3 incident OCC faces are available;
                                otherwise keep the scaffold node

    This does NOT change connectivity. It only improves node coordinates.

    Parameters
    ----------
    imported_solid : CadQuery object
        Original CAD model already loaded in the notebook.
    step1_data : dict
        Output of run_step1_scaffold(...)
    prefix : str
        Case prefix
    tol : float
        Geometric tolerance target
    maxiter_edge : int
        Maximum iterations for exact edge Newton
    maxiter_vertex : int
        Maximum iterations for exact wedge Newton
    """
    print(f"--- STEP 1b: PRECISE NODE-WISE GEOMETRIC CORRECTION [{prefix}] ---")

    def _as_cq_shape_local(obj):
        if hasattr(obj, "val") and callable(obj.val):
            return obj.val()
        return obj

    def _export_step_for_case_local(prefix, imported_solid, workdir=workdir):
        step_path = workdir / f"{prefix}_model.step"

        cq_shape = _as_cq_shape_local(imported_solid)
        occ_shape = getattr(cq_shape, "wrapped", None)
        if occ_shape is None:
            raise TypeError(
                f"Could not obtain OCC shape from imported_solid of type {type(imported_solid)!r}"
            )

        writer = STEPControl_Writer()
        writer.Transfer(occ_shape, STEPControl_AsIs)
        writer.Write(str(step_path))
        return step_path

    # Re-export geometry for the worker
    step_path = _export_step_for_case_local(prefix, imported_solid, workdir=workdir)

    # Save Step 1 arrays needed by the worker
    in_npz_path = workdir / f"{prefix}_step1_for_precise_nodes.npz"
    out_npz_path = workdir / f"{prefix}_precise_nodes.npz"
    worker_path = workdir / f"{prefix}_worker_step1b.py"

    np.savez(
        in_npz_path,
        nodes_3d=step1_data["nodes_3d"],
        node_tags=step1_data["node_tags"],
        node_dims=step1_data["node_dims"],
        node_entities=step1_data["node_entities"],
        tri_nodes=step1_data["tri_nodes"],
        tri_face_tags=step1_data["tri_face_tags"],
        line_nodes=step1_data["line_nodes"],
        line_curve_tags=step1_data["line_curve_tags"],
        feature_line_nodes=step1_data.get("feature_line_nodes", np.zeros((0, 2), dtype=int)),
        feature_line_face_tags=step1_data.get("feature_line_face_tags", np.zeros((0,), dtype=int)),
        feature_line_axis=step1_data.get("feature_line_axis", np.zeros((0,), dtype=int) - 1),
        feature_line_param=step1_data.get("feature_line_param", np.zeros((0,), dtype=float) + np.nan),
        face_tags_unique=step1_data["face_tags_unique"],
        face_bboxes=step1_data["face_bboxes"],
        face_centers=step1_data["face_centers"],
        face_sizes=step1_data["face_sizes"],
        face_diags=step1_data["face_diags"],
        face_areas=step1_data["face_areas"],
        curve_tags_unique=step1_data["curve_tags_unique"],
        curve_endpoint_vertices=step1_data["curve_endpoint_vertices"],
        face_boundary_curve_offsets=step1_data["face_boundary_curve_offsets"],
        face_boundary_curve_flat=step1_data["face_boundary_curve_flat"],
    )
    worker_script = _worker_script_path("step1b_worker.py")
    worker_args = get_occt_step_read_worker_args()

    try:
        subprocess.run(
            [
                sys.executable,
                str(worker_script),
                str(step_path),
                str(in_npz_path),
                str(out_npz_path),
                str(float(tol)),
                str(int(maxiter_edge)),
                str(int(maxiter_vertex)),
                *worker_args,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        print("Success! Precise node-wise correction generated.")
    except subprocess.CalledProcessError as e:
        print("Precise-node worker failed.")
        print("STDOUT:\n", e.stdout)
        print("STDERR:\n", e.stderr)
        raise

    if not out_npz_path.exists():
        raise FileNotFoundError(f"Expected output file not found: {out_npz_path}")

    out = np.load(out_npz_path)
    nodes_3d_precise = out["nodes_3d_precise"]
    node_proj_kind = out["node_proj_kind"]
    node_proj_residual = out["node_proj_residual"]
    node_edge_method = out["node_edge_method"] if "node_edge_method" in out.files else np.full(len(node_proj_kind), -1, dtype=int)
    n_vertex_rank_reject = int(out["n_vertex_rank_reject"][0]) if "n_vertex_rank_reject" in out.files else 0

    counts = {
        "n_face_nodes": int(np.sum(node_proj_kind == 2)),
        "n_edge_nodes": int(np.sum(node_proj_kind == 1)),
        "n_vertex_nodes": int(np.sum(node_proj_kind == 0)),
        "n_fallback": int(np.sum(node_proj_kind == -1)),
        "n_edge_newton": int(np.sum(node_edge_method == 0)),
        "n_edge_single_surface_skip": int(np.sum(node_edge_method == 1)),
        "n_edge_rank_reject": int(np.sum(node_edge_method == 2)),
        "n_vertex_rank_reject": n_vertex_rank_reject,
        "max_residual": float(np.nanmax(node_proj_residual)) if np.any(np.isfinite(node_proj_residual)) else np.nan,
        "mean_residual": float(np.nanmean(node_proj_residual)) if np.any(np.isfinite(node_proj_residual)) else np.nan,
    }

    print("Counts after precise correction:")
    for k, v in counts.items():
        print(f"  {k}: {v}")

    return {
        "precise_npz": out_npz_path,
        "nodes_3d_precise": nodes_3d_precise,
        "node_proj_kind": node_proj_kind,
        "node_proj_residual": node_proj_residual,
        "node_edge_method": node_edge_method,
        "counts": counts,
    }



# --- STEP 2: FIXED-ORDER CAD EDGE RECOVERY (GLL-16 DEFAULT) ---

def run_step2_curves(
    imported_solid,
    precise_nodes_data,
    prefix,
    curve_order=EDGE_GLL_ORDER,
    tol=1e-14,
    maxiter_edge=25,
    make_plot=False,
    workdir=WORKDIR,
):
    """
    Step 2 (fixed-order edge recovery):
    Compute per-segment edge carriers by:

      1) taking each scaffold curve segment,
      2) using 1D GLL nodes INCLUDING endpoints,
      3) fixing the two endpoints from Step 1b precise node correction,
      4) treating every scaffold curve segment as a CAD edge carrier,
      5) projecting GLL points onto the OCC 3D edge curve,
      6) applying exact 4x4 Newton ONLY when the true edge is a genuine
         two-support intersection with numerical normal rank 2.

    Segment treatment mode codes
    ----------------------------
        0 = true-edge curve projection + 4x4 Newton
        1 = true-edge curve projection only
        2 = flat / linear

    Returns
    -------
    dict with:
        curve_order
        curve_npz
        curved_edges
        n_newton_success
        n_curve_projection_success
        n_fallback_points
        n_fallback_segments
    """
    print(f"--- STEP 2: TRUE-INTERSECTION NEWTON / OTHERWISE OCC CURVE PROJECTION [{prefix}] ---")

    worker_path = workdir / f"{prefix}_worker_step2.py"
    curve_npz_path = workdir / f"{prefix}_curved_edges.npz"
    smart_npz_path = workdir / f"{prefix}_smart_mesh.npz"

    precise_npz_in_path = workdir / f"{prefix}_precise_nodes_for_step2.npz"

    np.savez(
        precise_npz_in_path,
        nodes_3d_precise=precise_nodes_data["nodes_3d_precise"],
    )
    worker_script = _worker_script_path("step2_worker.py")
    worker_args = get_occt_step_read_worker_args()

    # --- 2. EXPORT GEOMETRY AND RUN THE WORKER ---
    step_path = export_step_for_case(prefix, imported_solid, workdir=workdir)

    print(f"Using curve_order = {curve_order}")
    print("Recovering edge carriers with:")
    print("  - every scaffold CAD-curve segment kept as a geometric edge carrier")
    print("  - OCC 3D edge-curve projection on every true edge")
    print("  - exact 4x4 Newton only when two distinct support surfaces meet transversally")

    try:
        res = subprocess.run(
            [
                sys.executable,
                str(worker_script),
                str(step_path),
                str(smart_npz_path),
                str(precise_npz_in_path),
                str(curve_npz_path),
                str(int(curve_order)),
                str(tol),
                str(maxiter_edge),
                *worker_args,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        print("Success! Boundary curves generated.")
        if res.stdout.strip():
            print("\nWorker summary:")
            print(res.stdout)
        if res.stderr.strip():
            print("\nWorker stderr:")
            print(res.stderr)
    except subprocess.CalledProcessError as e:
        print("Curve extraction failed.")
        print("STDOUT:\n", e.stdout)
        print("STDERR:\n", e.stderr)
        raise

    if not curve_npz_path.exists():
        raise FileNotFoundError(f"Expected output file not found: {curve_npz_path}")

    # --- 3. LOAD DATA ---
    smart_data = np.load(smart_npz_path, allow_pickle=False)
    curve_data = np.load(curve_npz_path, allow_pickle=False)

    nodes_3d = smart_data["nodes_3d"]
    tri_nodes = smart_data["tri_nodes"]
    node_tags = smart_data["node_tags"]
    curved_edges = curve_data["curved_edges_3d"]

    n_newton_success = int(curve_data["n_newton_success"][0]) if "n_newton_success" in curve_data else 0
    n_curve_projection_success = int(curve_data["n_curve_projection_success"][0]) if "n_curve_projection_success" in curve_data else 0
    n_fallback_points = int(curve_data["n_fallback_points"][0]) if "n_fallback_points" in curve_data else 0
    n_fallback_segments = int(curve_data["n_fallback_segments"][0]) if "n_fallback_segments" in curve_data else 0

    print(f"Extracted {len(curved_edges)} curved scaffold edges.")
    if len(curved_edges) > 0:
        print(f"Points per edge: {curved_edges[0].shape[0]}")
    print(f"Newton-success points:      {n_newton_success}")
    print(f"Curve-projection successes: {n_curve_projection_success}")
    print(f"Fallback points:            {n_fallback_points}")
    print(f"Fallback segments:          {n_fallback_segments}")

    # --- 4. OPTIONAL VISUALIZATION ---
    if make_plot:
        tag_to_idx = {int(tag): i for i, tag in enumerate(node_tags)}
        fig = go.Figure()

        flat_x, flat_y, flat_z = [], [], []
        for tri in tri_nodes:
            idx = [tag_to_idx[int(t)] for t in tri]
            flat_x.extend([nodes_3d[idx[0], 0], nodes_3d[idx[1], 0], nodes_3d[idx[2], 0], nodes_3d[idx[0], 0], None])
            flat_y.extend([nodes_3d[idx[0], 1], nodes_3d[idx[1], 1], nodes_3d[idx[2], 1], nodes_3d[idx[0], 1], None])
            flat_z.extend([nodes_3d[idx[0], 2], nodes_3d[idx[1], 2], nodes_3d[idx[2], 2], nodes_3d[idx[0], 2], None])

        fig.add_trace(go.Scatter3d(
            x=flat_x, y=flat_y, z=flat_z, mode='lines',
            line=dict(color='gray', width=1), opacity=0.3, name='Flat Scaffolding'
        ))

        curve_x, curve_y, curve_z = [], [], []
        for edge in curved_edges:
            curve_x.extend(edge[:, 0].tolist() + [None])
            curve_y.extend(edge[:, 1].tolist() + [None])
            curve_z.extend(edge[:, 2].tolist() + [None])

        fig.add_trace(go.Scatter3d(
            x=curve_x, y=curve_y, z=curve_z, mode='lines',
            line=dict(color='magenta', width=4), name='Recovered CAD boundaries'
        ))

        fig.add_trace(go.Scatter3d(
            x=[p[0] for edge in curved_edges for p in edge],
            y=[p[1] for edge in curved_edges for p in edge],
            z=[p[2] for edge in curved_edges for p in edge],
            mode='markers', marker=dict(size=3, color='black'), name='GLL Nodes'
        ))

        fig.update_layout(
            title=f"Step 2: Boundary recovery [{prefix}]",
            scene=dict(aspectmode='data', xaxis_title='X', yaxis_title='Y', zaxis_title='Z'),
            width=1000, height=800
        )
        fig.show()

    return {
        "curve_order": int(curve_order),
        "curve_npz": curve_npz_path,
        "curved_edges": curved_edges,
        "n_newton_success": n_newton_success,
        "n_curve_projection_success": n_curve_projection_success,
        "n_fallback_points": n_fallback_points,
        "n_fallback_segments": n_fallback_segments,
    }



# --- BARYCENTRIC / REFINEMENT HELPERS ---

def barycentric_weights_1d(xnodes):
    xnodes = np.asarray(xnodes, dtype=float)
    n = len(xnodes)
    w = np.ones(n, dtype=float)
    for j in range(n):
        for k in range(n):
            if k != j:
                w[j] /= (xnodes[j] - xnodes[k])
    return w


def barycentric_interp_1d(xnodes, ynodes, xeval, weights=None, tol=1e-14):
    xnodes = np.asarray(xnodes, dtype=float)
    ynodes = np.asarray(ynodes, dtype=float)
    xeval = np.asarray(xeval, dtype=float)
    scalar_input = (xeval.ndim == 0)
    if scalar_input:
        xeval = xeval[None]
    if weights is None:
        weights = barycentric_weights_1d(xnodes)
    else:
        weights = np.asarray(weights, dtype=float)
    out_shape = (len(xeval),) + ynodes.shape[1:]
    yeval = np.empty(out_shape, dtype=float)
    for i, x in enumerate(xeval):
        diff = x - xnodes
        hit = np.where(np.abs(diff) < tol)[0]
        if len(hit) > 0:
            yeval[i] = ynodes[hit[0]]
        else:
            tmp = weights / diff
            denom = np.sum(tmp)
            numer = np.tensordot(tmp, ynodes, axes=(0, 0))
            yeval[i] = numer / denom
    if scalar_input:
        return yeval[0]
    return yeval


def make_edge_interpolator(alpha_nodes, edge_points_3d):
    alpha_nodes = np.asarray(alpha_nodes, dtype=float)
    edge_points_3d = np.asarray(edge_points_3d, dtype=float)
    weights = barycentric_weights_1d(alpha_nodes)
    def interp(t):
        return barycentric_interp_1d(alpha_nodes, edge_points_3d, t, weights=weights)
    return interp


def vr_barycentric_data(global_order):
    vr_quad = mp.VioreanuRokhlinSimplexQuadrature(int(global_order), 2)
    try:
        bary = mp.tools.unit_to_barycentric(vr_quad.nodes.T)
        bary = np.asarray(bary, dtype=float)
        if bary.shape[1] != 3:
            raise RuntimeError("Unexpected barycentric coordinate shape from modepy.")
        u_bary = bary[:, 0]
        v_bary = bary[:, 1]
        w_bary = bary[:, 2]
    except Exception:
        r, s = vr_quad.nodes
        u_bary = (np.asarray(r, dtype=float) + 1.0) / 2.0
        v_bary = (np.asarray(s, dtype=float) + 1.0) / 2.0
        w_bary = 1.0 - u_bary - v_bary
    return np.asarray(u_bary, float), np.asarray(v_bary, float), np.asarray(w_bary, float), vr_quad


def uniform_subtriangle_vertices(refinement_level):
    level = int(refinement_level)
    if level < 0:
        raise ValueError("refinement_level must be >= 0")
    m = 2 ** level

    def bary(i, j):
        u = i / m
        v = j / m
        w = 1.0 - u - v
        return np.array([u, v, w], dtype=float)

    subtris = []
    for i in range(m):
        for j in range(m - i):
            A = bary(i, j)
            B = bary(i + 1, j)
            C = bary(i, j + 1)
            subtris.append([A, B, C])
            if i + j <= m - 2:
                D = bary(i + 1, j + 1)
                subtris.append([B, D, C])

    return np.asarray(subtris, dtype=float)


def map_local_bary_to_parent(local_bary, subtriangle_vertices_bary):
    local_bary = np.asarray(local_bary, dtype=float)
    subtriangle_vertices_bary = np.asarray(subtriangle_vertices_bary, dtype=float)
    return np.einsum("qa,kab->kqb", local_bary, subtriangle_vertices_bary)


def _snap01_array(x, tol=1e-14):
    x = np.asarray(x, dtype=float).copy()
    x[np.abs(x) < tol] = 0.0
    x[np.abs(x - 1.0) < tol] = 1.0
    return x


def evaluate_base_triangle_points(
    u, v, w,
    *,
    v1, v2, v3,
    interp12, interp23, interp31,
    has_12, has_23, has_31,
    tol=1e-14,
):
    u = _snap01_array(u, tol=tol)
    v = _snap01_array(v, tol=tol)
    w = _snap01_array(w, tol=tol)

    scalar_input = (u.ndim == 0)
    if scalar_input:
        u = u[None]
        v = v[None]
        w = w[None]

    pts = (
        u[:, None] * np.asarray(v1, dtype=float)[None, :]
        + v[:, None] * np.asarray(v2, dtype=float)[None, :]
        + w[:, None] * np.asarray(v3, dtype=float)[None, :]
    )

    mask_u1 = np.abs(u - 1.0) < tol
    mask_v1 = np.abs(v - 1.0) < tol
    mask_w1 = np.abs(w - 1.0) < tol
    mask_corner = mask_u1 | mask_v1 | mask_w1
    mask_edge12 = (np.abs(w) < tol) & (~mask_corner)
    mask_edge23 = (np.abs(u) < tol) & (~mask_corner)
    mask_edge31 = (np.abs(v) < tol) & (~mask_corner)
    mask_interior = (~mask_corner) & (~mask_edge12) & (~mask_edge23) & (~mask_edge31)

    if np.any(mask_interior):
        pts_int = pts[mask_interior].copy()
        ui = u[mask_interior]
        vi = v[mask_interior]
        wi = w[mask_interior]

        if has_12:
            s = vi
            linear = (1.0 - s)[:, None] * v1 + s[:, None] * v2
            D = interp12(s) - linear
            den = np.maximum(vi * (1.0 - vi), 1e-300)
            pts_int += ((ui * vi) / den)[:, None] * D

        if has_23:
            s = wi
            linear = (1.0 - s)[:, None] * v2 + s[:, None] * v3
            D = interp23(s) - linear
            den = np.maximum(wi * (1.0 - wi), 1e-300)
            pts_int += ((vi * wi) / den)[:, None] * D

        if has_31:
            s = ui
            linear = (1.0 - s)[:, None] * v3 + s[:, None] * v1
            D = interp31(s) - linear
            den = np.maximum(ui * (1.0 - ui), 1e-300)
            pts_int += ((wi * ui) / den)[:, None] * D

        pts[mask_interior] = pts_int

    if np.any(mask_u1):
        pts[mask_u1] = np.asarray(v1, dtype=float)
    if np.any(mask_v1):
        pts[mask_v1] = np.asarray(v2, dtype=float)
    if np.any(mask_w1):
        pts[mask_w1] = np.asarray(v3, dtype=float)
    if np.any(mask_edge12):
        pts[mask_edge12] = interp12(v[mask_edge12])
    if np.any(mask_edge23):
        pts[mask_edge23] = interp23(w[mask_edge23])
    if np.any(mask_edge31):
        pts[mask_edge31] = interp31(u[mask_edge31])

    if scalar_input:
        return pts[0]
    return pts




# --- STEP 3: PREPARE COARSE BASE TRIANGLES + SAMPLE REFINED VR NODES ---

def run_step3_prepare_base_triangles(prefix, edge_curve_order=EDGE_GLL_ORDER, make_plot=False, workdir=WORKDIR):
    print(f"--- STEP 3A: PREPARE COARSE BASE TRIANGLES [{prefix}] ---")
    smart_npz_path = workdir / f"{prefix}_smart_mesh.npz"
    curve_npz_path = workdir / f"{prefix}_curved_edges.npz"
    precise_npz_path = workdir / f"{prefix}_precise_nodes.npz"
    base_npz_path = workdir / f"{prefix}_base_triangles.npz"

    if not (smart_npz_path.exists() and curve_npz_path.exists()):
        raise FileNotFoundError("Missing data from Step 1 or Step 2.")

    smart_data = np.load(smart_npz_path, allow_pickle=False)
    curve_data = np.load(curve_npz_path, allow_pickle=False)

    node_tags = smart_data["node_tags"]
    tri_nodes = smart_data["tri_nodes"]
    tri_face_tags = smart_data["tri_face_tags"]
    curved_edges = curve_data["curved_edges_3d"]
    line_nodes = curve_data["line_nodes_step2"] if "line_nodes_step2" in curve_data.files else smart_data["line_nodes"]

    if precise_npz_path.exists():
        precise_data = np.load(precise_npz_path, allow_pickle=False)
        nodes_3d_vertices = precise_data["nodes_3d_precise"]
        print("Using Step 1b precise node coordinates for coarse base-triangle vertices.")
    else:
        nodes_3d_vertices = smart_data["nodes_3d"]
        print("Step 1b precise-node file not found; using raw scaffold vertices.")

    gll_nodes = legendre_gauss_lobatto_nodes(int(edge_curve_order))
    if gll_nodes.ndim == 2:
        gll_nodes = gll_nodes[0]
    alpha_nodes = (np.asarray(gll_nodes, dtype=float) + 1.0) / 2.0

    if len(curved_edges) > 0 and curved_edges.shape[1] != len(alpha_nodes):
        raise ValueError(
            f"Expected {len(alpha_nodes)} edge points from Step 2 but found {curved_edges.shape[1]}."
        )

    true_geometry_oriented_edges = set()
    if "true_geometry_segment_flags" in curve_data.files and "line_nodes_step2" in curve_data.files:
        seg_true_flags = np.asarray(curve_data["true_geometry_segment_flags"], dtype=int)
        seg_line_nodes = np.asarray(curve_data["line_nodes_step2"], dtype=int)
        for seg, is_true in zip(seg_line_nodes, seg_true_flags):
            if int(is_true) == 0:
                continue
            a = int(seg[0]); b = int(seg[1])
            true_geometry_oriented_edges.add((a, b))
            true_geometry_oriented_edges.add((b, a))

    true_geometry_array = np.asarray(sorted(true_geometry_oriented_edges), dtype=int)
    if true_geometry_array.size == 0:
        true_geometry_array = np.zeros((0, 2), dtype=int)

    # Preserve legacy fields as empty arrays for compatibility with older diagnostics.
    single_face_array = np.zeros((0, 2), dtype=int)
    sphere_single_face_array = np.zeros((0, 2), dtype=int)

    tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}
    coarse_tri_corners = np.asarray([
        nodes_3d_vertices[[tag_to_idx[int(t)] for t in tri]]
        for tri in tri_nodes
    ], dtype=float)

    np.savez(
        base_npz_path,
        tri_nodes=tri_nodes,
        tri_face_tags=tri_face_tags,
        line_nodes=line_nodes,
        node_tags=node_tags,
        nodes_3d_vertices=nodes_3d_vertices,
        curved_edges=curved_edges,
        edge_alpha_nodes=alpha_nodes,
        true_geometry_oriented_edges=true_geometry_array,
        single_face_oriented_edges=single_face_array,
        sphere_single_face_oriented_edges=sphere_single_face_array,
        coarse_tri_corners=coarse_tri_corners,
    )

    print(f"Stored {len(tri_nodes)} coarse base triangles in: {base_npz_path}")
    print(f"Curved/feature edges available for blending: {len(true_geometry_oriented_edges) // 2}")
    print(f"Fixed edge order for coarse geometry carrier: {int(edge_curve_order)}")

    if make_plot:
        fig = go.Figure()
        wire_x, wire_y, wire_z = [], [], []
        for tri in coarse_tri_corners:
            wire_x.extend([tri[0, 0], tri[1, 0], tri[2, 0], tri[0, 0], None])
            wire_y.extend([tri[0, 1], tri[1, 1], tri[2, 1], tri[0, 1], None])
            wire_z.extend([tri[0, 2], tri[1, 2], tri[2, 2], tri[0, 2], None])
        fig.add_trace(go.Scatter3d(
            x=wire_x, y=wire_y, z=wire_z,
            mode="lines",
            line=dict(color="black", width=2),
            name="Coarse base triangles",
        ))
        fig.update_layout(
            title=f"Coarse base triangles [{prefix}]",
            scene=dict(aspectmode="data"),
            width=1000,
            height=800,
        )
        fig.show()

    return {
        "base_npz": base_npz_path,
        "tri_nodes": tri_nodes,
        "tri_face_tags": tri_face_tags,
        "coarse_tri_corners": coarse_tri_corners,
        "edge_curve_order": int(edge_curve_order),
    }


def run_step3_sample_refined(global_order, refinement_level, base_prefix, mesh_fraction,
                             case_prefix=None, make_plot=False, workdir=WORKDIR):
    if case_prefix is None:
        case_prefix = make_case_prefix(global_order, mesh_fraction, refinement_level)

    print(f"--- STEP 3B: SAMPLE REFINED VR NODES [{case_prefix}] ---")

    base_npz_path = workdir / f"{base_prefix}_base_triangles.npz"
    blended_npz_path = workdir / f"{case_prefix}_blended_vr.npz"

    if not base_npz_path.exists():
        raise FileNotFoundError(f"Missing base-triangle data: {base_npz_path}")

    base_data = np.load(base_npz_path, allow_pickle=False)
    tri_nodes = base_data["tri_nodes"]
    tri_face_tags = base_data["tri_face_tags"]
    line_nodes = base_data["line_nodes"]
    node_tags = base_data["node_tags"]
    nodes_3d_vertices = base_data["nodes_3d_vertices"]
    curved_edges = base_data["curved_edges"]
    alpha_nodes = base_data["edge_alpha_nodes"]
    true_geometry_edges_arr = base_data["true_geometry_oriented_edges"] if "true_geometry_oriented_edges" in base_data.files else np.zeros((0, 2), dtype=int)

    tag_to_coord = {
        int(t): np.asarray(c, dtype=float)
        for t, c in zip(node_tags, nodes_3d_vertices)
    }

    edge_dict = {}
    for (n1, n2), edge_3d in zip(line_nodes, curved_edges):
        n1 = int(n1); n2 = int(n2)
        edge_3d = np.asarray(edge_3d, dtype=float)
        edge_dict[(n1, n2)] = edge_3d
        edge_dict[(n2, n1)] = edge_3d[::-1].copy()

    true_geometry_oriented_edges = {
        (int(a), int(b)) for a, b in np.asarray(true_geometry_edges_arr, dtype=int)
    }

    subtri_vertices_bary = uniform_subtriangle_vertices(refinement_level)
    local_u, local_v, local_w, vr_quad = vr_barycentric_data(global_order)
    local_bary = np.column_stack([local_u, local_v, local_w])
    parent_bary = map_local_bary_to_parent(local_bary, subtri_vertices_bary)

    local_u = _snap01_array(local_u)
    local_v = _snap01_array(local_v)
    local_w = _snap01_array(local_w)
    local_interior_mask = (local_u > 1e-14) & (local_v > 1e-14) & (local_w > 1e-14)

    all_vr_x, all_vr_y, all_vr_z = [], [], []
    all_masks = []
    sample_tri_face_tags = []
    sample_parent_coarse_tri = []
    refined_tri_corners = []

    print(f"Coarse base triangles      : {len(tri_nodes)}")
    print(f"Refinement level           : {int(refinement_level)}")
    print(f"Subtriangles per coarse tri: {len(subtri_vertices_bary)}")
    print(f"VR nodes per sampled tri   : {len(local_bary)}")

    def get_edge_curve_or_straight(na, nb, ca, cb):
        if (na, nb) in edge_dict:
            return edge_dict[(na, nb)]
        return np.array([(1.0 - a) * ca + a * cb for a in alpha_nodes], dtype=float)

    for coarse_idx, (tri, face_tag) in enumerate(zip(tri_nodes, tri_face_tags)):
        n1, n2, n3 = [int(t) for t in tri]
        v1 = tag_to_coord[n1]
        v2 = tag_to_coord[n2]
        v3 = tag_to_coord[n3]

        has_12 = (n1, n2) in true_geometry_oriented_edges
        has_23 = (n2, n3) in true_geometry_oriented_edges
        has_31 = (n3, n1) in true_geometry_oriented_edges

        C12 = get_edge_curve_or_straight(n1, n2, v1, v2) if has_12 else np.array([(1.0 - a) * v1 + a * v2 for a in alpha_nodes], dtype=float)
        C23 = get_edge_curve_or_straight(n2, n3, v2, v3) if has_23 else np.array([(1.0 - a) * v2 + a * v3 for a in alpha_nodes], dtype=float)
        C31 = get_edge_curve_or_straight(n3, n1, v3, v1) if has_31 else np.array([(1.0 - a) * v3 + a * v1 for a in alpha_nodes], dtype=float)

        interp12 = make_edge_interpolator(alpha_nodes, C12)
        interp23 = make_edge_interpolator(alpha_nodes, C23)
        interp31 = make_edge_interpolator(alpha_nodes, C31)

        for subtri_bary, sample_bary in zip(subtri_vertices_bary, parent_bary):
            pts = evaluate_base_triangle_points(
                sample_bary[:, 0], sample_bary[:, 1], sample_bary[:, 2],
                v1=v1, v2=v2, v3=v3,
                interp12=interp12, interp23=interp23, interp31=interp31,
                has_12=has_12, has_23=has_23, has_31=has_31,
            )

            corners = evaluate_base_triangle_points(
                subtri_bary[:, 0], subtri_bary[:, 1], subtri_bary[:, 2],
                v1=v1, v2=v2, v3=v3,
                interp12=interp12, interp23=interp23, interp31=interp31,
                has_12=has_12, has_23=has_23, has_31=has_31,
            )

            all_vr_x.append(pts[:, 0])
            all_vr_y.append(pts[:, 1])
            all_vr_z.append(pts[:, 2])
            all_masks.append(local_interior_mask)
            sample_tri_face_tags.append(int(face_tag))
            sample_parent_coarse_tri.append(int(coarse_idx))
            refined_tri_corners.append(corners)

    all_vr_x = np.concatenate(all_vr_x).astype(float)
    all_vr_y = np.concatenate(all_vr_y).astype(float)
    all_vr_z = np.concatenate(all_vr_z).astype(float)
    all_masks = np.concatenate(all_masks).astype(bool)
    sample_tri_face_tags = np.asarray(sample_tri_face_tags, dtype=int)
    sample_parent_coarse_tri = np.asarray(sample_parent_coarse_tri, dtype=int)
    refined_tri_corners = np.asarray(refined_tri_corners, dtype=float)

    mesh_metrics = compute_triangle_mesh_metrics_from_corners(refined_tri_corners)

    np.savez(
        blended_npz_path,
        vr_x=all_vr_x,
        vr_y=all_vr_y,
        vr_z=all_vr_z,
        mask=all_masks,
        tri_face_tags=sample_tri_face_tags,
        parent_coarse_tri=sample_parent_coarse_tri,
        tri_corners=refined_tri_corners,
        refinement_level=np.array([int(refinement_level)], dtype=int),
        nodes_per_tri=np.array([len(local_bary)], dtype=int),
    )

    print(f"Sampled triangles: {mesh_metrics['n_tri']}")
    print(f"h_max            : {mesh_metrics['h_max']:.12e}")
    print(f"h_mean           : {mesh_metrics['h_mean']:.12e}")
    print(f"h_rms            : {mesh_metrics['h_rms']:.12e}")

    if make_plot:
        fig = go.Figure()
        fig.add_trace(go.Scatter3d(
            x=all_vr_x, y=all_vr_y, z=all_vr_z,
            mode="markers",
            marker=dict(
                size=2,
                color=np.where(all_masks, 1.0, 0.0),
                colorscale="Viridis",
                showscale=False,
            ),
            name="Sampled nodes",
        ))
        fig.update_layout(
            title=f"Refined VR sampling on fixed base triangles [{case_prefix}]",
            scene=dict(aspectmode="data"),
            width=1000,
            height=800,
        )
        fig.show()

    return {
        "blended_npz": blended_npz_path,
        "vr_x": all_vr_x,
        "vr_y": all_vr_y,
        "vr_z": all_vr_z,
        "interior_mask": all_masks,
        "nodes_per_tri": int(len(local_bary)),
        "mesh_metrics": mesh_metrics,
        "n_sample_tri": int(mesh_metrics["n_tri"]),
    }




# --- STEP 4: EXACT SUPPORT-SURFACE PROJECTION OF THE REFINED VR NODES ---

def run_step4_projection(imported_solid, base_prefix, case_prefix, make_plot=False, workdir=WORKDIR):
    print(f"--- STEP 4: EXACT SUPPORT-SURFACE MICRO-PROJECTION [{case_prefix}] ---")

    worker_path = workdir / f"{case_prefix}_worker_step4.py"
    smart_npz_path = workdir / f"{base_prefix}_smart_mesh.npz"
    blended_npz_path = workdir / f"{case_prefix}_blended_vr.npz"
    exact_npz_path = workdir / f"{case_prefix}_exact_vr.npz"
    step_path = workdir / f"{base_prefix}_model.step"

    if not (smart_npz_path.exists() and blended_npz_path.exists()):
        raise FileNotFoundError("Missing data from base geometry or Step 3 sampling.")

    if not step_path.exists():
        step_path = export_step_for_case(base_prefix, imported_solid, workdir=workdir)
    worker_script = _worker_script_path("step4_worker.py")
    worker_args = get_occt_step_read_worker_args()

    try:
        res = subprocess.run(
            [sys.executable, str(worker_script), str(step_path), str(smart_npz_path), str(blended_npz_path), str(exact_npz_path), *worker_args],
            check=True,
            capture_output=True,
            text=True,
        )
        print("Success! All sampled nodes projected to OCC support surfaces.")
        if res.stdout.strip():
            print("\nWorker summary:")
            print(res.stdout)
        if res.stderr.strip():
            print("\nWorker stderr:")
            print(res.stderr)
    except subprocess.CalledProcessError as e:
        print("Projection worker failed.")
        print("STDOUT:\n", e.stdout)
        print("STDERR:\n", e.stderr)
        raise

    if not exact_npz_path.exists():
        raise FileNotFoundError(f"Expected output file not found: {exact_npz_path}")

    exact_data = np.load(exact_npz_path, allow_pickle=False)
    exact_x = exact_data["exact_x"]
    exact_y = exact_data["exact_y"]
    exact_z = exact_data["exact_z"]
    proj_dist = exact_data["proj_dist"]

    proj_max = float(np.max(proj_dist)) if len(proj_dist) else 0.0
    proj_mean = float(np.mean(proj_dist[proj_dist > 0])) if np.any(proj_dist > 0) else 0.0

    print("\n--- PROJECTION METRICS ---")
    print(f"Maximum projection adjustment: {proj_max:.3e}")
    print(f"Mean projection adjustment:    {proj_mean:.3e}")

    if make_plot:
        fig = go.Figure()
        fig.add_trace(go.Scatter3d(
            x=exact_x, y=exact_y, z=exact_z,
            mode="markers",
            marker=dict(size=2),
            name="Projected nodes",
        ))
        fig.update_layout(
            title=f"Step 4 projected nodes [{case_prefix}]",
            scene=dict(aspectmode="data"),
            width=1000,
            height=800,
        )
        fig.show()

    return {
        "exact_npz": exact_npz_path,
        "exact_x": exact_x,
        "exact_y": exact_y,
        "exact_z": exact_z,
        "proj_dist": proj_dist,
        "proj_max": proj_max,
        "proj_mean": proj_mean,
    }
