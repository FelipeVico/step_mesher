from pathlib import Path

import numpy as np
import plotly.graph_objects as go

from .config import WORKDIR_DEFAULT

WORKDIR = WORKDIR_DEFAULT


def _base_tri_edge_trace(coords, local_tris, color="rgba(20,20,20,0.50)", width=2):
    edges = set()
    for tri in local_tris:
        a, b, c = map(int, tri)
        edges.add(tuple(sorted((a, b))))
        edges.add(tuple(sorted((b, c))))
        edges.add(tuple(sorted((c, a))))

    xe, ye, ze = [], [], []
    for a, b in edges:
        xe.extend([coords[a, 0], coords[b, 0], None])
        ye.extend([coords[a, 1], coords[b, 1], None])
        ze.extend([coords[a, 2], coords[b, 2], None])

    return go.Scatter3d(
        x=xe,
        y=ye,
        z=ze,
        mode="lines",
        line=dict(color=color, width=width),
        hoverinfo="skip",
        showlegend=False,
    )


CLASS_ORDER = ["flat", "curve_proj_no_newton", "newton_4x4"]
CLASS_LABELS = {
    "flat": "Flat carrier",
    "curve_proj_no_newton": "Curve projection only",
    "newton_4x4": "Curve projection + 4x4 Newton",
}
CLASS_COLORS = {
    "flat": "#B8C4D6",
    "curve_proj_no_newton": "#F4A261",
    "newton_4x4": "#D1495B",
}


def classify_base_triangles(base_data):
    base_prefix = str(base_data["base_prefix"])
    step1 = base_data["step1"]
    step2 = base_data["step2"]

    tri_nodes = np.asarray(step1["tri_nodes"], dtype=int)
    tri_face_tags = np.asarray(step1["tri_face_tags"], dtype=int)
    node_tags = np.asarray(step1["node_tags"], dtype=int)

    if "step1b" in base_data and "nodes_3d_precise" in base_data["step1b"]:
        nodes_geom = np.asarray(base_data["step1b"]["nodes_3d_precise"], dtype=float)
    else:
        nodes_geom = np.asarray(step1["nodes_3d"], dtype=float)

    curve_npz = step2.get("curve_npz", Path(WORKDIR) / f"{base_prefix}_curved_edges.npz")
    curve_data = np.load(Path(curve_npz), allow_pickle=False)

    if "segment_mode_codes" not in curve_data.files:
        raise RuntimeError(f"segment_mode_codes not found in {curve_npz}")

    seg_modes = np.asarray(curve_data["segment_mode_codes"], dtype=int)
    if "line_nodes_step2" in curve_data.files:
        seg_line_nodes = np.asarray(curve_data["line_nodes_step2"], dtype=int)
    else:
        seg_line_nodes = np.asarray(step1["line_nodes"], dtype=int)

    base_npz = Path(WORKDIR) / f"{base_prefix}_base_triangles.npz"
    true_geometry_oriented_edges = set()
    sphere_single_face_oriented_edges = set()
    if base_npz.exists():
        base_npz_data = np.load(base_npz, allow_pickle=False)
        if "true_geometry_oriented_edges" in base_npz_data.files:
            true_geometry_oriented_edges = {
                (int(a), int(b))
                for a, b in np.asarray(base_npz_data["true_geometry_oriented_edges"], dtype=int)
            }
        if "sphere_single_face_oriented_edges" in base_npz_data.files:
            sphere_single_face_oriented_edges = {
                (int(a), int(b))
                for a, b in np.asarray(base_npz_data["sphere_single_face_oriented_edges"], dtype=int)
            }

    edge_mode = {}
    for seg, mode in zip(seg_line_nodes, seg_modes):
        a = int(seg[0])
        b = int(seg[1])
        m = int(mode)
        edge_mode[(a, b)] = m
        edge_mode[(b, a)] = m

    tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}
    unique_tags = np.unique(tri_nodes.ravel())
    local_map = {int(t): i for i, t in enumerate(unique_tags)}
    coords = np.array([nodes_geom[tag_to_idx[int(t)]] for t in unique_tags], dtype=float)
    local_tris = np.array([[local_map[int(t)] for t in tri] for tri in tri_nodes], dtype=int)

    tri_classes = []
    edge_modes_per_tri = []
    hover_text = []

    for tri_idx, (tri, face_tag) in enumerate(zip(tri_nodes, tri_face_tags)):
        n1, n2, n3 = [int(t) for t in tri]
        edges = [(n1, n2), (n2, n3), (n3, n1)]
        modes = [int(edge_mode.get(edge, -1)) for edge in edges]
        true_edge_flags = [edge in true_geometry_oriented_edges for edge in edges]
        flattened = [edge in sphere_single_face_oriented_edges for edge in edges]
        edge_modes_per_tri.append(modes)

        if len(true_geometry_oriented_edges) > 0:
            has_newton = any((m == 0) and te for m, te in zip(modes, true_edge_flags))
            has_curve_proj = any((m == 1) and te for m, te in zip(modes, true_edge_flags))
        else:
            has_newton = any((m == 0) and (not f) for m, f in zip(modes, flattened))
            has_curve_proj = any((m in (1, 3, 4)) and (not f) for m, f in zip(modes, flattened))

        if has_newton:
            tri_class = "newton_4x4"
        elif has_curve_proj:
            tri_class = "curve_proj_no_newton"
        else:
            tri_class = "flat"

        tri_classes.append(tri_class)
        hover_text.append(
            f"coarse tri {tri_idx}"
            f"<br>class = {CLASS_LABELS[tri_class]}"
            f"<br>edge modes = {modes}"
            f"<br>true CAD edge sides = {true_edge_flags}"
            f"<br>sphere-flat seam sides = {flattened}"
            f"<br>face tag = {int(face_tag)}"
        )

    tri_classes = np.asarray(tri_classes, dtype=object)
    edge_modes_per_tri = np.asarray(edge_modes_per_tri, dtype=int)

    return {
        "base_prefix": base_prefix,
        "coords": coords,
        "local_tris": local_tris,
        "tri_classes": tri_classes,
        "edge_modes_per_tri": edge_modes_per_tri,
        "hover_text": hover_text,
        "n_true_cad_sides": int(len(true_geometry_oriented_edges) // 2),
        "n_flattened_sphere_sides": int(len(sphere_single_face_oriented_edges) // 2),
    }


def plot_base_triangle_classification(study_base_data):
    if len(study_base_data) == 0:
        raise RuntimeError("study_base_data is empty. Run the convergence study first.")

    lighting = dict(
        ambient=0.88,
        diffuse=0.30,
        specular=0.03,
        roughness=0.95,
        fresnel=0.02,
    )

    for base_prefix in sorted(study_base_data.keys()):
        base_plot = classify_base_triangles(study_base_data[base_prefix])

        coords = base_plot["coords"]
        local_tris = base_plot["local_tris"]
        tri_classes = base_plot["tri_classes"]
        hover_text = base_plot["hover_text"]

        counts = {cls: int(np.sum(tri_classes == cls)) for cls in CLASS_ORDER}
        print("\n" + "=" * 70)
        print(f"BASE-TRIANGLE EDGE-TREATMENT CLASSIFICATION [{base_prefix}]")
        print("=" * 70)
        for cls in CLASS_ORDER:
            print(f"  {CLASS_LABELS[cls]:28s}: {counts[cls]}")
        print(f"  true CAD sides: {base_plot['n_true_cad_sides']}")
        print(f"  flattened spherical seam sides: {base_plot['n_flattened_sphere_sides']}")
        if base_plot["n_flattened_sphere_sides"] > 0:
            print("  note: 'flat' includes spherical single-face seam sides that were left flat before Step 4 projection.")

        fig = go.Figure()

        for cls in CLASS_ORDER:
            mask = (tri_classes == cls)
            if not np.any(mask):
                continue

            tris_cls = local_tris[mask]
            centroids = coords[tris_cls].mean(axis=1)
            texts_cls = [txt for txt, keep in zip(hover_text, mask.tolist()) if keep]

            mesh_kwargs = dict(
                x=coords[:, 0],
                y=coords[:, 1],
                z=coords[:, 2],
                i=tris_cls[:, 0],
                j=tris_cls[:, 1],
                k=tris_cls[:, 2],
                color=CLASS_COLORS[cls],
                flatshading=True,
                opacity=1.0,
                lighting=lighting,
                hoverinfo="skip",
                showlegend=False,
            )

            fig.add_trace(go.Mesh3d(**mesh_kwargs))
            fig.add_trace(go.Mesh3d(
                x=coords[:, 0],
                y=coords[:, 1],
                z=coords[:, 2],
                i=tris_cls[:, 0],
                j=tris_cls[:, 2],
                k=tris_cls[:, 1],
                color=CLASS_COLORS[cls],
                flatshading=True,
                opacity=1.0,
                lighting=lighting,
                hoverinfo="skip",
                showlegend=False,
            ))

            fig.add_trace(go.Scatter3d(
                x=centroids[:, 0],
                y=centroids[:, 1],
                z=centroids[:, 2],
                mode="markers",
                marker=dict(size=4, color=CLASS_COLORS[cls], opacity=0.20),
                text=texts_cls,
                hovertemplate="%{text}<extra></extra>",
                name=f"{CLASS_LABELS[cls]} ({counts[cls]})",
                showlegend=True,
            ))

        fig.add_trace(_base_tri_edge_trace(coords, local_tris, color="rgba(25,25,25,0.55)", width=2))

        fig.update_layout(
            title=f"Base triangles classified by effective edge treatment [{base_prefix}]",
            width=1180,
            height=900,
            scene=dict(
                aspectmode="data",
                xaxis=dict(visible=False, showbackground=False),
                yaxis=dict(visible=False, showbackground=False),
                zaxis=dict(visible=False, showbackground=False),
                camera=dict(projection=dict(type="orthographic")),
            ),
            margin=dict(l=10, r=10, b=10, t=60),
            legend=dict(itemsizing="constant"),
        )
        fig.show()


def get_processed_scaffold_nodes(base_data_local):
    step1 = base_data_local["step1"]
    node_tags_local = np.asarray(step1["node_tags"], dtype=int)

    if "step1b" in base_data_local and "nodes_3d_precise" in base_data_local["step1b"]:
        coords_local = np.asarray(base_data_local["step1b"]["nodes_3d_precise"], dtype=float)
        source_label_local = "Step 1b processed scaffold nodes"
    else:
        coords_local = np.asarray(step1["nodes_3d"], dtype=float)
        source_label_local = "Raw Step 1 scaffold nodes"

    sort_idx = np.lexsort((
        node_tags_local,
        coords_local[:, 1],
        coords_local[:, 0],
        -coords_local[:, 2],
    ))

    processed_scaffold_nodes_sorted = np.asarray(coords_local[sort_idx], dtype=float)
    node_tags_sorted = np.asarray(node_tags_local[sort_idx], dtype=int)

    return {
        "node_tags_sorted": node_tags_sorted,
        "processed_scaffold_nodes_sorted": processed_scaffold_nodes_sorted,
        "source_label": source_label_local,
    }


def print_processed_scaffold_nodes(base_data_local):
    selected_base_prefix = str(base_data_local.get("base_prefix", "base"))
    data = get_processed_scaffold_nodes(base_data_local)

    print(f"Base geometry: {selected_base_prefix}")
    print(f"Source: {data['source_label']}")
    print(f"Number of scaffold nodes: {len(data['processed_scaffold_nodes_sorted'])}")
    print("Coordinates shown as: x y z")
    print()

    for xyz in data["processed_scaffold_nodes_sorted"]:
        print(f"{xyz[0]:.16e} {xyz[1]:.16e} {xyz[2]:.16e}")
