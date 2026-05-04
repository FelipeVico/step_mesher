from pathlib import Path

import numpy as np
import modepy as mp


def compute_surface_xyzw_from_exact_npz(global_order, exact_npz_path):
    exact_npz_path = Path(exact_npz_path)
    if not exact_npz_path.exists():
        raise FileNotFoundError(f"Missing projected VR data: {exact_npz_path}")

    exact_data = np.load(exact_npz_path, allow_pickle=False)
    tri_face_tags = np.asarray(exact_data["tri_face_tags"], dtype=int)
    exact_x = np.asarray(exact_data["exact_x"], dtype=float)
    exact_y = np.asarray(exact_data["exact_y"], dtype=float)
    exact_z = np.asarray(exact_data["exact_z"], dtype=float)

    num_triangles = len(tri_face_tags)
    total_nodes = len(exact_x)
    if num_triangles <= 0:
        raise RuntimeError(f"No triangles found in {exact_npz_path}")
    if total_nodes % num_triangles != 0:
        raise RuntimeError(
            f"Total projected nodes ({total_nodes}) is not divisible by number of triangles ({num_triangles})."
        )

    vr_order = int(global_order)
    vr_quad = mp.VioreanuRokhlinSimplexQuadrature(vr_order, 2)
    w_ref = np.asarray(vr_quad.weights, dtype=float)

    nodes_per_tri = total_nodes // num_triangles
    if nodes_per_tri != len(w_ref):
        raise ValueError(
            f"Inconsistent nodes_per_tri={nodes_per_tri} but quadrature has {len(w_ref)} nodes."
        )

    tri_shape = mp.Simplex(2)
    tri_space = mp.PN(tri_shape.dim, vr_order)
    tri_basis = mp.orthonormal_basis_for_space(tri_space, tri_shape)
    Dr, Ds = mp.diff_matrices(tri_basis, vr_quad.nodes)

    X = exact_x.reshape(num_triangles, nodes_per_tri)
    Y = exact_y.reshape(num_triangles, nodes_per_tri)
    Z = exact_z.reshape(num_triangles, nodes_per_tri)

    Xr = X @ Dr.T
    Xs = X @ Ds.T
    Yr = Y @ Dr.T
    Ys = Y @ Ds.T
    Zr = Z @ Dr.T
    Zs = Z @ Ds.T

    Nx = Yr * Zs - Zr * Ys
    Ny = Zr * Xs - Xr * Zs
    Nz = Xr * Ys - Yr * Xs
    J = np.sqrt(Nx**2 + Ny**2 + Nz**2)
    W = J * w_ref[None, :]

    xyzw = np.column_stack([
        exact_x,
        exact_y,
        exact_z,
        W.ravel(),
    ])

    return {
        "xyzw": xyzw,
        "weights": W.ravel(),
        "num_triangles": int(num_triangles),
        "nodes_per_tri": int(nodes_per_tri),
        "total_nodes": int(total_nodes),
    }


def export_case_surface_txt(case_result, step_file, workdir, output_dir):
    step_stem = Path(step_file).stem
    workdir = Path(workdir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prefix = str(case_result["prefix"])
    global_order = int(case_result["GLOBAL_ORDER"])
    exact_npz_path = workdir / f"{prefix}_exact_vr.npz"
    out_path = output_dir / f"{step_stem}__{prefix}_xyzw.txt"

    payload = compute_surface_xyzw_from_exact_npz(global_order, exact_npz_path)
    with open(out_path, "w") as f:
        f.write(f"{global_order},{payload['num_triangles']}\n")
        np.savetxt(f, payload["xyzw"], fmt="%.16e", delimiter=",")

    return {
        "prefix": prefix,
        "global_order": global_order,
        "mesh_fraction": float(case_result["MESH_FRACTION"]),
        "refinement_level": int(case_result["REFINEMENT_LEVEL"]),
        "step1_mesh_profile": case_result.get("step1_mesh_profile"),
        "exact_npz": exact_npz_path,
        "txt_path": out_path,
        "num_triangles": payload["num_triangles"],
        "nodes_per_tri": payload["nodes_per_tri"],
        "total_nodes": payload["total_nodes"],
    }


def export_study_surface_txts(study_results, step_file, workdir, output_dir):
    records = []
    for case_result in study_results:
        records.append(
            export_case_surface_txt(
                case_result=case_result,
                step_file=step_file,
                workdir=workdir,
                output_dir=output_dir,
            )
        )
    return records
