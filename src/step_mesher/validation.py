from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import modepy as mp

from .config import WORKDIR_DEFAULT

WORKDIR = WORKDIR_DEFAULT


# --- STEP 5: SPECTRAL AREA INTEGRATION + VALIDATION ---

def run_step5_and_validate(global_order, prefix, exact_cad_area, make_plot=False, workdir=WORKDIR):
    print(f"--- STEP 5: SPECTRAL INTEGRATION + VALIDATION [{prefix}] ---")

    exact_npz_path = workdir / f"{prefix}_exact_vr.npz"
    out_txt_path = workdir / f"{prefix}_integration.txt"

    if not exact_npz_path.exists():
        raise FileNotFoundError("Missing data from Step 4.")

    exact_data = np.load(exact_npz_path, allow_pickle=False)
    tri_face_tags = np.asarray(exact_data["tri_face_tags"], dtype=int)
    parent_coarse_tri = np.asarray(exact_data["parent_coarse_tri"], dtype=int) if "parent_coarse_tri" in exact_data else np.arange(len(tri_face_tags), dtype=int)

    exact_x = exact_data["exact_x"]
    exact_y = exact_data["exact_y"]
    exact_z = exact_data["exact_z"]

    vr_order = int(global_order)
    vr_quad = mp.VioreanuRokhlinSimplexQuadrature(vr_order, 2)
    w_ref = np.asarray(vr_quad.weights, dtype=float)
    tri_shape = mp.Simplex(2)
    tri_space = mp.PN(tri_shape.dim, vr_order)
    tri_basis = mp.orthonormal_basis_for_space(tri_space, tri_shape)
    Dr, Ds = mp.diff_matrices(tri_basis, vr_quad.nodes)

    num_triangles = len(tri_face_tags)
    total_nodes = len(exact_x)
    if total_nodes % num_triangles != 0:
        raise RuntimeError(
            f"Total projected nodes ({total_nodes}) is not divisible by number of triangles ({num_triangles})."
        )

    nodes_per_tri = total_nodes // num_triangles
    if nodes_per_tri != len(w_ref):
        raise ValueError(
            f"Inconsistent nodes_per_tri={nodes_per_tri} but quadrature has {len(w_ref)} nodes."
        )

    X = exact_x.reshape(num_triangles, nodes_per_tri)
    Y = exact_y.reshape(num_triangles, nodes_per_tri)
    Z = exact_z.reshape(num_triangles, nodes_per_tri)

    # Differentiate the projected 3D coordinates directly.
    # This avoids UV-parameterization singularities on surfaces such as spheres at the poles.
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
    print("  [using direct 3D differentiation of projected nodes]")

    J_safe = np.where(J > 1e-30, J, 1.0)
    Nx_norm = Nx / J_safe
    Ny_norm = Ny / J_safe
    Nz_norm = Nz / J_safe

    W = J * w_ref[None, :]
    numerical_area = float(np.sum(W))
    W_per_tri = np.sum(W, axis=1)

    per_face_areas = {}
    for ftag in np.unique(tri_face_tags):
        mask = (tri_face_tags == int(ftag))
        per_face_areas[int(ftag)] = float(np.sum(W_per_tri[mask]))

    per_coarse_triangle_areas = {}
    for coarse_idx in np.unique(parent_coarse_tri):
        mask = (parent_coarse_tri == int(coarse_idx))
        per_coarse_triangle_areas[int(coarse_idx)] = float(np.sum(W_per_tri[mask]))

    cad_area = float(exact_cad_area)
    abs_error = float(abs(numerical_area - cad_area))
    rel_error = float(abs_error / cad_area) if cad_area != 0.0 else np.nan

    with open(out_txt_path, "w") as f:
        f.write("SURFACE INTEGRATION SUMMARY\n")
        f.write("=" * 50 + "\n")
        f.write(f"GLOBAL_ORDER        : {global_order}\n")
        f.write(f"num_triangles       : {num_triangles}\n")
        f.write(f"nodes_per_triangle  : {nodes_per_tri}\n")
        f.write(f"total_nodes         : {total_nodes}\n")
        f.write(f"exact_cad_area      : {cad_area:.16e}\n")
        f.write(f"numerical_area      : {numerical_area:.16e}\n")
        f.write(f"absolute_error      : {abs_error:.16e}\n")
        f.write(f"relative_error      : {rel_error:.16e}\n")

    print("\n" + "=" * 50)
    print("          SURFACE AREA VALIDATION RESULTS          ")
    print("=" * 50)
    print(f"Exact OpenCASCADE Area:    {cad_area:.12e}")
    print(f"Spectral Quadrature Area:  {numerical_area:.12e}")
    print("-" * 50)
    print(f"Absolute Error:            {abs_error:.6e}")
    print(f"Relative Error:            {rel_error:.6e} ({100.0 * rel_error:.6f} %)")
    print("-" * 50)
    print("Per-face spectral areas:")
    for ftag in sorted(per_face_areas):
        print(f"  face {ftag}: {per_face_areas[ftag]:.12e}")
    print("=" * 50)

    if make_plot:
        node_face_tags = np.repeat(tri_face_tags, nodes_per_tri)
        fig = go.Figure()
        normal_norm = np.linalg.norm(
            np.vstack([Nx_norm.flatten(), Ny_norm.flatten(), Nz_norm.flatten()]).T,
            axis=1,
        )
        for face_tag in np.unique(node_face_tags):
            mask = (node_face_tags == face_tag)
            fig.add_trace(go.Scatter3d(
                x=exact_x[mask],
                y=exact_y[mask],
                z=exact_z[mask],
                mode="markers",
                marker=dict(size=3, color=normal_norm[mask], colorscale="Viridis", showscale=False),
                name=f"Surface {int(face_tag)}",
            ))
        fig.update_layout(
            title=f"Step 5 projected quadrature nodes [{prefix}]",
            scene=dict(aspectmode="data"),
            width=1000,
            height=800,
        )
        fig.show()

    return {
        "integration_txt": out_txt_path,
        "numerical_area": numerical_area,
        "cad_area": cad_area,
        "abs_error": abs_error,
        "rel_error": rel_error,
        "n_high_order_points_total": total_nodes,
        "nodes_per_tri": nodes_per_tri,
        "per_face_areas": per_face_areas,
        "per_coarse_triangle_areas": per_coarse_triangle_areas,
    }




# --- FLUX / GAUSS-LAW VALIDATION ---

def run_flux_validation(global_order, prefix, point_inside, point_outside, make_plot=False, workdir=WORKDIR):
    print(f"--- FLUX VALIDATION [{prefix}] ---")

    exact_npz_path = workdir / f"{prefix}_exact_vr.npz"
    if not exact_npz_path.exists():
        raise FileNotFoundError("Missing data from Step 4.")

    exact_data = np.load(exact_npz_path, allow_pickle=False)
    tri_face_tags = np.asarray(exact_data["tri_face_tags"], dtype=int)
    exact_x = exact_data["exact_x"]
    exact_y = exact_data["exact_y"]
    exact_z = exact_data["exact_z"]

    vr_order = int(global_order)
    vr_quad = mp.VioreanuRokhlinSimplexQuadrature(vr_order, 2)
    w_ref = np.asarray(vr_quad.weights, dtype=float)
    tri_shape = mp.Simplex(2)
    tri_space = mp.PN(tri_shape.dim, vr_order)
    tri_basis = mp.orthonormal_basis_for_space(tri_space, tri_shape)
    Dr, Ds = mp.diff_matrices(tri_basis, vr_quad.nodes)

    num_triangles = len(tri_face_tags)
    total_nodes = len(exact_x)
    if total_nodes % num_triangles != 0:
        raise RuntimeError(
            f"Total projected nodes ({total_nodes}) is not divisible by number of triangles ({num_triangles})."
        )

    nodes_per_tri = total_nodes // num_triangles
    if nodes_per_tri != len(w_ref):
        raise ValueError(
            f"Inconsistent nodes_per_tri={nodes_per_tri} but quadrature has {len(w_ref)} nodes."
        )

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
    print("  [using direct 3D differentiation of projected nodes]")

    J_safe = np.where(J > 1e-30, J, 1.0)
    nx = Nx / J_safe
    ny = Ny / J_safe
    nz = Nz / J_safe
    W = J * w_ref[None, :]

    x = X.ravel(); y = Y.ravel(); z = Z.ravel()
    nx_f = nx.ravel(); ny_f = ny.ravel(); nz_f = nz.ravel()
    w_f = W.ravel()

    pin = np.asarray(point_inside, dtype=float).reshape(3)
    pout = np.asarray(point_outside, dtype=float).reshape(3)

    def compute_flux_at_point(x0):
        rx = x - x0[0]; ry = y - x0[1]; rz = z - x0[2]
        r2 = rx**2 + ry**2 + rz**2
        r = np.sqrt(r2)
        r3 = np.maximum(r2 * r, 1e-300)
        Fx = rx / r3
        Fy = ry / r3
        Fz = rz / r3
        return float(np.sum((Fx * nx_f + Fy * ny_f + Fz * nz_f) * w_f))

    flux_inside = compute_flux_at_point(pin)
    flux_outside = compute_flux_at_point(pout)
    target = 4.0 * np.pi
    flux_inside_err_signed = abs(flux_inside - target)
    flux_inside_err_orientation_free = min(abs(flux_inside - target), abs(flux_inside + target))
    flux_outside_abs = abs(flux_outside)
    orientation_sign_guess = np.sign(flux_inside) if abs(flux_inside) > 1e-14 else 0.0

    print(f"Flux inside                  = {flux_inside:.12e}")
    print(f"Flux outside                 = {flux_outside:.12e}")
    print(f"|phi_in - 4pi|               = {flux_inside_err_signed:.6e}")
    print(f"orientation-free inside err  = {flux_inside_err_orientation_free:.6e}")
    print(f"|phi_out|                    = {flux_outside_abs:.6e}")
    print(f"orientation_sign_guess       = {orientation_sign_guess:+.0f}")

    if make_plot:
        fig = go.Figure()
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z,
            mode="markers",
            marker=dict(size=2, color=w_f, colorscale="Viridis", showscale=False),
            name="Quadrature nodes",
        ))
        fig.add_trace(go.Scatter3d(
            x=[pin[0]], y=[pin[1]], z=[pin[2]],
            mode="markers",
            marker=dict(size=8, color="red"),
            name="Inside point",
        ))
        fig.add_trace(go.Scatter3d(
            x=[pout[0]], y=[pout[1]], z=[pout[2]],
            mode="markers",
            marker=dict(size=8, color="blue"),
            name="Outside point",
        ))
        fig.update_layout(
            title=f"Flux validation points [{prefix}]",
            scene=dict(aspectmode="data"),
            width=1000,
            height=800,
        )
        fig.show()

    return {
        "flux_inside": float(flux_inside),
        "flux_outside": float(flux_outside),
        "flux_inside_err_signed": float(flux_inside_err_signed),
        "flux_inside_err_orientation_free": float(flux_inside_err_orientation_free),
        "flux_outside_abs": float(flux_outside_abs),
        "orientation_sign_guess": float(orientation_sign_guess),
    }


