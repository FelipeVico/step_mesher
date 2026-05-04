from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from IPython.display import display


def fit_loglog_slope(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if len(x) < 2:
        return np.nan
    a, _ = np.polyfit(np.log(x), np.log(y), 1)
    return float(a)


def make_log_cell_values(values, pad_decades=1.0):
    vals = np.asarray(values, dtype=float)
    finite_pos = vals[np.isfinite(vals) & (vals > 0)]

    if finite_pos.size == 0:
        floor_val = 1e-16
        safe_vals = np.full(vals.shape, floor_val, dtype=float)
        log_vals = np.log10(safe_vals)
        cmin = -16.0
        cmax = -15.0
        return safe_vals, log_vals, cmin, cmax

    floor_exp = np.floor(np.log10(finite_pos.min())) - pad_decades
    floor_val = 10.0 ** floor_exp
    safe_vals = np.where(np.isfinite(vals) & (vals > 0), vals, floor_val)
    log_vals = np.log10(safe_vals)

    cmin = float(np.floor(log_vals.min()))
    cmax = float(np.ceil(log_vals.max()))
    if not np.isfinite(cmin):
        cmin = float(np.floor(np.log10(floor_val)))
    if not np.isfinite(cmax):
        cmax = cmin + 1.0
    if cmax <= cmin:
        cmax = cmin + 1.0

    return safe_vals, log_vals, cmin, cmax


def make_log_tick_labels(cmin, cmax, max_ticks=8):
    imin = int(np.floor(cmin))
    imax = int(np.ceil(cmax))
    exponents = np.arange(imin, imax + 1, dtype=float)

    if len(exponents) > max_ticks:
        exponents = np.linspace(cmin, cmax, max_ticks)

    ticktext = []
    for e in exponents:
        if abs(e - round(e)) < 1e-10:
            ticktext.append(f"1e{int(round(e))}")
        else:
            ticktext.append(f"1e{e:.1f}")
    return exponents, ticktext


def build_triangle_edge_trace(coords, local_tris, color="rgba(20,20,20,0.55)", width=2):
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


def make_study_plots(
    study_results,
    save_study_csv=True,
    study_csv_name="convergence_results_v13.csv",
    step_file="study",
    per_face_occ_areas=None,
    study_base_data=None,
):
    per_face_occ_areas = per_face_occ_areas or {}
    study_base_data = study_base_data or {}

    if len(study_results) == 0:
        raise RuntimeError("study_results is empty. Run the convergence study first.")

    step_stem = Path(step_file).stem
    fig_dir = Path("figures_pdf")
    fig_dir.mkdir(parents=True, exist_ok=True)

    mpl.rcdefaults()
    mpl.rcParams.update({
        "figure.figsize": (7.0, 5.0),
        "figure.dpi": 140,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "lines.linewidth": 1.8,
        "lines.markersize": 5.5,
        "font.family": "serif",
        "mathtext.fontset": "cm",
    })

    def save_pdf(fig, suffix):
        out = fig_dir / f"{step_stem}__{suffix}.pdf"
        fig.savefig(out, format="pdf")
        print(f"Saved: {out}")
        return out

    def styled_loglog(ax, x, y, label):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        mask = (x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)
        if np.any(mask):
            ax.loglog(x[mask], y[mask], marker="o", label=label)
        ax.grid(True, which="both", alpha=0.25)

    df_study = pd.DataFrame(study_results)
    df_study = df_study.sort_values(["GLOBAL_ORDER", "h_max"], ascending=[True, False]).reset_index(drop=True)
    display(df_study)

    if save_study_csv:
        csv_cols = [c for c in df_study.columns if c not in ("per_face_areas", "per_coarse_triangle_areas")]
        df_study[csv_cols].to_csv(study_csv_name, index=False)
        print(f"Saved: {study_csv_name}")

    ref_order = int(df_study["GLOBAL_ORDER"].max())
    ref_row = df_study[df_study["GLOBAL_ORDER"] == ref_order].sort_values("h_max", ascending=True).iloc[0]
    area_ref_global = float(ref_row["numerical_area"])
    if area_ref_global != 0.0:
        df_study["area_err_to_ref_global"] = (
            np.abs(df_study["numerical_area"] - area_ref_global) / abs(area_ref_global)
        )
    else:
        df_study["area_err_to_ref_global"] = np.nan

    plot_specs = [
        ("flux_inside_err_orientation_free", "h_max", r"$h_{\max}$", "Inside flux error", "flux_inside_vs_hmax"),
        ("flux_outside_abs", "h_max", r"$h_{\max}$", r"$|\Phi_{\mathrm{out}}|$", "flux_outside_vs_hmax"),
        ("rel_error", "h_max", r"$h_{\max}$", "Relative area error", "area_rel_occ_vs_hmax"),
        ("rel_error", "n_tri", "Number of sampled triangles", "Relative area error", "area_rel_occ_vs_ntri"),
        ("area_err_to_ref_global", "h_max", r"$h_{\max}$", r"$|A_h - A_{\mathrm{ref,global}}| / |A_{\mathrm{ref,global}}|$", "area_consistency_global_vs_hmax"),
        ("flux_inside_err_orientation_free", "n_tri", "Number of sampled triangles", "Inside flux error", "flux_inside_vs_ntri"),
        ("abs_error", "h_max", r"$h_{\max}$", "Absolute area error", "area_abs_occ_vs_hmax"),
        ("proj_max", "h_max", r"$h_{\max}$", "Maximum Step-4 projection distance", "proj_max_vs_hmax"),
    ]

    for ycol, xcol, xlabel, ylabel, suffix in plot_specs:
        fig, ax = plt.subplots()
        for p in sorted(df_study["GLOBAL_ORDER"].unique()):
            sub = df_study[df_study["GLOBAL_ORDER"] == p].sort_values(xcol)
            styled_loglog(ax, sub[xcol], sub[ycol], rf"$p={int(p)}$")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.legend()
        save_pdf(fig, suffix)
        plt.show()

    print("\nEmpirical slopes (vs h_max):")
    for p in sorted(df_study["GLOBAL_ORDER"].unique()):
        sub = df_study[df_study["GLOBAL_ORDER"] == p].sort_values("h_max")
        print(
            f"p={int(p)}: "
            f"flux_in ~ h_max^{fit_loglog_slope(sub['h_max'], sub['flux_inside_err_orientation_free']):.3f}, "
            f"flux_out ~ h_max^{fit_loglog_slope(sub['h_max'], sub['flux_outside_abs']):.3f}, "
            f"area_OCC ~ h_max^{fit_loglog_slope(sub['h_max'], sub['rel_error']):.3f}, "
            f"area_consistency_global ~ h_max^{fit_loglog_slope(sub['h_max'], sub['area_err_to_ref_global']):.3f}, "
            f"proj_max ~ h_max^{fit_loglog_slope(sub['h_max'], sub['proj_max']):.3f}"
        )

    print("\n" + "=" * 70)
    print("PER-FACE AREA CONVERGENCE ANALYSIS")
    print("=" * 70)

    per_face_records = []
    for _, row in df_study.iterrows():
        pfa = row.get("per_face_areas", {})
        if isinstance(pfa, dict):
            for ftag, farea in pfa.items():
                per_face_records.append({
                    "GLOBAL_ORDER": int(row["GLOBAL_ORDER"]),
                    "MESH_FRACTION": float(row["MESH_FRACTION"]),
                    "REFINEMENT_LEVEL": int(row["REFINEMENT_LEVEL"]),
                    "h_max": float(row["h_max"]),
                    "n_tri": int(row["n_tri"]),
                    "face_tag": int(ftag),
                    "spectral_area": float(farea),
                })

    if len(per_face_records) > 0:
        df_pf = pd.DataFrame(per_face_records)
        all_face_tags = sorted(df_pf["face_tag"].unique())
        gmsh_to_occ = {int(ftag): int(ftag) - 1 for ftag in all_face_tags}

        per_face_occ = dict(per_face_occ_areas)

        ref_order_pf = int(df_pf["GLOBAL_ORDER"].max())
        ref_subset = df_pf[df_pf["GLOBAL_ORDER"] == ref_order_pf].copy()
        per_face_ref = {}
        for ftag in all_face_tags:
            sub = ref_subset[ref_subset["face_tag"] == ftag].sort_values("h_max", ascending=True)
            if len(sub) > 0:
                per_face_ref[int(ftag)] = float(sub.iloc[0]["spectral_area"])

        df_pf["self_consistency_err"] = np.nan
        df_pf["occ_abs_err"] = np.nan
        df_pf["occ_rel_err"] = np.nan

        for i, row in df_pf.iterrows():
            ftag = int(row["face_tag"])
            sa = float(row["spectral_area"])
            ref_a = per_face_ref.get(ftag, np.nan)
            if np.isfinite(ref_a):
                df_pf.at[i, "self_consistency_err"] = abs(sa - ref_a)
            occ_idx = gmsh_to_occ.get(ftag, ftag - 1)
            occ_a = per_face_occ.get(occ_idx, np.nan)
            if np.isfinite(occ_a) and occ_a > 0:
                df_pf.at[i, "occ_abs_err"] = abs(sa - occ_a)
                df_pf.at[i, "occ_rel_err"] = abs(sa - occ_a) / occ_a

        ncols = min(3, len(all_face_tags))
        nrows = (len(all_face_tags) + ncols - 1) // ncols

        fig_sc, axes_sc = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows), squeeze=False)
        for idx_f, ftag in enumerate(all_face_tags):
            ax = axes_sc[idx_f // ncols, idx_f % ncols]
            sub_face = df_pf[df_pf["face_tag"] == ftag]
            for p in sorted(sub_face["GLOBAL_ORDER"].unique()):
                sp = sub_face[sub_face["GLOBAL_ORDER"] == p].sort_values("h_max")
                vals = sp["self_consistency_err"].values
                hh = sp["h_max"].values
                valid = np.isfinite(vals) & (vals > 0) & np.isfinite(hh) & (hh > 0)
                if np.any(valid):
                    ax.loglog(hh[valid], vals[valid], marker="o", label=rf"$p={int(p)}$")
            ax.set_xlabel(r"$h_{\max}$")
            ax.set_ylabel(r"$|A_{\mathrm{face}} - A_{\mathrm{face,ref}}|$")
            ax.set_title(f"Face {ftag} (OCC idx {gmsh_to_occ.get(ftag, ftag - 1)})", fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(True, which="both", alpha=0.25)
        for idx_f in range(len(all_face_tags), nrows * ncols):
            axes_sc[idx_f // ncols, idx_f % ncols].set_visible(False)
        fig_sc.suptitle("Per-face area self-consistency convergence", fontsize=14, y=1.01)
        fig_sc.tight_layout()
        save_pdf(fig_sc, "perface_self_consistency_vs_hmax")
        plt.show()

        if len(per_face_occ) > 0:
            fig_occ, axes_occ = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows), squeeze=False)
            for idx_f, ftag in enumerate(all_face_tags):
                ax = axes_occ[idx_f // ncols, idx_f % ncols]
                sub_face = df_pf[df_pf["face_tag"] == ftag]
                for p in sorted(sub_face["GLOBAL_ORDER"].unique()):
                    sp = sub_face[sub_face["GLOBAL_ORDER"] == p].sort_values("h_max")
                    vals = sp["occ_rel_err"].values
                    hh = sp["h_max"].values
                    valid = np.isfinite(vals) & (vals > 0) & np.isfinite(hh) & (hh > 0)
                    if np.any(valid):
                        ax.loglog(hh[valid], vals[valid], marker="o", label=rf"$p={int(p)}$")
                ax.set_xlabel(r"$h_{\max}$")
                ax.set_ylabel(r"Relative area error vs OCC")
                ax.set_title(f"Face {ftag} (OCC idx {gmsh_to_occ.get(ftag, ftag - 1)})", fontsize=10)
                ax.legend(fontsize=8)
                ax.grid(True, which="both", alpha=0.25)
            for idx_f in range(len(all_face_tags), nrows * ncols):
                axes_occ[idx_f // ncols, idx_f % ncols].set_visible(False)
            fig_occ.suptitle("Per-face area error vs OCC reference", fontsize=14, y=1.01)
            fig_occ.tight_layout()
            save_pdf(fig_occ, "perface_occ_error_vs_hmax")
            plt.show()

        fig_p, axes_p = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows), squeeze=False)
        for idx_f, ftag in enumerate(all_face_tags):
            ax = axes_p[idx_f // ncols, idx_f % ncols]
            sub_face = df_pf[df_pf["face_tag"] == ftag]
            for rl in sorted(sub_face["REFINEMENT_LEVEL"].unique()):
                sp = sub_face[sub_face["REFINEMENT_LEVEL"] == rl].sort_values("GLOBAL_ORDER")
                vals = sp["self_consistency_err"].values
                pp = sp["GLOBAL_ORDER"].values
                valid = np.isfinite(vals) & (vals > 0) & np.isfinite(pp)
                if np.any(valid):
                    ax.semilogy(pp[valid], vals[valid], marker="o", label=f"rl={int(rl)}")
            ax.set_xlabel(r"Polynomial order $p$")
            ax.set_ylabel(r"$|A_{\mathrm{face}} - A_{\mathrm{face,ref}}|$")
            ax.set_title(f"Face {ftag} (OCC idx {gmsh_to_occ.get(ftag, ftag - 1)})", fontsize=10)
            ax.legend(fontsize=7, ncol=2)
            ax.grid(True, which="both", alpha=0.25)
        for idx_f in range(len(all_face_tags), nrows * ncols):
            axes_p[idx_f // ncols, idx_f % ncols].set_visible(False)
        fig_p.suptitle("Per-face area self-consistency vs polynomial order", fontsize=14, y=1.01)
        fig_p.tight_layout()
        save_pdf(fig_p, "perface_self_consistency_vs_p")
        plt.show()

        if len(per_face_occ) > 0:
            fig_p2, axes_p2 = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.5 * nrows), squeeze=False)
            for idx_f, ftag in enumerate(all_face_tags):
                ax = axes_p2[idx_f // ncols, idx_f % ncols]
                sub_face = df_pf[df_pf["face_tag"] == ftag]
                for rl in sorted(sub_face["REFINEMENT_LEVEL"].unique()):
                    sp = sub_face[sub_face["REFINEMENT_LEVEL"] == rl].sort_values("GLOBAL_ORDER")
                    vals = sp["occ_rel_err"].values
                    pp = sp["GLOBAL_ORDER"].values
                    valid = np.isfinite(vals) & (vals > 0) & np.isfinite(pp)
                    if np.any(valid):
                        ax.semilogy(pp[valid], vals[valid], marker="o", label=f"rl={int(rl)}")
                ax.set_xlabel(r"Polynomial order $p$")
                ax.set_ylabel(r"Relative area error vs OCC")
                ax.set_title(f"Face {ftag} (OCC idx {gmsh_to_occ.get(ftag, ftag - 1)})", fontsize=10)
                ax.legend(fontsize=7, ncol=2)
                ax.grid(True, which="both", alpha=0.25)
            for idx_f in range(len(all_face_tags), nrows * ncols):
                axes_p2[idx_f // ncols, idx_f % ncols].set_visible(False)
            fig_p2.suptitle("Per-face area error vs OCC reference (vs polynomial order)", fontsize=14, y=1.01)
            fig_p2.tight_layout()
            save_pdf(fig_p2, "perface_occ_error_vs_p")
            plt.show()

    coarse_records = []
    for _, row in df_study.iterrows():
        pca = row.get("per_coarse_triangle_areas", {})
        if isinstance(pca, dict):
            for tri_idx, area_val in pca.items():
                coarse_records.append({
                    "base_prefix": row["base_prefix"],
                    "GLOBAL_ORDER": int(row["GLOBAL_ORDER"]),
                    "MESH_FRACTION": float(row["MESH_FRACTION"]),
                    "REFINEMENT_LEVEL": int(row["REFINEMENT_LEVEL"]),
                    "h_max": float(row["h_max"]),
                    "coarse_tri_idx": int(tri_idx),
                    "spectral_area": float(area_val),
                })

    if len(coarse_records) > 0:
        df_ct = pd.DataFrame(coarse_records)
        highest_p = int(df_ct["GLOBAL_ORDER"].max())
        df_ct = df_ct[df_ct["GLOBAL_ORDER"] == highest_p].copy()

        for base_prefix, sub_base in df_ct.groupby("base_prefix"):
            ref_rows = (
                sub_base.sort_values("h_max", ascending=True)
                .groupby("coarse_tri_idx", as_index=False)
                .first()
                .rename(columns={"spectral_area": "spectral_area_ref", "h_max": "h_ref"})
            )

            sub = sub_base.merge(
                ref_rows[["coarse_tri_idx", "spectral_area_ref", "h_ref"]],
                on="coarse_tri_idx",
                how="left",
            )
            sub["self_consistency_err"] = np.abs(sub["spectral_area"] - sub["spectral_area_ref"])

            sub_nonref = sub[sub["h_max"] > sub["h_ref"] * (1.0 + 1e-14)].copy()
            if len(sub_nonref) == 0:
                continue

            best_err = sub_nonref.groupby("coarse_tri_idx", as_index=False)["self_consistency_err"].min()
            base_data = study_base_data.get(base_prefix)
            if base_data is None:
                continue

            tri_nodes = base_data["step1"]["tri_nodes"]
            node_tags = base_data["step1"]["node_tags"]

            if "step1b" in base_data and "nodes_3d_precise" in base_data["step1b"]:
                nodes_geom = base_data["step1b"]["nodes_3d_precise"]
            else:
                nodes_geom = base_data["step1"]["nodes_xyz"]

            tag_to_idx = {int(t): i for i, t in enumerate(node_tags)}

            unique_tags = np.unique(tri_nodes.ravel())
            local_map = {int(t): i for i, t in enumerate(unique_tags)}
            coords = np.array([nodes_geom[tag_to_idx[int(t)]] for t in unique_tags], dtype=float)
            local_tris = np.array([[local_map[int(t)] for t in tri] for tri in tri_nodes], dtype=int)

            raw_error = np.full(len(tri_nodes), np.nan, dtype=float)
            best_lookup = {int(r["coarse_tri_idx"]): float(r["self_consistency_err"]) for _, r in best_err.iterrows()}
            for i in range(len(tri_nodes)):
                raw_error[i] = best_lookup.get(int(i), np.nan)

            safe_error, log_error, cmin, cmax = make_log_cell_values(raw_error, pad_decades=1.0)
            tickvals, ticktext = make_log_tick_labels(cmin, cmax, max_ticks=8)

            edge_trace = build_triangle_edge_trace(coords, local_tris, color="rgba(25,25,25,0.50)", width=2)

            lighting = dict(
                ambient=0.88,
                diffuse=0.30,
                specular=0.03,
                roughness=0.95,
                fresnel=0.02,
            )

            mesh_kwargs = dict(
                x=coords[:, 0],
                y=coords[:, 1],
                z=coords[:, 2],
                intensity=log_error,
                intensitymode="cell",
                cmin=cmin,
                cmax=cmax,
                colorscale="Turbo",
                flatshading=True,
                opacity=1.0,
                lighting=lighting,
                hoverinfo="skip",
            )

            fig = go.Figure()
            fig.add_trace(go.Mesh3d(
                i=local_tris[:, 0],
                j=local_tris[:, 1],
                k=local_tris[:, 2],
                colorbar=dict(
                    title="min self-consistency err",
                    tickvals=tickvals,
                    ticktext=ticktext,
                    len=0.78,
                ),
                showscale=True,
                **mesh_kwargs,
            ))
            fig.add_trace(go.Mesh3d(
                i=local_tris[:, 0],
                j=local_tris[:, 2],
                k=local_tris[:, 1],
                showscale=False,
                **mesh_kwargs,
            ))
            fig.add_trace(edge_trace)

            centroids = coords[local_tris].mean(axis=1)
            hover_text = [
                f"coarse tri {i}<br>min err = {safe_error[i]:.3e}"
                for i in range(len(local_tris))
            ]
            fig.add_trace(go.Scatter3d(
                x=centroids[:, 0],
                y=centroids[:, 1],
                z=centroids[:, 2],
                mode="markers",
                marker=dict(
                    size=3,
                    color=log_error,
                    cmin=cmin,
                    cmax=cmax,
                    colorscale="Turbo",
                    opacity=0.18,
                ),
                text=hover_text,
                hovertemplate="%{text}<extra></extra>",
                showlegend=False,
            ))

            fig.update_layout(
                title=f"Coarse-triangle best self-consistency error at highest order [{base_prefix}]",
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
            )
            fig.show()

    return df_study
