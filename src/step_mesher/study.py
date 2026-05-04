from .config import EDGE_GLL_ORDER_DEFAULT, STEP1_MESH_PROFILE_DEFAULT, WORKDIR_DEFAULT
from .pipeline import (
    cleanup_case_files,
    cleanup_base_files,
    make_base_prefix,
    make_case_prefix,
    run_step1_scaffold,
    run_step1b_precise_nodes,
    run_step2_curves,
    run_step3_prepare_base_triangles,
    run_step3_sample_refined,
    run_step4_projection,
)
from .validation import run_flux_validation, run_step5_and_validate

EDGE_GLL_ORDER = EDGE_GLL_ORDER_DEFAULT
WORKDIR = WORKDIR_DEFAULT


def prepare_base_geometry(
    imported_solid,
    mesh_fraction,
    edge_curve_order=EDGE_GLL_ORDER,
    make_plots=False,
    workdir=WORKDIR,
    step1_mesh_profile=STEP1_MESH_PROFILE_DEFAULT,
):
    base_prefix = make_base_prefix(mesh_fraction)
    cleanup_base_files(base_prefix, workdir=workdir)

    step1 = run_step1_scaffold(
        imported_solid=imported_solid,
        mesh_fraction=mesh_fraction,
        prefix=base_prefix,
        make_plot=make_plots,
        workdir=workdir,
        step1_mesh_profile=step1_mesh_profile,
    )

    step1b = run_step1b_precise_nodes(
        imported_solid=imported_solid,
        step1_data=step1,
        prefix=base_prefix,
        tol=1e-14,
        maxiter_edge=25,
        maxiter_vertex=30,
        workdir=workdir,
    )

    step2 = run_step2_curves(
        imported_solid=imported_solid,
        precise_nodes_data=step1b,
        prefix=base_prefix,
        curve_order=edge_curve_order,
        tol=1e-14,
        maxiter_edge=25,
        make_plot=make_plots,
        workdir=workdir,
    )

    step3_base = run_step3_prepare_base_triangles(
        prefix=base_prefix,
        edge_curve_order=edge_curve_order,
        make_plot=make_plots,
        workdir=workdir,
    )

    return {
        "base_prefix": base_prefix,
        "mesh_fraction": float(mesh_fraction),
        "step1_mesh_profile": step1["step1_mesh_profile"],
        "step1": step1,
        "step1b": step1b,
        "step2": step2,
        "step3_base": step3_base,
    }


def run_one_case(imported_solid, global_order, mesh_fraction, refinement_level,
                 exact_cad_area, point_inside, point_outside,
                 base_data=None, make_plots=False, keep_temp_files=False, workdir=WORKDIR,
                 step1_mesh_profile=STEP1_MESH_PROFILE_DEFAULT):
    if base_data is None:
        base_data = prepare_base_geometry(
            imported_solid=imported_solid,
            mesh_fraction=mesh_fraction,
            edge_curve_order=EDGE_GLL_ORDER,
            make_plots=False,
            workdir=workdir,
            step1_mesh_profile=step1_mesh_profile,
        )

    base_prefix = base_data["base_prefix"]
    case_prefix = make_case_prefix(global_order, mesh_fraction, refinement_level)
    cleanup_case_files(case_prefix, workdir=workdir)

    step3 = run_step3_sample_refined(
        global_order=global_order,
        refinement_level=refinement_level,
        base_prefix=base_prefix,
        mesh_fraction=mesh_fraction,
        case_prefix=case_prefix,
        make_plot=make_plots,
        workdir=workdir,
    )

    step4 = run_step4_projection(
        imported_solid=imported_solid,
        base_prefix=base_prefix,
        case_prefix=case_prefix,
        make_plot=make_plots,
        workdir=workdir,
    )

    step5 = run_step5_and_validate(
        global_order=global_order,
        prefix=case_prefix,
        exact_cad_area=exact_cad_area,
        make_plot=make_plots,
        workdir=workdir,
    )

    flux = run_flux_validation(
        global_order=global_order,
        prefix=case_prefix,
        point_inside=point_inside,
        point_outside=point_outside,
        make_plot=False,
        workdir=workdir,
    )

    result = {
        "GLOBAL_ORDER": int(global_order),
        "MESH_FRACTION": float(mesh_fraction),
        "REFINEMENT_LEVEL": int(refinement_level),
        "base_prefix": base_prefix,
        "prefix": case_prefix,
        "step1_mesh_profile": str(base_data.get("step1_mesh_profile", base_data["step1"].get("step1_mesh_profile", STEP1_MESH_PROFILE_DEFAULT))),
        "edge_curve_order": int(base_data["step2"]["curve_order"]),
        "mesh_size_3d": float(base_data["step1"]["mesh_size_3d"]),
        "base_n_tri": int(base_data["step1"]["mesh_metrics"]["n_tri"]),
        "base_h_max": float(base_data["step1"]["mesh_metrics"]["h_max"]),
        "base_h_mean": float(base_data["step1"]["mesh_metrics"]["h_mean"]),
        "base_h_rms": float(base_data["step1"]["mesh_metrics"]["h_rms"]),
        "base_flat_area_sum": float(base_data["step1"]["mesh_metrics"]["flat_area_sum"]),
        "n_tri": int(step3["mesh_metrics"]["n_tri"]),
        "h_max": float(step3["mesh_metrics"]["h_max"]),
        "h_mean": float(step3["mesh_metrics"]["h_mean"]),
        "h_rms": float(step3["mesh_metrics"]["h_rms"]),
        "base_triangle_area_sum": float(step3["mesh_metrics"]["area_sum"]),
        "step1b_n_face_nodes": int(base_data["step1b"]["counts"]["n_face_nodes"]),
        "step1b_n_edge_nodes": int(base_data["step1b"]["counts"]["n_edge_nodes"]),
        "step1b_n_edge_newton": int(base_data["step1b"]["counts"].get("n_edge_newton", 0)),
        "step1b_n_edge_single_surface_skip": int(base_data["step1b"]["counts"].get("n_edge_single_surface_skip", 0)),
        "step1b_n_edge_rank_reject": int(base_data["step1b"]["counts"].get("n_edge_rank_reject", 0)),
        "step1b_n_vertex_nodes": int(base_data["step1b"]["counts"]["n_vertex_nodes"]),
        "step1b_n_fallback": int(base_data["step1b"]["counts"]["n_fallback"]),
        "step1b_max_residual": float(base_data["step1b"]["counts"]["max_residual"]),
        "step1b_mean_residual": float(base_data["step1b"]["counts"]["mean_residual"]),
        "n_newton_success": int(base_data["step2"]["n_newton_success"]),
        "n_curve_projection_success": int(base_data["step2"].get("n_curve_projection_success", 0)),
        "n_fallback_points": int(base_data["step2"]["n_fallback_points"]),
        "n_fallback_segments": int(base_data["step2"]["n_fallback_segments"]),
        "proj_max": float(step4["proj_max"]),
        "proj_mean": float(step4["proj_mean"]),
        "nodes_per_tri": int(step5["nodes_per_tri"]),
        "n_high_order_points_total": int(step5["n_high_order_points_total"]),
        "numerical_area": float(step5["numerical_area"]),
        "cad_area": float(step5["cad_area"]),
        "abs_error": float(step5["abs_error"]),
        "rel_error": float(step5["rel_error"]),
        "per_face_areas": step5.get("per_face_areas", {}),
        "per_coarse_triangle_areas": step5.get("per_coarse_triangle_areas", {}),
        "flux_inside": float(flux["flux_inside"]),
        "flux_outside": float(flux["flux_outside"]),
        "flux_inside_err_signed": float(flux["flux_inside_err_signed"]),
        "flux_inside_err_orientation_free": float(flux["flux_inside_err_orientation_free"]),
        "flux_outside_abs": float(flux["flux_outside_abs"]),
        "orientation_sign_guess": float(flux["orientation_sign_guess"]),
    }

    if not keep_temp_files:
        cleanup_case_files(case_prefix, workdir=workdir)

    return result


def run_convergence_study(
    imported_solid,
    exact_cad_area,
    point_inside,
    point_outside,
    study_orders,
    study_mesh_fractions,
    study_refinement_levels,
    edge_gll_order=EDGE_GLL_ORDER,
    make_plots=False,
    keep_temp_files=False,
    workdir=WORKDIR,
    step1_mesh_profile=STEP1_MESH_PROFILE_DEFAULT,
):
    study_results = []
    study_failures = []
    study_base_data = {}

    for mf in study_mesh_fractions:
        print("\n" + "=" * 70)
        print(f"Preparing base geometry once for MESH_FRACTION={mf}")
        print(f"Step 1 Gmsh profile: {step1_mesh_profile}")
        print("=" * 70)

        try:
            base_data = prepare_base_geometry(
                imported_solid=imported_solid,
                mesh_fraction=mf,
                edge_curve_order=edge_gll_order,
                make_plots=False,
                workdir=workdir,
                step1_mesh_profile=step1_mesh_profile,
            )
            study_base_data[base_data["base_prefix"]] = base_data
        except Exception as e:
            msg = str(e)
            study_failures.append({
                "GLOBAL_ORDER": None,
                "MESH_FRACTION": float(mf),
                "REFINEMENT_LEVEL": None,
                "step1_mesh_profile": str(step1_mesh_profile),
                "error": f"Base-geometry preparation failed: {msg}",
            })
            print(f"FAILED TO PREPARE BASE GEOMETRY: {msg}")
            continue

        for p in study_orders:
            for rl in study_refinement_levels:
                print("\n" + "=" * 70)
                print(f"Running case: GLOBAL_ORDER={p}, MESH_FRACTION={mf}, REFINEMENT_LEVEL={rl}")
                print("=" * 70)
                try:
                    out = run_one_case(
                        imported_solid=imported_solid,
                        global_order=p,
                        mesh_fraction=mf,
                        refinement_level=rl,
                        exact_cad_area=exact_cad_area,
                        point_inside=point_inside,
                        point_outside=point_outside,
                        base_data=base_data,
                        make_plots=make_plots,
                        keep_temp_files=keep_temp_files,
                        workdir=workdir,
                        step1_mesh_profile=step1_mesh_profile,
                    )
                    study_results.append(out)
                    print(
                        "Done: "
                        f"h_max={out['h_max']:.6e}, "
                        f"n_tri={out['n_tri']}, "
                        f"rel_area_err={out['rel_error']:.6e}, "
                        f"flux_inside_err={out['flux_inside_err_orientation_free']:.6e}, "
                        f"flux_outside_abs={out['flux_outside_abs']:.6e}, "
                        f"proj_max={out['proj_max']:.6e}"
                    )
                except Exception as e:
                    msg = str(e)
                    study_failures.append({
                        "GLOBAL_ORDER": int(p),
                        "MESH_FRACTION": float(mf),
                        "REFINEMENT_LEVEL": int(rl),
                        "step1_mesh_profile": str(step1_mesh_profile),
                        "error": msg,
                    })
                    print(f"FAILED: {msg}")

    print("\n" + "=" * 70)
    print("CONVERGENCE STUDY SUMMARY")
    print("=" * 70)
    print(f"Successful cases: {len(study_results)}")
    print(f"Failed cases:     {len(study_failures)}")

    return {
        "study_results": study_results,
        "study_failures": study_failures,
        "study_base_data": study_base_data,
    }
