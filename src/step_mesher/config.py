from pathlib import Path

ORDERS_DEFAULT = [4, 6, 8]
MESH_FRACTIONS_DEFAULT = [0.10]
REFINEMENT_LEVELS_DEFAULT = [0, 1, 2, 3]
EDGE_GLL_ORDER_DEFAULT = 16
RUN_SANITY_PLOTS_DEFAULT = False
KEEP_TEMP_FILES_DEFAULT = False
STEP1_MESH_PROFILE_DEFAULT = "rigid"
WORKDIR_DEFAULT = Path("study_tmp")
WORKDIR_DEFAULT.mkdir(exist_ok=True)


STEP1_MESH_PROFILES = {
    "rigid": {
        "description": "Uniform size; current convergence-study behavior.",
        "hmin_factor": 1.0,
        "hmax_factor": 1.0,
        "mesh_size_from_points": 0,
        "mesh_size_from_curvature": 0,
        "mesh_size_extend_from_boundary": 0,
        "minimum_curve_nodes": None,
        "minimum_circle_nodes": None,
        "algorithm": None,
        "helper_curve_spacing_factor": 0.75,
        "smoothing": None,
        "optimizer": None,
        "optimizer_niter": 1,
    },
    "quality": {
        "description": "Uniform size with smoother triangulation for continuity-fragmented spline faces.",
        "hmin_factor": 1.0,
        "hmax_factor": 1.0,
        "mesh_size_from_points": 0,
        "mesh_size_from_curvature": 0,
        "mesh_size_extend_from_boundary": 0,
        "minimum_curve_nodes": None,
        "minimum_circle_nodes": None,
        "algorithm": 6,
        "helper_curve_spacing_factor": 0.75,
        "smoothing": 100,
        "optimizer": "Laplace2D",
        "optimizer_niter": 20,
    },
    "adaptive": {
        "description": "Moderate local refinement near CAD points, curves, and curvature.",
        "hmin_factor": 1.0 / 30.0,
        "hmax_factor": 1.0,
        "mesh_size_from_points": 1,
        "mesh_size_from_curvature": 30,
        "mesh_size_extend_from_boundary": 1,
        "minimum_curve_nodes": 6,
        "minimum_circle_nodes": 24,
        "algorithm": None,
        "helper_curve_spacing_factor": 0.75,
        "smoothing": None,
        "optimizer": None,
        "optimizer_niter": 1,
    },
    "robust": {
        "description": "Stronger local refinement and Delaunay meshing for difficult STEP faces.",
        "hmin_factor": 1.0 / 50.0,
        "hmax_factor": 1.0,
        "mesh_size_from_points": 1,
        "mesh_size_from_curvature": 40,
        "mesh_size_extend_from_boundary": 1,
        "minimum_curve_nodes": 8,
        "minimum_circle_nodes": 32,
        "algorithm": 5,
        "helper_curve_spacing_factor": 0.75,
        "smoothing": None,
        "optimizer": None,
        "optimizer_niter": 1,
    },
}


def normalize_step1_mesh_profile(profile_name=None):
    if profile_name is None:
        profile_name = STEP1_MESH_PROFILE_DEFAULT
    profile_name = str(profile_name).strip().lower()
    if profile_name not in STEP1_MESH_PROFILES:
        available = ", ".join(sorted(STEP1_MESH_PROFILES))
        raise ValueError(f"Unknown Step 1 mesh profile {profile_name!r}. Available profiles: {available}")
    return profile_name


def get_step1_mesh_profile(profile_name=None):
    profile_name = normalize_step1_mesh_profile(profile_name)
    profile = dict(STEP1_MESH_PROFILES[profile_name])
    profile["name"] = profile_name
    return profile


def describe_step1_mesh_profiles():
    return {name: dict(profile) for name, profile in STEP1_MESH_PROFILES.items()}


_OCCT_STEP_SETTINGS = {
    "precision_mm": 1e-6,
    "maxprecision_mm": 1e-6,
    "maxprecision_mode": "preferred",
    "sameparameter": True,
    "surfacecurve_mode": "3d_preferred",
}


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
    from OCP.Interface import Interface_Static

    return _call_first_available(Interface_Static, ["SetIVal_s", "SetIVal"], name, int(value))


def set_rval(name, value: float):
    from OCP.Interface import Interface_Static

    return _call_first_available(Interface_Static, ["SetRVal_s", "SetRVal"], name, float(value))


def configure_occt_step_read(*,
    precision_mm=1e-6,
    maxprecision_mm=1e-6,
    maxprecision_mode="preferred",
    sameparameter=True,
    surfacecurve_mode="3d_preferred",
):
    set_ival("read.precision.mode", 1)
    set_rval("read.precision.val", float(precision_mm))
    set_rval("read.maxprecision.val", float(maxprecision_mm))
    if maxprecision_mode.lower().startswith("forc"):
        set_ival("read.maxprecision.mode", 1)
    else:
        set_ival("read.maxprecision.mode", 0)
    set_ival("read.stdsameparameter.mode", 1 if sameparameter else 0)
    if surfacecurve_mode.lower().startswith("3d"):
        set_ival("read.surfacecurve.mode", 3)
    else:
        set_ival("read.surfacecurve.mode", 0)

    _OCCT_STEP_SETTINGS.update({
        "precision_mm": float(precision_mm),
        "maxprecision_mm": float(maxprecision_mm),
        "maxprecision_mode": str(maxprecision_mode),
        "sameparameter": bool(sameparameter),
        "surfacecurve_mode": str(surfacecurve_mode),
    })
    return dict(_OCCT_STEP_SETTINGS)


def get_occt_step_read_settings():
    return dict(_OCCT_STEP_SETTINGS)


def get_occt_step_read_worker_args():
    settings = get_occt_step_read_settings()
    return [
        str(float(settings["precision_mm"])),
        str(float(settings["maxprecision_mm"])),
        "1" if str(settings["maxprecision_mode"]).lower().startswith("forc") else "0",
        "1" if bool(settings["sameparameter"]) else "0",
        "3" if str(settings["surfacecurve_mode"]).lower().startswith("3d") else "0",
    ]


def describe_occt_step_read_settings():
    settings = get_occt_step_read_settings()
    return {
        "read.precision.mode": 1,
        "read.precision.val": float(settings["precision_mm"]),
        "read.maxprecision.val": float(settings["maxprecision_mm"]),
        "read.maxprecision.mode": 1 if str(settings["maxprecision_mode"]).lower().startswith("forc") else 0,
        "read.stdsameparameter.mode": 1 if bool(settings["sameparameter"]) else 0,
        "read.surfacecurve.mode": 3 if str(settings["surfacecurve_mode"]).lower().startswith("3d") else 0,
    }
