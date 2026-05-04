from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path


def _run_python_subprocess(script: str, *args: str) -> dict:
    proc = subprocess.run(
        [sys.executable, "-c", script, *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "Repair subprocess failed.\n"
            f"Return code: {proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\n\n"
            f"STDERR:\n{proc.stderr}"
        )
    stdout = proc.stdout.strip()
    if not stdout:
        raise RuntimeError(
            "Repair subprocess returned no JSON payload.\n"
            f"STDERR:\n{proc.stderr}"
        )
    json_payload = stdout
    if not stdout.startswith("{"):
        lines = [line.strip() for line in stdout.splitlines() if line.strip()]
        json_lines = [line for line in lines if line.startswith("{") and line.endswith("}")]
        if not json_lines:
            raise RuntimeError(
                "Repair subprocess did not return valid JSON.\n"
                f"STDOUT:\n{proc.stdout}\n\nSTDERR:\n{proc.stderr}"
            )
        json_payload = json_lines[-1]
    try:
        return json.loads(json_payload)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "Repair subprocess did not return valid JSON.\n"
            f"STDOUT:\n{proc.stdout}\n\nSTDERR:\n{proc.stderr}"
        ) from exc


def diagnose_sliver_faces_subprocess(
    step_file,
    min_to_max_edge_ratio_threshold=1e-3,
    max_area_to_longest_edge2_threshold=2e-4,
):
    script = textwrap.dedent(
        r"""
        import json
        import math
        import sys
        from pathlib import Path

        import cadquery as cq

        step_file = Path(sys.argv[1])
        ratio_threshold = float(sys.argv[2])
        area_threshold = float(sys.argv[3])

        shape = cq.importers.importStep(str(step_file))
        cq_shape = shape.val() if hasattr(shape, "val") and callable(shape.val) else shape
        faces = list(cq_shape.Faces())

        records = []
        suspect_indices = []

        for face_index, face in enumerate(faces):
            try:
                area = float(face.Area()) if callable(face.Area) else float(face.Area)
            except Exception:
                area = float("nan")

            try:
                edges = list(face.OuterWire().Edges())
            except Exception:
                edges = list(face.Edges())

            edge_lengths = []
            for edge in edges:
                try:
                    edge_lengths.append(float(edge.Length()))
                except Exception:
                    pass

            longest = max(edge_lengths) if edge_lengths else 0.0
            shortest = min(edge_lengths) if edge_lengths else 0.0
            ratio = shortest / (longest if longest > 0 else 1.0)
            area_over_l2 = area / (longest**2 if longest > 0 else 1.0)

            is_suspect = (
                len(edges) == 3
                and (
                    ratio <= ratio_threshold
                    or area_over_l2 <= area_threshold
                )
            )

            record = {
                "face_index": int(face_index),
                "outer_edge_count": int(len(edges)),
                "edge_lengths": [float(x) for x in edge_lengths],
                "edge_lengths_sorted": [float(x) for x in sorted(edge_lengths)],
                "area": float(area),
                "min_to_max_ratio": float(ratio),
                "area_over_longest2": float(area_over_l2),
                "is_suspect": bool(is_suspect),
            }
            records.append(record)
            if is_suspect:
                suspect_indices.append(int(face_index))

        try:
            volume = float(cq_shape.Volume())
        except Exception:
            volume = float("nan")

        payload = {
            "step_file": str(step_file),
            "n_faces": len(faces),
            "n_suspect_faces": len(suspect_indices),
            "suspect_face_indices": suspect_indices,
            "suspect_records": [rec for rec in records if rec["is_suspect"]],
            "volume": volume,
        }
        print(json.dumps(payload))
        """
    )
    return _run_python_subprocess(
        script,
        str(Path(step_file).resolve()),
        str(float(min_to_max_edge_ratio_threshold)),
        str(float(max_area_to_longest_edge2_threshold)),
    )


def targeted_sliver_repair_subprocess(
    input_step,
    output_step,
    suspect_face_indices,
    precision=1e-5,
    max_tol=2e-4,
    sewing_tol=2e-5,
):
    script = textwrap.dedent(
        r"""
        import json
        import math
        import sys
        from pathlib import Path

        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
        from OCP.BRepCheck import BRepCheck_Analyzer
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.ShapeBuild import ShapeBuild_ReShape
        from OCP.ShapeFix import ShapeFix_Shape
        from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer
        from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS

        input_step = Path(sys.argv[1])
        output_step = Path(sys.argv[2])
        suspect_face_indices = json.loads(sys.argv[3])
        precision = float(sys.argv[4])
        max_tol = float(sys.argv[5])
        sewing_tol = float(sys.argv[6])

        def read_shape(path):
            reader = STEPControl_Reader()
            status = reader.ReadFile(str(path))
            if status != IFSelect_RetDone:
                raise RuntimeError(f"STEP read failed with status {status}")
            reader.TransferRoots()
            return reader.OneShape()

        def write_shape(shape, path):
            writer = STEPControl_Writer()
            writer.Transfer(shape, STEPControl_AsIs)
            writer.Write(str(path))

        def collect(shape, kind, caster=None):
            out = []
            ex = TopExp_Explorer(shape, kind)
            while ex.More():
                cur = ex.Current()
                out.append(caster(cur) if caster else cur)
                ex.Next()
            return out

        def shape_volume(shape):
            props = GProp_GProps()
            BRepGProp.VolumeProperties_s(shape, props)
            return float(props.Mass())

        shape0 = read_shape(input_step)
        faces0 = collect(shape0, TopAbs_FACE, TopoDS.Face_s)
        solids0 = collect(shape0, TopAbs_SOLID, TopoDS.Solid_s)

        if not solids0:
            raise RuntimeError("Input STEP does not contain a solid.")

        volume_before = shape_volume(solids0[0])

        reshape = ShapeBuild_ReShape()
        removed_face_indices = []
        skipped_face_indices = []
        for face_index in suspect_face_indices:
            if 0 <= int(face_index) < len(faces0):
                reshape.Remove(faces0[int(face_index)])
                removed_face_indices.append(int(face_index))
            else:
                skipped_face_indices.append(int(face_index))

        shape_removed = reshape.Apply(shape0)

        sewing = BRepBuilderAPI_Sewing(sewing_tol)
        sewing.Add(shape_removed)
        sewing.Perform()
        sewed_shape = sewing.SewedShape()

        shells = collect(sewed_shape, TopAbs_SHELL, TopoDS.Shell_s)
        solids_after_sew = collect(sewed_shape, TopAbs_SOLID, TopoDS.Solid_s)

        if solids_after_sew:
            candidate_solid = solids_after_sew[0]
        elif shells:
            try:
                maker = BRepBuilderAPI_MakeSolid(shells[0])
            except Exception:
                maker = BRepBuilderAPI_MakeSolid()
                for shell in shells:
                    maker.Add(shell)
            try:
                candidate_solid = maker.Solid()
            except Exception:
                candidate_solid = maker.Shape()
        else:
            raise RuntimeError("Sewing produced no shell and no solid.")

        shape_fix = ShapeFix_Shape(candidate_solid)
        shape_fix.SetPrecision(precision)
        shape_fix.SetMaxTolerance(max_tol)
        shape_fix.Perform()
        final_shape = shape_fix.Shape()

        final_solids = collect(final_shape, TopAbs_SOLID, TopoDS.Solid_s)
        final_shells = collect(final_shape, TopAbs_SHELL, TopoDS.Shell_s)
        final_faces = collect(final_shape, TopAbs_FACE)

        if final_solids:
            volume_shape = final_solids[0]
        else:
            volume_shape = final_shape

        volume_after = shape_volume(volume_shape)
        rel_volume_change = abs(volume_after - volume_before) / abs(volume_before)

        write_shape(final_shape, output_step)

        payload = {
            "input_step": str(input_step),
            "output_step": str(output_step),
            "removed_face_indices": removed_face_indices,
            "skipped_face_indices": skipped_face_indices,
            "n_faces_before": len(faces0),
            "n_faces_after": len(final_faces),
            "n_shells_after": len(final_shells),
            "n_solids_after": len(final_solids),
            "valid_after_sewing": bool(BRepCheck_Analyzer(sewed_shape).IsValid()),
            "valid_final": bool(BRepCheck_Analyzer(final_shape).IsValid()),
            "volume_before": float(volume_before),
            "volume_after": float(volume_after),
            "relative_volume_change": float(rel_volume_change),
        }
        print(json.dumps(payload))
        """
    )
    return _run_python_subprocess(
        script,
        str(Path(input_step).resolve()),
        str(Path(output_step).resolve()),
        json.dumps([int(x) for x in suspect_face_indices]),
        str(float(precision)),
        str(float(max_tol)),
        str(float(sewing_tol)),
    )
