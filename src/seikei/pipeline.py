"""The Seikei pipeline: image -> generate -> validate -> repair -> verify
-> profile -> GLB with embedded provenance -> local ledger.

The order matters and is the product's promise: nothing is exported that
has not been validated, repairs are reported rather than silent, and a
mesh that still fails a profile's hard requirements is not written at all.
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

from . import glbio, provenance
from .backends import BackendUnavailable, get_runnable_backend
from .backends.native import ShapeOptions
from .meshcheck import ValidationReport, validate_mesh
from .models import get_backend
from .profiles import ExportProfile, apply_profile, get_profile
from .repair import repair_mesh


@dataclass
class GenerationResult:
    output_path: Path
    record: dict
    report_before: ValidationReport
    report_after: ValidationReport
    repairs: list[str]


class PipelineError(RuntimeError):
    """The pipeline stopped before export; the message says why, plainly."""


def run_pipeline(*, image_path: str | Path, backend_id: str,
                 profile_id: str, output_path: str | Path,
                 seed: int = 0, write_ledger: bool = True,
                 options: ShapeOptions | None = None) -> GenerationResult:
    image_path = Path(image_path)
    if not image_path.is_file():
        raise PipelineError(f"input image not found: {image_path}")
    info = get_backend(backend_id)
    profile: ExportProfile = get_profile(profile_id)
    parameters = {"seed": seed}
    sources = [image_path]
    if backend_id == "seikei":
        options = options or ShapeOptions()
        parameters = {"mode": options.mode, "depth": options.depth,
                      "resolution": options.resolution}
        if options.side is not None:
            side = Path(options.side)
            if not side.is_file():
                raise PipelineError(f"side image not found: {side}")
            sources.append(side)
            parameters["side"] = {"file_name": side.name, "sha256": provenance.sha256_file(side)}
    if any(Path(output_path).resolve() == source.resolve() for source in sources):
        raise PipelineError("Choose a different output path from the input images.")
    backend = get_runnable_backend(backend_id, options)

    with tempfile.TemporaryDirectory(prefix="seikei-") as td:
        try:
            raw_path = backend.generate(image_path, Path(td), seed=seed)
        except BackendUnavailable as exc:
            raise PipelineError(str(exc)) from None
        mesh = glbio.load_mesh(raw_path)

        report_before = validate_mesh(mesh)
        mesh, repairs = repair_mesh(mesh)
        mesh = apply_profile(mesh, profile)
        report_after = validate_mesh(mesh, require_watertight=profile.require_watertight)

        budget_ok = report_after.face_count <= profile.max_faces
        if not budget_ok:
            report_after.checks.append(type(report_after.checks[0])(
                "within_face_budget", False,
                f"{report_after.face_count} faces exceed the {profile.display_name} "
                f"budget of {profile.max_faces}"))
        if not report_after.ok:
            raise PipelineError(
                "the generated mesh did not pass validation for profile "
                f"'{profile.id}': {', '.join(report_after.failures)}. "
                "Nothing was exported. Try another backend or profile.")

        # Include smooth normals on the reconstructed surface even when
        # the profile scaling or repair step invalidated cached normals.
        glb = glbio.mesh_to_glb_bytes(mesh, include_normals=True if backend_id == "seikei" else None)
        record = provenance.build_record(
            input_path=image_path, backend=info,
            parameters=parameters,
            validation=report_after.to_dict(), repairs=repairs,
            profile_id=profile.id,
            output_sha256=provenance.sha256_bytes(glb))
        glb = glbio.inject_provenance(glb, record)
        # The hash in the record covers the pre-injection GLB (the model
        # payload); injection changes only the JSON metadata chunk.
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(glb)
        if write_ledger:
            provenance.append_ledger(record)
        return GenerationResult(output_path=output_path, record=record,
                                report_before=report_before,
                                report_after=report_after, repairs=repairs)
