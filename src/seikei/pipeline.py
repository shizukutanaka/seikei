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

from PIL import Image

from . import glbio, provenance
from .backends import BackendUnavailable, get_runnable_backend
from .backends.native import ShapeOptions, build_surface
from .errors import PipelineError
from .meshcheck import ValidationReport, validate_mesh
from .models import get_backend
from .photo import color_gains, photo_mesh
from .profiles import ExportProfile, apply_profile, get_profile
from .repair import repair_mesh


@dataclass
class GenerationResult:
    output_path: Path
    record: dict
    report_before: ValidationReport
    report_after: ValidationReport
    repairs: list[str]


@dataclass(frozen=True)
class PreparedModel:
    """A validated GLB snapshot. Only saving it creates a ledger entry."""

    data: bytes
    sources: tuple[Path, ...]
    report_before: ValidationReport
    report_after: ValidationReport
    repairs: tuple[str, ...]

    def save(self, output_path: str | Path, *, write_ledger: bool = True) -> GenerationResult:
        path = Path(output_path)
        if path.resolve() in self.sources:
            raise PipelineError("Choose a different output path from the input images.")
        if path.resolve() == provenance.ledger_path().resolve():
            raise PipelineError("Choose a different output path from the Seikei ledger.")
        record = glbio.extract_provenance(self.data)
        if record is None:
            raise PipelineError("The prepared model is missing its provenance.")

        # Stage on the destination filesystem so a failed write cannot
        # truncate an existing model. A retry uses the same immutable bytes.
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".seikei-") as td:
            staged = Path(td) / "model.glb"
            staged.write_bytes(self.data)
            staged.replace(path)
        if write_ledger:
            try:
                provenance.append_ledger(record)
            except OSError as exc:
                raise PipelineError(f"GLB saved to {path}, but ledger update failed: {exc}") from exc
        return GenerationResult(path, record, self.report_before, self.report_after, list(self.repairs))


def run_pipeline(*, image_path: str | Path, backend_id: str,
                 profile_id: str, output_path: str | Path,
                 seed: int = 0, write_ledger: bool = True,
                 options: ShapeOptions | None = None) -> GenerationResult:
    model = prepare_model(image_path=image_path, backend_id=backend_id, profile_id=profile_id,
                          seed=seed, options=options)
    return model.save(output_path, write_ledger=write_ledger)


def prepare_model(*, image_path: str | Path, backend_id: str, profile_id: str,
                  seed: int = 0, options: ShapeOptions | None = None) -> PreparedModel:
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
        if options.ultra:
            parameters["quality"] = "ultra"
        if options.mode == "lathe":
            parameters["back_fill"] = "photo" if options.back is not None else "edge_colors"
        for name, path in options.extra_paths().items():
            if not path.is_file():
                raise PipelineError(f"{name} image not found: {path}")
            sources.append(path)
            parameters[name] = {"file_name": path.name, "sha256": provenance.sha256_file(path)}
    source_paths = tuple(source.resolve() for source in sources)
    backend = get_runnable_backend(backend_id, options)

    with tempfile.TemporaryDirectory(prefix="seikei-") as td:
        try:
            if options and options.ultra:
                views = options.views(options.front(image_path))
                mesh = build_surface(views, options)
            else:
                raw_path = backend.generate(image_path, Path(td), seed=seed)
                mesh = glbio.load_mesh(raw_path)
        except (BackendUnavailable, ValueError, OSError, Image.DecompressionBombError) as exc:
            raise PipelineError(str(exc)) from None

        report_before = validate_mesh(mesh)
        mesh, repairs = repair_mesh(mesh)
        mesh = apply_profile(mesh, profile)
        if options and options.ultra:
            # UV splits can resemble small holes to geometric repair tools.
            if options.match_colors:
                parameters["color_gains"] = color_gains(mesh, views)
            mesh = photo_mesh(mesh, views, parameters.get("color_gains"))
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
        return PreparedModel(glb, source_paths, report_before, report_after, tuple(repairs))
