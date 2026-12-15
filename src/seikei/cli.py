"""Command-line interface: seikei models / generate / verify / install."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, environment, glbio
from .backends.native import ShapeOptions
from .meshcheck import validate_mesh
from .models import SELECTABLE, recommend
from .pipeline import PipelineError, prepare_model
from .profiles import PROFILES
from .studio import render_views, save_views


def _cmd_models(_args) -> int:
    vram = environment.best_vram_gb()
    print(f"Detected GPU VRAM: {vram:.0f} GB" if vram else "Detected GPU VRAM: none found (nvidia-smi)")
    print()
    for info in SELECTABLE.values():
        fit = "?" if vram is None else ("fits" if info.vram_gb <= vram else "does not fit")
        if info.id == "seikei":
            fit = "built in"
        print(f"{info.id:12s} {info.display_name}")
        print(f"{'':12s} license: {info.license} | VRAM {info.vram_gb:.0f} GB | "
              f"weights ~{info.weights_gb:.0f} GB | {info.kind} | this machine: {fit}")
        if info.license_warning:
            print(f"{'':12s} WARNING: {info.license_warning}")
    recs = recommend(vram or 0, want_texture=True)
    print(f"\nRecommended for this machine: {recs[0].display_name}")
    return 0


def _cmd_generate(args) -> int:
    try:
        options = None
        ultra = args.ultra or args.match_colors or args.tiktoksys is not None
        if args.backend == "seikei" or ultra or any(
            value is not None for value in (args.side, args.back, args.left, args.top, args.bottom,
                                            args.mode, args.depth, args.resolution)
        ):
            options = ShapeOptions(mode=args.mode or "rounded", side=args.side, ultra=ultra,
                                   match_colors=args.match_colors,
                                   back=args.back, left=args.left, top=args.top, bottom=args.bottom,
                                   depth=args.depth if args.depth is not None else 1.0,
                                   resolution=args.resolution if args.resolution is not None else 96)
        if args.preview and (args.preview.suffix.lower() != ".html" or args.preview.resolve() in {
            path.resolve() for path in (args.image, args.side, args.back, args.left,
                                        args.top, args.bottom, args.out) if path
        }):
            raise ValueError("Use a separate HTML path for the preview.")
        if args.tiktoksys:
            folder = args.tiktoksys.resolve()
            if folder.exists() or any(
                path.resolve().is_relative_to(folder) or folder.is_relative_to(path.resolve())
                for path in (args.out, args.preview) if path
            ):
                raise ValueError("Use a new, separate folder for TiktokSys assets.")
        model = prepare_model(image_path=args.image, backend_id=args.backend,
                              profile_id=args.profile, seed=args.seed, options=options)
        views = render_views(model.data) if args.tiktoksys else None
        result = model.save(args.out)
    except (PipelineError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    rep = result.report_after
    print(f"Wrote {result.output_path} "
          f"({rep.vertex_count} vertices, {rep.face_count} faces, "
          f"validation: {'PASSED' if rep.ok else 'FAILED'})")
    for action in result.repairs:
        print(f"  repair: {action}")
    if args.match_colors:
        gains = result.record["parameters"]["color_gains"]
        print("Color matched to front:", ", ".join(gains) or "no reliable overlap")
    print("Provenance embedded in the GLB (asset.extras.seikei) and appended "
          "to the local ledger.")
    if views:
        try:
            save_views(views, args.tiktoksys)
        except (OSError, ValueError) as exc:
            print(f"GLB saved, TiktokSys export failed: {exc}", file=sys.stderr)
            return 1
        print(f"TiktokSys backgrounds: {args.tiktoksys} (ledger: {args.tiktoksys / 'characters.json'})")
    if args.preview:
        try:
            glbio.write_preview(result.output_path, args.preview)
        except (OSError, ValueError) as exc:
            print(f"GLB saved, preview failed: {exc}", file=sys.stderr)
            return 1
        print(f"Interactive preview: {args.preview}")
    return 0


def _cmd_verify(args) -> int:
    data = Path(args.file).read_bytes()
    mesh = glbio.load_mesh(args.file)
    report = validate_mesh(mesh)
    print(f"{args.file}: {report.vertex_count} vertices, {report.face_count} faces")
    for c in report.checks:
        print(f"  [{'ok' if c.ok else 'FAIL'}] {c.name}: {c.detail}")
    record = glbio.extract_provenance(data)
    if record:
        print("Provenance (embedded by Seikei):")
        print(json.dumps(record, indent=2, ensure_ascii=False))
    else:
        print("Provenance: none embedded (not a Seikei export, or stripped).")
    return 0 if report.ok else 1


def _cmd_install(args) -> int:
    if args.backend == "seikei":
        print("Seikei is built in. No model download required.")
        return 0
    from .backends.subprocess_backend import install_backend
    env = install_backend(args.backend)
    print(f"Environment ready at {env}. Model weights are fetched by the "
          "backend runner on first generation (or see the backend's README).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="seikei",
        description="Seikei — local image-to-3D with verified GLB export. "
                    "Nothing leaves your machine.")
    parser.add_argument("--version", action="version", version=f"Seikei {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("models", help="list backends, licenses and VRAM fit")
    g = sub.add_parser("generate", help="image -> validated GLB")
    g.add_argument("--image", required=True, type=Path)
    g.add_argument("--backend", default="seikei", choices=SELECTABLE)
    g.add_argument("--profile", default="blender", choices=PROFILES)
    g.add_argument("--out", required=True, type=Path)
    g.add_argument("--preview", type=Path, help="also save a standalone interactive HTML view")
    g.add_argument("--side", type=Path, help="right view, aligned vertically with the front")
    g.add_argument("--back", type=Path, help="upright rear view (lathe requires --ultra)")
    g.add_argument("--left", type=Path, help="left view, front facing right")
    g.add_argument("--top", type=Path, help="top view, front at the bottom of the photo")
    g.add_argument("--bottom", type=Path, help="underside, front at the top of the photo")
    g.add_argument("--ultra", action="store_true", help="embed high-resolution photo textures")
    g.add_argument("--match-colors", action="store_true",
                   help="match exposure and white balance across overlapping views (enables Ultra)")
    g.add_argument("--tiktoksys", type=Path, metavar="NEW_DIR",
                   help="enable Ultra and export three vertical PNGs and a character ledger")
    g.add_argument("--mode", choices=("rounded", "lathe", "relief"),
                   help="cross-sections, upright rotational symmetry or height relief")
    g.add_argument("--depth", type=float, help="depth multiplier (0.1 to 2, default 1)")
    g.add_argument("--resolution", type=int, help="shape detail (48 to 144, default 96)")
    g.add_argument("--seed", type=int, default=0)
    v = sub.add_parser("verify", help="validate a GLB and show its provenance")
    v.add_argument("file")
    i = sub.add_parser("install", help="prepare a backend's local environment")
    i.add_argument("backend", choices=SELECTABLE)

    args = parser.parse_args(argv)
    handler = {"models": _cmd_models, "generate": _cmd_generate,
               "verify": _cmd_verify, "install": _cmd_install}[args.command]
    return handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
