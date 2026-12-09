"""Provenance: what made this model, under what license, from what input.

Every Seikei export carries a record answering, in machine-readable form:
which input image (by hash — the image itself is never copied anywhere),
which backend and version, under which model license, with which
parameters, and what the validation found and repaired. The record is
embedded in the GLB and appended to a local ledger on the user's machine.
Nothing is transmitted anywhere.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .models import BackendInfo

SCHEMA = "seikei.provenance/1"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_record(*, input_path: str | Path, backend: BackendInfo,
                 parameters: dict, validation: dict,
                 repairs: list[str], profile_id: str,
                 output_sha256: str) -> dict:
    return {
        "schema": SCHEMA,
        "tool": {"name": "Seikei", "version": __version__},
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": {
            "file_name": Path(input_path).name,
            "sha256": sha256_file(input_path),
        },
        "backend": {
            "id": backend.id,
            "display_name": backend.display_name,
            "provider": backend.provider,
            "license": backend.license,
            "weights_repo": backend.weights_repo,
        },
        "parameters": parameters,
        "profile": profile_id,
        "validation": validation,
        "repairs": repairs,
        "output_sha256": output_sha256,
        "rights_note": (
            "Generated locally with the backend named above, under that "
            "backend's license. Seikei itself claims no rights in outputs."
        ),
    }


def ledger_path() -> Path:
    home = os.environ.get("SEIKEI_HOME")
    base = Path(home) if home else Path.home() / ".seikei"
    return base / "ledger.jsonl"


def append_ledger(record: dict) -> Path:
    path = ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path
