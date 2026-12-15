"""GLB reading/writing, including provenance embedded in the file itself.

The provenance record lives in the glTF JSON chunk as ``asset.extras.seikei``
so it travels with the model wherever the file goes. Injection rewrites only
the JSON chunk (re-padded to a 4-byte boundary); the binary chunk is copied
byte-for-byte.
"""
from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np
import trimesh

_MAGIC = b"glTF"
_JSON_CHUNK = 0x4E4F534A  # 'JSON'
_BIN_CHUNK = 0x004E4942   # 'BIN\0'


def mesh_to_glb_bytes(mesh: trimesh.Trimesh, *, include_normals: bool | None = None) -> bytes:
    return mesh.export(file_type="glb", include_normals=include_normals)


def write_preview(model: Path | bytes, destination: Path) -> None:
    """Embed geometry and the viewer together for offline rotation and zoom."""
    from trimesh.viewer import scene_to_html

    if destination.suffix.lower() != ".html" or (
        isinstance(model, Path) and model.resolve() == destination.resolve()
    ):
        raise ValueError("Choose a separate .html file for the preview.")
    mesh = load_mesh(model)
    scene = trimesh.Scene(mesh)
    scene.set_camera(angles=(-0.16, 0.48, 0.0))
    html = scene_to_html(scene)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(html, encoding="utf-8")


def load_mesh(data_or_path) -> trimesh.Trimesh:
    if isinstance(data_or_path, bytes):
        loaded = trimesh.load(io.BytesIO(data_or_path), file_type="glb")
    else:
        loaded = trimesh.load(data_or_path)
    if isinstance(loaded, trimesh.Scene):
        nodes = loaded.graph.nodes_geometry
        if not nodes:
            raise ValueError("file contains no geometry")
        # Flattening a single mesh discards its authored smooth normals
        # at UV seams. Keep them when there is no scene transform to bake.
        transform, name = loaded.graph[nodes[0]]
        if len(nodes) == 1 and np.array_equal(transform, np.eye(4)):
            loaded = loaded.geometry[name]
        else:
            loaded = loaded.to_mesh() if hasattr(loaded, "to_mesh") else loaded.dump(concatenate=True)
    if not isinstance(loaded, trimesh.Trimesh):
        raise ValueError(f"unsupported content: {type(loaded).__name__}")
    return loaded


def _split_glb(data: bytes) -> tuple[dict, bytes]:
    if len(data) < 20 or data[:4] != _MAGIC:
        raise ValueError("not a GLB file")
    version, total = struct.unpack_from("<II", data, 4)
    if version != 2 or total != len(data):
        raise ValueError("unsupported GLB version or length mismatch")
    offset = 12
    json_obj = None
    bin_chunk = b""
    while offset < len(data):
        clen, ctype = struct.unpack_from("<II", data, offset)
        payload = data[offset + 8: offset + 8 + clen]
        if ctype == _JSON_CHUNK:
            json_obj = json.loads(payload.decode("utf-8"))
        elif ctype == _BIN_CHUNK:
            bin_chunk = payload
        offset += 8 + clen
    if json_obj is None:
        raise ValueError("GLB has no JSON chunk")
    return json_obj, bin_chunk


def _join_glb(json_obj: dict, bin_chunk: bytes) -> bytes:
    payload = json.dumps(json_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    payload += b" " * (-len(payload) % 4)
    out = bytearray()
    body = bytearray()
    body += struct.pack("<II", len(payload), _JSON_CHUNK) + payload
    if bin_chunk:
        padded = bin_chunk + b"\x00" * (-len(bin_chunk) % 4)
        body += struct.pack("<II", len(padded), _BIN_CHUNK) + padded
    out += _MAGIC + struct.pack("<II", 2, 12 + len(body)) + body
    return bytes(out)


def inject_provenance(glb: bytes, record: dict) -> bytes:
    """Return a new GLB with ``record`` embedded at asset.extras.seikei."""
    json_obj, bin_chunk = _split_glb(glb)
    asset = json_obj.setdefault("asset", {})
    extras = asset.setdefault("extras", {})
    extras["seikei"] = record
    return _join_glb(json_obj, bin_chunk)


def extract_provenance(glb: bytes) -> dict | None:
    """Return the embedded Seikei record, or None if the file has none."""
    json_obj, _ = _split_glb(glb)
    try:
        rec = json_obj["asset"]["extras"]["seikei"]
        return rec if isinstance(rec, dict) else None
    except (KeyError, TypeError):
        return None
