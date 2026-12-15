"""Generation backends.

A backend turns an input image into a raw mesh file. The native engine
runs in-process. Optional external adapters run in separate environments.
"""
from .base import Backend, BackendUnavailable

__all__ = ["Backend", "BackendUnavailable", "get_runnable_backend"]

from .mock import MockBackend
from .native import NativeBackend, ShapeOptions
from .subprocess_backend import SubprocessBackend


def get_runnable_backend(backend_id: str, options: ShapeOptions | None = None) -> Backend:
    if backend_id == "seikei":
        return NativeBackend(options or ShapeOptions())
    if options is not None:
        raise ValueError("Shape options require the seikei backend.")
    if backend_id == "mock":
        return MockBackend()
    return SubprocessBackend(backend_id)
