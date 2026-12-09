"""Generation backends.

A backend turns an input image into a raw mesh file. Backends run in their
own Python environments (each upstream model pins conflicting dependencies),
so real backends are subprocess adapters; Seikei's own code never imports a
model's framework directly.
"""
from .base import Backend, BackendUnavailable

__all__ = ["Backend", "BackendUnavailable", "get_runnable_backend"]

from .mock import MockBackend
from .subprocess_backend import SubprocessBackend


def get_runnable_backend(backend_id: str) -> Backend:
    if backend_id == "mock":
        return MockBackend()
    return SubprocessBackend(backend_id)
