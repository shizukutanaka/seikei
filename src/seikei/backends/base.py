from __future__ import annotations

from pathlib import Path


class BackendUnavailable(RuntimeError):
    """The backend cannot run on this machine (not installed, no GPU, ...).

    The message is written for the end user: it says what is missing and
    what to do, never a stack trace.
    """


class Backend:
    id: str = "base"

    def generate(self, image_path: Path, work_dir: Path, *,
                 seed: int = 0) -> Path:
        """Generate a mesh from ``image_path``; return the raw mesh file path."""
        raise NotImplementedError
