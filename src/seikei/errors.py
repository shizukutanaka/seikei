"""Generation errors shared by the engine, pipeline and desktop app."""


class PipelineError(RuntimeError):
    """The pipeline stopped before export; the message says why, plainly."""


class LatheInputError(PipelineError):
    """An opening or gap would be filled by revolving the outer silhouette."""

    def __init__(self, row: int, height: int) -> None:
        self.percent = round(100 * (row + 0.5) / height)
        super().__init__(
            f"Lathe needs a solid silhouette. Found a gap {self.percent}% down the subject. "
            "Try --mode rounded to preserve separate spans.")
