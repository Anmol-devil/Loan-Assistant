"""Exception hierarchy. Everything the pipeline raises on purpose derives from PipelineError."""
from __future__ import annotations


class PipelineError(Exception):
    """Base class for expected pipeline failures."""


class NeedsOcr(PipelineError):
    """The native parser says this document needs OCR."""


class OcrUnavailable(PipelineError):
    """Ollama / the GLM-OCR model cannot be reached or prepared."""


class FastOcrUnavailable(PipelineError):
    """RapidOCR (the lightweight classifier OCR) is not installed or failed to initialise."""
