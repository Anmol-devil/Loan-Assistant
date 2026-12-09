"""RapidOCR wrapper: small CPU OCR used to classify documents and read simple ID cards.

Supports both the current `rapidocr` package (result object with boxes/txts/scores) and the
legacy `rapidocr_onnxruntime` package (list of [box, text, score]). Models load lazily on first use.
"""
from __future__ import annotations

import importlib.util
import logging
import threading
from typing import Any, List, Optional

from docparser.config import FastOcrConfig
from docparser.engines import imaging
from docparser.errors import FastOcrUnavailable
from docparser.models import OcrLine

log = logging.getLogger(__name__)


def rapidocr_installed() -> bool:
    return any(importlib.util.find_spec(m) is not None for m in ("rapidocr", "rapidocr_onnxruntime"))


def _box_metrics(box: Any):
    """(y_center, height, x_left) from a 4-point box, or None."""
    try:
        ys = [float(p[1]) for p in box]
        xs = [float(p[0]) for p in box]
        return (min(ys) + max(ys)) / 2, max(max(ys) - min(ys), 1.0), min(xs)
    except Exception:
        return None


def lines_to_text(lines: List[OcrLine]) -> str:
    """Rebuild reading order: group detections that sit on the same visual row, left to right."""
    if not lines:
        return ""
    metrics = [_box_metrics(l.box) if l.box is not None else None for l in lines]
    if any(m is None for m in metrics):
        return "\n".join(l.text for l in lines)
    items = sorted(zip(lines, metrics), key=lambda it: it[1][0])
    heights = sorted(m[1] for _, m in items)
    tol = 0.5 * heights[len(heights) // 2]
    rows: List[List] = []
    row_y: List[float] = []
    for line, (yc, _h, xl) in items:
        if rows and abs(yc - row_y[-1]) <= tol:
            rows[-1].append((xl, line.text))
            row_y[-1] = (row_y[-1] * (len(rows[-1]) - 1) + yc) / len(rows[-1])
        else:
            rows.append([(xl, line.text)])
            row_y.append(yc)
    return "\n".join(" ".join(t for _, t in sorted(r, key=lambda x: x[0])) for r in rows)


class RapidOcrEngine:
    def __init__(self, cfg: FastOcrConfig):
        self.cfg = cfg
        self._engine: Optional[Any] = None
        self._lock = threading.Lock()

    @staticmethod
    def is_available() -> bool:
        return rapidocr_installed()

    def _load(self):
        if self._engine is not None:
            return self._engine
        try:
            from rapidocr import RapidOCR  # current package
        except ImportError:
            try:
                from rapidocr_onnxruntime import RapidOCR  # legacy package
            except ImportError as e:
                raise FastOcrUnavailable(
                    "RapidOCR is not installed. Run `uv add rapidocr onnxruntime` (or `uv sync`)."
                ) from e
        try:
            self._engine = RapidOCR()
        except Exception as e:  # model download / onnxruntime problems
            raise FastOcrUnavailable(f"RapidOCR failed to initialise: {e}") from e
        return self._engine

    def read(self, img) -> List[OcrLine]:
        """OCR a PIL image; returns recognised lines above the score threshold."""
        import numpy as np
        engine = self._load()
        arr = np.asarray(imaging.limit_longest_side(imaging.to_rgb(img), self.cfg.max_side))
        with self._lock:
            out = engine(arr)

        lines: List[OcrLine] = []
        if isinstance(out, tuple):                       # legacy: (result, elapse)
            for item in (out[0] or []):
                box, text, score = item[0], item[1], float(item[2])
                lines.append(OcrLine(str(text), score, box))
        else:                                            # current: RapidOCROutput
            txts = getattr(out, "txts", None)
            if txts:
                boxes = getattr(out, "boxes", None)
                scores = getattr(out, "scores", None) or [1.0] * len(txts)
                for i, t in enumerate(txts):
                    box = boxes[i].tolist() if boxes is not None and hasattr(boxes[i], "tolist") else None
                    lines.append(OcrLine(str(t), float(scores[i]), box))
        return [l for l in lines if l.text.strip() and l.score >= self.cfg.min_line_score]
