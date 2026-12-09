"""Native engine: DocVortex first, light fallbacks (pdfplumber / pandas) if it is missing or fails."""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import List, Tuple

from docparser.config import PipelineConfig
from docparser.errors import NeedsOcr, PipelineError
from docparser.utils import rows_to_markdown

log = logging.getLogger(__name__)

_docvortex_quieted = False


def _quiet_docvortex() -> None:
    global _docvortex_quieted
    if _docvortex_quieted:
        return
    try:
        from loguru import logger as _lg
        _lg.remove()
        _lg.add(sys.stderr, level="WARNING")
    except Exception:
        pass
    _docvortex_quieted = True


class NativeEngine:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

    def parse(self, path: Path, out_dir: Path, kind: str, md_name: str = "document.md") -> Tuple[str, str, List[str]]:
        """Returns (markdown, engine_name, warnings)."""
        warnings: List[str] = []
        try:
            import docvortex  # noqa
        except ImportError:
            docvortex = None
            warnings.append("docvortex not installed - using fallback parser")

        if docvortex is not None:
            if self.cfg.quiet_native_logs:
                _quiet_docvortex()
            try:
                md_path = out_dir / md_name
                result = docvortex.parse(str(path), parse_mode="auto")
                result.export(str(md_path), output_format="markdown")
                return md_path.read_text(encoding="utf-8"), "docvortex", warnings
            except Exception as e:
                if "pdf_ocr_unsupported" in str(e):
                    raise NeedsOcr(str(e))
                warnings.append(f"docvortex failed ({type(e).__name__}: {e}) - using fallback parser")

        return self._fallback(path, kind), "fallback", warnings

    # -- fallbacks -----------------------------------------------------------
    def _fallback(self, path: Path, kind: str) -> str:
        ext = path.suffix.lower()
        if kind == "pdf":
            return self._fallback_pdf(path)
        if kind == "spreadsheet":
            return self._fallback_sheet(path, ext)
        if ext in (".txt", ".md"):
            return path.read_text(encoding="utf-8", errors="replace")
        raise PipelineError(f"No native parser available for '{ext}' (install docvortex).")

    @staticmethod
    def _fallback_pdf(path: Path) -> str:
        import pdfplumber
        parts: List[str] = []
        with pdfplumber.open(str(path)) as pdf:
            for page in pdf.pages:
                tables = page.find_tables()
                boxes = [t.bbox for t in tables]

                def outside(o, boxes=boxes):
                    cx, cy = (o["x0"] + o["x1"]) / 2, (o["top"] + o["bottom"]) / 2
                    return not any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in boxes)

                text = (page.filter(outside).extract_text() if boxes else page.extract_text()) or ""
                if text.strip():
                    parts.append(text.strip())
                for t in tables:
                    md = rows_to_markdown(t.extract())
                    if md:
                        parts.append(md)
        return "\n\n".join(parts)

    @staticmethod
    def _fallback_sheet(path: Path, ext: str) -> str:
        import pandas as pd
        if ext in (".csv", ".tsv"):
            frames = {"Sheet1": pd.read_csv(path, sep="\t" if ext == ".tsv" else ",", header=None, dtype=str)}
        else:
            frames = pd.read_excel(path, sheet_name=None, header=None, dtype=str)
        parts = []
        for name, df in frames.items():
            md = rows_to_markdown(df.fillna("").values.tolist())
            if md:
                parts.append(f"## Sheet: {name}\n\n{md}")
        return "\n\n".join(parts)
