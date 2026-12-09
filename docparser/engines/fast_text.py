"""Page text for classification and ID extraction: PDF text layer when present, RapidOCR otherwise.

A PageTextSession caches per-page results so the pages OCR'd to classify a document are reused
(not re-read) when the same pages are later used for field extraction.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

from docparser.config import FastOcrConfig
from docparser.engines import imaging
from docparser.engines.fast_ocr import RapidOcrEngine, lines_to_text
from docparser.errors import FastOcrUnavailable
from docparser.models import DocProfile, PageText

log = logging.getLogger(__name__)


def read_pdf_text_layer(pdf_path: Path, page_1based: int) -> str:
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        page = pdf[page_1based - 1]
        try:
            tp = page.get_textpage()
            try:
                text = tp.get_text_range() or ""
            finally:
                tp.close()
        finally:
            page.close()
    finally:
        pdf.close()
    lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(ln for ln in lines if ln.strip())


class PageTextSession:
    def __init__(self, path: Path, prof: DocProfile, fast_cfg: FastOcrConfig, ocr: Optional[RapidOcrEngine]):
        self.path, self.prof, self.cfg, self.ocr = path, prof, fast_cfg, ocr
        self._cache: Dict[int, PageText] = {}

    # -- public --------------------------------------------------------------
    def get(self, page: int) -> PageText:
        if page not in self._cache:
            self._cache[page] = self._read(page)
        return self._cache[page]

    def get_many(self, pages: List[int]) -> List[PageText]:
        return [self.get(p) for p in pages]

    def needs_ocr(self, page: int) -> bool:
        if self.prof.kind == "image":
            return True
        if self.prof.pages and 0 < page <= len(self.prof.pages):
            return self.prof.pages[page - 1].scanned
        return False

    @property
    def sources(self) -> List[str]:
        return sorted({p.source for p in self._cache.values()})

    # -- internals -----------------------------------------------------------
    def _read(self, page: int) -> PageText:
        if self.prof.kind == "pdf" and not self.needs_ocr(page):
            text = read_pdf_text_layer(self.path, page)
            if len(text.strip()) >= 10:
                return PageText(page, text, "text_layer", 1.0)
            # Empty text layer despite being classed native: fall through to OCR.
        return self._ocr_page(page)

    def _ocr_page(self, page: int) -> PageText:
        if self.ocr is None:
            raise FastOcrUnavailable("RapidOCR is disabled in the configuration.")
        if self.prof.kind == "pdf":
            _, img = next(imaging.render_pdf_pages(self.path, [page], self.cfg.render_width))
        else:
            img = imaging.load_image_frame(self.path, page)
        lines = self.ocr.read(img)
        text = lines_to_text(lines)
        conf = round(sum(l.score for l in lines) / len(lines), 3) if lines else 0.0
        return PageText(page, text, "rapidocr", conf, lines)
