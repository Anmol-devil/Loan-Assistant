"""Document profiling: what is this file, and which parsing route does it need?

PDFs are analysed per page (text-layer size, garbled text, image coverage) so that mixed
documents (native + scanned pages) are routed correctly.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import List, Optional

from docparser.config import PipelineConfig, RoutingConfig
from docparser.models import DocProfile, PageInfo

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
SPREADSHEET_EXTS = {".xlsx", ".xls", ".xlsm", ".csv", ".tsv"}
OFFICE_EXTS = {".docx", ".doc", ".pptx", ".ppt", ".odt", ".rtf", ".html", ".htm", ".txt", ".md"}


def sniff_kind(path: Path) -> Optional[str]:
    """Trust magic bytes over the extension (users upload mislabelled files)."""
    try:
        with open(path, "rb") as f:
            head = f.read(1024)
    except OSError:
        return None
    if b"%PDF" in head:
        return "pdf"
    if (head.startswith(b"\x89PNG") or head[:3] == b"\xff\xd8\xff" or head[:4] in (b"II*\x00", b"MM\x00*")
            or head[:2] == b"BM" or (head[:4] == b"RIFF" and head[8:12] == b"WEBP")):
        return "image"
    return None


def analyze_pdf(path: Path, rcfg: RoutingConfig) -> List[PageInfo]:
    """Per-page text/image analysis with pdfium (fast: no rendering)."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as pdfium_c

    pdf = pdfium.PdfDocument(str(path))
    pages: List[PageInfo] = []
    try:
        for i in range(len(pdf)):
            page = pdf[i]
            try:
                w, h = page.get_size()
                text = ""
                try:
                    tp = page.get_textpage()
                    text = tp.get_text_range() or ""
                    tp.close()
                except Exception:
                    pass
                chars = len(re.sub(r"\s+", "", text))
                junk = sum(1 for c in text if c == "�" or (ord(c) < 32 and c not in "\n\r\t"))
                garbled = chars > 0 and junk / max(len(text), 1) >= rcfg.garbled_ratio

                cover: Optional[float] = None
                try:
                    area, acc = max(w * h, 1.0), 0.0
                    for obj in page.get_objects(filter=[pdfium_c.FPDF_PAGEOBJ_IMAGE]):
                        l, b, r, t = obj.get_pos()
                        acc += max(0.0, r - l) * max(0.0, t - b)
                    cover = min(1.0, acc / area)
                except Exception:
                    cover = None

                sparse = chars < rcfg.min_chars_per_page
                # Sparse AND image-dominated => scan. Sparse with no image => genuinely short native page.
                scanned = garbled or (sparse and (cover is None or cover >= rcfg.scan_image_cover))
                pages.append(PageInfo(i, chars, cover, garbled, scanned))
            finally:
                page.close()
    finally:
        pdf.close()
    return pages


def _image_frame_count(path: Path) -> int:
    try:
        from PIL import Image
        with Image.open(path) as im:
            return max(1, getattr(im, "n_frames", 1))
    except Exception:
        return 1


def profile_document(path: str | Path, cfg: PipelineConfig) -> DocProfile:
    path = Path(path)
    ext = path.suffix.lower()
    sniffed = sniff_kind(path)
    size_kb = round(path.stat().st_size / 1024, 2)

    if sniffed == "image" or (sniffed is None and ext in IMAGE_EXTS):
        kind = "image"
    elif sniffed == "pdf" or ext == ".pdf":
        kind = "pdf"
    elif ext in SPREADSHEET_EXTS:
        kind = "spreadsheet"
    elif ext in OFFICE_EXTS:
        kind = "office"
    else:
        kind = "other"

    prof = DocProfile(str(path), path.name, ext, kind, size_kb, "native", "", 0.5)
    if sniffed and ext and ((sniffed == "pdf" and ext != ".pdf") or (sniffed == "image" and ext not in IMAGE_EXTS)):
        log.warning("Extension %s does not match content (%s) - trusting content.", ext, sniffed)

    if kind == "image":
        prof.route, prof.confidence, prof.reason = "ocr", 1.0, "Image file - OCR required."
        prof.page_count = _image_frame_count(path)
        prof.scanned_pages = list(range(1, prof.page_count + 1))
        return prof

    if kind == "spreadsheet":
        prof.route, prof.confidence, prof.reason = "native", 1.0, "Spreadsheet - native parsing is optimal."
        return prof

    if kind == "pdf":
        try:
            pages = analyze_pdf(path, cfg.routing)
        except Exception as e:  # encrypted / corrupt: let the native engine have a go, OCR as fallback
            prof.route, prof.confidence = "native", 0.4
            prof.reason = f"Could not inspect PDF ({e}); trying native parser first."
            return prof
        prof.pages, prof.page_count = pages, len(pages)
        prof.scanned_pages = [p.index + 1 for p in pages if p.scanned]
        prof.native_pages = [p.index + 1 for p in pages if not p.scanned]
        avg = sum(p.chars for p in pages) / max(len(pages), 1)
        if not pages:
            prof.reason, prof.confidence = "Empty PDF.", 0.3
        elif not prof.scanned_pages:
            prof.route, prof.confidence = "native", 0.95
            prof.reason = f"Native PDF ({len(pages)} pages, avg {avg:.0f} chars/page)."
        elif not prof.native_pages:
            prof.route, prof.confidence = "ocr", 0.92
            prof.reason = f"Scanned PDF ({len(pages)} pages, avg {avg:.0f} chars/page) - OCR required."
        else:
            prof.route, prof.confidence = "hybrid", 0.85
            prof.reason = (f"Mixed PDF: {len(prof.native_pages)} native + {len(prof.scanned_pages)} scanned pages "
                           f"- native pages parsed directly, scanned pages OCR'd.")
        return prof

    prof.route, prof.confidence = "native", 0.7
    prof.reason = f"{ext or 'unknown type'} - native parser."
    return prof
