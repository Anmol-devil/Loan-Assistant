"""GLM-OCR engine: page rendering + threaded, resumable OCR through a local Ollama server."""
from __future__ import annotations

import concurrent.futures as cf
import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from docparser.config import GlmOcrConfig
from docparser.engines import imaging
from docparser.engines.ollama_client import OllamaClient
from docparser.errors import OcrUnavailable, PipelineError
from docparser.models import PageOcr
from docparser.structure.tables import find_table_blocks_simple
from docparser.utils import write_text

log = logging.getLogger(__name__)


def clean_ocr_output(content: str) -> str:
    """Strip code fences and chatty preambles the model sometimes adds."""
    content = re.sub(r"^```(?:markdown|md)?\s*\n", "", content.strip(), flags=re.MULTILINE)
    content = re.sub(r"\n```\s*$", "", content, flags=re.MULTILINE)
    # Preamble only ever appears on the first line - don't eat legitimate content further down.
    content = re.sub(r"\A(?:Here is|Below is|The extracted|I have extracted)[^\n]*\n", "", content.lstrip(),
                     flags=re.IGNORECASE)
    return content.strip()


def assemble_ocr_markdown(results: List[PageOcr]) -> str:
    parts = []
    for r in results:
        if r.status in ("success", "cached") and r.markdown:
            parts.append(f"<!-- page {r.page_number} -->\n\n{r.markdown}")
        elif r.status == "failed":
            parts.append(f"<!-- page {r.page_number} -->\n\n<!-- OCR FAILED: {r.error} -->")
    return "\n\n---\n\n".join(parts) + "\n"


class GlmOcrEngine:
    def __init__(self, cfg: GlmOcrConfig, client: Optional[OllamaClient] = None, log_dir: Optional[Path] = None):
        self.cfg = cfg
        self.client = client or OllamaClient(cfg, log_dir)

    def run(self, source: Path, kind: str, pages_1based: Optional[List[int]], out_dir: Path,
            cache_tag: str) -> List[PageOcr]:
        """OCR the given pages (or all frames of an image). Resumable via a per-page cache."""
        cfg = self.cfg
        pages_dir = out_dir / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        tag_file = pages_dir / "_cache_tag.txt"
        if not tag_file.exists() or tag_file.read_text() != cache_tag:
            for old in pages_dir.glob("page_*_ocr.md"):
                old.unlink()
            tag_file.write_text(cache_tag)
        img_dir = out_dir / "page_images"
        if cfg.save_page_images:
            img_dir.mkdir(exist_ok=True)

        results: Dict[int, PageOcr] = {}
        if kind == "pdf":
            gen = imaging.render_pdf_pages(source, pages_1based or [], cfg.max_width * cfg.render_oversample)
        else:
            gen = imaging.iter_image_frames(source)

        def ocr_job(pn: int, b64: str) -> PageOcr:
            t0 = time.perf_counter()
            res = PageOcr(pn)
            try:
                raw, meta = self.client.ocr_image(b64)
                md = clean_ocr_output(raw)
                res.markdown, res.chars = md, len(md)
                res.tables = len(find_table_blocks_simple(md))
                res.attempts, res.truncated = meta["attempts"], meta["truncated"]
                res.status = "success" if md else "empty"
                if res.truncated:
                    log.warning("Page %d hit the num_predict limit - output may be cut off "
                                "(raise glm.num_predict).", pn)
                if md:
                    write_text(pages_dir / f"page_{pn:03d}_ocr.md", md)
            except OcrUnavailable:
                raise
            except Exception as e:
                res.status, res.error = "failed", str(e)
            res.seconds = round(time.perf_counter() - t0, 2)
            return res

        ensured = False
        workers = max(1, cfg.workers)
        inflight: Dict[cf.Future, int] = {}
        # Producer renders sequentially (pdfium is not thread-safe); consumers talk HTTP in parallel.
        with cf.ThreadPoolExecutor(max_workers=workers) as pool:
            def drain(block_until: int):
                while len(inflight) > block_until:
                    done, _ = cf.wait(list(inflight), return_when=cf.FIRST_COMPLETED)
                    for fut in done:
                        pn = inflight.pop(fut)
                        results[pn] = fut.result()

            for pn, img in gen:
                cached = pages_dir / f"page_{pn:03d}_ocr.md"
                if cached.exists():
                    md = cached.read_text(encoding="utf-8")
                    results[pn] = PageOcr(pn, "cached", md, len(md), len(find_table_blocks_simple(md)))
                    continue
                prepared = imaging.prepare_for_glm(img, cfg.max_width)
                if cfg.skip_blank_pages and imaging.is_blank(prepared):
                    results[pn] = PageOcr(pn, "blank")
                    continue
                if cfg.save_page_images:
                    prepared.save(img_dir / f"page_{pn:03d}.png")
                if not ensured:                      # only touch Ollama when there is real work
                    self.client.ensure_ready()
                    ensured = True
                b64 = imaging.encode_jpeg(prepared, cfg.jpeg_quality)
                inflight[pool.submit(ocr_job, pn, b64)] = pn
                drain(workers * 2 - 1)               # bounded in-flight window keeps memory flat
            drain(0)

        ordered = [results[k] for k in sorted(results)]
        real = [r for r in ordered if r.status != "blank"]
        if real and all(r.status == "failed" for r in real):
            raise PipelineError("OCR failed on every page: " + (real[0].error or "unknown error"))
        return ordered
