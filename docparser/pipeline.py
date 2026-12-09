"""Orchestration.

    upload -> profile -> classify (text layer / RapidOCR)
        simple ID card (Aadhaar / PAN / Voter ID)
            -> rule-based field extraction on the fast text
            -> weak or incomplete?  escalate to GLM-OCR and merge
        everything else (bank statement, salary slip, unknown, spreadsheets, office files, long PDFs)
            -> native (DocVortex) | OCR (GLM) | hybrid, chosen per page
            -> shared structure stage (tables, basic info, metadata)
        -> verification -> files on disk

Self-healing: a native parse that reports "pdf_ocr_unsupported" or returns (almost) nothing is
re-routed to GLM-OCR. Native documents never touch Ollama; RapidOCR only loads for scanned input.
"""
from __future__ import annotations

import logging
import shutil
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from docparser import __version__
from docparser.classification import classify_text
from docparser.config import PipelineConfig
from docparser.engines.fast_ocr import RapidOcrEngine
from docparser.engines.fast_text import PageTextSession
from docparser.engines.glm_ocr import GlmOcrEngine, assemble_ocr_markdown
from docparser.engines.native import NativeEngine
from docparser.gating import ContentGate, ContentVerdict
from docparser.security import SecureIntake
from docparser.security.provenance import assess_for_doc_type
from docparser.errors import FastOcrUnavailable, NeedsOcr, OcrUnavailable, PipelineError
from docparser.extraction import EXTRACTORS, extract_id_fields, markdown_to_text, merge_extractions
from docparser.models import Classification, DocProfile, IdExtraction, PageOcr, PipelineResult
from docparser.outputs import build_outputs, write_outputs
from docparser.routing.profiler import profile_document
from docparser.utils import safe_name, sha256_file, write_json, write_text
from docparser.verification import (
    overall_accuracy, verify_basic_info_against_markdown, verify_id_fields, verify_tables_against_markdown,
)

log = logging.getLogger(__name__)

EventCallback = Callable[[str], None]


class ContentRejected(Exception):
    def __init__(self, verdict: ContentVerdict):
        super().__init__("content gate rejected the document")
        self.verdict = verdict


class DocumentPipeline:
    def __init__(self, config: Optional[PipelineConfig] = None, *, fast_ocr: Optional[RapidOcrEngine] = None,
                 glm: Optional[GlmOcrEngine] = None, on_event: Optional[EventCallback] = None):
        self.cfg = config or PipelineConfig()
        self.native = NativeEngine(self.cfg)
        self._fast = fast_ocr            # engines are created lazily: native documents never need OCR
        self._glm = glm
        self.on_event = on_event
        self._intake: Optional[SecureIntake] = None
        self._gate: Optional[ContentGate] = None

    @property
    def intake(self) -> SecureIntake:
        if self._intake is None:
            self._intake = SecureIntake(self.cfg, self._emit)
        return self._intake

    @property
    def gate(self) -> ContentGate:
        if self._gate is None:
            self._gate = ContentGate(self.cfg.content_gate, self.cfg.glm.host)
        return self._gate

    # ---- lazy engines --------------------------------------------------------
    @property
    def fast(self) -> RapidOcrEngine:
        if self._fast is None:
            self._fast = RapidOcrEngine(self.cfg.fast_ocr)
        return self._fast

    @property
    def glm(self) -> GlmOcrEngine:
        if self._glm is None:
            self._glm = GlmOcrEngine(self.cfg.glm, log_dir=Path(self.cfg.output_root) / "ollama_logs")
        return self._glm

    def _emit(self, msg: str) -> None:
        log.info(msg)
        if self.on_event:
            try:
                self.on_event(msg)
            except Exception:  # a broken UI callback must never break parsing
                log.debug("on_event callback failed", exc_info=True)

    # ---- public API ----------------------------------------------------------
    def profile(self, path: str | Path) -> DocProfile:
        return profile_document(path, self.cfg)

    def classify(self, path: str | Path) -> Tuple[DocProfile, Optional[Classification]]:
        """Profile + classify only (no extraction, nothing written to disk)."""
        prof = self.profile(path)
        cls, _, _ = self._classify(Path(path), prof, [], [])
        return prof, cls

    def process(self, path: str | Path, force: bool = False, *, passwords: Optional[List[str]] = None,
                original_name: Optional[str] = None, source: str = "api") -> PipelineResult:
        """Security gate -> (cache) -> profile -> classify -> content gate -> parse. Blocked files never reach a parser."""
        path = Path(path)
        t_start = time.perf_counter()
        rep = None
        work, display = path, original_name or path.name
        out_dir: Optional[Path] = None
        created_out = False
        try:
            if not path.exists():
                raise PipelineError(f"File not found: {path}")
            if self.cfg.security.enabled:
                rep = self.intake.admit(path, original_name=original_name, passwords=passwords, source=source)
                sec = rep.to_dict()
                if rep.decision == "block":
                    return PipelineResult(False, str(path), error="Blocked by security check: " + "; ".join(rep.reasons[:3]),
                                          status="blocked", security=sec, attempt_id=rep.attempt_id)
                if rep.decision == "needs_password":
                    msg = ("Password required." if not passwords else "The password was not accepted.")
                    return PipelineResult(False, str(path), error=msg, status="needs_password", security=sec,
                                          attempt_id=rep.attempt_id)
                work, display, digest = Path(rep.admitted_path), rep.filename, rep.sha256
            else:
                digest = sha256_file(path)
            out_dir = Path(self.cfg.output_root) / f"{safe_name(Path(display).stem)}__{digest[:8]}"
            created_out = not out_dir.exists()
            out_dir.mkdir(parents=True, exist_ok=True)
            res = self._process_admitted(work, display, digest, out_dir, force, rep, t_start)
            if res.status == "not_document":
                if created_out:
                    shutil.rmtree(out_dir, ignore_errors=True)
                if rep is not None and work.exists() and work != path:
                    work.unlink(missing_ok=True)       # a rejected upload is not retained
            return res
        except Exception as e:
            log.error("Failed to process %s: %s", display, e)
            log.debug("traceback", exc_info=True)
            self._audit(rep, "error", {"error": f"{type(e).__name__}: {e}"[:300]}, "error")
            return PipelineResult(False, str(path), error=f"{type(e).__name__}: {e}",
                                  security=rep.to_dict() if rep else {}, attempt_id=rep.attempt_id if rep else "")

    def _audit(self, rep, event: str, data: dict, decision: str = "") -> None:
        if rep is None or not self.cfg.security.audit or self.intake.audit is None:
            return
        try:
            self.intake.audit.append(rep.attempt_id, event, data, sha256=rep.sha256, filename=rep.filename,
                                     decision=decision)
        except Exception:
            log.debug("audit append failed", exc_info=True)

    def _gate_check(self, text: str, cls: Optional[Classification]) -> ContentVerdict:
        known = cls.confidence if cls is not None and cls.doc_type != "unknown" else 0.0
        return self.gate.check(text, known_type_conf=known)

    def _process_admitted(self, path: Path, display: str, digest: str, out_dir: Path, force: bool, rep, t_start: float
                          ) -> PipelineResult:
        sec_dict = rep.to_dict() if rep else {}
        attempt = rep.attempt_id if rep else ""
        cached = self._load_cache(path, out_dir, digest)
        if cached and not force and self.cfg.use_cache:
            self._emit("Loaded cached result")
            cached.security, cached.attempt_id = sec_dict, attempt
            self._audit(rep, "processed", {"status": "ok", "cached": True, "doc_type": cached.doc_type}, "ok")
            return cached

        timings: Dict[str, float] = {}
        fallbacks: List[str] = []
        warnings: List[str] = []
        if rep:
            warnings += [f"Security: {f.title}" for f in rep.findings if not f.advisory and f.severity != "info"]

        t0 = time.perf_counter()
        prof = self.profile(path)
        timings["profile"] = round(time.perf_counter() - t0, 2)
        self._emit(f"Profiled: {prof.kind}, {prof.page_count or '?'} page(s) - {prof.reason}")

        t0 = time.perf_counter()
        cls, session, text = self._classify(path, prof, fallbacks, warnings)
        timings["classify"] = round(time.perf_counter() - t0, 2)
        if cls:
            self._emit(f"Classified as {cls.label} (confidence {cls.confidence:.0%}, via {cls.method})")

        # content gate, pre-parse: free when we already hold the text (text layer / RapidOCR)
        verdict: Optional[ContentVerdict] = None
        if self.cfg.content_gate.enabled and len(text.split()) >= self.cfg.content_gate.min_words:
            self._emit("Checking that this is a document (not an article)...")
            verdict = self._gate_check(text, cls)
            if not verdict.allowed:
                return self._reject(rep, verdict, path)

        use_id_path = (cls is not None and cls.tier == "simple" and session is not None
                       and 0 < prof.page_count <= self.cfg.classifier.id_max_pages)
        try:
            if use_id_path:
                body = self._run_id_path(path, prof, cls, session, out_dir, digest, timings, fallbacks, warnings)
            else:
                body = self._run_general_path(path, prof, cls, out_dir, digest, timings, fallbacks, warnings,
                                              gate_pending=verdict is None)
        except ContentRejected as cr:
            return self._reject(rep, cr.verdict, path)
        verdict = verdict or body.get("gate")
        if verdict and verdict.warning:
            warnings.append(verdict.warning)

        # provenance: generator vs what is expected for this document type (advisory, never blocks)
        prov = dict(rep.provenance) if rep and rep.provenance else {}
        if prov:
            doc_type = body["classification"].get("doc_type", "unknown")
            adv = assess_for_doc_type(prov, doc_type, self.intake.learned)
            prov["findings"] = [f.to_dict() for f in adv]
            warnings += [f"Provenance: {f.title}" for f in adv if f.severity in ("medium", "high")]

        summary = body["summary"]
        summary["doc_type"] = body["classification"].get("doc_type", "unknown")
        summary["total_seconds"] = round(time.perf_counter() - t_start, 2)
        gate_dict = verdict.to_dict() if verdict else {}
        report = {
            "pipeline_version": __version__, "source": display, "sha256": digest,
            "config_key": self.cfg.cache_key(), "timestamp": datetime.now().isoformat(),
            "profile": {k: v for k, v in asdict(prof).items() if k != "pages"},
            "page_analysis": [asdict(pg) for pg in prof.pages],
            "route_used": body["route"], "fallbacks": fallbacks, "warnings": warnings,
            "classification": body["classification"], "id_fields": body["id_fields"],
            "ocr_pages": [{k: v for k, v in asdict(pg).items() if k != "markdown"} for pg in body["ocr_pages"]],
            "timings_sec": timings, "summary": summary, "files": body["files"],
            "security": {k: sec_dict.get(k) for k in ("verdict", "decision", "score", "findings", "isolation",
                                                       "encrypted", "decrypted", "attempt_id")} if sec_dict else {},
            "content_gate": gate_dict, "provenance": prov,
        }
        rpath = out_dir / "pipeline_report.json"
        write_json(rpath, report)
        body["files"]["report"] = str(rpath)
        self._audit(rep, "content_gate", gate_dict, "allow")
        self._audit(rep, "processed", {"status": "ok", "doc_type": summary["doc_type"], "route": body["route"],
                                       "out_dir": out_dir.name, "seconds": summary["total_seconds"]}, "ok")
        return PipelineResult(True, str(path), body["route"], str(out_dir), body["files"], summary,
                              doc_type=summary["doc_type"], classification=body["classification"],
                              id_fields=body["id_fields"], security=sec_dict, content_gate=gate_dict,
                              provenance=prov, attempt_id=attempt)

    def _reject(self, rep, verdict: ContentVerdict, path: Path) -> PipelineResult:
        self._emit("Rejected: not a document")
        self._audit(rep, "content_gate", verdict.to_dict(), "block")
        msg = "Not a document: " + (verdict.reasons[0] if verdict.reasons else "reads like an article/essay")
        return PipelineResult(False, str(path), error=msg, status="not_document", content_gate=verdict.to_dict(),
                              security=rep.to_dict() if rep else {}, attempt_id=rep.attempt_id if rep else "")

    def process_many(self, paths: List[str | Path], force: bool = False) -> List[PipelineResult]:
        """Each file is isolated: one bad upload never stops the batch."""
        return [self.process(p, force=force) for p in paths]

    # ---- stage: classification ---------------------------------------------
    def _classify(self, path: Path, prof: DocProfile, fallbacks: List[str], warnings: List[str]
                  ) -> Tuple[Optional[Classification], Optional[PageTextSession], str]:
        c = self.cfg
        if (not c.classifier.enabled or c.routing.force_route != "auto"
                or prof.kind not in ("pdf", "image") or prof.page_count == 0):
            return None, None, ""
        ocr = self.fast if c.fast_ocr.enabled else None
        session = PageTextSession(path, prof, c.fast_ocr, ocr)
        sample = list(range(1, min(c.classifier.sample_pages, prof.page_count) + 1))
        try:
            self._emit("Reading first page(s) for classification...")
            pages = session.get_many(sample)
        except FastOcrUnavailable as e:
            warnings.append(f"Classification skipped: {e}")
            return None, None, ""
        except Exception as e:  # OCR crashed on a weird image: classification is optional, parsing is not
            warnings.append(f"Classification failed ({type(e).__name__}: {e})")
            log.debug("classification failure", exc_info=True)
            return None, None, ""
        text = "\n".join(p.text for p in pages)
        method = "+".join(session.sources) or "none"
        return classify_text(text, c.classifier.min_confidence, method), session, text

    # ---- path A: simple ID cards -------------------------------------------
    def _run_id_path(self, path: Path, prof: DocProfile, cls: Classification, session: PageTextSession,
                     out_dir: Path, digest: str, timings: Dict[str, float], fallbacks: List[str],
                     warnings: List[str]) -> dict:
        c = self.cfg
        t0 = time.perf_counter()
        pages = list(range(1, prof.page_count + 1))
        page_texts = session.get_many(pages)
        fast_text = "\n".join(p.text for p in page_texts)
        engine = "+".join(session.sources)
        self._emit(f"Extracting {cls.label} fields...")
        extraction: IdExtraction = extract_id_fields(cls.doc_type, fast_text)
        source_text = fast_text
        document_md = "\n\n".join(f"<!-- page {p.page} -->\n\n{p.text}" for p in page_texts) + "\n"
        ocr_pages: List[PageOcr] = []
        route = "fast_id"

        if c.classifier.escalate_to_glm and extraction.needs_escalation(c.classifier.escalate_below):
            reason = (f"missing required {extraction.missing_required}" if extraction.missing_required
                      else f"missing {extraction.missing_expected}" if extraction.missing_expected
                      else f"low confidence {extraction.mean_confidence:.2f}")
            self._emit(f"Fast extraction incomplete ({reason}) - re-reading with GLM-OCR...")
            try:
                ocr_pages = self.glm.run(path, prof.kind, pages if prof.kind == "pdf" else None, out_dir,
                                         f"{digest}:{c.ocr_cache_key()}")
                glm_md = assemble_ocr_markdown(ocr_pages)
                glm_text = markdown_to_text(glm_md)
                extraction = merge_extractions(extraction, extract_id_fields(cls.doc_type, glm_text))
                source_text += "\n" + glm_text
                document_md += "\n---\n\n## GLM-OCR re-read\n\n" + glm_md
                fallbacks.append(f"fast-ocr -> glm-ocr ({reason})")
                engine += "+glm-ocr"
                route = "fast_id+glm"
            except (OcrUnavailable, PipelineError) as e:
                warnings.append(f"GLM-OCR escalation skipped: {e}")
        timings["extract"] = round(time.perf_counter() - t0, 2)

        files: Dict[str, str] = {}
        needs_review = bool(extraction.missing_required or extraction.missing_expected)
        id_payload = {"source_file": path.name, "document_type": cls.doc_type, "label": cls.label,
                      "needs_review": needs_review, **extraction.to_dict()}
        cls_payload = asdict(cls)
        write_text(out_dir / "document.md", document_md)
        write_json(out_dir / "id_fields.json", id_payload)
        write_json(out_dir / "classification.json", cls_payload)
        files.update(document_md=str(out_dir / "document.md"), id_fields=str(out_dir / "id_fields.json"),
                     classification=str(out_dir / "classification.json"))

        accuracy = None
        if c.verify:
            t0 = time.perf_counter()
            vr = verify_id_fields(extraction.fields, source_text)
            accuracy = vr["summary"]["overall_pass_rate"]
            write_json(out_dir / "dual_verification_report.json",
                       {"source_file": path.name, "verification_timestamp": datetime.now().isoformat(),
                        "overall_accuracy": accuracy, "id_fields_verification": vr})
            files["verification"] = str(out_dir / "dual_verification_report.json")
            timings["verify"] = round(time.perf_counter() - t0, 2)

        summary = {"route": route, "engine": engine, "pages": prof.page_count, "tables": 0, "table_rows": 0,
                   "key_value_pairs": len(extraction.fields), "paragraphs": 0,
                   "metadata_fields": list(extraction.fields), "overall_accuracy": accuracy,
                   "needs_review": needs_review, "classification_confidence": cls.confidence}
        return {"route": route, "summary": summary, "files": files, "classification": cls_payload,
                "id_fields": id_payload, "ocr_pages": ocr_pages}

    # ---- path B: everything else -----------------------------------------
    def _run_general_path(self, path: Path, prof: DocProfile, cls: Optional[Classification], out_dir: Path,
                          digest: str, timings: Dict[str, float], fallbacks: List[str],
                          warnings: List[str], gate_pending: bool = False) -> dict:
        c = self.cfg
        route = {"auto": prof.route}.get(c.routing.force_route, c.routing.force_route)
        if route == "ocr" and prof.kind not in ("pdf", "image"):
            raise PipelineError(f"OCR route only supports PDF and images, not '{prof.extension}'.")
        if route == "hybrid" and prof.kind != "pdf":
            route = "native"
        self._emit(f"Routing to {route.upper()} ({prof.reason})")

        t0 = time.perf_counter()
        markdown, engine, ocr_pages, route = self._parse(path, prof, route, out_dir, digest, fallbacks, warnings)
        timings["parse"] = round(time.perf_counter() - t0, 2)

        gate_verdict: Optional[ContentVerdict] = None
        if gate_pending and c.content_gate.enabled:
            self._emit("Checking that this is a document (not an article)...")
            gate_verdict = self._gate_check(markdown_to_text(markdown), cls)
            if not gate_verdict.allowed:
                raise ContentRejected(gate_verdict)

        # Post-parse classification labels documents that could not be classified up front
        # (spreadsheets, office files, scanned docs when RapidOCR is missing, long PDFs).
        if cls is None or cls.doc_type == "unknown":
            post = classify_text(markdown[:30000], c.classifier.min_confidence, "post_parse")
            if post.doc_type != "unknown" or cls is None:
                cls = post
                self._emit(f"Classified after parsing as {cls.label}")

        t0 = time.perf_counter()
        parser_label = {"docvortex": "DocVortex", "fallback": "Fallback parser (pdfplumber/pandas)",
                        "glm-ocr": f"GLM-OCR ({c.glm.model} via Ollama)"}.get(engine, engine)
        built = build_outputs(markdown, path.name, parser_label, route)
        files = write_outputs(out_dir, markdown, built, path.name)
        cls_payload = asdict(cls)
        write_json(out_dir / "classification.json", cls_payload)
        files["classification"] = str(out_dir / "classification.json")
        timings["extract"] = round(time.perf_counter() - t0, 2)

        accuracy = None
        if c.verify:
            t0 = time.perf_counter()
            tr = verify_tables_against_markdown(built["tables"], markdown)
            br = verify_basic_info_against_markdown(
                {"financial_metadata": built["meta"], "key_value_pairs": built["basic"]["key_value_pairs"],
                 "paragraphs": built["basic"]["paragraphs"]}, markdown)
            accuracy = overall_accuracy(tr, br)
            vpath = out_dir / "dual_verification_report.json"
            write_json(vpath, {"source_file": path.name, "verification_timestamp": datetime.now().isoformat(),
                               "overall_accuracy": accuracy, "tables_verification": tr,
                               "basic_info_verification": br})
            files["verification"] = str(vpath)
            timings["verify"] = round(time.perf_counter() - t0, 2)

        # An ID card that only got identified *after* parsing (RapidOCR missing/failed, or a long PDF) must
        # still yield its fields: run the same extractor over the parsed text.
        id_payload: dict = {}
        needs_review = False
        if (c.routing.force_route == "auto" and cls.tier == "simple" and cls.doc_type in EXTRACTORS
                and 0 < (prof.page_count or 1) <= c.classifier.id_max_pages):
            extraction = extract_id_fields(cls.doc_type, markdown_to_text(markdown))
            needs_review = bool(extraction.missing_required or extraction.missing_expected)
            id_payload = {"source_file": path.name, "document_type": cls.doc_type, "label": cls.label,
                          "needs_review": needs_review, **extraction.to_dict()}
            write_json(out_dir / "id_fields.json", id_payload)
            files["id_fields"] = str(out_dir / "id_fields.json")
            self._emit(f"Extracted {cls.label} fields from parsed text")

        summary = {"route": route, "engine": engine, "pages": prof.page_count or None,
                   "tables": len(built["tables"]), "table_rows": sum(t["row_count"] for t in built["tables"]),
                   "key_value_pairs": len(built["basic"]["key_value_pairs"]),
                   "paragraphs": len(built["basic"]["paragraphs"]),
                   "metadata_fields": list(built["meta"].keys()), "overall_accuracy": accuracy,
                   "needs_review": needs_review, "classification_confidence": cls.confidence}
        return {"route": route, "summary": summary, "files": files, "classification": cls_payload,
                "id_fields": id_payload, "ocr_pages": ocr_pages, "gate": gate_verdict}

    # ---- cache -------------------------------------------------------------
    def _load_cache(self, path: Path, out_dir: Path, digest: str) -> Optional[PipelineResult]:
        import json
        rp = out_dir / "pipeline_report.json"
        if not rp.exists():
            return None
        try:
            rep = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            return None
        if rep.get("sha256") == digest and rep.get("config_key") == self.cfg.cache_key():
            summary = rep.get("summary", {})
            return PipelineResult(True, str(path), rep.get("route_used", ""), str(out_dir),
                                  rep.get("files", {}), summary, cached=True,
                                  doc_type=summary.get("doc_type", "unknown"),
                                  classification=rep.get("classification", {}), id_fields=rep.get("id_fields", {}),
                                  content_gate=rep.get("content_gate", {}), provenance=rep.get("provenance", {}))
        return None

    # ---- general parsing (native | ocr | hybrid, with self-healing) -------
    def _parse(self, path: Path, prof: DocProfile, route: str, out_dir: Path, digest: str,
               fallbacks: List[str], warnings: List[str]):
        """Returns (markdown, engine, ocr_page_results, final_route)."""
        ocr_tag = f"{digest}:{self.cfg.ocr_cache_key()}"

        if route == "native":
            try:
                md, engine, warns = self.native.parse(path, out_dir, prof.kind)
                warnings += warns
                if prof.kind == "pdf" and len(md.strip()) < self.cfg.routing.min_native_chars:
                    raise NeedsOcr("native parse returned almost no text")
                return md, engine, [], "native"
            except NeedsOcr as e:
                if prof.kind not in ("pdf", "image"):
                    raise
                fallbacks.append(f"native -> ocr ({e})")
                self._emit(f"Native parse insufficient ({e}) - re-routing to GLM-OCR")
                route = "ocr"

        if route == "ocr":
            pages = list(range(1, prof.page_count + 1)) if prof.kind == "pdf" and prof.page_count else None
            if prof.kind == "pdf" and pages is None:
                pages = self._count_pdf_pages(path)
            results = self.glm.run(path, prof.kind, pages, out_dir, ocr_tag)
            md = assemble_ocr_markdown(results)
            if prof.kind == "pdf":
                prof.page_count = len(results) or prof.page_count
            return md, "glm-ocr", results, "ocr"

        if route == "hybrid":
            return self._parse_hybrid(path, prof, out_dir, ocr_tag, warnings)

        raise PipelineError(f"Unknown route '{route}'")

    @staticmethod
    def _count_pdf_pages(path: Path) -> List[int]:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(str(path))
        try:
            return list(range(1, len(pdf) + 1))
        finally:
            pdf.close()

    def _parse_hybrid(self, path: Path, prof: DocProfile, out_dir: Path, ocr_tag: str, warnings: List[str]):
        import pypdfium2 as pdfium

        # contiguous runs of the same page type -> segments (is_scanned, first, last), 1-based inclusive
        segments: List[Tuple[bool, int, int]] = []
        for i, f in enumerate([p.scanned for p in prof.pages], start=1):
            if segments and segments[-1][0] == f:
                segments[-1] = (f, segments[-1][1], i)
            else:
                segments.append((f, i, i))

        # OCR all scanned pages in one pass (one Ollama warm-up)
        ocr_results = self.glm.run(path, "pdf", prof.scanned_pages, out_dir, ocr_tag)
        by_page = {r.page_number: r for r in ocr_results}

        parts: List[str] = []
        engines = {"glm-ocr"}
        src = pdfium.PdfDocument(str(path))
        try:
            for k, (scanned, a, b) in enumerate(segments, start=1):
                if scanned:
                    parts.append(assemble_ocr_markdown([by_page[p] for p in range(a, b + 1) if p in by_page]).strip())
                    continue
                sub_dir = out_dir / f"native_seg_{k}"
                sub_dir.mkdir(exist_ok=True)
                sub_pdf = sub_dir / "segment.pdf"
                sub = pdfium.PdfDocument.new()
                sub.import_pages(src, list(range(a - 1, b)))
                sub.save(str(sub_pdf))
                sub.close()
                md, eng, warns = self.native.parse(sub_pdf, sub_dir, "pdf")
                engines.add(eng)
                warnings += warns
                md = md.replace("](images/", f"](native_seg_{k}/images/")
                parts.append(f"<!-- segment: native pages {a}-{b} -->\n\n{md.strip()}")
        finally:
            src.close()
        engine = "glm-ocr+" + "+".join(sorted(engines - {"glm-ocr"})) if len(engines) > 1 else "glm-ocr"
        return "\n\n---\n\n".join(p for p in parts if p) + "\n", engine, ocr_results, "hybrid"
