"""Facts -> findings. Pure functions (no I/O, no subprocess), so every rule is unit-testable.

Inputs: static facts (bytes-only stage), worker facts (sandbox stage), SandboxResult flags, SecurityConfig.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from docparser.config import SecurityConfig
from docparser.security.models import Finding, ScanReport

_EXEC_MAGIC_HEX = {"4d5a": "Windows executable", "7f454c46": "ELF executable", "2321": "script", "504b0304": "ZIP archive"}


def sandbox_findings(res) -> List[Finding]:
    fs: List[Finding] = []
    if res.timed_out:
        fs.append(Finding("sandbox.timeout", "critical", "Parser exceeded its time/CPU budget in the sandbox",
                          res.detail + " - typical of a decompression/algorithmic bomb.", "sandbox"))
    if res.oom:
        fs.append(Finding("sandbox.memory", "critical", "Parser exceeded its memory budget in the sandbox",
                          "Typical of an image/PDF/zip memory bomb.", "sandbox"))
    if res.crashed and not (res.timed_out or res.oom):
        fs.append(Finding("sandbox.crash", "critical", "Parser crashed on this file",
                          res.detail + " - a file that crashes a parser must never reach it in the main process.",
                          "sandbox"))
    return fs


def evaluate_facts(facts: Dict[str, Any], static: Dict[str, Any], cfg: SecurityConfig) -> List[Finding]:
    fs: List[Finding] = []
    for e in facts.get("errors", []):
        if "MemoryError" in e:
            fs.append(Finding("sandbox.memory", "critical", "Parser ran out of memory", e, "sandbox"))
        else:
            fs.append(Finding("parse.error", "low", "File could not be fully parsed", e, "sandbox"))
    for h in facts.get("payload_hits", []):
        # command-execution / injection strings inside a document are never legitimate: block-level weight
        w = 60 if h["severity"] == "high" else -1
        fs.append(Finding(f"payload.{h['id']}", h["severity"], h["title"], f"Found inside {h['where']}.", "payload", weight=w))
    if facts.get("pdf"):
        fs += _pdf(facts["pdf"], static.get("pdf") or {}, cfg)
    if facts.get("zip"):
        fs += _zip(facts["zip"], cfg)
    if facts.get("image"):
        fs += _image(facts["image"], cfg)
    if facts.get("text") and facts["text"].get("nul_ratio", 0) > 0.01:
        fs.append(Finding("text.binary", "high", "Text/CSV file contains binary data",
                          f"{facts['text']['nul_ratio']:.1%} NUL bytes.", "filetype"))
    ole = facts.get("ole") or {}
    if ole.get("decrypt_unavailable"):
        fs.append(Finding("encryption.tool_missing", "low", "Encrypted Office file but decryption tool is missing",
                          ole["decrypt_unavailable"], "encryption", advisory=True))
    return fs


# ------------------------------------------------------------------ PDF
def _pdf(w: Dict[str, Any], raw: Dict[str, Any], cfg: SecurityConfig) -> List[Finding]:
    fs: List[Finding] = []
    if w.get("needs_password"):
        return fs
    # prefer the parser's object-level counts; fall back to the raw-byte counts if pypdf could not parse the file
    counts: Dict[str, int] = dict(w.get("counts") or {}) if w.get("parsed") else dict(raw.get("keys") or {})
    if w.get("parsed"):
        for k in ("Launch", "RichMedia", "XFA", "SubmitForm", "GoToR", "GoToE", "ImportData"):
            counts[k] = max(counts.get(k, 0), 0)
    else:
        fs.append(Finding("pdf.unparsable", "low", "PDF structure could not be parsed",
                          "Falling back to raw-byte indicators only.", "pdf"))
    js = counts.get("JavaScript", 0) + counts.get("JS", 0)
    auto = counts.get("OpenAction", 0) + counts.get("AA", 0)
    if counts.get("Launch", 0):
        fs.append(Finding("pdf.launch", "critical", "PDF can launch an external program",
                          f"{counts['Launch']} /Launch action(s).", "pdf"))
    if js:
        fs.append(Finding("pdf.javascript", "high", "PDF contains JavaScript",
                          f"{js} script reference(s). Statements, ID cards and slips do not need scripts.", "pdf"))
    if auto:
        fs.append(Finding("pdf.auto_action", "medium", "PDF runs an action automatically on open",
                          f"{auto} OpenAction/AA entries.", "pdf"))
    if js and auto:
        fs.append(Finding("pdf.auto_js", "high", "JavaScript runs automatically when the PDF opens", "", "pdf"))
    if counts.get("RichMedia", 0) or counts.get("Movie", 0) or counts.get("Sound", 0) or counts.get("Rendition", 0):
        fs.append(Finding("pdf.rich_media", "high", "PDF embeds Flash/video/audio content", "", "pdf"))
    if counts.get("XFA", 0):
        fs.append(Finding("pdf.xfa", "medium", "PDF uses XFA forms (large historical attack surface)", "", "pdf"))
    if counts.get("SubmitForm", 0) or counts.get("ImportData", 0):
        fs.append(Finding("pdf.form_submit", "medium", "PDF can send or import form data", "", "pdf"))
    if counts.get("GoToR", 0) or counts.get("GoToE", 0):
        fs.append(Finding("pdf.remote_goto", "medium", "PDF jumps into other/remote files", "", "pdf"))
    emb = w.get("embedded") or []
    emb_files = [e for e in emb if "magic_hex" in e] or ([{}] * counts.get("EmbeddedFile", 0))
    if emb_files:
        bad = [e for e in emb_files if any(e.get("magic_hex", "").startswith(h) for h in ("4d5a", "7f454c46", "2321", "504b0304"))]
        if bad:
            kind = next(l for h, l in _EXEC_MAGIC_HEX.items() if bad[0]["magic_hex"].startswith(h))
            fs.append(Finding("pdf.embedded_executable", "critical", f"PDF carries an embedded {kind}", "", "pdf"))
        else:
            names = [e["name"] for e in emb if "name" in e][:3]
            fs.append(Finding("pdf.embedded_files", "medium", "PDF carries embedded file attachment(s)",
                              ", ".join(names) or f"{len(emb_files)} attachment(s)", "pdf"))
    if w.get("pages", 0) > cfg.max_pdf_pages:
        fs.append(Finding("pdf.too_many_pages", "high", "Unusually many pages", f"{w['pages']} > {cfg.max_pdf_pages}.", "pdf"))
    if w.get("objects_truncated") or w.get("objects", 0) > cfg.max_pdf_objects:
        fs.append(Finding("pdf.too_many_objects", "high", "Unusually many PDF objects",
                          f"{w.get('objects')} objects (limit {cfg.max_pdf_objects}).", "pdf"))
    if w.get("page_size_max_pt", 0) > 14400:                      # 200 inches
        fs.append(Finding("pdf.huge_page", "high", "Absurd page dimensions (render bomb)",
                          f"{w['page_size_max_pt']:.0f} pt.", "pdf"))
    if w.get("render_ok") is False:
        fs.append(Finding("pdf.render_failed", "low", "PDF could not be opened/rendered", w.get("render_error", ""), "pdf"))
    if counts.get("URI", 0):
        fs.append(Finding("pdf.links", "info", f"PDF contains {counts['URI']} link(s)", ", ".join(w.get("uris", [])[:3]), "pdf"))
    return fs


# ------------------------------------------------------------------ ZIP / OOXML
def _zip(z: Dict[str, Any], cfg: SecurityConfig) -> List[Finding]:
    fs: List[Finding] = []
    mb = 1 << 20
    if z.get("too_many_entries") or z.get("entries", 0) > cfg.max_zip_entries * 10:
        fs.append(Finding("zip.entries_bomb", "critical", "Container holds an absurd number of entries", f"{z.get('entries')}", "container"))
    elif z.get("entries", 0) > cfg.max_zip_entries:
        fs.append(Finding("zip.many_entries", "high", "Container holds very many entries", f"{z['entries']} > {cfg.max_zip_entries}.", "container"))
    if z.get("total_uncompressed", 0) > cfg.max_uncompressed_mb * mb:
        fs.append(Finding("zip.size_bomb", "critical", "Container expands to a huge size (zip bomb)",
                          f"{z['total_uncompressed'] / mb:.0f} MB uncompressed > {cfg.max_uncompressed_mb} MB.", "container"))
    if z.get("total_uncompressed", 0) > cfg.ratio_min_total_mb * mb and z.get("ratio", 0) > cfg.max_ratio:
        fs.append(Finding("zip.ratio_bomb", "critical", "Extreme compression ratio (zip bomb)",
                          f"ratio {z['ratio']}:1 on {z['total_uncompressed'] / mb:.0f} MB.", "container"))
    elif z.get("max_entry_ratio", 0) > cfg.max_ratio:
        fs.append(Finding("zip.entry_ratio", "high", "A member expands by an extreme ratio", f"{z['max_entry_ratio']}:1", "container"))
    if z.get("overlap"):
        fs.append(Finding("zip.overlap", "critical", "Overlapping archive entries (overlap zip bomb)", "", "container"))
    if z.get("traversal"):
        fs.append(Finding("zip.path_traversal", "critical", "Archive paths escape the extraction folder (zip-slip)",
                          ", ".join(z["traversal"][:3]), "container"))
    if z.get("exec_members") or z.get("magic_members"):
        names = z.get("exec_members", []) + [m["name"] for m in z.get("magic_members", []) if m["kind"] in ("pe", "elf", "macho", "script")]
        if names:
            fs.append(Finding("zip.executable_member", "critical", "Container holds an executable or script",
                              ", ".join(names[:3]), "container"))
        arch = [m["name"] for m in z.get("magic_members", []) if m["kind"] in ("zip", "archive")]
        if arch and not z.get("is_ooxml"):
            fs.append(Finding("zip.nested_archive", "high", "Nested archive inside container", ", ".join(arch[:3]), "container"))
    if z.get("nested_archives"):
        fs.append(Finding("zip.nested_archive_name", "high", "Archive file inside a document container",
                          ", ".join(z["nested_archives"][:3]), "container"))
    if z.get("encrypted_entries"):
        fs.append(Finding("zip.encrypted_entries", "high", "Container has encrypted members (content hidden from scanning)",
                          f"{z['encrypted_entries']} member(s).", "container"))
    if z.get("oversize_parts"):
        fs.append(Finding("zip.oversize_part", "high", "A document part is abnormally large", ", ".join(z["oversize_parts"][:3]), "container"))
    if not z.get("is_ooxml"):
        fs.append(Finding("zip.not_ooxml", "high", "ZIP is not a valid Office document",
                          "Missing [Content_Types].xml / main part: this is a generic archive.", "container"))
        return fs
    if z.get("vba"):
        fs.append(Finding("office.macro", "critical", "Document contains VBA macros", "vbaProject.bin present.", "office"))
    if z.get("activex"):
        fs.append(Finding("office.activex", "high", "Document embeds ActiveX controls", f"{z['activex']} part(s).", "office"))
    if z.get("embeddings"):
        fs.append(Finding("office.embedded_objects", "medium", "Document embeds OLE/package objects", ", ".join(z["embeddings"][:3]), "office"))
    if z.get("dde"):
        fs.append(Finding("office.dde", "high", "Document uses DDE (command execution via fields)", "", "office", weight=60))
    if z.get("dtd"):
        fs.append(Finding("xml.dtd", "high", "XML part declares DTD/entities (XXE / entity-expansion bomb)", ", ".join(z["dtd"][:3]), "office", weight=60))
    for r in z.get("external_rels", []):
        t, tgt = r["type"].lower(), r["target"]
        local = tgt.lower().startswith(("file:", "\\\\", "//")) or tgt[:2].lower().replace(":", "") in ("c", "d")
        if t == "attachedtemplate":
            fs.append(Finding("office.remote_template", "high", "Document pulls a remote template (template injection)", tgt[:120], "office", weight=60))
        elif t in ("oleobject", "frame", "subdocument", "externallink") or local:
            fs.append(Finding("office.external_object", "high" if local or t == "oleobject" else "medium",
                              "Document references an external object", f"{t}: {tgt[:120]}", "office"))
    return fs


# ------------------------------------------------------------------ images
def _image(i: Dict[str, Any], cfg: SecurityConfig) -> List[Finding]:
    fs: List[Finding] = []
    if i.get("open_error"):
        fs.append(Finding("image.undecodable", "medium", "Image could not be opened", i["open_error"], "image"))
        return fs
    if i.get("megapixels", 0) > cfg.max_image_megapixels:
        fs.append(Finding("image.pixel_bomb", "critical", "Image is enormous for its file size (decompression bomb)",
                          f"{i['width']}x{i['height']} = {i['megapixels']} MP > {cfg.max_image_megapixels} MP.", "image"))
    if i.get("frames", 1) > cfg.max_image_frames:
        fs.append(Finding("image.frame_bomb", "high", "Image has an absurd number of frames", f"{i['frames']}", "image"))
    if i.get("decode_error"):
        fs.append(Finding("image.decode_error", "medium", "Image data is corrupt", i["decode_error"], "image"))
    return fs


# ------------------------------------------------------------------ verdict + policy
def decide(report: ScanReport, cfg: SecurityConfig) -> None:
    """Fill verdict, score, decision and reasons from report.findings."""
    scored = [f for f in report.findings if not f.advisory]
    report.score = min(100, sum(f.weight for f in scored))
    blocking = [f for f in scored if f.blocking]
    unsupported = [f for f in blocking if f.code in ("filetype.unsupported", "filetype.empty", "file.too_large")]
    malicious_block = [f for f in blocking if f not in unsupported]
    if malicious_block or report.score >= cfg.block_score:
        report.verdict = "malicious"
    elif unsupported:
        report.verdict = "unsupported"
    elif report.score >= cfg.review_score:
        report.verdict = "suspicious"
    else:
        report.verdict = "clean"

    block = report.verdict in ("malicious", "unsupported") or (report.verdict == "suspicious" and cfg.policy == "strict")
    report.decision = "block" if block else "allow"
    if block:
        top = sorted(malicious_block or unsupported or scored, key=lambda f: -f.weight)
        report.reasons = [f"{f.title}" + (f" ({f.detail})" if f.detail else "") for f in top[:5]]
        if not top:
            report.reasons = [f"Risk score {report.score} reached the strict-policy threshold."]
    elif report.verdict == "suspicious":
        report.reasons = [f.title for f in sorted(scored, key=lambda f: -f.weight)[:4]]
