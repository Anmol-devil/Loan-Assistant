"""Stage 1 - bytes-only checks. No parser touches the file here, so a hostile file cannot attack this stage.

Streams the file once (bounded by `max_scan_mb`) looking for: test-virus string, PE stub, payload patterns,
PDF name tokens (with `#xx` obfuscation decoded), legacy-Office macro markers, encrypted-OOXML wrapper.
Then looks at the tail for data appended after the end-of-file marker (classic polyglot / dropper trick).
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

from docparser.config import SecurityConfig
from docparser.security.models import Finding
from docparser.security.signatures import EICAR, PAYLOAD_PATTERNS, PE_STUB

CHUNK = 4 << 20
OVERLAP = 256
PDF_KEYS = {"JavaScript", "JS", "Launch", "OpenAction", "AA", "EmbeddedFile", "EmbeddedFiles", "RichMedia", "XFA",
            "SubmitForm", "GoToR", "GoToE", "ImportData", "URI", "JBIG2Decode", "Encrypt", "ObjStm", "Sig", "ByteRange"}
_NAME = re.compile(rb"/((?:[A-Za-z0-9_]|#[0-9A-Fa-f]{2}){2,24})(?=[\s/<>\[\]()%])")
_HEX = re.compile(rb"#([0-9A-Fa-f]{2})")
_PAYLOAD = [(pid, sev, title, re.compile(rx.encode(), re.I | re.M)) for pid, sev, title, rx in PAYLOAD_PATTERNS]
_VBA16 = "_VBA_PROJECT".encode("utf-16-le")
_ENCPKG16 = "EncryptedPackage".encode("utf-16-le")
_APPENDED_SIGS = [(PE_STUB, "Windows executable"), (b"\x7fELF", "ELF executable"), (b"PK\x03\x04", "ZIP archive"),
                  (b"Rar!\x1a", "RAR archive"), (b"MZ\x90\x00", "Windows executable")]


def _decode_name(raw: bytes) -> str:
    return _HEX.sub(lambda m: bytes([int(m.group(1), 16)]), raw).decode("latin-1")


def static_scan(path: Path, detected: str, size: int, cfg: SecurityConfig) -> Tuple[List[Finding], Dict[str, Any]]:
    fs: List[Finding] = []
    facts: Dict[str, Any] = {"pdf": None, "ole": None}
    limit = cfg.max_scan_mb << 20
    seen_payload: set = set()
    names: Counter = Counter()
    obfuscated: set = set()
    eicar = pe_stub = vba = enc_pkg = xlm = False
    eof_count = 0
    linearized = False
    header_offset = -1
    pdf_version = ""
    is_pdf, is_ole = detected == "pdf", detected == "ole"

    with open(path, "rb") as f:
        prev, scanned, first = b"", 0, True
        while scanned < limit:
            chunk = f.read(CHUNK)
            if not chunk:
                break
            buf, skip = prev + chunk, len(prev)
            if first:
                header_offset = buf.find(b"%PDF-") if is_pdf else -1
                if header_offset >= 0:
                    mv = re.match(rb"%PDF-(\d\.\d)", buf[header_offset:header_offset + 12])
                    pdf_version = mv.group(1).decode() if mv else ""
                linearized = is_pdf and b"/Linearized" in buf[:2048]
            eicar = eicar or EICAR in buf
            pe_stub = pe_stub or (PE_STUB in buf and detected not in ("exec",))
            for pid, sev, title, rx in _PAYLOAD:
                if pid not in seen_payload and (m := rx.search(buf)) and m.end() > skip:
                    seen_payload.add(pid)
                    fs.append(Finding(f"payload.{pid}", sev, title, f"Found in the raw file bytes: {title}.", "payload",
                                      weight=60 if sev == "high" else -1))
            if is_pdf:
                eof_count += buf.count(b"%%EOF", skip - 4 if skip >= 4 else 0)
                for m in _NAME.finditer(buf):
                    if m.end() <= skip:
                        continue
                    raw = m.group(1)
                    dec = _decode_name(raw)
                    if dec in PDF_KEYS:
                        names[dec] += 1
                        if b"#" in raw:
                            obfuscated.add(dec)
            if is_ole:
                vba = vba or _VBA16 in buf or b"_VBA_PROJECT" in buf
                enc_pkg = enc_pkg or _ENCPKG16 in buf
                xlm = xlm or b"Auto_Open" in buf or "Auto_Open".encode("utf-16-le") in buf
            prev, first = buf[-OVERLAP:], False
            scanned += len(chunk)
    if scanned >= limit < size:
        fs.append(Finding("scan.truncated", "low", "Only the first part of a very large file was byte-scanned",
                          f"Scanned {limit >> 20} MB of {size >> 20} MB.", "payload"))

    if eicar:
        fs.append(Finding("av.eicar", "critical", "Antivirus test signature (EICAR) present",
                          "Standard anti-malware test string.", "payload"))
    if pe_stub:
        fs.append(Finding("payload.pe_stub", "critical", "Embedded Windows executable",
                          "DOS-stub text of a PE executable found inside a document file.", "payload"))

    if is_pdf:
        facts["pdf"] = {"keys": dict(names), "obfuscated": sorted(obfuscated), "eof_count": eof_count,
                        "header_offset": header_offset, "linearized": linearized,
                        "version": pdf_version}
        if obfuscated:
            fs.append(Finding("pdf.obfuscated_names", "high", "PDF uses hex-escaped keywords to hide features",
                              "Escaped names for: " + ", ".join(sorted(obfuscated)) + ". Legitimate generators do not do this.",
                              "pdf"))
        if header_offset > 8:
            fs.append(Finding("pdf.header_offset", "medium", "Data precedes the PDF header",
                              f"PDF header at byte {header_offset} (polyglot technique).", "pdf"))
    if is_ole:
        facts["ole"] = {"vba": vba, "encrypted_package": enc_pkg, "xlm_auto_open": xlm}
        if vba:
            fs.append(Finding("office.macro_legacy", "critical", "Document contains VBA macros",
                              "A VBA project is embedded in this legacy Office file.", "office"))
        if xlm:
            fs.append(Finding("office.xlm_auto_open", "high", "Excel 4.0 macro auto-open marker", "", "office"))

    fs.extend(_trailing_data(path, detected, size))
    return fs, facts


def _trailing_data(path: Path, detected: str, size: int) -> List[Finding]:
    """Anything after the format's own end marker (PDF %%EOF, JPEG FFD9, PNG IEND) is suspicious."""
    if detected not in ("pdf", "jpeg", "png"):
        return []
    tail_len = min(size, 16 << 20)
    with open(path, "rb") as f:
        f.seek(size - tail_len)
        tail = f.read()
    if detected == "pdf":
        i = tail.rfind(b"%%EOF")
        trailing = tail[i + 5:] if i >= 0 else b""
        if i < 0 and tail_len == size:
            return [Finding("pdf.no_eof", "low", "PDF has no end-of-file marker", "Truncated or malformed.", "pdf")]
    elif detected == "jpeg":
        i = tail.rfind(b"\xff\xd9")
        trailing = tail[i + 2:] if i >= 0 else b""
        if trailing[:3] == b"\xff\xd8\xff":          # multi-picture (MPO) phone photos append a second JPEG
            trailing = b""
    else:
        i = tail.rfind(b"IEND")
        trailing = tail[i + 8:] if i >= 0 else b""
    trailing = trailing.strip(b"\r\n\x00 \t")
    if not trailing:
        return []
    out: List[Finding] = []
    for sig, label in _APPENDED_SIGS:
        if sig in trailing:
            out.append(Finding("payload.appended_executable", "critical", f"{label} appended after end of {detected.upper()}",
                               f"{len(trailing)} bytes follow the end marker and contain a {label} signature.", "payload"))
            return out
    if len(trailing) > 1024 or (detected == "png" and len(trailing) > 16):
        out.append(Finding("payload.trailing_data", "medium", f"Unexplained data after end of {detected.upper()}",
                           f"{len(trailing)} bytes follow the format's end marker.", "payload"))
    return out
