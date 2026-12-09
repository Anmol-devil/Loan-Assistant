"""Magic-byte file typing, extension policy and file-name hygiene. Bytes only - no parsers."""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import List, Tuple

from docparser.security.models import Finding
from docparser.security.signatures import ARCHIVE_EXTENSIONS, EXEC_EXTENSIONS, magic_label

HEAD_BYTES = 8192

# extension -> detected types that are acceptable for it
EXT_EXPECTS = {
    ".pdf": {"pdf"}, ".png": {"png"}, ".jpg": {"jpeg"}, ".jpeg": {"jpeg"}, ".tif": {"tiff"}, ".tiff": {"tiff"},
    ".bmp": {"bmp"}, ".webp": {"webp"}, ".gif": {"gif"},
    ".xlsx": {"zip"}, ".xlsm": {"zip"}, ".docx": {"zip"}, ".pptx": {"zip"}, ".docm": {"zip"},
    ".xls": {"ole", "zip", "text"}, ".doc": {"ole"}, ".ppt": {"ole"},
    ".csv": {"text"}, ".tsv": {"text"}, ".txt": {"text"}, ".md": {"text"},
}
IMAGE_TYPES = {"png", "jpeg", "tiff", "bmp", "webp", "gif"}
_BIDI = re.compile("[‪-‮⁦-⁩​-‏﻿]")


def read_head(path: Path, n: int = HEAD_BYTES) -> bytes:
    with open(path, "rb") as f:
        return f.read(n)


def detect_type(head: bytes) -> str:
    """pdf png jpeg gif bmp webp tiff zip ole exec script html rtf text unknown."""
    if not head:
        return "empty"
    if b"%PDF-" in head[:1024]:
        return "pdf"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if head[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        return "tiff"
    if head[:2] == b"BM" and len(head) > 14:
        return "bmp"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head.startswith(b"PK\x03\x04") or head.startswith(b"PK\x05\x06"):
        return "zip"
    if head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return "ole"
    if head.startswith(b"{\\rtf"):
        return "rtf"
    if magic_label(head):
        return "exec"
    lower = head[:2048].lower().lstrip()
    if lower.startswith((b"<!doctype html", b"<html", b"<script", b"<svg", b"<?xml")) or b"<script" in lower:
        return "html"
    if b"\x00" not in head:
        return "text"
    return "unknown"


def sanitize_filename(name: str, max_len: int = 120) -> Tuple[str, List[Finding]]:
    """Display-safe name + findings about tricks (path parts, control/bidi characters, double extensions)."""
    fs: List[Finding] = []
    raw = name or "upload"
    if "\x00" in raw or _BIDI.search(raw) or any(ord(c) < 32 for c in raw):
        fs.append(Finding("name.control_chars", "medium", "File name contains hidden/control characters",
                          "Right-to-left override and similar characters are used to disguise extensions.",
                          "filetype"))
    if "/" in raw or "\\" in raw or ".." in Path(raw).parts:
        fs.append(Finding("name.path_parts", "low", "File name contains path separators", "Path was stripped.", "filetype"))
    base = re.split(r"[\\/]", raw)[-1]
    base = _BIDI.sub("", unicodedata.normalize("NFKC", base))
    base = re.sub(r"[\x00-\x1f]", "", base)
    base = re.sub(r"[^\w\-. ()\[\]]", "_", base, flags=re.UNICODE).strip(" .") or "upload"
    stem, ext = Path(base).stem, Path(base).suffix.lower()
    if len(base) > max_len:
        base = stem[: max_len - len(ext)] + ext
    parts = [p.lower() for p in Path(base).suffixes]
    if len(parts) >= 2 and any(p in EXEC_EXTENSIONS | ARCHIVE_EXTENSIONS for p in parts[:-1]):
        fs.append(Finding("name.double_extension", "high", "Double extension hides an executable/archive type",
                          f"'{base}' has inner extension {parts[-2]}.", "filetype"))
    return base, fs


def check_type(display_name: str, detected: str, allowed_ext: List[str]) -> List[Finding]:
    """Extension allow-list and extension vs real content type."""
    fs: List[Finding] = []
    ext = Path(display_name).suffix.lower()
    if ext in EXEC_EXTENSIONS or ext in ARCHIVE_EXTENSIONS or ext not in {e.lower() for e in allowed_ext}:
        fs.append(Finding("filetype.unsupported", "high", f"File type '{ext or '(none)'}' is not accepted",
                          "Only documents and images are accepted (" + ", ".join(sorted(allowed_ext)) + ").",
                          "filetype", blocking=True))
        return fs
    if detected in ("exec", "script"):
        fs.append(Finding("filetype.executable_disguised", "critical", "Executable disguised as a document",
                          f"Content is {detected} but the name says '{ext}'.", "filetype"))
        return fs
    if detected == "empty":
        fs.append(Finding("filetype.empty", "high", "File is empty", "", "filetype", blocking=True))
        return fs
    expected = EXT_EXPECTS.get(ext)
    if expected and detected not in expected:
        both_img = detected in IMAGE_TYPES and expected <= IMAGE_TYPES
        sev, w = ("info", 0) if both_img else ("medium", 20)
        if detected in ("zip", "ole", "unknown", "html", "rtf") and not (ext in (".xls",) and detected in ("ole", "zip")):
            sev, w = "high", 40
        fs.append(Finding("filetype.mismatch", sev, "File content does not match its extension",
                          f"Extension '{ext}' but content looks like '{detected}'.", "filetype", weight=w))
    return fs
