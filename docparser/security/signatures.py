"""Byte signatures and content patterns. Pure data: shared by the parent (raw bytes) and handed to the
sandbox worker (decoded content: PDF JavaScript, OOXML parts, CSV text)."""
from __future__ import annotations

EICAR = b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
PE_STUB = b"This program cannot be run in DOS mode"

# (id, severity, title, regex[bytes-compatible, case-insensitive])
PAYLOAD_PATTERNS = [
    ("powershell", "high", "PowerShell launcher", r"powershell(\.exe)?\s+(-|/)(e|enc|encodedcommand|w\s+hidden|nop|ep\s+bypass)"),
    ("cmd_exec", "high", "Command interpreter invocation", r"\bcmd(\.exe)?\s*/[ck]\s"),
    ("mshta", "high", "mshta / HTA execution", r"\bmshta(\.exe)?\b"),
    ("wscript_shell", "high", "WScript.Shell object", r"wscript\.shell|scripting\.filesystemobject"),
    ("lolbin", "high", "Living-off-the-land binary", r"\b(regsvr32|rundll32|certutil|bitsadmin|msiexec)(\.exe)?\s+(/|-)"),
    ("download_exec", "high", "Download-and-execute pattern", r"(invoke-webrequest|downloadstring|downloadfile|urlmon|xmlhttp)"),
    ("js_eval_obf", "medium", "Obfuscated JavaScript (eval/unescape/fromCharCode)",
     r"eval\s*\(\s*(unescape|atob|String\.fromCharCode)|fromcharcode\s*\(\s*\d+\s*(,\s*\d+\s*){8,}"),
    ("html_script", "medium", "Embedded <script> / javascript: URI", r"<script\b|javascript\s*:"),
    ("shell_script_hdr", "high", "Shell script header", r"^#!\s*/(usr/)?bin/(env\s+)?(ba|z|k|c)?sh\b"),
    ("dde", "high", "DDE command (DDEAUTO / DDE field)", r"\bDDEAUTO\b|\bDDE\s+\"?c:"),
    ("csv_formula", "high", "Spreadsheet formula injection", r"(^|[\r\n,;\t])\s*[=+@-]\s*(cmd|powershell|mshta|hyperlink|dde)\b"),
]

# magic numbers that must never appear as the *content* of a document container member / appended data
EXEC_MAGIC = [
    (b"MZ", "Windows PE executable"),
    (b"\x7fELF", "ELF executable"),
    (b"\xfe\xed\xfa\xce", "Mach-O executable"), (b"\xfe\xed\xfa\xcf", "Mach-O executable"),
    (b"\xcf\xfa\xed\xfe", "Mach-O executable"), (b"\xca\xfe\xba\xbe", "Mach-O / Java class"),
    (b"#!", "script with shebang"),
]
ARCHIVE_MAGIC = [(b"PK\x03\x04", "ZIP archive"), (b"Rar!", "RAR archive"), (b"7z\xbc\xaf", "7-Zip archive"),
                 (b"\x1f\x8b", "gzip archive")]

EXEC_EXTENSIONS = {".exe", ".dll", ".scr", ".bat", ".cmd", ".com", ".msi", ".js", ".jse", ".vbs", ".vbe", ".wsf",
                   ".ps1", ".psm1", ".jar", ".hta", ".lnk", ".sh", ".apk", ".reg", ".cpl", ".pif", ".py", ".pyc"}
ARCHIVE_EXTENSIONS = {".zip", ".rar", ".7z", ".gz", ".tgz", ".tar", ".bz2", ".xz", ".iso", ".cab"}


def magic_label(head: bytes, table=EXEC_MAGIC) -> str | None:
    """MZ is only 2 bytes, so require the DOS-header e_lfanew sanity (or the stub text) to avoid false hits."""
    for sig, label in table:
        if head.startswith(sig):
            if sig == b"MZ" and not _looks_like_pe(head):
                continue
            return label
    return None


def _looks_like_pe(head: bytes) -> bool:
    """'MZ' alone is 2 bytes of text; a real PE has e_lfanew at 0x3C pointing at 'PE\\0\\0' (or the DOS stub text)."""
    if len(head) < 0x40:
        return False
    if PE_STUB in head[:1024]:
        return True
    e_lfanew = int.from_bytes(head[0x3C:0x40], "little")
    return e_lfanew + 4 <= len(head) and head[e_lfanew:e_lfanew + 4] == b"PE\x00\x00"
