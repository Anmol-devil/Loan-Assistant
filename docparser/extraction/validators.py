"""Checksum / format validators for Indian identity documents."""
from __future__ import annotations

import re
from typing import Optional

# Verhoeff algorithm tables (UIDAI uses it for the 12th Aadhaar digit).
_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]
_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]


def verhoeff_valid(number: str) -> bool:
    if not number.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def digits_only(s: str) -> str:
    return re.sub(r"\D", "", s or "")


def is_valid_aadhaar(value: str) -> bool:
    d = digits_only(value)
    return len(d) == 12 and d[0] in "23456789" and verhoeff_valid(d)


def format_aadhaar(value: str) -> str:
    d = digits_only(value)
    return f"{d[:4]} {d[4:8]} {d[8:]}" if len(d) == 12 else value


# 4th character of a PAN encodes the holder type.
PAN_ENTITY = {
    "P": "Individual", "C": "Company", "H": "Hindu Undivided Family", "F": "Firm / LLP",
    "A": "Association of Persons", "T": "Trust", "B": "Body of Individuals",
    "L": "Local Authority", "J": "Artificial Juridical Person", "G": "Government",
}
PAN_RE = re.compile(r"\b([A-Z]{3}[PCHFATBLJG][A-Z]\d{4}[A-Z])\b")
EPIC_RE = re.compile(r"\b([A-Z]{3}\d{7})\b")


def is_valid_pan(value: str) -> bool:
    return bool(PAN_RE.fullmatch((value or "").strip().upper()))


def is_valid_epic(value: str) -> bool:
    return bool(EPIC_RE.fullmatch((value or "").strip().upper()))


# OCR confuses these glyphs; fix them only in positions where the format demands a letter/digit.
_TO_DIGIT = str.maketrans({"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "B": "8", "G": "6"})
_TO_ALPHA = str.maketrans({"0": "O", "1": "I", "2": "Z", "5": "S", "8": "B", "6": "G"})


def repair_pan(token: str) -> Optional[str]:
    """Fix common OCR confusions in a 10-char PAN-shaped token (AAAAA9999A)."""
    t = re.sub(r"[^A-Z0-9]", "", (token or "").upper())
    if len(t) != 10:
        return None
    fixed = t[:5].translate(_TO_ALPHA) + t[5:9].translate(_TO_DIGIT) + t[9].translate(_TO_ALPHA)
    return fixed if is_valid_pan(fixed) else None


def repair_epic(token: str) -> Optional[str]:
    """Fix common OCR confusions in a voter-ID EPIC token (AAA9999999)."""
    t = re.sub(r"[^A-Z0-9]", "", (token or "").upper())
    if len(t) != 10:
        return None
    fixed = t[:3].translate(_TO_ALPHA) + t[3:].translate(_TO_DIGIT)
    return fixed if is_valid_epic(fixed) else None
