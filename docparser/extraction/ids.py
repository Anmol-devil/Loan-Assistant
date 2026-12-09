"""Rule-based field extraction for simple ID cards (Aadhaar, PAN, Voter ID).

Input is plain text (PDF text layer, RapidOCR, or GLM-OCR markdown flattened by
`markdown_to_text`). Output is an IdExtraction with a confidence per field, plus which
required / expected fields are missing so the pipeline can decide to escalate to GLM-OCR.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Callable, Dict, List, Optional, Tuple

from docparser.extraction.validators import (
    EPIC_RE, PAN_ENTITY, PAN_RE, format_aadhaar, is_valid_aadhaar, repair_epic, repair_pan,
)
from docparser.models import FieldValue, IdExtraction

# ---------------------------------------------------------------------------
# text normalisation
# ---------------------------------------------------------------------------
def markdown_to_text(md: str) -> str:
    """Flatten GLM-OCR markdown (tables, comments, emphasis) to label/value-friendly lines."""
    out: List[str] = []
    for raw in md.splitlines():
        line = raw.strip()
        if not line or re.fullmatch(r"-{3,}", line) or re.match(r"<!--.*-->$", line):
            continue
        if line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(re.fullmatch(r":?-{3,}:?", c) for c in cells if c):
                continue
            cells = [c for c in cells if c]
            line = " : ".join(cells) if len(cells) == 2 else "  ".join(cells)
        line = re.sub(r"<[^>]+>", " ", line)
        line = re.sub(r"[*_`#>]+", "", line).strip()
        if line:
            out.append(line)
    return "\n".join(out)


def _lines(text: str) -> List[str]:
    return [" ".join(l.split()) for l in text.splitlines() if l.strip()]


# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------
_NAME_BLACKLIST = {
    "government", "govt", "india", "aadhaar", "aadhar", "authority", "unique", "identification", "income", "tax",
    "department", "permanent", "account", "number", "card", "election", "commission", "elector", "electors",
    "photo", "identity", "signature", "father", "mother", "husband", "name", "dob", "date", "birth", "male",
    "female", "address", "vid", "download", "issued", "enrolment", "enrollment", "year", "mobile", "gender",
    "sex", "epic", "voter", "assembly", "constituency", "part", "to", "of", "the", "and", "digitally", "signed",
}
_LABEL_START = re.compile(
    r"^(?:father|husband|mother|name|date of birth|dob|gender|sex|address|signature|permanent account|income tax|"
    r"govt|government|elector|age|assembly|part|आयकर|पिता|नाम|जन्म)\b", re.I)
_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})(?!\d)")


def _accept_name(s: str) -> Optional[str]:
    s = re.sub(r"\s+", " ", s.strip(" :-–—|.,"))
    if not re.fullmatch(r"[A-Za-z][A-Za-z .'\-]{1,49}", s):
        return None
    words = [w.strip(".'-").lower() for w in s.split()]
    if not words or any(w in _NAME_BLACKLIST for w in words):
        return None
    if sum(c.isalpha() for c in s) < 3:
        return None
    return s


def find_date(s: str) -> Optional[str]:
    for m in _DATE_RE.finditer(s):
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= d <= 31 and 1 <= mo <= 12 and 1900 <= y <= date.today().year:
            return f"{d:02d}/{mo:02d}/{y}"
    return None


def _accept_date(s: str) -> Optional[str]:
    return find_date(s)


def _after_label(lines: List[str], label_rx: "re.Pattern[str]", accept: Callable[[str], Optional[str]],
                 lookahead: int = 3, line_filter: Optional[Callable[[str], bool]] = None) -> Optional[str]:
    """Value on the same line after the label, else on one of the next `lookahead` lines."""
    for i, line in enumerate(lines):
        if line_filter and not line_filter(line):
            continue
        m = label_rx.search(line)
        if not m:
            continue
        rest = line[m.end():].strip(" :-–—|./")
        if rest:
            v = accept(rest)
            if v:
                return v
        for j in range(i + 1, min(i + 1 + lookahead, len(lines))):
            nxt = lines[j]
            if _LABEL_START.match(nxt):
                break                                   # ran into the next label: no value here
            v = accept(nxt)
            if v:
                return v
    return None


def _put(fields: Dict[str, FieldValue], name: str, value: Optional[str], conf: float, source: str) -> None:
    if value and (name not in fields or fields[name].confidence < conf):
        fields[name] = FieldValue(value, round(conf, 2), source)


def _gender(text: str) -> Optional[str]:
    m = re.search(r"(?<![A-Za-z])(female|male|transgender)(?![A-Za-z])", text, re.I)
    if m:
        return m.group(1).capitalize()
    if "महिला" in text:
        return "Female"
    if "पुरुष" in text:
        return "Male"
    return None


# ---------------------------------------------------------------------------
# Aadhaar
# ---------------------------------------------------------------------------
_AADHAAR_RE = re.compile(r"(?<!\d)([2-9]\d{3}\s?\d{4}\s?\d{4})(?!\s?\d{4}\b)(?!\d)")
_VID_RE = re.compile(r"\bvid\s*[:\-]?\s*((?:\d{4}\s?){4})", re.I)
_MASKED_RE = re.compile(r"(?<![A-Za-z0-9])([Xx*]{4}\s?[Xx*]{4}\s?\d{4})(?!\d)")
_PIN_RE = re.compile(r"(?<!\d)([1-9]\d{5})(?!\d)")
_DOB_LABEL = re.compile(r"\b(?:dob|d\.o\.b|date of birth|birth date)\b|जन्म\s*(?:तिथि|तारीख)", re.I)


def extract_aadhaar(text: str) -> IdExtraction:
    lines = _lines(text)
    flat = "\n".join(lines)
    fields: Dict[str, FieldValue] = {}
    notes: List[str] = []

    vid_m = _VID_RE.search(flat)
    vid_span = vid_m.span(1) if vid_m else None
    if vid_m:
        _put(fields, "vid", " ".join(re.findall(r"\d{4}", vid_m.group(1))), 0.9, "label")

    number = None
    for m in _AADHAAR_RE.finditer(flat):
        if vid_span and vid_span[0] <= m.start(1) < vid_span[1]:
            continue
        if is_valid_aadhaar(m.group(1)):
            number = m.group(1)
            _put(fields, "aadhaar_number", format_aadhaar(number), 0.97, "regex_validated")
            break
    if number is None:
        m = _MASKED_RE.search(flat)
        if m:
            _put(fields, "aadhaar_number", re.sub(r"\s+", " ", m.group(1)).upper().replace("*", "X"), 0.70, "regex_masked")
            notes.append("Aadhaar number is masked on the document.")
        else:
            m2 = re.search(r"aadhaar\s*(?:no\.?|number)?\s*[:\-]?\s*(\d{4}\s?\d{4}\s?\d{4})", flat, re.I)
            if m2:
                _put(fields, "aadhaar_number", format_aadhaar(m2.group(1)), 0.50, "label_unvalidated")
                notes.append("Aadhaar number failed the Verhoeff checksum - likely an OCR digit error.")

    # name: the English line just above the DOB / year-of-birth line
    dob_idx = next((i for i, l in enumerate(lines) if _DOB_LABEL.search(l) or re.search(r"year of birth", l, re.I)), None)
    name = None
    if dob_idx is not None:
        for j in range(dob_idx - 1, max(dob_idx - 4, -1), -1):
            name = _accept_name(lines[j])
            if name:
                _put(fields, "name", name, 0.80, "heuristic")
                break
    if "name" not in fields:                                  # e-Aadhaar letter: "To\n<Name>\nS/O ..."
        for i, l in enumerate(lines):
            if re.fullmatch(r"to:?", l, re.I) and i + 1 < len(lines):
                name = _accept_name(lines[i + 1])
                if name:
                    _put(fields, "name", name, 0.75, "heuristic")
                break

    dob = _after_label(lines, _DOB_LABEL, _accept_date, lookahead=1)
    if dob:
        _put(fields, "dob", dob, 0.90, "label")
    else:
        yob = re.search(r"year of birth\s*[:\-]?\s*((?:19|20)\d{2})", flat, re.I)
        if yob:
            _put(fields, "year_of_birth", yob.group(1), 0.85, "label")
        else:
            any_date = find_date(flat)
            if any_date:
                _put(fields, "dob", any_date, 0.55, "heuristic")

    g = _gender(flat)
    _put(fields, "gender", g, 0.85 if dob_idx is not None else 0.70, "regex")

    addr = re.search(r"address\s*[:\-]?\s*(.+?(?<!\d)([1-9]\d{5})(?!\d))", flat, re.I | re.S)
    if addr and len(addr.group(1)) <= 300:
        value = re.sub(r"\s+", " ", addr.group(1)).strip(" ,")
        _put(fields, "address", value, 0.75, "label")
        _put(fields, "pincode", addr.group(2), 0.90, "regex")
        co = re.match(r"((?:[SDWC])/[O]\s*:?\s*[A-Za-z .]+?)(?:,|\s{2,}|$)", value, re.I)
        if co:
            _put(fields, "care_of", co.group(1).strip(), 0.70, "regex")

    return _finalize("aadhaar", fields, notes)


# ---------------------------------------------------------------------------
# PAN
# ---------------------------------------------------------------------------
_NAME_LABEL = re.compile(r"\bname\b|नाम", re.I)
_FATHER_LABEL = re.compile(r"father'?s?\s*name|पिता", re.I)


def _find_pan(text: str) -> Tuple[Optional[str], float]:
    upper = text.upper()
    m = PAN_RE.search(upper)
    if m:
        return m.group(1), 0.97
    for tok in re.findall(r"[A-Z0-9]{10}", upper):
        if sum(c.isalpha() for c in tok[:5]) >= 3 and sum(c.isdigit() for c in tok[5:9]) >= 2:
            fixed = repair_pan(tok)
            if fixed:
                return fixed, 0.80
    return None, 0.0


def extract_pan(text: str) -> IdExtraction:
    lines = _lines(text)
    fields: Dict[str, FieldValue] = {}
    notes: List[str] = []

    pan, conf = _find_pan("\n".join(lines))
    if pan:
        _put(fields, "pan_number", pan, conf, "regex_validated" if conf > 0.9 else "regex_repaired")
        _put(fields, "holder_type", PAN_ENTITY.get(pan[3]), 0.95, "derived")
        if conf < 0.9:
            notes.append("PAN was corrected for likely OCR confusions (O/0, I/1, S/5, B/8).")

    name = _after_label(lines, _NAME_LABEL, _accept_name,
                        line_filter=lambda l: not _FATHER_LABEL.search(l))
    father = _after_label(lines, _FATHER_LABEL, _accept_name)
    if name:
        _put(fields, "name", name, 0.85, "label")
    if father:
        _put(fields, "father_name", father, 0.85, "label")
    if "name" not in fields and pan:                       # layout fallback: names follow the PAN line
        idx = next((i for i, l in enumerate(lines) if pan in l.upper().replace(" ", "")), None)
        if idx is not None:
            cands = [v for v in (_accept_name(l) for l in lines[idx + 1: idx + 8]) if v]
            if cands:
                _put(fields, "name", cands[0], 0.50, "heuristic")
                if len(cands) > 1 and "father_name" not in fields:
                    _put(fields, "father_name", cands[1], 0.45, "heuristic")

    dob = _after_label(lines, re.compile(r"date of birth|जन्म", re.I), _accept_date, lookahead=2)
    if dob:
        _put(fields, "dob", dob, 0.90, "label")
    else:
        _put(fields, "dob", find_date("\n".join(lines)), 0.55, "heuristic")

    return _finalize("pan", fields, notes)


# ---------------------------------------------------------------------------
# Voter ID (EPIC)
# ---------------------------------------------------------------------------
_RELATION_LABEL = re.compile(r"(father|husband|mother)'?s?\s*name|relation(?:'?s)?\s*name", re.I)
_ELECTOR_NAME_LABEL = re.compile(r"elector'?s?\s*name|\bname\b", re.I)


def extract_voter_id(text: str) -> IdExtraction:
    lines = _lines(text)
    flat = "\n".join(lines)
    fields: Dict[str, FieldValue] = {}
    notes: List[str] = []

    upper = flat.upper()
    m = EPIC_RE.search(upper)
    if m:
        _put(fields, "epic_number", m.group(1), 0.97, "regex_validated")
    else:
        for tok in re.findall(r"[A-Z0-9]{10}", upper):
            if sum(c.isalpha() for c in tok[:3]) >= 2 and sum(c.isdigit() for c in tok[3:]) >= 4:
                fixed = repair_epic(tok)
                if fixed:
                    _put(fields, "epic_number", fixed, 0.80, "regex_repaired")
                    notes.append("EPIC number was corrected for likely OCR confusions.")
                    break

    name = _after_label(lines, _ELECTOR_NAME_LABEL, _accept_name,
                        line_filter=lambda l: not _RELATION_LABEL.search(l))
    _put(fields, "name", name, 0.85, "label")

    rel_value = _after_label(lines, _RELATION_LABEL, _accept_name)
    if rel_value:
        _put(fields, "relation_name", rel_value, 0.85, "label")
        rm = _RELATION_LABEL.search(flat)
        if rm and rm.group(1):
            _put(fields, "relation_type", rm.group(1).capitalize(), 0.90, "label")

    _put(fields, "gender", _gender(flat), 0.80, "regex")
    dob = _after_label(lines, re.compile(r"date of birth|\bdob\b", re.I), _accept_date, lookahead=1)
    _put(fields, "dob", dob, 0.88, "label")
    age = re.search(r"\bage\b[^0-9]{0,15}(\d{2,3})\b", flat, re.I)
    if age and "dob" not in fields:
        _put(fields, "age", age.group(1), 0.80, "label")

    addr = re.search(r"address\s*[:\-]?\s*(.+?(?<!\d)[1-9]\d{5}(?!\d))", flat, re.I | re.S)
    if addr and len(addr.group(1)) <= 300:
        _put(fields, "address", re.sub(r"\s+", " ", addr.group(1)).strip(" ,"), 0.75, "label")
    ac = re.search(r"assembly constituency[^:\n]{0,20}[:\-]?\s*([^\n]{3,60})", flat, re.I)
    if ac:
        _put(fields, "assembly_constituency", ac.group(1).strip(" :-"), 0.70, "label")

    return _finalize("voter_id", fields, notes)


# ---------------------------------------------------------------------------
# registry + finalisation
# ---------------------------------------------------------------------------
REQUIRED = {"aadhaar": ["aadhaar_number"], "pan": ["pan_number"], "voter_id": ["epic_number"]}


def _expected_missing(doc_type: str, fields: Dict[str, FieldValue]) -> List[str]:
    if doc_type == "aadhaar":
        if "address" in fields:                      # back side of the card: only the number is expected
            return []
        miss = [] if "name" in fields else ["name"]
        if "dob" not in fields and "year_of_birth" not in fields:
            miss.append("dob")
        return miss
    if doc_type == "pan":
        return [f for f in ("name", "dob") if f not in fields]
    if doc_type == "voter_id":
        return [f for f in ("name",) if f not in fields]
    return []


def _finalize(doc_type: str, fields: Dict[str, FieldValue], notes: List[str]) -> IdExtraction:
    return IdExtraction(
        doc_type=doc_type, fields=fields,
        missing_required=[f for f in REQUIRED.get(doc_type, []) if f not in fields],
        missing_expected=_expected_missing(doc_type, fields), notes=notes)


EXTRACTORS: Dict[str, Callable[[str], IdExtraction]] = {
    "aadhaar": extract_aadhaar, "pan": extract_pan, "voter_id": extract_voter_id,
}


def extract_id_fields(doc_type: str, text: str) -> IdExtraction:
    fn = EXTRACTORS.get(doc_type)
    if fn is None:
        raise KeyError(f"No ID extractor registered for '{doc_type}'")
    return fn(text)


def merge_extractions(primary: IdExtraction, secondary: IdExtraction) -> IdExtraction:
    """Union of both extractions; for a field present in both keep the higher-confidence value."""
    fields = dict(primary.fields)
    for k, v in secondary.fields.items():
        if k not in fields or v.confidence > fields[k].confidence:
            fields[k] = v
    notes = list(dict.fromkeys(primary.notes + secondary.notes))
    return _finalize(primary.doc_type, fields, notes)
