"""Financial / payroll metadata: candidates -> validation -> ranking."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

# (field, label regex matched against the lower-cased label). Order matters: first match wins.
FIELD_LABELS: List[Tuple[str, str]] = [
    ("branch_code", r"branch\s*code|sol\s*id"),
    ("employee_name", r"employee\s*name|name\s*of\s*(the\s*)?employee|emp\.?\s*name"),
    ("employee_id", r"employee\s*(id|code|no|number)|emp\.?\s*(id|code|no)"),
    ("designation", r"^designation$"),
    ("pay_period", r"pay\s*period|salary\s*(month|period)|pay\s*month|^month$"),
    ("gross_salary", r"gross\s*(salary|pay|earnings)|total\s*earnings"),
    ("net_pay", r"net\s*(pay|salary|amount\s*payable)|take\s*home"),
    ("account_holder", r"account\s*holder|customer\s*name|member\s*name|name\s*of\s*(the\s*)?(account|customer)|a/c\s*holder|^name$"),
    ("account_number", r"account\s*(no|number|#|id)|a/c\s*(no|number)|acc\.?\s*(no|number)"),
    ("bank_name", r"^bank(\s*name)?$|name\s*of\s*(the\s*)?bank"),
    ("branch", r"^branch(\s*name)?$|^home\s*branch$"),
    ("statement_period", r"statement\s*period|date\s*range|^period$"),
    ("currency", r"^currency$"),
    ("opening_balance", r"opening\s*balance|balance\s*brought\s*forward|b/f"),
    ("closing_balance", r"closing\s*balance|ending\s*balance|balance\s*carried\s*forward|c/f"),
    ("ifsc_code", r"ifsc|ifs\s*code"),
    ("micr_code", r"micr"),
    ("pan_card", r"\bpan\b|permanent\s*account\s*number"),
    ("mobile", r"mobile|phone|contact\s*(no|number)|\bcell\b"),
    ("email", r"e-?mail"),
    ("address", r"^address$|registered\s*address|mailing\s*address|customer\s*address"),
]
_FIELD_RE = [(f, re.compile(p, re.I)) for f, p in FIELD_LABELS]

ID_PATTERNS = {
    "pan_card": re.compile(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b"),
    "ifsc_code": re.compile(r"\b([A-Z]{4}0[A-Z0-9]{6})\b"),
    "micr_code": re.compile(r"\b(\d{9})\b"),
    "account_number": re.compile(r"\b(\d{9,20})\b"),
    "cin_number": re.compile(r"\b([A-Z]\d{5}[A-Z]{2}\d{4}[A-Z]{3}\d{6})\b"),
    "email": re.compile(r"\b([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b"),
}
_LABEL_STOPWORDS = {"details", "detail", "name", "code", "no", "number", "address", "date", "status", "type",
                    "branch", "account", "bank", "holder", ":", "-", "n/a", "na", "nil", "none"}
_NUMERIC_FIELDS = ("opening_balance", "closing_balance", "statement_period", "gross_salary", "net_pay")


def looks_like_date(value) -> bool:
    s = re.sub(r"[^0-9]", "", str(value))
    if len(s) == 8:
        d, m, y = int(s[:2]), int(s[2:4]), int(s[4:])
        if 1 <= d <= 31 and 1 <= m <= 12 and 1900 <= y <= 2100:
            return True
        m, d, y = int(s[:2]), int(s[2:4]), int(s[4:])
        if 1 <= m <= 12 and 1 <= d <= 31 and 1900 <= y <= 2100:
            return True
        y, m, d = int(s[:4]), int(s[4:6]), int(s[6:])
        if 1900 <= y <= 2100 and 1 <= m <= 12 and 1 <= d <= 31:
            return True
    if len(s) == 6 and 1 <= int(s[:2]) <= 31 and 1 <= int(s[2:4]) <= 12:
        return True
    return False


def is_valid_account_number(value) -> Tuple[bool, str]:
    s = re.sub(r"[^0-9]", "", str(value))
    if not 8 <= len(s) <= 22:
        return False, "wrong length"
    if looks_like_date(s):
        return False, "looks like a date"
    if len(set(s)) == 1:
        return False, "all same digit"
    if len(s) == 10 and s[0] in "6789":
        return False, "looks like phone number"
    return True, "valid"


def _clean_value(field_name: str, value: str) -> Optional[str]:
    """Field-specific validation. Returns the cleaned value or None if it is not plausible."""
    v = (value or "").strip(" :-\t|*")
    if not v or len(v) < 2 or v.lower() in _LABEL_STOPWORDS:
        return None
    if field_name == "ifsc_code":
        m = ID_PATTERNS["ifsc_code"].search(v.upper())
        return m.group(1) if m else None
    if field_name == "pan_card":
        m = ID_PATTERNS["pan_card"].search(v.upper())
        return m.group(1) if m else None
    if field_name == "micr_code":
        m = ID_PATTERNS["micr_code"].search(v)
        return m.group(1) if m else None
    if field_name == "email":
        m = ID_PATTERNS["email"].search(v)
        return m.group(1) if m else None
    if field_name == "mobile":
        m = re.search(r"(?:\+?91[\s-]?)?([6-9]\d{9})\b", v.replace(" ", ""))
        return m.group(1) if m else None
    if field_name == "account_number":
        for run in re.findall(r"\d[\d ]{6,}\d", v):
            run = run.replace(" ", "")
            if is_valid_account_number(run)[0]:
                return run
        return None
    if field_name in _NUMERIC_FIELDS:
        return v if re.search(r"\d", v) else None
    return v if len(v) <= 200 else None


def extract_metadata_candidates(tables: List[dict], basic_info: dict) -> Dict[str, List[dict]]:
    cands: Dict[str, List[dict]] = {}

    def add(field_name, value, conf, source, context=""):
        v = _clean_value(field_name, value)
        if v is None:
            return
        if field_name == "account_number" and ("label" in source or "key_value" in source):
            conf = min(0.99, conf + 0.15)         # label-adjacent account numbers are far more trustworthy
        cands.setdefault(field_name, []).append(
            {"value": v, "confidence": round(conf, 2), "source": source, "context": context[:160]})

    def field_for(label: str) -> Optional[str]:
        lab = " ".join(label.lower().split())
        for f, rx in _FIELD_RE:
            if rx.search(lab):
                return f
        return None

    # 1) metadata-style tables (key | value rows). Skip big transaction tables.
    for t in tables:
        if t["row_count"] > 100:
            continue
        # The header row counts too: in key/value sheets the first "Label | Value" row becomes the header.
        candidates_rows = [t.get("_raw_header", [])] + [list(r.values()) for r in t["data"]]
        for row_vals in candidates_rows:
            vals = [("" if v is None else str(v).strip()) for v in row_vals]
            if len(vals) < 2:
                continue
            f = field_for(vals[0])
            if f and vals[1]:
                add(f, vals[1], 0.60 if vals[0].strip().lower() == "name" else 0.90, "table_label_value",
                    " | ".join(vals))
            for v in vals:
                for fname in ("pan_card", "ifsc_code", "email"):
                    m = ID_PATTERNS[fname].search(v)
                    if m:
                        add(fname, m.group(1), 0.75, "regex_table_cell", v)

    # 2) key-value pairs from free text
    for kv in basic_info.get("key_value_pairs", []):
        f = field_for(kv["key"])
        if f:
            add(f, kv["value"], 0.85, "markdown_key_value", f"{kv['key']}: {kv['value']}")

    # 3) regex identifiers over text lines + headers (line-by-line so values never bleed across lines)
    for line in basic_info.get("raw_text", "").splitlines():
        s = line.strip()
        if not s:
            continue
        for fname in ("pan_card", "ifsc_code", "cin_number", "email"):
            for m in ID_PATTERNS[fname].finditer(s):
                add(fname, m.group(1), 0.70, "regex_text", s)
        for fname in ("micr_code", "account_number"):
            for m in ID_PATTERNS[fname].finditer(s):
                add(fname, m.group(1), 0.40, "regex_text", s)

    # 4) account holder fallback: capitalised name right after a name-ish keyword
    if "account_holder" not in cands:
        for line in basic_info.get("raw_text", "").splitlines():
            m = re.search(r"(?:account\s*holder|customer|name)\s*[:\-]\s*([A-Z][A-Za-z.&']+(?:\s+[A-Z][A-Za-z.&']+){0,3})", line)
            if m:
                add("account_holder", m.group(1), 0.50, "name_heuristic", line)
                break
    return cands


def rank_candidates(cands: Dict[str, List[dict]]) -> Tuple[Dict[str, str], Dict[str, dict]]:
    meta, evidence = {}, {}
    for f, items in cands.items():
        if not items:
            continue
        best = sorted(items, key=lambda x: x["confidence"], reverse=True)[0]
        meta[f], evidence[f] = best["value"], best
    return meta, evidence
