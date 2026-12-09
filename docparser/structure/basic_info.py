"""Headers / key-value pairs / paragraphs from the non-table lines of a markdown document."""
from __future__ import annotations

import re
from typing import List, Optional, Tuple

LABEL_VOCAB = {
    "account", "acct", "no", "number", "name", "address", "date", "status", "code", "branch", "ifsc", "micr",
    "currency", "balance", "holder", "opening", "closing", "statement", "period", "email", "mobile", "phone",
    "customer", "nominee", "registered", "id", "sol", "type", "bank", "pan", "cin", "from", "to", "cif", "a/c",
    "contact", "city", "state", "pin", "pincode", "product", "scheme", "joint", "holders", "available", "ledger",
    "employee", "designation", "department", "pay", "salary", "month", "gross", "net",
}
_IMG_ONLY_RE = re.compile(r"^!\[[^\]]*\]\([^)]*\)$")


def _is_sep_colon(s: str, i: int) -> bool:
    if s[i + 1:i + 3] == "//":                                      # URL
        return False
    if 0 < i < len(s) - 1 and s[i - 1].isdigit() and s[i + 1].isdigit():  # time 10:30
        return False
    return True


def try_extract_key_value(line: str) -> Optional[dict]:
    m = re.match(r"^\*\*(.+?):\*\*\s*(.+)$", line)
    if m:
        return {"key": m.group(1).strip(), "value": m.group(2).strip()}
    if ":" in line and not line.startswith("http"):
        key, value = (p.strip() for p in line.split(":", 1))
        if 2 <= len(key) <= 60 and not key[0].isdigit() and not key.lower().startswith(("of ", "the ", "a ", "an ")):
            return {"key": key, "value": value}
    return None


def split_inline_pairs(line: str) -> List[dict]:
    """
    'Account No : 1080... Account Opening Date : 11-02-2021 Account Status: Active' -> 3 pairs.
    Falls back to the original single split when there is only one colon.
    """
    colons = [i for i, ch in enumerate(line) if ch == ":" and _is_sep_colon(line, i)]
    if len(colons) < 2:
        kv = try_extract_key_value(line)
        return [kv] if kv else []
    if line.startswith("http") or line.startswith("**"):
        kv = try_extract_key_value(line)
        return [kv] if kv else []

    pairs: List[dict] = []
    key = line[:colons[0]].strip()
    for n, c in enumerate(colons):
        nxt = colons[n + 1] if n + 1 < len(colons) else None
        seg = line[c + 1:nxt] if nxt is not None else line[c + 1:]
        if nxt is None:
            value, next_key = seg.strip(), None
        else:
            toks = seg.split()
            j = len(toks)
            while j > 0 and len(toks) - j < 4 and toks[j - 1].lower().strip("()") in LABEL_VOCAB:
                j -= 1
            if j == len(toks):                       # no vocabulary label found: last token is the label
                j = max(len(toks) - 1, 0)
            value, next_key = " ".join(toks[:j]), " ".join(toks[j:])
        if key and 2 <= len(key) <= 60 and not key[0].isdigit():
            pairs.append({"key": key, "value": value})
        key = next_key or ""
    return pairs


def extract_basic_info(text_lines: List[Tuple[int, str]]) -> dict:
    info = {"headers": [], "key_value_pairs": [], "paragraphs": [], "raw_text": "\n".join(l for _, l in text_lines)}
    last_para: Optional[dict] = None
    seen_kv: set = set()
    seen_hdr: set = set()
    for no, line in text_lines:
        s = line.strip()
        if not s or (s.startswith("<") and s.endswith(">")) or _IMG_ONLY_RE.match(s) or re.fullmatch(r"-{3,}", s):
            continue
        if s.startswith("#"):
            level = len(s) - len(s.lstrip("#"))
            txt = s.lstrip("#").strip()
            if txt and (level, txt.lower()) not in seen_hdr:
                seen_hdr.add((level, txt.lower()))
                info["headers"].append({"level": level, "text": txt, "line_number": no})
            last_para = None
            continue

        # layout like:  "Account No\n\n: 1080102000015747 ..."  (label and value on different lines)
        if s.startswith(":") and last_para is not None and len(last_para["text"]) <= 60:
            info["paragraphs"].remove(last_para)
            s = f"{last_para['text']} {s}"
            last_para = None

        pairs = split_inline_pairs(s)
        if pairs:
            for kv in pairs:
                sig = (kv["key"].lower(), kv["value"].lower())
                if sig in seen_kv:               # page headers repeat on every scanned page
                    continue
                seen_kv.add(sig)
                info["key_value_pairs"].append({**kv, "line_number": no})
            last_para = None
            continue
        if len(s) > 3:
            last_para = {"text": s, "line_number": no}
            info["paragraphs"].append(last_para)
    return info
