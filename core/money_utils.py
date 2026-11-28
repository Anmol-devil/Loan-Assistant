import re
from typing import Any
from typing import Optional
import datetime

# Pre-compiled canonical Indian currency regexes (fast, module-level cache)
MONEY_STRICT_RE = re.compile(
    r"(?:(?<!\d)[+\-−]?\s*(?:₹|Rs\.?|INR)?\s*)?"
    r"(?:\(\s*)?"
    r"(?:\d{1,3}(?:,\d{2,3})+(?:\.\d{1,2})?|\d+\.\d{1,2}|\.\d{1,2})"
    r"(?:\s*\))?"
    r"(?:\s*(?:Dr|Cr|DR|CR)\.?)?"
)

# Permissive token check for single-cell numeric values (supports IndusInd small integers like '1', '5', '100')
MONEY_CELL_RE = re.compile(
    r"^\s*(?:₹|Rs\.?|INR)?\s*([+\-−]?)\s*(\(?)\s*"
    r"(\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?|\.\d{1,2})"
    r"\s*(\)?)\s*(Dr|Cr|DR|CR)?\.?\s*$"
)

# Common Indian bank statement dates: DD/MM/YYYY, DD-MM-YY, DD-Mon-YYYY, DD Mon YYYY
DATE_TOKEN_RE = re.compile(
    r"\b(?:"
    r"(?:0?[1-9]|[12]\d|3[01])[-/\.](?:0?[1-9]|1[0-2])[-/\.](?:\d{4}|\d{2})"
    r"|"
    r"(?:0?[1-9]|[12]\d|3[01])[\-\s](?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*[\-\s,]+(?:\d{4}|\d{2})"
    r"|"
    r"(?:\d{4})[-/\.](?:0?[1-9]|1[0-2])[-/\.](?:0?[1-9]|[12]\d|3[01])"
    r")\b",
    re.IGNORECASE,
)


def parse_indian_float(raw: Any, allow_small_integer: bool = True) -> Optional[float]:
    val, _ = parse_amount_with_sign(raw)  
    if val is not None and not allow_small_integer and "." not in str(raw) and abs(val) < 100:  
        return None
    return val


def is_date_token(text: str) -> bool:
    """Fast check for whether a string contains a valid Indian statement date."""
    return bool(text and DATE_TOKEN_RE.search(text))


DATE_RE = re.compile(
    r"^(?:(0?[1-9]|[12]\d|3[01])[-/\s\.]+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|[A-Za-z]{3,9})[-/\s\.]*\d{2,4}"
    r"|(0?[1-9]|[12]\d|3[01])(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[-/\s\.]*\d{2,4}"
    r"|(0?[1-9]|[12]\d|3[01])[-/](0?[1-9]|1[0-2])[-/]\d{2,4})\b",
    re.IGNORECASE,
)

MALFORMED_MULTI_DOT_RE = re.compile(r"^[₹$\s]*([+-]?\d{1,3}(?:\.\d{2,3})+\.\d{1,2})$")
MALFORMED_THREE_DEC_RE = re.compile(r"^[₹$\s]*([+-]?\d{1,3})\.(\d{3})$")

AMOUNT_CR_DR_RE = re.compile(
    r"^([+-]?(?:(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d{1,2})?|\.\d{2}))\s*(?:\((Cr|Dr)\)|(Cr|Dr)\b)?([+-])?$",
    re.IGNORECASE,
)

NUMERIC_FRAGMENT_RE = re.compile(r"^[₹$,.:\d\s+-]+$")
CR_DR_SUFFIX_RE = re.compile(r"^(?:\((?:Cr|Dr)\)|(?:Cr|Dr))$", re.IGNORECASE)
DECIMAL_AMOUNT_TOKEN_RE = re.compile(
    r"^[₹$\s]*[+-]?(?:(?:\d{1,3}(?:,\d{2,3})+|\d+)[\.,:\-]\d{2}|\.\d{2})(?:\s*\(?[CD]r\)?)?$",
    re.IGNORECASE,
)

INLINE_DECIMAL_FINDER_RE = re.compile(
    r"(?<![A-Za-z0-9\./\-])([+-]?(?:(?:\d{1,3}(?:,\d{2,3})+|\d{1,9})[\.,:\-]\d{2}|\.\d{2})(?:\s*\((?:Cr|Dr)\))?|[+-]?\d{3,8}\s\d{2}(?=\s+[A-Za-z\[]|$))(?![A-Za-z0-9\./\-])",
    re.IGNORECASE,
)

PURE_CURRENCY_RE = re.compile(
    r"^[₹$\s]*[+-]?(?:(?:\d{1,3}(?:,\d{2,3})+|\d+)\.\d{2}|\.\d{2})\s*(?:\((?:Cr|Dr)\)|(?:Cr|Dr)\b)?$",
    re.IGNORECASE,
)

MONTH_MAP = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}


def normalize_font(font_name):
    if not font_name:
        return "Unknown"
    if font_name.startswith("Type3"):
        return "Type3"
    if "+" in font_name:
        return font_name.split("+", 1)[1]
    return font_name


def normalize_ocr_amount_str(s: str) -> str:
    if not s:
        return s
    out = s.strip()
    if DATE_RE.match(out) or re.match(r"^\d{2}:\d{2}:\d{2}$", out):
        return out
    out = re.sub(r"^([+-]?\d{1,2}):(\d{3,}\.\d{2})$", r"\1\2", out)
    out = re.sub(r"^([+-]?[\d,]+):(\d{2})(\s*(?:\([CD]r\)|\b[CD]r\b))?$", r"\1.\2\3", out, flags=re.IGNORECASE)
    out = re.sub(r"^([+-]?[\d,]{3,})-(\d{2})(\s*(?:\([CD]r\)|\b[CD]r\b))?$", r"\1.\2\3", out, flags=re.IGNORECASE)
    if "." not in out:
        out = re.sub(r"^([+-]?\d+),(\d{2})(\s*(?:\([CD]r\)|\b[CD]r\b))?$", r"\1.\2\3", out, flags=re.IGNORECASE)
    if "." not in out:
        out = re.sub(
            r"^([+-]?(?:\d{1,3}(?:,\d{2,3})+|\d{3,8}))\s+(\d{2})(\s*(?:\([CD]r\)|\b[CD]r\b))?$",
            r"\1.\2\3",
            out,
            flags=re.IGNORECASE,
        )
    return out


def parse_amount_with_sign(text):
    if not text:
        return None, None
    s = normalize_ocr_amount_str(str(text).strip())

    prefix_ind = None
    m_pref = re.match(r"^(?:\((Cr|Dr)\)|\b(Cr|Dr)\b)\s*(.+)$", s, re.IGNORECASE)
    if m_pref:
        prefix_ind = (m_pref.group(1) or m_pref.group(2)).upper()
        s = normalize_ocr_amount_str(m_pref.group(3).strip())

    s_no_crdr = re.sub(r"\((?:Cr|Dr)\)|(?<=[\d\s])(?:Cr|Dr)\b", "", s, flags=re.IGNORECASE).strip()
    s_no_curr = re.sub(r"(?:INR|Rs\.?|₹|\$)", "", s_no_crdr, flags=re.IGNORECASE).strip()
    s_no_curr = normalize_ocr_amount_str(s_no_curr)
    if re.search(r"[A-Za-z:@/]", s_no_curr):
        return None, None

    if DATE_RE.match(s):
        return None, None
    if re.match(r"^\d{2}:\d{2}(?::\d{2})?(?:\s*[AP]M)?$", s, re.IGNORECASE):
        return None, None

    m_mdot = MALFORMED_MULTI_DOT_RE.match(s_no_crdr)
    if m_mdot:
        raw_mal = m_mdot.group(1)
        parts = raw_mal.split(".")
        fixed_str = "".join(parts[:-1]) + "." + parts[-1]
        try:
            return round(float(fixed_str), 2), "MALFORMED_DOT"
        except ValueError:
            pass

    m_3dec = MALFORMED_THREE_DEC_RE.match(s_no_crdr)
    if m_3dec:
        fixed_str = f"{m_3dec.group(1)}{m_3dec.group(2)}"
        try:
            return round(float(fixed_str), 2), "MALFORMED_DOT"
        except ValueError:
            pass

    raw_digits = re.sub(r"[^\d]", "", s_no_curr)
    if len(raw_digits) >= 9 and "," not in s_no_curr and "." not in s_no_curr:
        return None, None
    int_part_digits = re.sub(r"[^\d]", "", s_no_curr.split(".")[0])
    if len(int_part_digits) >= 10 and "," not in s_no_curr.split(".")[0]:
        return None, None

    cleaned_for_re = normalize_ocr_amount_str(re.sub(r"(?:INR|Rs\.?|₹|\$)", "", s, flags=re.IGNORECASE).strip())
    m = AMOUNT_CR_DR_RE.match(cleaned_for_re)
    if not m:
        return None, None

    num_str = m.group(1).replace(",", "")
    if num_str.startswith("."):
        num_str = "0" + num_str
    elif num_str.startswith("-."):
        num_str = "-0." + num_str[2:]
    elif num_str.startswith("+."):
        num_str = "0." + num_str[2:]

    trailing_sign = m.group(4)
    if trailing_sign == "-" and not num_str.startswith("-"):
        num_str = "-" + num_str

    indicator = (m.group(2) or m.group(3) or prefix_ind or "").upper() or None
    if num_str.startswith("-") and indicator is None:
        indicator = "DR"

    try:
        return round(float(num_str), 2), indicator
    except ValueError:
        return None, None


def parse_amount(text):
    val, _ = parse_amount_with_sign(text)
    return val


def center_x(bbox):
    return (bbox[0] + bbox[2]) / 2.0


def center_y(bbox):
    return (bbox[1] + bbox[3]) / 2.0


def group_into_rows(spans, y_tolerance=6.0):
    sorted_spans = sorted(spans, key=lambda s: s["cy"])
    rows = []
    for span in sorted_spans:
        placed = False
        for row in rows:
            avg_cy = sum(s["cy"] for s in row) / len(row)
            if abs(span["cy"] - avg_cy) <= y_tolerance:
                row.append(span)
                placed = True
                break
        if not placed:
            rows.append([span])

    for row in rows:
        row.sort(key=lambda s: s["cx"])
    return rows


def _parse_indian_date_safe(date_str: str) -> datetime.date | None:
    if not date_str:
        return None
    s = str(date_str).strip()
    m_num = re.match(r"^(0?[1-9]|[12]\d|3[01])[-/\.](0?[1-9]|1[0-2])[-/\.](\d{2,4})\b", s)
    if m_num:
        d, m, y = int(m_num.group(1)), int(m_num.group(2)), int(m_num.group(3))
        if y < 100:
            y += 2000
        elif 200 <= y <= 209:
            y = 2024
        try:
            return datetime.date(y, m, d)
        except ValueError:
            return None

    m_alpha = re.match(r"^(0?[1-9]|[12]\d|3[01])[-/\s\.]*([A-Za-z]{3,9})[-/\s\.,]*(\d{2,4})\b", s)
    if m_alpha:
        d = int(m_alpha.group(1))
        mon_s = m_alpha.group(2).lower()
        y = int(m_alpha.group(3))
        if y < 100:
            y += 2000
        elif 200 <= y <= 209:
            y = 2024
        m = MONTH_MAP.get(mon_s) or MONTH_MAP.get(mon_s[:3])
        if m:
            try:
                return datetime.date(y, m, d)
            except ValueError:
                return None
    return None


def extract_declared_statement_period(full_text: str):
    if not full_text:
        return None, None, None, None
    header_slice = full_text[:3500]
    date_pat = r"((?:0?[1-9]|[12]\d|3[01])(?:[-/\s\.]+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|[A-Za-z]{3,9})[-/\s\.,]*\d{2,4}|[-/\.](?:0?[1-9]|1[0-2])[-/\.]\d{2,4}))"

    period_patterns = [
        rf"From\s*Date\s*[,:\-]?\s*{date_pat}\s*To\s*Date\s*[,:\-]?\s*{date_pat}",
        rf"Period\s*[,:\-]?\s*{date_pat}\s*(?:to|\-|\–)\s*{date_pat}",
        rf"From\s*[,:\-]?\s*{date_pat}[\s\S]{{1,220}}?\b(?:To|Το)\s*[,:\-]?\s*{date_pat}",
        rf"period\s+of[\s\S]{{0,120}}?{date_pat}\s+to\s+{date_pat}",
        rf"\b{date_pat}\s+(?:to|TO|To|\–)\s+{date_pat}\b",
        rf"Statement\s*Date[\s,:\|\-]*{date_pat}[\s\|\n]+(?:to|\-|\–)[\s\|\n]*{date_pat}",
    ]
    for pat in period_patterns:
        for m in re.finditer(pat, header_slice, re.IGNORECASE):
            raw_start, raw_end = m.group(1).strip(), m.group(2).strip()
            d_start = _parse_indian_date_safe(raw_start)
            d_end = _parse_indian_date_safe(raw_end)
            if d_start and d_end and d_end >= d_start:
                return raw_start, raw_end, d_start, d_end
    return None, None, None, None