from __future__ import annotations

import base64
import gc
import html
import io
import json
import logging
import os
import re
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pymupdf
from PIL import Image
from core.bank_metadata import UNIVERSAL_IFSC_BANK_MAP as _IFSC_BANKS, is_valid_branch_name
try:                                 
    from bank_parser.bank_schema import UNIVERSAL_IFSC_MAP as _IFSC_BANKS
except Exception:                     
    _IFSC_BANKS = {
        "HDFC": "HDFC Bank", "ICIC": "ICICI Bank", "SBIN": "State Bank of India", "UTIB": "Axis Bank",
        "KKBK": "Kotak Mahindra Bank", "PUNB": "Punjab National Bank", "BARB": "Bank of Baroda",
        "CNRB": "Canara Bank", "UBIN": "Union Bank of India", "BKID": "Bank of India", "IDIB": "Indian Bank",
        "IBKL": "IDBI Bank", "INDB": "IndusInd Bank", "YESB": "Yes Bank", "IDFB": "IDFC First Bank",
        "SCBL": "Standard Chartered Bank", "JAKA": "Jammu & Kashmir Bank", "FDRL": "Federal Bank",
    }

import extractor.ocr_engines as ocr_engines

logger = logging.getLogger(__name__)

STRICT_LOCAL_ONLY = True             # documented policy flag; nothing in this file contacts a network service
MASK_AADHAAR_IN_OUTPUT = True        # UIDAI guidance: do not keep full Aadhaar numbers (checksum is still verified)
CANONICAL_DPI = 200                  # OCR span coordinates are reported in pixels at this DPI (same as before)
MAX_NATIVE_SAMPLE_PAGES = 60

KNOWN_BANKS = [
    "INDIAN BANK", "STATE BANK OF INDIA", "SBI", "HDFC BANK", "ICICI BANK",
    "AXIS BANK", "KOTAK MAHINDRA BANK", "BANK OF BARODA", "PUNJAB NATIONAL BANK",
    "PNB", "CANARA BANK", "UNION BANK OF INDIA", "BANK OF INDIA", "IDBI BANK",
    "INDUSIND BANK", "YES BANK", "IDFC FIRST BANK", "STANDARD CHARTERED",
]

FIELD_LABELS = {
    "account_holder": ["account holder", "account holder name", "name of account holder", "customer name"],
    "account_number": ["account number", "account no", "a/c no", "acct no"],
    "ifsc_code": ["ifsc", "ifsc code", "rtgs/neft ifsc"],
    "pan": ["pan", "pan no", "pan number", "pan card"],
    "bank_name": ["bank name", "bank"],
    "branch": ["branch name", "home branch", "account branch", "branch"],
    "statement_period": ["statement period", "statement date", "period", "transaction date from"],
}

GLM_OCR_PROMPT = (
    "You are an expert document OCR engine. Extract ALL text and tables from this image.\n\n"
    "CRITICAL RULES:\n"
    "1. Preserve EXACT text, numbers, and dates. Do not paraphrase.\n"
    "2. For tables: Use proper Markdown format with `|` separators and `|---|` header rows.\n"
    "3. Maintain original reading order.\n"
    "4. Output ONLY the extracted content in clean Markdown. No introductory text."
)


def _local_vlm_allowed() -> bool:
    return os.environ.get("ALLOW_LOCAL_VLM", "").strip().lower() in {"1", "true", "yes"}


# ==============================================================================
# 1. DOCUMENT TYPE DETECTION (page level - a PDF can mix native and scanned pages)
# ==============================================================================
def _page_text_quality(page) -> Dict[str, Any]:
    txt = page.get_text() or ""
    stripped = txt.strip()
    n = len(stripped)
    alpha = sum(ch.isalnum() for ch in stripped)
    cid = stripped.count("(cid:") + stripped.count("\ufffd")
    cover = 0.0
    try:
        page_area = max(1.0, page.rect.width * page.rect.height)
        for img in page.get_image_info():
            b = img.get("bbox")
            if b:
                cover = max(cover, ((b[2] - b[0]) * (b[3] - b[1])) / page_area)
    except Exception:
        pass
    good = n >= 80 and (alpha / max(1, n)) >= 0.45 and cid <= max(2, 0.02 * n)
    # a page that is one big picture with only a trickle of text is a scan with a thin / unreliable text layer
    if cover > 0.85 and n < 400:
        good = False
    return {"chars": n, "alnum_ratio": round(alpha / max(1, n), 3), "garbage": cid, "image_cover": round(cover, 2), "native_ok": good}


def detect_document_mode(file_path: str) -> Dict[str, Any]:
    """Native vs OCR decision. Adds page_modes so hybrid PDFs are handled page by page."""
    ext = Path(file_path).suffix.lower()
    info = {
        "filename": Path(file_path).name, "extension": ext, "is_image": False, "is_native_pdf": False,
        "is_scanned_pdf": False, "is_spreadsheet": False, "requires_ocr": False,
        "recommended_engine": "docvortex", "avg_chars_per_page": 0.0, "page_modes": [], "is_hybrid_pdf": False,
    }
    if ext in {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".webp"}:
        info.update({"is_image": True, "requires_ocr": True, "recommended_engine": "ocr", "page_modes": ["ocr"]})
        return info
    if ext in {".xlsx", ".xls", ".xlsm", ".csv", ".tsv", ".docx"}:
        info.update({"is_spreadsheet": ext != ".docx", "requires_ocr": False, "recommended_engine": "docvortex"})
        return info
    if ext == ".pdf":
        try:
            with pymupdf.open(file_path) as doc:
                modes, chars = [], []
                for i in range(min(len(doc), MAX_NATIVE_SAMPLE_PAGES)):
                    q = _page_text_quality(doc[i])
                    chars.append(q["chars"])
                    modes.append("native" if q["native_ok"] else "ocr")
                modes += ["native" if modes and modes.count("native") >= modes.count("ocr") else "ocr"] * max(0, len(doc) - len(modes))
            info["avg_chars_per_page"] = round(sum(chars) / max(1, len(chars)), 1)
            info["page_modes"] = modes
            n_ocr = modes.count("ocr")
            if n_ocr == 0:
                info.update({"is_native_pdf": True, "requires_ocr": False, "recommended_engine": "docvortex"})
            elif n_ocr == len(modes):
                info.update({"is_scanned_pdf": True, "requires_ocr": True, "recommended_engine": "ocr"})
            else:
                info.update({"is_hybrid_pdf": True, "requires_ocr": True, "recommended_engine": "hybrid"})
        except Exception:
            info.update({"is_scanned_pdf": True, "requires_ocr": True, "recommended_engine": "ocr"})
    return info


# ==============================================================================
# 2. PAGE RENDERING
# ==============================================================================
def _render_file_to_images(file_path: str, tmp_dir: Path, dpi: int = 200) -> List[Dict[str, Any]]:
    ext = Path(file_path).suffix.lower()
    pages: List[Dict[str, Any]] = []
    if ext == ".pdf":
        with pymupdf.open(file_path) as doc:
            for idx, page in enumerate(doc):
                pix = page.get_pixmap(dpi=dpi)
                out_path = tmp_dir / f"page_{idx + 1:03d}.png"
                pix.save(str(out_path))
                pages.append({"page_number": idx + 1, "path": str(out_path), "dpi": dpi})
    elif ext in {".jpg", ".jpeg", ".png", ".tiff", ".tif", ".bmp", ".webp"}:
        with Image.open(file_path) as img:
            frames = getattr(img, "n_frames", 1)
            for fi in range(frames):                       # multi-page TIFF support
                img.seek(fi)
                out_path = tmp_dir / f"page_{fi + 1:03d}.png"
                img.convert("RGB").save(out_path, "PNG")
                pages.append({"page_number": fi + 1, "path": str(out_path), "dpi": None})
    else:
        raise ValueError(f"Unsupported file type for OCR: {ext}")
    return pages


def _load_rgb(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


# ==============================================================================
# 3. LAYOUT RECONSTRUCTION: spans -> rows -> real Markdown tables
# ==============================================================================
_HEADER_GROUPS = {
    "date": r"date|dt|txn date|tran date|value date|posting date",
    "desc": r"narration|description|particulars?|details?|remarks?|transaction details?",
    "debit": r"debits?|withdrawals?|withdrawl|dr|paid out|withdrawal amt\.?",
    "credit": r"credits?|deposits?|cr|paid in|deposit amt\.?",
    "balance": r"balance|bal\.?|closing balance|running balance",
    "amount": r"amount|amt\.?",
    "ref": r"chq\.?|cheque|ref\.?|reference|instrument|utr|chq/ref",
}
_TEXT_GROUPS = {"date", "desc", "ref"}
_NUMERIC_GROUPS = {"debit", "credit", "balance", "amount"}
_AMOUNT_TOKEN = re.compile(r"^[₹$]?\s*[+-]?\d{1,3}(?:,\d{2,3})*(?:\.\d{1,2})?(?:\s?(?:Cr|Dr|CR|DR))?$|^[+-]?\d+\.\d{1,2}$")
_DATE_TOKEN = re.compile(r"^\d{1,2}[-/. ](?:\d{1,2}|[A-Za-z]{3,9})[-/. ]\d{2,4}$")
_STOP_ROWS = ("end of statement", "end of the statement", "statement summary", "legends used", "disclaimer", "--end of")


def _median_height(spans: List[Dict[str, Any]]) -> float:
    hs = sorted(max(1.0, s["bbox"][3] - s["bbox"][1]) for s in spans)
    return hs[len(hs) // 2] if hs else 10.0


def _cluster_rows(spans: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Group spans into text rows by vertical centre. The old code bucketed y // 12, which splits one row in
    two whenever it straddles a bucket boundary."""
    if not spans:
        return []
    tol = max(2.0, 0.55 * _median_height(spans))
    rows: List[List[Dict[str, Any]]] = []
    means: List[float] = []
    for s in sorted(spans, key=lambda sp: sp["cy"]):
        if rows and abs(s["cy"] - means[-1]) <= tol:
            rows[-1].append(s)
            means[-1] = sum(x["cy"] for x in rows[-1]) / len(rows[-1])
        else:
            rows.append([s])
            means.append(s["cy"])
    for r in rows:
        r.sort(key=lambda sp: sp["bbox"][0])
    return rows


def _merge_cells(row: List[Dict[str, Any]], med_h: float) -> List[Dict[str, Any]]:
    """Merge fragments that belong to one cell (small horizontal gap)."""
    cells: List[Dict[str, Any]] = []
    for s in row:
        if cells and (s["bbox"][0] - cells[-1]["bbox"][2]) <= 0.6 * med_h:
            c = cells[-1]
            c["text"] = f"{c['text']} {s['text']}".strip()
            c["bbox"] = [c["bbox"][0], min(c["bbox"][1], s["bbox"][1]), max(c["bbox"][2], s["bbox"][2]), max(c["bbox"][3], s["bbox"][3])]
            c["conf"] = min(c.get("conf", 1.0), s.get("conf", 1.0))
        else:
            cells.append({"text": s["text"], "bbox": list(s["bbox"]), "conf": s.get("conf", 1.0)})
    return cells


def _group_of(text: str) -> Optional[str]:
    t = re.sub(r"[^a-z/. ]", "", text.lower()).strip()
    for g, pat in _HEADER_GROUPS.items():
        if re.fullmatch(rf"(?:{pat})(?:\s*\(?(?:dr|cr|rs\.?|inr)\)?)?", t):
            return g
    return None


def _find_header(rows_cells: List[List[Dict[str, Any]]]) -> Optional[int]:
    for i, cells in enumerate(rows_cells):
        groups = {g for g in (_group_of(c["text"]) for c in cells) if g}
        if "balance" in groups and len(groups) >= 3:
            return i
    return None


def _build_columns(header_cells: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cols, seen = [], defaultdict(int)
    for c in header_cells:
        g = _group_of(c["text"]) or "other"
        seen[g] += 1
        cols.append({"name": c["text"].strip(), "group": g, "x0": c["bbox"][0], "x1": c["bbox"][2],
                     "cx": (c["bbox"][0] + c["bbox"][2]) / 2.0})
    return cols


def _assign_column(cell: Dict[str, Any], cols: List[Dict[str, Any]], med_h: float) -> int:
    txt = cell["text"].strip()
    cx = (cell["bbox"][0] + cell["bbox"][2]) / 2.0
    num_idx = [i for i, c in enumerate(cols) if c["group"] in _NUMERIC_GROUPS]
    if _AMOUNT_TOKEN.match(txt) and num_idx:
        # numbers are right- (or centre-) aligned under their header: use the best of right edge / centre
        return min(num_idx, key=lambda i: min(abs(cx - cols[i]["cx"]), abs(cell["bbox"][2] - cols[i]["x1"])))
    if _DATE_TOKEN.match(txt):
        d = [i for i, c in enumerate(cols) if c["group"] == "date"]
        if d:
            return min(d, key=lambda i: abs(cell["bbox"][0] - cols[i]["x0"]))
    text_idx = [i for i, c in enumerate(cols) if c["group"] not in _NUMERIC_GROUPS]
    if not text_idx:
        return min(range(len(cols)), key=lambda i: abs(cx - cols[i]["cx"]))
    best = text_idx[0]
    for i in text_idx:                       # rightmost text column whose left edge is at/left of the cell
        if cols[i]["x0"] - 0.8 * med_h <= cell["bbox"][0]:
            best = i
    d_idx = [i for i in text_idx if cols[i]["group"] == "desc"]
    if d_idx and best != d_idx[0] and cols[best]["group"] == "date" and cell["bbox"][0] >= cols[d_idx[0]]["x0"] - 0.8 * med_h:
        best = d_idx[0]
    return best


def _md_cell(s: str) -> str:
    return s.replace("|", "\\|").strip()


def _row_is_txn(cells: List[Dict[str, Any]]) -> bool:
    return any(_DATE_TOKEN.match(c["text"].strip()) for c in cells) or sum(bool(_AMOUNT_TOKEN.match(c["text"].strip())) for c in cells) >= 2


def spans_to_markdown(spans: List[Dict[str, Any]], carry: Optional[Dict[str, Any]] = None) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Rebuild a page as Markdown. Rows are clustered by vertical centre; a header row (>=3 recognisable column
    names incl. Balance) defines the column anchors; every following row is assigned to those columns, wrapped
    narration lines are appended to the previous row. 'carry' passes the column anchors to the next page so
    continuation pages (no repeated header) still become table rows. Returns (markdown, carry_for_next_page)."""
    if not spans:
        return "", carry
    med_h = _median_height(spans)
    rows_cells = [_merge_cells(r, med_h) for r in _cluster_rows(spans)]
    h_idx = _find_header(rows_cells)
    cols: Optional[List[Dict[str, Any]]] = None
    start = None
    if h_idx is not None:
        cols = _build_columns(rows_cells[h_idx])
        start = h_idx + 1
    elif carry and carry.get("cols"):
        cols = carry["cols"]
        start = next((i for i, cells in enumerate(rows_cells) if _row_is_txn(cells)), None)
    if cols is None or start is None or len(cols) < 3:
        return "\n".join(" ".join(c["text"] for c in cells) for cells in rows_cells), carry

    lines: List[str] = [" ".join(c["text"] for c in cells) for cells in rows_cells[: (h_idx if h_idx is not None else start)]]
    if h_idx is None:
        lines = [" ".join(c["text"] for c in cells) for cells in rows_cells[:start]]
    ncol = len(cols)
    desc_i = next((i for i, c in enumerate(cols) if c["group"] == "desc"), None)
    table_rows: List[List[str]] = []
    tail: List[str] = []
    stopped = False
    for cells in rows_cells[start:]:
        row_text = " ".join(c["text"] for c in cells).lower()
        if stopped or any(k in row_text for k in _STOP_ROWS):
            stopped = True
            tail.append(" ".join(c["text"] for c in cells))
            continue
        if re.search(r"\bpage\s*\d+\s*(?:of|/)\s*\d+\b", row_text):
            tail.append(" ".join(c["text"] for c in cells))
            continue
        out = [""] * ncol
        for c in cells:
            j = _assign_column(c, cols, med_h)
            out[j] = (out[j] + " " + c["text"]).strip()
        has_num = any(out[i] for i, c in enumerate(cols) if c["group"] in _NUMERIC_GROUPS)
        has_date = any(out[i] for i, c in enumerate(cols) if c["group"] == "date")
        if table_rows and not has_num and not has_date and desc_i is not None and out[desc_i]:
            table_rows[-1][desc_i] = (table_rows[-1][desc_i] + " " + out[desc_i]).strip()   # wrapped narration
            continue
        table_rows.append(out)

    header = "| " + " | ".join(_md_cell(c["name"]) for c in cols) + " |"
    sep = "| " + " | ".join(["---"] * ncol) + " |"
    body = ["| " + " | ".join(_md_cell(x) for x in r) + " |" for r in table_rows]
    md = "\n".join(lines + ["", header, sep] + body + [""] + tail)
    return md, {"cols": cols}


# ==============================================================================
# 4. OCR PIPELINE (local engines) + optional local VLM (disabled by default)
# ==============================================================================
def _spans_from_ocr(raw_spans: List[Dict[str, Any]], dpi: Optional[int], page_no: int) -> List[Dict[str, Any]]:
    k = (CANONICAL_DPI / dpi) if dpi else 1.0
    out = []
    for s in raw_spans:
        b = [round(c * k, 2) for c in s["bbox"]]
        d = dict(s)
        d.update({"bbox": b, "cx": round((b[0] + b[2]) / 2, 2), "cy": round((b[1] + b[3]) / 2, 2), "page": page_no, "src": "ocr"})
        out.append(d)
    return out


def _rapidocr_image_to_markdown(image_path: str) -> str:
    """Kept for compatibility: OCR one image (fast mode) and rebuild its layout."""
    res = ocr_engines.ocr_page_image(_load_rgb(image_path), mode="fast")
    spans = _spans_from_ocr(res["spans"], None, 1)
    return spans_to_markdown(spans)[0]


def _glm_ocr_image_to_markdown(image_path: str, model: str = "glm-ocr:q8_0") -> str:
    """Local Ollama vision-language model. Only reachable when ALLOW_LOCAL_VLM=1 (see module docstring)."""
    if not _local_vlm_allowed():
        raise PermissionError("Local VLM OCR is disabled by policy (set ALLOW_LOCAL_VLM=1 to enable).")
    import ollama

    img = Image.open(image_path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.width > 1000:
        img = img.resize((1000, int(img.height * (1000 / img.width))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75, optimize=True)
    img.close()
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": GLM_OCR_PROMPT, "images": [b64]}],
        options={"temperature": 0.1, "num_predict": 4000, "num_ctx": 8192},
    )
    raw = response["message"]["content"]
    cleaned = re.sub(r"^```(?:markdown)?\s*\n", "", raw, flags=re.MULTILINE)
    cleaned = re.sub(r"\n```\s*$", "", cleaned, flags=re.MULTILINE)
    return cleaned.strip()


def _native_page_spans(page, page_no: int) -> List[Dict[str, Any]]:
    spans = []
    for blk in page.get_text("dict").get("blocks", []):
        for line in blk.get("lines", []):
            for sp in line.get("spans", []):
                t = (sp.get("text") or "").strip()
                if not t:
                    continue
                b = [round(x, 2) for x in sp["bbox"]]
                spans.append({"text": t, "bbox": b, "conf": 1.0, "cx": round((b[0] + b[2]) / 2, 2), "cy": round((b[1] + b[3]) / 2, 2),
                              "page": page_no, "src": "native", "engine": "pymupdf", "font": sp.get("font"), "size": round(sp.get("size", 0), 1)})
    return spans


def _rescale_carry(carry: Optional[Dict[str, Any]], k: float) -> Optional[Dict[str, Any]]:
    """Table column anchors from a native page are in PDF points, OCR pages are in pixels@200dpi."""
    if not carry or not carry.get("cols"):
        return carry
    cols = [dict(c, x0=c["x0"] * k, x1=c["x1"] * k, cx=c["cx"] * k) for c in carry["cols"]]
    return {"cols": cols}


def _run_pages(file_path: str, mode: Dict[str, Any], ocr_mode: str, use_glm_ocr: bool, glm_model: str,
               progress: Optional[Callable[[int, int, str], None]], warnings: List[str]) -> Tuple[List[Dict[str, Any]], str]:
    """Per-page extraction: native text layer where it is trustworthy, local OCR elsewhere."""
    ext = Path(file_path).suffix.lower()
    dpi = {"fast": 200, "accurate": 250, "max": 300}.get(ocr_mode, 200)
    pages_out: List[Dict[str, Any]] = []
    carry = None
    carry_frame = None            # 'pts' (native page) or 'px' (OCR page) - anchors must be converted between them
    pts_to_px = CANONICAL_DPI / 72.0
    engines_seen: set = set()
    use_glm = use_glm_ocr
    if use_glm and not _local_vlm_allowed():
        warnings.append("use_glm_ocr ignored: local VLM OCR is disabled by policy (set ALLOW_LOCAL_VLM=1 to allow it).")
        use_glm = False

    with tempfile.TemporaryDirectory(prefix="doc_ocr_") as tmp:
        doc = pymupdf.open(file_path) if ext == ".pdf" else None
        try:
            if doc is not None:
                total = len(doc)
                modes = mode.get("page_modes") or ["ocr"] * total
                for i in range(total):
                    page_no = i + 1
                    if progress:
                        progress(page_no, total, f"page {page_no}/{total} ({modes[i] if i < len(modes) else 'ocr'})")
                    pm = modes[i] if i < len(modes) else "ocr"
                    page = doc[i]
                    if pm == "native":
                        spans = _native_page_spans(page, page_no)
                        c_in = _rescale_carry(carry, 1.0 / pts_to_px) if carry_frame == "px" else carry
                        md, carry = spans_to_markdown(spans, c_in)
                        carry_frame = "pts"
                        pages_out.append({"page_number": page_no, "source": "native", "width": round(page.rect.width, 1), "height": round(page.rect.height, 1),
                                          "coordinate_space": "pdf_points", "spans": spans, "markdown": md, "ocr": None})
                        engines_seen.add("pymupdf")
                        continue
                    pix = page.get_pixmap(dpi=dpi)
                    rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3].copy()
                    c_in = _rescale_carry(carry, pts_to_px) if carry_frame == "pts" else carry
                    pages_out.append(_ocr_one_page(rgb, dpi, page_no, ocr_mode, use_glm, glm_model, tmp, c_in, engines_seen, warnings))
                    carry = pages_out[-1].pop("_carry", carry)
                    carry_frame = "px"
                    gc.collect()
            else:
                rendered = _render_file_to_images(file_path, Path(tmp), dpi=dpi)
                total = len(rendered)
                for rp in rendered:
                    if progress:
                        progress(rp["page_number"], total, f"image page {rp['page_number']}/{total}")
                    rgb = _load_rgb(rp["path"])
                    pages_out.append(_ocr_one_page(rgb, None, rp["page_number"], ocr_mode, use_glm, glm_model, tmp, carry, engines_seen, warnings))
                    carry = pages_out[-1].pop("_carry", carry)
                    gc.collect()
        finally:
            if doc is not None:
                doc.close()
    engine_label = "+".join(sorted(engines_seen)) or "none"
    return pages_out, engine_label


def _ocr_one_page(rgb: np.ndarray, dpi: Optional[int], page_no: int, ocr_mode: str, use_glm: bool, glm_model: str,
                  tmp: str, carry, engines_seen: set, warnings: List[str]) -> Dict[str, Any]:
    h, w = rgb.shape[:2]
    if use_glm:
        p = Path(tmp) / f"glm_{page_no:03d}.png"
        Image.fromarray(rgb).save(p)
        try:
            md = _glm_ocr_image_to_markdown(str(p), model=glm_model)
            engines_seen.add(f"ollama:{glm_model}")
            return {"page_number": page_no, "source": "ocr", "width": w, "height": h, "coordinate_space": "pixels",
                    "spans": [], "markdown": md, "ocr": {"mode": "local_vlm"}}
        except Exception as exc:
            warnings.append(f"page {page_no}: local VLM failed ({exc}); used regular OCR instead")
    res = ocr_engines.ocr_page_image(rgb, mode=ocr_mode, psm=6)
    for e in res["report"].get("engines", []):
        engines_seen.add(e)
    for err in res["report"].get("errors", []):
        warnings.append(f"page {page_no}: {err}")
    spans = _spans_from_ocr(res["spans"], dpi, page_no)
    md, new_carry = spans_to_markdown(spans, carry)
    scale = (CANONICAL_DPI / dpi) if dpi else 1.0
    return {"page_number": page_no, "source": "ocr", "width": round(w * scale, 1), "height": round(h * scale, 1),
            "coordinate_space": f"pixels@{CANONICAL_DPI}dpi", "spans": spans, "markdown": md, "ocr": res["report"], "_carry": new_carry}


def _run_ocr_pipeline(file_path: str, use_glm_ocr: bool = False, glm_model: str = "glm-ocr:q8_0") -> Tuple[str, str]:
    """Compatibility wrapper (markdown, engine_label) around the per-page pipeline."""
    mode = {"page_modes": None}
    pages, label = _run_pages(file_path, mode, os.environ.get("DOC_OCR_MODE", "max"), use_glm_ocr, glm_model, None, [])
    md = "\n\n".join(f"--- PAGE {p['page_number']} ---\n{p['markdown']}" for p in pages)
    return md, label


# ==============================================================================
# 5. OPTIONAL NATIVE PIPELINE (DocVortex) - only used when installed
# ==============================================================================
def _run_docvortex_pipeline(file_path: str) -> Tuple[str, Optional[dict]]:
    import docvortex

    with tempfile.TemporaryDirectory(prefix="doc_vortex_") as tmp:
        tmp_dir = Path(tmp)
        result = docvortex.parse(file_path, parse_mode="auto")
        md_path = tmp_dir / "document.md"
        result.export(str(md_path), output_format="markdown")
        markdown_content = md_path.read_text(encoding="utf-8")
        json_content = None
        try:
            json_path = tmp_dir / "document.json"
            result.export(str(json_path), output_format="structured_content")
            json_content = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception:
            json_content = None
    return _clean_docvortex_markdown(markdown_content), json_content


def _clean_docvortex_markdown(md_text: str) -> str:
    """Strips DocVortex HTML image placeholder blocks and noisy bold punctuation."""
    if not md_text:
        return ""
    cleaned = re.sub(r"<details>[\s\S]*?</details>", "", md_text, flags=re.IGNORECASE)
    cleaned = re.sub(r"\*\*([:,\-/\.]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


# ==============================================================================
# 6. MARKDOWN / HTML TABLE EXTRACTION (pure Python - polars was only used to copy dicts)
# ==============================================================================
def _split_md_row(line: str) -> List[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.replace(r"\|", "|").strip() for c in re.split(r"(?<!\\)\|", line)]


def _is_md_table_line(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.endswith("|") and s.count("|") >= 2


def _is_separator_row(line: str) -> bool:
    cells = _split_md_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c.strip()) for c in cells)


def _html_table_to_markdown(html_table: str) -> str:
    html_table = html.unescape(html_table)
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html_table, re.DOTALL | re.IGNORECASE)
    if not rows:
        return ""
    md_rows = []
    for row in rows:
        cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.DOTALL | re.IGNORECASE)
        cleaned = [" ".join(re.sub(r"<[^>]+>", " ", c).split()).strip().replace("|", r"\|") for c in cells]
        if cleaned:
            md_rows.append("| " + " | ".join(cleaned) + " |")
    if len(md_rows) < 2:
        return "\n".join(md_rows)
    num_cols = md_rows[0].count("|") - 1
    sep = "| " + " | ".join(["---"] * num_cols) + " |"
    return "\n".join([md_rows[0], sep] + md_rows[1:])


def _normalize_html_tables_in_markdown(markdown_text: str) -> str:
    return re.sub(r"<table[\s\S]*?</table>", lambda m: "\n" + _html_table_to_markdown(m.group(0)) + "\n",
                  markdown_text, flags=re.IGNORECASE)


def _page_of_line(line_no: int, page_marks: List[Tuple[int, int]]) -> int:
    page = 1
    for ln, pg in page_marks:
        if ln <= line_no:
            page = pg
        else:
            break
    return page


def extract_tables_with_polars(markdown_text: str) -> List[Dict[str, Any]]:
    """Name kept for compatibility (polars is no longer needed). Markdown tables -> list of table dicts.

    Multi-page fix: a statement table that continues on the next page used to be split by the page marker
    and the continuation block (no separator row) was silently dropped. Consecutive blocks with identical
    columns are now stitched into one table ('pages' lists the pages it spans, 'row_pages' maps each row)."""
    norm_md = _normalize_html_tables_in_markdown(markdown_text)
    lines = norm_md.splitlines()
    page_marks = [(i + 1, int(m.group(1))) for i, ln in enumerate(lines) if (m := re.match(r"^---\s*PAGE\s+(\d+)\s*---\s*$", ln.strip()))]

    blocks: List[Dict[str, Any]] = []
    current: List[str] = []
    start_line = None
    for line_no, line in enumerate(lines, start=1):
        if _is_md_table_line(line):
            if not current:
                start_line = line_no
            current.append(line)
        else:
            if len(current) >= 2:
                blocks.append({"start_line": start_line, "lines": current})
            current, start_line = [], None
    if len(current) >= 2:
        blocks.append({"start_line": start_line, "lines": current})

    parsed: List[Dict[str, Any]] = []
    for block in blocks:
        t_lines = block["lines"]
        sep_idx = [i for i, ln in enumerate(t_lines) if _is_separator_row(ln)]
        if sep_idx and sep_idx[0] > 0:
            header_line, data_lines, has_header = t_lines[sep_idx[0] - 1], t_lines[sep_idx[0] + 1:], True
        elif sep_idx:
            continue
        else:
            header_line, data_lines, has_header = t_lines[0], t_lines[1:], False
        raw_headers = _split_md_row(header_line)
        headers, seen = [], {}
        for i, h in enumerate(raw_headers, start=1):
            base = h.strip() if h and h.strip() else f"column_{i}"
            if base not in seen:
                seen[base] = 0
                headers.append(base)
            else:
                seen[base] += 1
                headers.append(f"{base}_{seen[base]}")
        rows = []
        for ln in data_lines:
            if _is_separator_row(ln):
                continue
            cells = _split_md_row(ln)
            if len(cells) < len(headers):
                cells += [None] * (len(headers) - len(cells))
            elif len(cells) > len(headers):
                cells = cells[: len(headers)]
            cleaned = [None if c is None or str(c).strip() == "" else str(c).strip() for c in cells]
            rows.append(dict(zip(headers, cleaned)))
        if rows:
            parsed.append({"headers": headers, "rows": rows, "page": _page_of_line(block["start_line"], page_marks), "has_header": has_header})

    # stitch continuation blocks with the same columns
    merged: List[Dict[str, Any]] = []
    for blk in parsed:
        if merged and merged[-1]["headers"] == blk["headers"]:
            prev = merged[-1]
            prev["rows"].extend(blk["rows"])
            prev["row_pages"].extend([blk["page"]] * len(blk["rows"]))
            if blk["page"] not in prev["pages"]:
                prev["pages"].append(blk["page"])
        else:
            merged.append({"headers": blk["headers"], "rows": list(blk["rows"]), "pages": [blk["page"]], "row_pages": [blk["page"]] * len(blk["rows"])})

    tables: List[Dict[str, Any]] = []
    for t_idx, m in enumerate(merged, start=1):
        tables.append({
            "table_number": t_idx, "row_count": len(m["rows"]), "column_count": len(m["headers"]),
            "columns": m["headers"], "data": m["rows"], "pages": m["pages"], "row_pages": m["row_pages"],
        })
    return tables


# ==============================================================================
# 7. KYC VALIDATORS (pure Python, deterministic)
_VD = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6], [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
       [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1], [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
       [8, 7, 6, 5, 9, 3, 2, 1, 0, 4], [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_VP = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2], [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
       [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1], [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]
_VINV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_validate(number: str) -> bool:
    """Aadhaar checksum. A 12-digit number with a wrong Verhoeff digit is not a real Aadhaar number."""
    if not number or not number.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _VD[c][_VP[i % 8][int(ch)]]
    return c == 0


def verhoeff_generate(number: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(number)):
        c = _VD[c][_VP[(i + 1) % 8][int(ch)]]
    return str(_VINV[c])


_GST_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def gstin_checksum_valid(gstin: str) -> bool:
    """15th character of a GSTIN is a mod-36 check character over the first 14."""
    g = (gstin or "").strip().upper()
    if not re.fullmatch(r"[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]", g):
        return False
    total = 0
    for i, ch in enumerate(g[:14]):
        prod = _GST_CHARS.index(ch) * (2 if i % 2 else 1)
        total += prod // 36 + prod % 36
    return _GST_CHARS[(36 - total % 36) % 36] == g[14]


PAN_RE = r"\b[A-Z]{3}[PCHFATBLJG][A-Z][0-9]{4}[A-Z]\b"
PAN_CATEGORY = {"P": "Individual", "C": "Company", "H": "HUF", "F": "Firm / LLP", "A": "Association of Persons",
                "T": "Trust", "B": "Body of Individuals", "L": "Local Authority", "J": "Artificial Juridical Person", "G": "Government"}
_PAN_NOISE = ("income tax", "govt", "government", "permanent account", "number card", "signature", "date of birth", "father", "name", "भारत", "आयकर", 
              "please", "inform", "return", "lost", "found", "nsdl", "protean")


def _latin_lines(text: str) -> List[str]:
    return [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines() if re.search(r"[A-Za-z]{2}", ln)]


def extract_pan_card_fields(text: str) -> Dict[str, Any]:
    up = text.upper()
    m = re.search(PAN_RE, up)
    pan = m.group(0) if m else None
    lines = _latin_lines(text)
    name = father = None

    def value_after(label_re: str, exclude_re: Optional[str] = None) -> Optional[str]:
        for i, ln in enumerate(lines):
            if re.search(label_re, ln, re.I) and not (exclude_re and re.search(exclude_re, ln, re.I)):
                rest = re.split(r"[:\-]", ln, 1)[1].strip() if re.search(r"[:\-]", ln) and len(re.split(r"[:\-]", ln, 1)[1].strip()) > 2 else ""
                if rest and re.fullmatch(r"[A-Za-z .]{3,60}", rest):
                    return rest
                for nxt in lines[i + 1: i + 3]:
                    if re.fullmatch(r"[A-Za-z .]{3,60}", nxt) and not any(k in nxt.lower() for k in _PAN_NOISE):
                        return nxt
        return None

    name = value_after(r"\bname\b", r"father|bank|branch")
    father = value_after(r"father")
    dob = None
    for i, ln in enumerate(lines):
        if re.search(r"birth|dob", ln, re.I):
            mm = re.search(r"(\d{2})[/-](\d{2})[/-](\d{4})", " ".join(lines[i: i + 2]))
            if mm:
                dob = "-".join(mm.groups())
                break
    if dob is None:
        mm = re.search(r"\b(\d{2})[/-](\d{2})[/-](\d{4})\b", text)
        if mm:
            dob = "-".join(mm.groups())
    category = PAN_CATEGORY.get(pan[3]) if pan else None
    surname_match = None
    if pan and pan[3] == "P" and name:
        surname_match = name.split()[-1][:1].upper() == pan[4]
    return {"pan": pan, "pan_category": category, "name": name.upper() if name else None,
            "father_name": father.upper() if father else None, "date_of_birth": dob,
            "pan_5th_char_matches_surname_initial": surname_match}


def extract_aadhaar_fields(text: str) -> Dict[str, Any]:
    candidates = re.findall(r"(?<!\d)([2-9]\d{3})[\s-]?(\d{4})[\s-]?(\d{4})(?!\d)", text)
    valid, invalid = [], []
    for a, b, c in candidates:
        num = a + b + c
        (valid if verhoeff_validate(num) else invalid).append(num)
    masked = re.findall(r"(?:X{4}|\*{4})[\s-]*(?:X{4}|\*{4})[\s-]*(\d{4})", text, re.I)
    number = valid[0] if valid else None
    vid = re.search(r"(?<!\d)(\d{4})[\s-]?(\d{4})[\s-]?(\d{4})[\s-]?(\d{4})(?!\d)", text)
    lines = _latin_lines(text)
    dob = yob = name = gender = None
    for i, ln in enumerate(lines):
        mm = re.search(r"(?:dob|date of birth|d\.o\.b)[^0-9]{0,6}(\d{2})[/-](\d{2})[/-](\d{4})", ln, re.I)
        if mm and dob is None:
            dob = "-".join(mm.groups())
            for prev in reversed(lines[max(0, i - 3): i]):
                if re.fullmatch(r"[A-Za-z .]{3,60}", prev) and not re.search(r"government|india|authority|uidai|aadhaar|male|female", prev, re.I):
                    name = prev.upper()
                    break
        ym = re.search(r"year of birth[^0-9]{0,6}(\d{4})", ln, re.I)
        if ym and yob is None:
            yob = ym.group(1)
    gm = re.search(r"\b(male|female|transgender)\b", text, re.I)
    if gm:
        gender = gm.group(1).upper()
    pin = re.findall(r"(?<!\d)([1-9]\d{5})(?!\d)", text)
    result = {
        "aadhaar_checksum_valid": bool(valid),
        "aadhaar_last4": (number[-4:] if number else (masked[0] if masked else None)),
        "aadhaar_masked_on_card": bool(masked) and not valid,
        "vid_present": bool(vid) and not valid,
        "name": name, "date_of_birth": dob, "year_of_birth": yob, "gender": gender,
        "pin_code": pin[-1] if pin else None,
        "invalid_checksum_candidates": len(invalid),
    }
    if number:
        result["aadhaar_number"] = ("XXXX XXXX " + number[-4:]) if MASK_AADHAAR_IN_OUTPUT else f"{number[:4]} {number[4:8]} {number[8:]}"
    return result


def detect_identity_document(text: str) -> Optional[str]:
    low = text.lower()
    if re.search(r"unique identification authority|uidai|aadhaar|आधार|your aadhaar no", low):
        return "AADHAAR_CARD"
    if re.search(r"income tax department|permanent account number", low) and re.search(PAN_RE, text.upper()):
        return "PAN_CARD"
    return None


def extract_identity_fields(text: str) -> Dict[str, Any]:
    kind = detect_identity_document(text)
    out: Dict[str, Any] = {"document_hint": kind}
    if kind == "PAN_CARD":
        out["pan_card"] = extract_pan_card_fields(text)
    elif kind == "AADHAAR_CARD":
        out["aadhaar_card"] = extract_aadhaar_fields(text)
    gst = re.findall(r"\b[0-3][0-9][A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", text.upper())
    if gst:
        out["gstin_checks"] = [{"gstin": g, "checksum_valid": gstin_checksum_valid(g)} for g in dict.fromkeys(gst)]
    return out


# 8. BANK METADATA EXTRACTION
def _clean_meta_text(value: Any) -> str:
    if value is None:
        return ""
    s = html.unescape(str(value))
    s = re.sub(r"<[^>]+>", " ", s)
    s = s.replace("**", "").replace("__", "").replace("|", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return re.sub(r"^[\s:\-–=]+", "", s).strip()


def _extract_pdf_page1_visual_lines(file_path: Optional[str]) -> str:
    """Page-1 lines rebuilt from native text (vertical-centre clustering, not y//4 buckets)."""
    if not file_path or Path(file_path).suffix.lower() != ".pdf":
        return ""
    try:
        with pymupdf.open(file_path) as doc:
            if len(doc) == 0:
                return ""
            spans = _native_page_spans(doc[0], 1)
        return "\n".join(" ".join(c["text"] for c in _merge_cells(r, _median_height(spans))) for r in _cluster_rows(spans))
    except Exception:
        return ""


def _bank_from_text(up: str) -> Optional[str]:
    for bank in KNOWN_BANKS:
        if re.search(rf"(?<![A-Z0-9]){re.escape(bank)}(?![A-Z0-9])", up):     # 'SBI' no longer matches inside 'SBIN0001234'
            return bank
    return None


def extract_financial_metadata(markdown_text: str, tables_data: List[Dict[str, Any]], file_path: Optional[str] = None) -> Dict[str, Any]:
    """Bank / KYC metadata with validation."""
    candidates = defaultdict(list)

    def _validate(field: str, val: str) -> Optional[str]:
        v = _clean_meta_text(val)
        if not v:
            return None
        up = v.upper()
        if field == "ifsc_code":
            m = re.search(r"\b[A-Z]{4}0[A-Z0-9]{6}\b", up)
            return m.group(0) if m else None
        if field == "pan":
            m = re.search(PAN_RE, up)
            return m.group(0) if m else None
        if field == "account_number":
            m = re.search(r"\b\d{8,22}\b", v)
            return m.group(0) if m else None
        if field == "bank_name":
            if re.fullmatch(r"[\d,.\-+\s]+", v) or len(re.findall(r"[A-Za-z]", v)) < 3:
                return None
            b = _bank_from_text(up)
            if b:
                return b
            return v if 3 <= len(v) <= 60 else None
        if field == "branch":
            low_v = v.lower().strip()
            if low_v in {"details", "detail", "info", "information", "summary", "name", "code", "address", "contact", "n/a", "na", "none"}:
                return None
            if any(bad in low_v for bad in ("account type", "account number", "currency", "statement date")):
                return None
            return v if 2 <= len(re.findall(r"[A-Za-z]", v)) and len(v) <= 60 else None
        if field == "account_holder":
            if any(w in v.lower() for w in ("withdrawal", "deposit", "neft", "rtgs", "imps", "upi", "balance")):
                return None
            return v if 2 <= len(re.findall(r"[A-Za-z]", v)) and len(v) <= 100 else None
        return v

    def _add(field: str, value: Any, conf: float) -> bool:
        val = _validate(field, str(value))
        if val:
            candidates[field].append((conf, val))
            return True
        return False                                   # (this used to return None, so `matched` was never True)

    visual_p1 = _extract_pdf_page1_visual_lines(file_path)
    norm_md = _normalize_html_tables_in_markdown(markdown_text or "")
    combined_source = f"{visual_p1}\n{norm_md}" if visual_p1 else norm_md
    header_part = re.split(r"(?i)\b(?:balance\s+brought\s+forward|date\s+description\s+withdrawal|\|\s*date\s*\|)", combined_source, maxsplit=1)[0]

    for line in header_part.splitlines():
        lc = _clean_meta_text(line)
        if not lc:
            continue
        lc = re.sub(r"(?i)acc[o0]unt", "Account", lc)          # 'Acc0untNo' (letter O read as zero)
        up = lc.upper()
        for m in re.finditer(r"(?<![A-Z0-9])[A-Z]{4}0[A-Z0-9]{6}(?![0-9])", up):    # tolerant of glued text ('...1234PAN')
            _add("ifsc_code", m.group(0), 0.90)
            bank = _IFSC_BANKS.get(m.group(0)[:4])
            if bank:
                _add("bank_name", bank, 0.86)           # bank from the IFSC prefix - deterministic, OCR-proof
        for m in re.finditer(PAN_RE, up):
            _add("pan", m.group(0), 0.90)
        b = _bank_from_text(up)
        if b:
            _add("bank_name", b, 0.85)
        # several 'Label: value' pairs on one line (OCR rows are joined): split on the labels
        for k_low_pat, field, val_pat in (
            (r"account\s*(?:no|number)\.?", "account_number", r"(\d{8,22})"),
            (r"ifsc(?:\s*code)?", "ifsc_code", r"([A-Z]{4}0[A-Z0-9]{6})"),
            (r"pan(?:\s*(?:no|number))?", "pan", r"([A-Z]{3}[PCHFATBLJG][A-Z][0-9]{4}[A-Z])"),
        ):
            for m in re.finditer(rf"(?i){k_low_pat}\s*[:\-]?\s*{val_pat}", lc):
                _add(field, m.group(1), 0.89)
        if ":" in lc:
            k, v = lc.split(":", 1)
            k_low = re.sub(r"[^a-z0-9]+", " ", k.lower()).strip()
            k_low = re.sub(r"(?<=[a-z])(?=(?:holder|number|no|name|code|period|date)\b)", " ", k_low) if " " not in k_low else k_low
            matched = False
            for field, labels in FIELD_LABELS.items():
                if any(re.search(rf"\b{re.escape(lbl)}$", k_low) for lbl in labels):
                    if _add(field, v, 0.88 if visual_p1 else 0.82):
                        matched = True
                        break
            if not matched:
                for field, labels in FIELD_LABELS.items():
                    if field == "branch" and any(w in k_low for w in ("address", "code", "phone", "mobile", "email", "fax", "ifsc", "micr", "pin", "gst", "contact", "details", "timing", "hours")):
                        continue
                    if any(re.search(rf"\b{re.escape(lbl)}\b", k_low) for lbl in labels):
                        if _add(field, v, 0.84 if visual_p1 else 0.80):
                            break

    final_meta = {}
    for field, items in candidates.items():
        items.sort(key=lambda x: x[0], reverse=True)
        final_meta[field] = items[0][1]
    return final_meta


# ==============================================================================
# 9. VERIFICATION (real checks - the old one compared the Markdown with itself and always passed)
# ==============================================================================
def _parse_amount_loose(s: Any) -> Optional[float]:
    if s is None:
        return None
    t = re.sub(r"(?:Cr|Dr|CR|DR)$", "", str(s).strip()).replace(",", "").replace("₹", "").strip()
    try:
        return float(t)
    except ValueError:
        return None


def verify_extraction_against_markdown(tables_data: List[Dict[str, Any]], markdown_text: str,
                                       pages: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """A row is 'verified' when (a) every cell under a Debit/Credit/Balance/Amount column parses as a number
    and (b) none of its cells is a span the OCR engines disagreed about. For native-text pages confidence is 1.0.
    Same keys as before (+ extras)."""
    low_agree: set = set()
    confs: List[float] = []
    agree: List[float] = []
    for p in pages or []:
        for s in p.get("spans", []):
            confs.append(float(s.get("conf", 1.0)))
            a = float(s.get("agreement", 1.0))
            agree.append(a)
            if a < 0.6 or float(s.get("conf", 1.0)) < 0.5:
                low_agree.add(re.sub(r"\s+", "", s["text"]).lower())
                for alt in s.get("alts", []):
                    low_agree.add(re.sub(r"\s+", "", alt).lower())

    total_rows = verified_rows = numeric_cells = numeric_ok = 0
    for tbl in tables_data:
        num_cols = [c for c in tbl.get("columns", []) if _group_of(re.sub(r"_\d+$", "", c)) in _NUMERIC_GROUPS]
        for row in tbl.get("data", []):
            total_rows += 1
            ok = True
            for c in num_cols:
                v = row.get(c)
                if v is None:
                    continue
                numeric_cells += 1
                if _parse_amount_loose(v) is None:
                    ok = False
                else:
                    numeric_ok += 1
            if ok and any(re.sub(r"\s+", "", str(v)).lower() in low_agree for v in row.values() if v):
                ok = False
            if ok and num_cols:
                verified_rows += 1
            elif ok and not num_cols:
                verified_rows += 1
    pass_rate = round((verified_rows / max(1, total_rows)) * 100, 2) if total_rows else 100.0
    return {
        "total_tables": len(tables_data), "total_rows": total_rows, "verified_rows": verified_rows, "row_pass_rate": pass_rate,
        "numeric_cells": numeric_cells, "numeric_cells_valid": numeric_ok,
        "ocr_mean_confidence": round(sum(confs) / len(confs), 4) if confs else None,
        "ocr_mean_agreement": round(sum(agree) / len(agree), 4) if agree else None,
        "low_confidence_spans": len(low_agree),
        "method": "numeric_format + cross_engine_agreement",
    }

# 10. MAIN ENTRY POINT
def extract_universal_document(file_path: str, use_glm_ocr: bool = False, ocr_mode: Optional[str] = None,
                               progress_callback: Optional[Callable[[int, int, str], None]] = None,
                               include_spans: bool = True) -> Dict[str, Any]:
    """Unified, local-only extraction. Returns the same keys as before plus pages / identity_fields / warnings."""
    t0 = time.time()
    from core.doc_extractor import check_password_protection

    lock_info = check_password_protection(file_path)
    if lock_info["is_protected"]:
        return {
            "status": "PASSWORD_PROTECTED",
            "is_password_protected": True,
            "message": lock_info["reason"],
            "source_file": Path(file_path).name,
            "extraction_engine": "SECURITY_GATE",
            "processing_time_sec": round(time.time() - t0, 2),
            "detection": {"doc_code": "PASSWORD_PROTECTED", "is_protected": True},
            "markdown_content": "",
            "financial_metadata": {},
            "identity_fields": {},
            "tables": [],
            "structured_json": None,
            "verification": {},
            "pages": [],
            "warnings": [lock_info["reason"]],
        }
    ocr_mode = (ocr_mode or os.environ.get("DOC_OCR_MODE") or "fast").lower()
    if ocr_mode not in {"fast", "accurate", "max"}:
        ocr_mode = "fast"
    mode = detect_document_mode(file_path)
    warnings: List[str] = []
    json_content = None
    engine_used = "PYMUPDF_NATIVE"
    pages: List[Dict[str, Any]] = []
    ext = Path(file_path).suffix.lower()

    if ext in {".xlsx", ".xls", ".xlsm", ".csv", ".tsv", ".docx"}:
        markdown_content, json_content = _run_docvortex_pipeline(file_path)      # needs docvortex; unchanged behaviour
        engine_used = "DOCVORTEX_NATIVE"
    else:
        markdown_content = ""
        if mode.get("is_native_pdf"):
            try:
                markdown_content, json_content = _run_docvortex_pipeline(file_path)
                engine_used = "DOCVORTEX_NATIVE"
            except Exception as exc:
                if not isinstance(exc, ImportError):
                    warnings.append(f"DocVortex failed ({exc}); used the built-in PyMuPDF layout instead")
                markdown_content = ""
        pages, label = _run_pages(file_path, mode, ocr_mode, use_glm_ocr, "glm-ocr:q8_0", progress_callback, warnings)
        if not markdown_content:
            markdown_content = "\n\n".join(f"--- PAGE {p['page_number']} ---\n{p['markdown']}" for p in pages)
            kinds = {p["source"] for p in pages}
            if kinds == {"native"}:
                engine_used = "PYMUPDF_NATIVE"
            elif kinds == {"ocr"}:
                engine_used = f"LOCAL_OCR[{label}]/{ocr_mode.upper()}"
            else:
                engine_used = f"HYBRID[{label}]"

    tables_data = extract_tables_with_polars(markdown_content)
    financial_metadata = extract_financial_metadata(markdown_content, tables_data, file_path=file_path)
    identity_fields = extract_identity_fields(markdown_content)
    verification = verify_extraction_against_markdown(tables_data, markdown_content, pages)

    pages_out = []
    for p in pages:
        q = {k: v for k, v in p.items() if k not in ("spans",)}
        if include_spans:
            q["spans"] = p.get("spans", [])
        pages_out.append(q)

    return {
        "source_file": Path(file_path).name,
        "extraction_engine": engine_used,
        "processing_time_sec": round(time.time() - t0, 2),
        "detection": mode,
        "markdown_content": markdown_content,
        "financial_metadata": financial_metadata,
        "identity_fields": identity_fields,
        "tables": tables_data,
        "structured_json": json_content,
        "verification": verification,
        "pages": pages_out,
        "warnings": warnings,
        "privacy": {"llm_used": False, "external_calls": False, "local_vlm_allowed": _local_vlm_allowed()},
        "timestamp": datetime.now().isoformat(),
    }
