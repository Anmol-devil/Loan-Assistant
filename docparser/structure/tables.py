"""Markdown/HTML -> structured tables (with multi-page continuation merging)."""
from __future__ import annotations

import html
import logging
import re
from typing import List, Optional, Tuple

log = logging.getLogger(__name__)

PAGE_RE = re.compile(r"<!--\s*page\s+(\d+)\s*-->", re.I)
SEG_RE = re.compile(r"<!--\s*segment\b", re.I)


def split_markdown_row(line: str) -> List[str]:
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    cells = re.split(r"(?<!\\)\|", line)
    return [c.replace(r"\|", "|").strip() for c in cells]


def is_table_line(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.endswith("|") and s.count("|") >= 2


def is_separator_row(line: str) -> bool:
    cells = split_markdown_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c.strip()) for c in cells)


def make_unique_headers(headers: List[str]) -> List[str]:
    out, seen = [], {}
    for i, h in enumerate(headers, start=1):
        base = h.strip() if h and h.strip() else f"column_{i}"
        if base not in seen:
            seen[base] = 0
            out.append(base)
        else:
            seen[base] += 1
            out.append(f"{base}_{seen[base]}")
    return out


def html_table_to_markdown(html_table: str) -> str:
    try:
        html_table = html.unescape(html_table)
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html_table, re.DOTALL | re.IGNORECASE)
        md_rows = []
        for row in rows:
            cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.DOTALL | re.IGNORECASE)
            cleaned = []
            for cell in cells:
                txt = " ".join(re.sub(r"<[^>]+>", " ", cell).split()).strip()
                cleaned.append(txt.replace("|", "\\|"))
            if cleaned:
                md_rows.append("| " + " | ".join(cleaned) + " |")
        if len(md_rows) < 2:
            return "\n".join(md_rows)
        ncols = md_rows[0].count("|") - 1
        return "\n".join([md_rows[0], "| " + " | ".join(["---"] * ncols) + " |"] + md_rows[1:])
    except Exception as e:  # pragma: no cover
        log.warning("HTML table conversion failed: %s", e)
        return ""


def find_table_blocks_simple(markdown_text: str) -> List[List[str]]:
    """Cheap table counter for OCR statistics."""
    blocks, cur = [], []
    for line in markdown_text.splitlines():
        if is_table_line(line):
            cur.append(line)
        else:
            if len(cur) >= 2:
                blocks.append(cur)
            cur = []
    if len(cur) >= 2:
        blocks.append(cur)
    return blocks


def split_tables_and_text(markdown_text: str):
    """
    One pass over the markdown: returns (table_blocks, text_lines).
    - Markdown AND HTML tables are both captured (HTML converted to markdown).
    - Page markers (<!-- page N -->) are tracked so tables know which page they live on.
    """
    lines = markdown_text.splitlines()
    blocks: List[dict] = []
    text_lines: List[Tuple[int, str]] = []
    cur: List[Tuple[int, str]] = []
    cur_page: Optional[int] = None
    page: Optional[int] = None
    html_buf: Optional[List[str]] = None
    html_start = 0
    html_page: Optional[int] = None

    def flush_md():
        nonlocal cur
        if len(cur) >= 2:
            blocks.append({"start_line": cur[0][0], "end_line": cur[-1][0], "lines": [l for _, l in cur],
                           "format": "markdown", "page": cur_page})
        else:
            text_lines.extend(cur)
        cur = []

    def finish_html(end_no: int):
        nonlocal html_buf
        md = html_table_to_markdown("\n".join(html_buf))
        if md:
            blocks.append({"start_line": html_start, "end_line": end_no, "lines": md.splitlines(),
                           "format": "html", "page": html_page})
        html_buf = None

    for no, line in enumerate(lines, start=1):
        if html_buf is None:
            m = PAGE_RE.search(line)
            if m:
                flush_md()
                page = int(m.group(1))
                text_lines.append((no, line))
                continue
            if SEG_RE.search(line):
                flush_md()
                page = None
                text_lines.append((no, line))
                continue

        low = line.lower()
        if html_buf is None and "<table" in low:
            flush_md()
            html_buf, html_start, html_page = [line], no, page
            if "</table>" in low:               # one-line <table>...</table> (very common in OCR output)
                finish_html(no)
            continue
        if html_buf is not None:
            html_buf.append(line)
            if "</table>" in low:
                finish_html(no)
            continue

        if is_table_line(line):
            if not cur:
                cur_page = page
            cur.append((no, line))
        else:
            flush_md()
            text_lines.append((no, line))

    flush_md()
    if html_buf is not None:                    # unterminated <table>: keep it as text
        text_lines.extend((html_start + i, l) for i, l in enumerate(html_buf))
    return blocks, text_lines


def parse_table_block(block: dict, number: int) -> dict:
    lines = block["lines"]
    warnings: List[dict] = []
    sep_idx = next((i for i, l in enumerate(lines) if is_separator_row(l)), None)

    if sep_idx is None:
        warnings.append({"row": 0, "issue": "no_separator_row_first_row_used_as_header"})
        raw_header, data_lines = split_markdown_row(lines[0]), lines[1:]
    elif sep_idx == 0:
        data_lines = lines[1:]
        width = len(split_markdown_row(data_lines[0])) if data_lines else 0
        raw_header = [""] * width
    else:
        raw_header, data_lines = split_markdown_row(lines[sep_idx - 1]), lines[sep_idx + 1:]

    headers = make_unique_headers(raw_header)
    rows: List[dict] = []
    for line in data_lines:
        if is_separator_row(line):
            continue
        cells = split_markdown_row(line)
        if not any(c.strip() for c in cells):
            continue
        n_exp, n_act = len(headers), len(cells)
        row_no = len(rows) + 1
        if n_act < n_exp:
            warnings.append({"row": row_no, "issue": "missing_cells", "expected": n_exp, "actual": n_act,
                             "raw_line": line})
            cells = cells + [None] * (n_exp - n_act)
        elif n_act > n_exp:
            warnings.append({"row": row_no, "issue": "extra_cells", "expected": n_exp, "actual": n_act,
                             "raw_line": line, "extra": cells[n_exp:]})
            cells = cells[:n_exp]
        cleaned = [None if c is None or str(c).strip() == "" else str(c).strip() for c in cells]
        rows.append(dict(zip(headers, cleaned)))

    return {
        "table_number": number,
        "source_markdown_lines": {"start": block["start_line"], "end": block["end_line"]},
        "row_count": len(rows),
        "column_count": len(headers),
        "columns": headers,
        "warnings": warnings,
        "data": rows,
        "original_format": block["format"],
        "pages": [block["page"]] if block["page"] is not None else [],
        "_raw_header": raw_header,
        "_md": "\n".join(lines),
        "_merged": False,
    }


def _norm_header(cells: List[str]) -> List[str]:
    return [re.sub(r"[^a-z0-9]", "", c.lower()) for c in cells]


def _header_looks_like_data(cells: List[str]) -> bool:
    filled = [c for c in cells if c.strip()]
    return bool(filled) and sum(1 for c in filled if re.search(r"\d", c)) / len(filled) >= 0.5


def table_to_markdown(t: dict) -> str:
    esc = lambda v: "" if v is None else str(v).replace("|", "\\|")
    out = ["| " + " | ".join(esc(c) for c in t["columns"]) + " |",
           "| " + " | ".join(["---"] * len(t["columns"])) + " |"]
    for r in t["data"]:
        out.append("| " + " | ".join(esc(r.get(c)) for c in t["columns"]) + " |")
    return "\n".join(out)


def merge_continued_tables(tables: List[dict]) -> List[dict]:
    """
    Scanned statements come back page-by-page, so one logical table arrives as N tables.
    Merge table B into A when B starts on the page right after A ends and either
      * B repeats A's header, or
      * B has no header row (its 'header' looks like data) and the same column count.
    Native results carry no page info so they are never touched.
    """
    out: List[dict] = []
    for t in tables:
        prev = out[-1] if out else None
        if prev and prev["pages"] and t["pages"] and t["pages"][0] == prev["pages"][-1] + 1:
            same_header = (_norm_header(prev["_raw_header"]) == _norm_header(t["_raw_header"])
                           and any(_norm_header(prev["_raw_header"])))
            headerless = (t["column_count"] == prev["column_count"] and _header_looks_like_data(t["_raw_header"])
                          and not _header_looks_like_data(prev["_raw_header"]))
            if same_header or headerless:
                offset = prev["row_count"]
                if headerless:
                    first = dict(zip(prev["columns"], [c or None for c in t["_raw_header"]]))
                    t["data"] = [first] + [dict(zip(prev["columns"], r.values())) for r in t["data"]]
                    prev["warnings"].append({"row": offset + 1, "issue": "merged_headerless_continuation",
                                             "page": t["pages"][0]})
                else:
                    t["data"] = [dict(zip(prev["columns"], r.values())) for r in t["data"]]
                for w in t["warnings"]:
                    w = dict(w)
                    w["row"] = w.get("row", 0) + offset
                    prev["warnings"].append(w)
                prev["data"].extend(t["data"])
                prev["row_count"] = len(prev["data"])
                prev["pages"].append(t["pages"][0])
                prev["source_markdown_lines"]["end"] = t["source_markdown_lines"]["end"]
                prev["_merged"] = True
                continue
        out.append(t)
    for i, t in enumerate(out, start=1):
        t["table_number"] = i
        t["_md"] = table_to_markdown(t) if t["_merged"] else t["_md"]
    return out
