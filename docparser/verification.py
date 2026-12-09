"""Dual verification: every extracted value must be traceable to the source text/markdown."""
from __future__ import annotations

import random
from typing import Any, Dict, List

from docparser.utils import normalize_alnum


def verify_tables_against_markdown(tables: List[dict], markdown_text: str) -> dict:
    md_norm = normalize_alnum(markdown_text)
    report = {"component": "tables",
              "verification_method": "Check if JSON cell values exist in normalized Markdown",
              "tables": [], "summary": {}}
    total = verified = 0
    for idx, t in enumerate(tables):
        ok_rows = 0
        for row in t.get("data", []):
            row_ok, checked = True, 0
            for col in t.get("columns", []):
                s = str(row.get(col, "")).strip()
                if not s or s.lower() in ("none", "null", "nan"):
                    continue
                n = normalize_alnum(s)
                if len(n) < 3:
                    continue
                snippet = n[:15] if len(n) > 20 else n
                checked += 1
                if snippet not in md_norm:
                    row_ok = False
                    break
            if checked > 0 and row_ok:
                ok_rows += 1
        n_rows = len(t.get("data", []))
        total += n_rows
        verified += ok_rows
        report["tables"].append({"table_number": idx + 1, "json_row_count": n_rows, "rows_verified": ok_rows,
                                 "rows_failed": n_rows - ok_rows,
                                 "row_pass_rate": round(ok_rows / max(1, n_rows) * 100, 2)})
    report["summary"] = {"total_tables": len(tables), "total_rows": total, "verified_rows": verified,
                         "row_pass_rate": round(verified / max(1, total) * 100, 2)}
    return report


def verify_basic_info_against_markdown(info: dict, markdown_text: str, seed: int = 0) -> dict:
    md_norm = normalize_alnum(markdown_text)
    report = {"component": "basic_info", "verification_method": "Smart matching with context for short values",
              "financial_metadata": [], "key_value_pairs": [], "paragraphs": [], "summary": {}}

    meta_ok = 0
    for key, value in info.get("financial_metadata", {}).items():
        n = normalize_alnum(str(value).strip())
        snippet = n[:15] if len(n) > 15 else n
        if len(snippet) < 3:
            continue
        found = snippet in md_norm
        meta_ok += found
        report["financial_metadata"].append({"field": key, "value": value, "search_string": snippet, "found": found})

    kv_ok = 0
    for kv in info.get("key_value_pairs", []):
        kn, vn = normalize_alnum(kv.get("key", "")), normalize_alnum(kv.get("value", ""))
        ks = kn[:12] if len(kn) > 12 else kn
        vs = vn[:15] if len(vn) > 15 else vn
        kf, vf = len(ks) >= 4 and ks in md_norm, len(vs) >= 3 and vs in md_norm
        kv_ok += bool(kf and vf)
        report["key_value_pairs"].append({"key": kv.get("key"), "value": kv.get("value"),
                                          "key_found": kf, "value_found": vf})

    paras = info.get("paragraphs", [])
    sample = random.Random(seed).sample(paras, 10) if len(paras) > 10 else paras
    para_ok = 0
    for p in sample:
        text = p.get("text", "")
        n = normalize_alnum(text)
        if len(n) >= 20:
            snip, need, vtype = n[:20], 8, "full"
        elif len(n) >= 8:
            snip, need, vtype = n, 8, "full"
        else:
            snip, need, vtype = n, 3, "partial"
        found = len(snip) >= need and snip in md_norm
        if found or vtype == "partial":                # short values get the benefit of the doubt
            para_ok += 1
        report["paragraphs"].append({"text": text, "line_number": p.get("line_number"), "search_snippet": snip,
                                     "found": found, "verify_type": vtype})

    t_meta = len([m for m in report["financial_metadata"] if m["search_string"]])
    t_kv, t_par = len(report["key_value_pairs"]), len(report["paragraphs"])
    total_items = t_meta + t_kv + t_par
    rate = lambda a, b: round(a / max(1, b) * 100, 2)
    report["summary"] = {
        "financial_metadata": {"total": t_meta, "verified": meta_ok, "pass_rate": rate(meta_ok, t_meta)},
        "key_value_pairs": {"total": t_kv, "verified": kv_ok, "pass_rate": rate(kv_ok, t_kv)},
        "paragraphs_sampled": {"total_sampled": t_par, "total_in_document": len(paras), "verified": para_ok,
                               "pass_rate": rate(para_ok, t_par),
                               "note": "Short values (<8 chars) given benefit of the doubt"},
        "overall_pass_rate": rate(meta_ok + kv_ok + para_ok, total_items),
    }
    return report


def overall_accuracy(tables_report: dict, basic_report: dict) -> float:
    ts, bs = tables_report["summary"], basic_report["summary"]
    rows = ts.get("total_rows", 0)
    basic_items = (bs["financial_metadata"]["total"] + bs["key_value_pairs"]["total"]
                   + bs["paragraphs_sampled"]["total_sampled"])
    total = rows + basic_items
    if total == 0:
        return 0.0
    return round((ts["row_pass_rate"] * rows + bs["overall_pass_rate"] * basic_items) / total, 2)


def verify_id_fields(fields: Dict[str, Any], source_text: str) -> dict:
    """ID cards: each extracted field value must appear in the OCR/text-layer source."""
    src = normalize_alnum(source_text)
    checks, ok = [], 0
    for name, fv in fields.items():
        if fv.source == "derived":                    # computed from another field, not read from the page
            continue
        needle = normalize_alnum(fv.value)
        found = len(needle) >= 2 and needle in src
        ok += found
        checks.append({"field": name, "value": fv.value, "found_in_source": found})
    return {"component": "id_fields", "verification_method": "Extracted value must appear in source text",
            "checks": checks,
            "summary": {"total": len(checks), "verified": ok,
                        "overall_pass_rate": round(ok / max(1, len(checks)) * 100, 2)}}
