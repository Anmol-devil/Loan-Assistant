"""Shared post-processing (markdown -> tables / basic info / metadata) and the file writers."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict

from docparser.structure.basic_info import extract_basic_info
from docparser.structure.metadata import extract_metadata_candidates, rank_candidates
from docparser.structure.tables import merge_continued_tables, parse_table_block, split_tables_and_text
from docparser.utils import write_json, write_text


def _public_table(t: dict) -> dict:
    return {k: v for k, v in t.items() if not k.startswith("_")}


def build_outputs(markdown: str, source_name: str, parser_label: str, route: str) -> dict:
    """Shared post-processing for EVERY general route: markdown in -> all structured artefacts out."""
    blocks, text_lines = split_tables_and_text(markdown)
    tables = merge_continued_tables([parse_table_block(b, i) for i, b in enumerate(blocks, 1)])
    basic = extract_basic_info(text_lines)
    cands = extract_metadata_candidates(tables, basic)
    meta, evidence = rank_candidates(cands)

    tables_md = "# Extracted Tables\n\n" + "".join(f"## Table {t['table_number']}\n\n{t['_md']}\n\n" for t in tables)

    basic_md = "# Document Metadata & Basic Info\n\n"
    if meta:
        basic_md += "## Key Information\n\n"
        basic_md += "".join(f"- **{k.replace('_', ' ').title()}:** {v}\n" for k, v in meta.items()) + "\n"
    if basic["headers"]:
        basic_md += "## Document Headers\n\n"
        basic_md += "".join(f"{'#' * h['level']} {h['text']}\n" for h in basic["headers"]) + "\n"
    if basic["key_value_pairs"]:
        basic_md += "## All Key-Value Pairs\n\n"
        basic_md += "".join(f"- **{kv['key']}:** {kv['value']}\n" for kv in basic["key_value_pairs"]) + "\n"
    if basic["paragraphs"]:
        basic_md += "## Paragraphs / Free Text\n\n"
        basic_md += "".join(f"{p['text']}\n\n" for p in basic["paragraphs"])

    combined_md = ("# Complete Document\n\n## Part 1: Document Metadata\n\n"
                   + basic_md.replace("# Document Metadata & Basic Info\n\n", "")
                   + "\n---\n\n## Part 2: Extracted Tables\n\n"
                   + tables_md.replace("# Extracted Tables\n\n", ""))

    pub_tables = [_public_table(t) for t in tables]
    tables_json = {"extraction_type": "tables", "tables_count": len(pub_tables), "tables": pub_tables}
    basic_json = {"extraction_type": "basic_info", "financial_metadata": meta, "metadata_evidence": evidence,
                  "metadata_candidates": cands, "headers": basic["headers"],
                  "key_value_pairs": basic["key_value_pairs"], "paragraphs": basic["paragraphs"],
                  "raw_text": basic["raw_text"]}
    combined_json = {
        "document_info": {"source_file": source_name, "extraction_timestamp": datetime.now().isoformat(),
                          "parser": parser_label, "route": route},
        "financial_metadata": meta, "metadata_evidence": evidence,
        "basic_info": {"headers": basic["headers"], "key_value_pairs": basic["key_value_pairs"],
                       "paragraphs_count": len(basic["paragraphs"])},
        "tables": pub_tables,
    }
    return {"tables": pub_tables, "basic": basic, "meta": meta, "evidence": evidence, "candidates": cands,
            "tables_md": tables_md, "basic_md": basic_md, "combined_md": combined_md,
            "tables_json": tables_json, "basic_json": basic_json, "combined_json": combined_json,
            "html_tables": sum(1 for b in blocks if b["format"] == "html"),
            "md_tables": sum(1 for b in blocks if b["format"] == "markdown")}


def write_outputs(out_dir: Path, markdown: str, built: dict, source_name: str) -> Dict[str, str]:
    files = {
        "document_md": out_dir / "document.md",
        "tables_md": out_dir / "tables_only.md", "tables_json": out_dir / "tables_only.json",
        "basic_md": out_dir / "basic_info.md", "basic_json": out_dir / "basic_info.json",
        "combined_md": out_dir / "combined_document.md", "combined_json": out_dir / "combined_document.json",
        "metadata_evidence": out_dir / "metadata_evidence.json",
    }
    write_text(files["document_md"], markdown)
    write_text(files["tables_md"], built["tables_md"])
    write_json(files["tables_json"], built["tables_json"])
    write_text(files["basic_md"], built["basic_md"])
    write_json(files["basic_json"], built["basic_json"])
    write_text(files["combined_md"], built["combined_md"])
    write_json(files["combined_json"], built["combined_json"])
    write_json(files["metadata_evidence"], {
        "source_file": source_name, "timestamp": datetime.now().isoformat(),
        "financial_metadata": built["meta"], "selected_evidence": built["evidence"],
        "all_candidates": built["candidates"]})
    return {k: str(v) for k, v in files.items()}
