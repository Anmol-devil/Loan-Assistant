"""Markdown -> structured data. Pure functions, no I/O, no engine dependencies."""
from docparser.structure.basic_info import extract_basic_info  # noqa: F401
from docparser.structure.metadata import extract_metadata_candidates, rank_candidates  # noqa: F401
from docparser.structure.tables import (  # noqa: F401
    find_table_blocks_simple, merge_continued_tables, parse_table_block, split_tables_and_text,
)
