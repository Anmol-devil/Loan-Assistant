"""Plain data containers shared across modules (no behaviour, no heavy imports)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


# ---- profiling / routing ----------------------------------------------------
@dataclass
class PageInfo:
    index: int                      # 0-based
    chars: int = 0
    image_cover: Optional[float] = None
    garbled: bool = False
    scanned: bool = False


@dataclass
class DocProfile:
    path: str
    filename: str
    extension: str
    kind: str                       # pdf | image | spreadsheet | office | other
    size_kb: float
    route: str                      # native | ocr | hybrid
    reason: str
    confidence: float
    page_count: int = 0
    scanned_pages: List[int] = field(default_factory=list)   # 1-based
    native_pages: List[int] = field(default_factory=list)    # 1-based
    pages: List[PageInfo] = field(default_factory=list, repr=False)

    @property
    def requires_ocr(self) -> bool:
        return self.route in ("ocr", "hybrid")


# ---- OCR ---------------------------------------------------------------------
@dataclass
class OcrLine:
    text: str
    score: float
    box: Any = None                 # 4 points [[x,y],...] or None


@dataclass
class PageText:
    """Plain text of one page from either the PDF text layer or RapidOCR."""
    page: int                       # 1-based
    text: str
    source: str                     # text_layer | rapidocr
    confidence: float = 1.0
    lines: List[OcrLine] = field(default_factory=list, repr=False)


@dataclass
class PageOcr:
    page_number: int                 # 1-based page number in the source document
    status: str = "pending"          # success | blank | empty | failed | cached
    markdown: str = ""
    chars: int = 0
    tables: int = 0
    seconds: float = 0.0
    attempts: int = 0
    truncated: bool = False
    error: Optional[str] = None


# ---- classification / extraction ------------------------------------------
@dataclass
class Classification:
    doc_type: str                    # aadhaar | pan | voter_id | bank_statement | salary_slip | unknown
    label: str
    tier: str                        # simple (ID card) | complex (tables) | unknown
    confidence: float
    scores: Dict[str, float] = field(default_factory=dict)
    evidence: List[str] = field(default_factory=list)
    method: str = ""                 # text_layer | rapidocr | post_parse
    text_chars: int = 0


@dataclass
class FieldValue:
    value: str
    confidence: float
    source: str                      # regex_validated | label | heuristic


@dataclass
class IdExtraction:
    doc_type: str
    fields: Dict[str, FieldValue] = field(default_factory=dict)
    missing_required: List[str] = field(default_factory=list)
    missing_expected: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def mean_confidence(self) -> float:
        if not self.fields:
            return 0.0
        return round(sum(f.confidence for f in self.fields.values()) / len(self.fields), 3)

    def needs_escalation(self, below: float) -> bool:
        return bool(self.missing_required) or bool(self.missing_expected) or self.mean_confidence < below

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_type": self.doc_type,
            "fields": {k: {"value": v.value, "confidence": v.confidence, "source": v.source}
                       for k, v in self.fields.items()},
            "missing_required": self.missing_required,
            "missing_expected": self.missing_expected,
            "notes": self.notes,
            "mean_confidence": self.mean_confidence,
        }


# ---- result ------------------------------------------------------------------
@dataclass
class PipelineResult:
    ok: bool
    source: str
    route: str = ""
    out_dir: str = ""
    files: Dict[str, str] = field(default_factory=dict)
    summary: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    cached: bool = False
    doc_type: str = "unknown"
    classification: Dict[str, Any] = field(default_factory=dict)
    id_fields: Dict[str, Any] = field(default_factory=dict)   # IdExtraction.to_dict() for ID cards
    status: str = ""                 # ok | failed | blocked | needs_password | not_document  ("" -> derived from ok)
    security: Dict[str, Any] = field(default_factory=dict)       # ScanReport.to_dict()
    content_gate: Dict[str, Any] = field(default_factory=dict)   # ContentVerdict.to_dict()
    provenance: Dict[str, Any] = field(default_factory=dict)     # generator, tamper signals, advisory findings
    attempt_id: str = ""

    def __post_init__(self) -> None:
        if not self.status:
            self.status = "ok" if self.ok else "failed"

    def __str__(self) -> str:
        if self.status in ("blocked", "not_document", "needs_password"):
            return f"[{self.status.upper()}] {Path(self.source).name}: {self.error}"
        if not self.ok:
            return f"[FAILED] {self.source}: {self.error}"
        s = self.summary
        return (f"[OK{' (cached)' if self.cached else ''}] {Path(self.source).name} -> "
                f"type={self.doc_type} route={self.route} engine={s.get('engine')} "
                f"pages={s.get('pages')} tables={s.get('tables')} accuracy={s.get('overall_accuracy')}% "
                f"time={s.get('total_seconds')}s\n        outputs: {self.out_dir}")
