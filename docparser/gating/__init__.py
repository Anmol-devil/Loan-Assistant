"""Content gate: is the upload really a document (and not an article / essay / chapter summary)?"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .judge import LlmJudge
from .scorer import GateScore, score_text

__all__ = ["ContentGate", "ContentVerdict"]


@dataclass
class ContentVerdict:
    decision: str                 # allow | block
    method: str                   # skipped | known_type | heuristic | llm | fallback
    category: str = ""
    document_score: float = 0.0
    prose_score: float = 0.0
    reasons: List[str] = field(default_factory=list)
    warning: str = ""

    @property
    def allowed(self) -> bool:
        return self.decision == "allow"

    def to_dict(self) -> dict:
        return {"decision": self.decision, "method": self.method, "category": self.category,
                "document_score": round(self.document_score, 3), "prose_score": round(self.prose_score, 3),
                "reasons": self.reasons, "warning": self.warning}

    @classmethod
    def from_dict(cls, d: dict) -> "ContentVerdict":
        return cls(d.get("decision", "allow"), d.get("method", ""), d.get("category", ""), d.get("document_score", 0.0),
                   d.get("prose_score", 0.0), list(d.get("reasons", [])), d.get("warning", ""))


class ContentGate:
    def __init__(self, cfg, ollama_host: str = "http://localhost:11434", judge: Optional[LlmJudge] = None):
        self.cfg = cfg
        self.judge = judge if judge is not None else (LlmJudge(cfg, ollama_host) if cfg.use_llm else None)

    def check(self, text: str, *, known_type_conf: float = 0.0) -> ContentVerdict:
        c = self.cfg
        if not c.enabled or c.mode == "off":
            return ContentVerdict("allow", "skipped")
        text = (text or "")[: c.sample_chars]
        s: GateScore = score_text(text, c, known_type_conf=known_type_conf)
        v = ContentVerdict("allow", "heuristic", document_score=s.document, prose_score=s.prose, reasons=list(s.reasons))
        if s.decision == "document":
            v.method = "known_type" if known_type_conf >= c.known_type_min_confidence and s.prose < c.known_type_max_prose and s.prose < 0.5 else "heuristic"
            return v
        if s.decision == "not_document":
            v.decision, v.category = "block", "prose"
            v.reasons.insert(0, "Text reads like an article/essay/summary, not a document")
            return v
        # grey zone
        if self.judge is not None:
            j = self.judge.classify(text)
            if j is not None and j.confidence >= c.llm_min_confidence:
                v.method, v.category = "llm", j.category
                v.reasons.append(f"local model: {j.category} ({j.confidence:.2f}) - {j.reason}")
                v.decision = "allow" if j.is_document else "block"
                return v
        v.method = "fallback"
        block = c.uncertain_action == "block" or c.mode == "strict"
        v.decision = "block" if block else "allow"
        if block:
            v.reasons.insert(0, "Could not decide whether this is a document (blocked by policy)")
        else:
            v.warning = "Content check was inconclusive; processed anyway (set content_gate.uncertain_action=block to refuse)."
        return v
