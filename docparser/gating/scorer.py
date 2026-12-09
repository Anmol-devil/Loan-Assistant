"""Explainable document-vs-prose scorer. Two independent 0..1 scores, each a sum of listed contributions."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .features import Features, extract_features

# phrases that only occur in paperwork (letters, certificates, agreements, forms)
FORMAL_RX = re.compile(
    r"\b(hereby|whereas|hereinafter|witness(?:eth)?|in witness whereof|this is to certify|to whom it may concern|"
    r"dear (?:sir|madam|mr|ms|mrs)|yours (?:sincerely|faithfully)|authori[sz]ed signatory|lessor|lessee|landlord|tenant|"
    r"signature|signed|declaration|undersigned|applicant|employee id|ref(?:erence)? ?(?:no|number)?\s*[:.]|"
    r"subject\s*:|annexure|clause|terms and conditions|date of joining|ctc|probation|notice period|designation)\b", re.I)


@dataclass
class GateScore:
    document: float = 0.0           # 0..1
    prose: float = 0.0              # 0..1
    decision: str = "uncertain"     # document | not_document | uncertain
    reasons: List[str] = field(default_factory=list)
    features: Features = field(default_factory=Features)

    def to_dict(self) -> dict:
        return {"document_score": round(self.document, 3), "prose_score": round(self.prose, 3), "decision": self.decision,
                "reasons": list(self.reasons), "features": self.features.to_dict()}


def _cap(x: float) -> float:
    return max(0.0, min(1.0, x))


def score_text(text: str, cfg, *, known_type_conf: float = 0.0) -> GateScore:
    f = extract_features(text)
    g = GateScore(features=f)
    if f.words < cfg.min_words:
        g.reasons.append(f"only {f.words} words (< {cfg.min_words}): too little text to judge")
        g.decision = "uncertain"
        return g

    formal = len({m.group(1).lower() for m in FORMAL_RX.finditer(text)})
    structure = _cap(1.2 * f.kv_ratio + 1.2 * f.table_ratio + f.numbered_ratio)
    parts: List[Tuple[str, float, float]] = [
        ("label:value / table / clause structure", 0.40 * structure, structure),
        ("dates, amounts, ID-like tokens", 0.25 * _cap(f.fielded_rate / 8.0), f.fielded_rate),
        ("paperwork phrases (certify, hereby, signature...)", 0.25 * _cap(formal / 3.0), formal),
        ("official vocabulary", 0.10 * _cap(f.vocab_distinct / 12.0), f.vocab_distinct),
    ]
    doc = sum(p[1] for p in parts)
    prose_parts: List[Tuple[str, float, float]] = [
        ("mostly long wrapped paragraphs", 0.30 * _cap((f.long_line_word_share - 0.5) / 0.5), f.long_line_word_share),
        ("essay/story/news wording (chapter, author, argues...)", 0.30 * _cap(f.narrative_rate / 3.0), f.narrative_rate),
        ("long flowing sentences", 0.25 * _cap(f.sentences / 5.0) if f.avg_sentence_words >= 14 else 0.0, f.avg_sentence_words),
        ("personal pronouns (he/she/we/you)", 0.10 * _cap(f.pronoun_rate / 6.0), f.pronoun_rate),
        ("section headings (Chapter, Summary, Introduction)", 0.10 * _cap(float(f.headings)), f.headings),
    ]
    prose = sum(p[1] for p in prose_parts)
    # prose about a subject has paragraphs but none of the form structure: that is the strongest single signal
    if structure < 0.1 and f.fielded_rate < 3 and formal == 0 and f.long_line_word_share > 0.8:
        prose += 0.10
        prose_parts.append(("no fields, tables or paperwork phrases at all", 0.10, 0.0))
    g.document, g.prose = _cap(doc), _cap(prose)
    for name, w, v in parts:
        if w >= 0.02:
            g.reasons.append(f"+document {w:.2f}  {name} ({v:.2f})")
    for name, w, v in prose_parts:
        if w >= 0.02:
            g.reasons.append(f"+prose {w:.2f}  {name} ({v:.2f})")

    if known_type_conf >= cfg.known_type_min_confidence and g.prose < cfg.known_type_max_prose and g.prose < 0.5:
        g.decision = "document"
        g.reasons.append(f"classified as a known document type ({known_type_conf:.2f}) and text is not prose")
    elif g.prose >= cfg.block_prose_above and g.document < cfg.block_if_document_below:
        g.decision = "not_document"
    elif g.document >= cfg.pass_document_above and g.prose < cfg.pass_if_prose_below:
        g.decision = "document"
    elif g.prose - g.document >= 0.35:
        g.decision = "not_document"
    elif g.document - g.prose >= 0.25:
        g.decision = "document"
    else:
        g.decision = "uncertain"
    return g
