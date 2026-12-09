"""Rule-based document classifier: keyword + validated-pattern scoring over plain text.

Deliberately model-free: it runs in milliseconds on text from the PDF text layer or RapidOCR,
is deterministic, explains itself (`evidence`), and tolerates OCR noise by matching long
phrases on a "compact" form (letters/digits only) so spacing and punctuation glitches don't matter.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

from docparser.classification.rules import DOC_TYPES, DocTypeSpec, TIER_SIMPLE
from docparser.models import Classification

_NON_WORD = re.compile(r"[\W_]+", re.UNICODE)


def _compact(s: str) -> str:
    return _NON_WORD.sub("", s.lower())


def _keyword_hit(phrase: str, text_lower: str, text_compact: str) -> bool:
    phrase = phrase.strip().lower()
    if not phrase.isascii():
        return phrase in text_lower                          # e.g. Devanagari: plain substring
    comp = _compact(phrase)
    if len(comp) >= 6:
        return comp in text_compact                          # robust to spacing / punctuation noise
    # short tokens ("pf", "vid", "basic"): demand word boundaries to avoid accidental hits
    pat = r"(?<![a-z0-9])" + r"\s+".join(re.escape(w) for w in phrase.split()) + r"(?![a-z0-9])"
    return re.search(pat, text_lower) is not None


def _score_spec(spec: DocTypeSpec, text: str, text_lower: str, text_compact: str) -> Tuple[float, List[str]]:
    raw, evidence = 0.0, []
    for alternatives, weight in spec.keywords:
        for phrase in alternatives.split("|"):
            if _keyword_hit(phrase, text_lower, text_compact):
                raw += weight
                evidence.append(f"keyword:{phrase.strip()}")
                break
    for rule in spec.patterns:
        for m in rule.regex.finditer(text):
            token = m.group(1) if m.groups() else m.group(0)
            if rule.validator is None or rule.validator(token):
                raw += rule.weight
                evidence.append(f"pattern:{rule.name}")
                break
    # ID cards are short. A long document that merely mentions an ID number is not an ID card.
    if spec.tier == TIER_SIMPLE:
        words = len(text.split())
        if words > 800:
            raw *= 0.5
        elif words > 350:
            raw *= 0.75
    return raw, evidence


def classify_text(text: str, min_confidence: float = 0.55, method: str = "",
                  specs: Optional[Sequence[DocTypeSpec]] = None) -> Classification:
    specs = specs or DOC_TYPES
    text = text or ""
    text_lower = " ".join(text.lower().split())
    text_compact = _compact(text)

    raws: Dict[str, float] = {}
    evid: Dict[str, List[str]] = {}
    for spec in specs:
        raws[spec.doc_type], evid[spec.doc_type] = _score_spec(spec, text, text_lower, text_compact)

    ranked = sorted(raws.items(), key=lambda kv: kv[1], reverse=True)
    best_type, best_raw = ranked[0] if ranked else ("unknown", 0.0)
    second_raw = ranked[1][1] if len(ranked) > 1 else 0.0

    top = min(1.0, best_raw)
    # a close runner-up lowers confidence (tie => x0.6)
    confidence = round(top * (1 - 0.4 * min(1.0, second_raw / max(best_raw, 0.01))), 3) if best_raw > 0 else 0.0
    scores = {k: round(min(1.0, v), 3) for k, v in ranked}

    if confidence < min_confidence:
        return Classification("unknown", "Unknown / other", "unknown", confidence, scores,
                              evid.get(best_type, []), method, len(text))
    spec = next(s for s in specs if s.doc_type == best_type)
    return Classification(spec.doc_type, spec.label, spec.tier, confidence, scores,
                          evid[best_type], method, len(text))
