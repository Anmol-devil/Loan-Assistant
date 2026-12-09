"""Plain data containers for the security gate (no behaviour that touches files)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

SEVERITY_WEIGHT = {"info": 0, "low": 8, "medium": 20, "high": 40, "critical": 100}
SEVERITY_ORDER = ["info", "low", "medium", "high", "critical"]


@dataclass
class Finding:
    """One observation. `critical` findings (or blocking=True) refuse the file regardless of score.
    `advisory` findings (provenance, privacy) are shown to the reviewer but never count towards blocking."""
    code: str
    severity: str                      # info | low | medium | high | critical
    title: str
    detail: str = ""
    category: str = "general"          # filetype | container | pdf | office | image | payload | sandbox | encryption | ...
    weight: int = -1                   # default derived from severity
    blocking: bool = False
    advisory: bool = False

    def __post_init__(self) -> None:
        if self.weight < 0:
            self.weight = SEVERITY_WEIGHT[self.severity]
        if self.severity == "critical":
            self.blocking = True

    def to_dict(self) -> Dict[str, Any]:
        return {"code": self.code, "severity": self.severity, "title": self.title, "detail": self.detail,
                "category": self.category, "weight": self.weight, "blocking": self.blocking,
                "advisory": self.advisory}


# verdicts: clean | suspicious | malicious | unsupported       decisions: allow | block | needs_password
@dataclass
class ScanReport:
    attempt_id: str = ""
    filename: str = ""                 # sanitised display name
    sha256: str = ""
    size: int = 0
    extension: str = ""
    detected_type: str = ""
    verdict: str = "clean"
    decision: str = "allow"
    score: int = 0
    findings: List[Finding] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)          # human summary of why it was blocked
    encrypted: bool = False
    decrypted: bool = False
    needs_password: bool = False
    isolation: str = "none"            # bwrap | netns | limits-only | none
    metadata: Dict[str, Any] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)
    admitted_path: str = ""            # the exact bytes that will be parsed (decrypted copy if applicable)
    known_good_cached: bool = False
    seconds: float = 0.0

    @property
    def allowed(self) -> bool:
        return self.decision == "allow"

    def add(self, *f: Finding) -> None:
        self.findings.extend(f)

    def worst(self) -> str:
        sev = [x.severity for x in self.findings if not x.advisory]
        return max(sev, key=SEVERITY_ORDER.index) if sev else "info"

    def to_dict(self) -> Dict[str, Any]:
        return {"attempt_id": self.attempt_id, "filename": self.filename, "sha256": self.sha256, "size": self.size,
                "extension": self.extension, "detected_type": self.detected_type, "verdict": self.verdict,
                "decision": self.decision, "score": self.score, "reasons": self.reasons,
                "findings": [f.to_dict() for f in self.findings], "encrypted": self.encrypted,
                "decrypted": self.decrypted, "needs_password": self.needs_password, "isolation": self.isolation,
                "metadata": self.metadata, "provenance": self.provenance,
                "known_good_cached": self.known_good_cached, "seconds": round(self.seconds, 2)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ScanReport":
        r = cls(**{k: d[k] for k in ("attempt_id", "filename", "sha256", "size", "extension", "detected_type",
                                     "verdict", "decision", "score", "reasons", "encrypted", "decrypted",
                                     "needs_password", "isolation", "metadata", "provenance",
                                     "known_good_cached", "seconds") if k in d})
        r.findings = [Finding(**f) for f in d.get("findings", [])]
        return r
